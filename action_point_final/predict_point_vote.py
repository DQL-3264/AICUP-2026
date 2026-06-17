"""Build the final 15-checkpoint ACTION-hidden POINT vote submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from workbase.data.loader import RallyDataset, build_test_rallies, collate_fn
from workbase.evaluation.point_structured_decode import structured_point_scores
from workbase.inference.export_weighted_cache_submission import validate_submission_frame, validate_submission_matches_test_csv
from workbase.inference.model_loader import load_nn_model
from .workbase.training.train_temporal_gnn import point_structured_decode_enabled
from .config import FinalRecipe, POINT_FAMILY_WEIGHTS
from .stage_utils import PYTHON, add_recipe_args, module_command, recipe_from_args, run_commands

MODULE_NAME = "action_point_final.predict_point_vote"


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    return [[*module_command(MODULE_NAME, recipe), "--run-internal"]]


def ordered_test_rallies(test_csv: Path, cats: object) -> list[dict[str, Any]]:
    test_rows = pd.read_csv(test_csv)
    unordered = build_test_rallies(test_rows, cats)
    by_uid = {int(row["rally_uid"]): dict(row) for row in unordered}
    ordered_uids = [int(value) for value in test_rows.drop_duplicates("rally_uid")["rally_uid"].tolist()]
    return [by_uid[rally_uid] for rally_uid in ordered_uids]


def load_test_action_hidden_mean(root: Path, expected_uids: list[int], expected_lens: list[int], n_folds: int) -> np.ndarray:
    hidden_parts: list[np.ndarray] = []
    reference_uids: np.ndarray | None = None
    reference_lens: np.ndarray | None = None
    for fold in range(n_folds):
        path = root / f"test_hidden_fold{fold}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as data:
            hidden = data["hidden"].astype(np.float32)
            rally_uid = data["rally_uid"].astype(np.int64)
            prefix_len = data["prefix_len"].astype(np.int64)
        if reference_uids is None or reference_lens is None:
            reference_uids = rally_uid
            reference_lens = prefix_len
        elif not np.array_equal(rally_uid, reference_uids) or not np.array_equal(prefix_len, reference_lens):
            raise ValueError(f"test hidden fold{fold} row order mismatch")
        hidden_parts.append(hidden)
    if reference_uids is None or reference_lens is None:
        raise ValueError("no ACTION hidden folds were found")
    if reference_uids.tolist() != expected_uids:
        raise ValueError("test hidden rally_uid order does not match test CSV order")
    if reference_lens.tolist() != expected_lens:
        raise ValueError("test hidden prefix_len order does not match test CSV contexts")
    return np.mean(np.stack(hidden_parts, axis=0), axis=0).astype(np.float32)


def checkpoint_args(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    raw_args = checkpoint.get("args", {})
    if not isinstance(raw_args, dict):
        raise ValueError(f"checkpoint args must be a dict: {path}")
    return dict(raw_args)


@torch.no_grad()
def predict_point_probabilities(
    checkpoint_path: Path,
    test_csv: Path,
    action_hidden_root: Path,
    batch_size: int,
    n_folds: int,
    device: torch.device,
) -> tuple[list[int], list[int], list[int], np.ndarray]:
    args = checkpoint_args(checkpoint_path)
    model, raw_meta = load_nn_model(checkpoint_path, device)
    meta = dict(raw_meta)
    labels = [int(value) for value in meta["pt_classes"].tolist()]
    test_rallies = ordered_test_rallies(test_csv, meta["cats"])
    expected_uids = [int(row["rally_uid"]) for row in test_rallies]
    expected_lens = [int(row["L"]) for row in test_rallies]
    style = load_test_action_hidden_mean(action_hidden_root, expected_uids, expected_lens, n_folds)
    for row, features in zip(test_rallies, style, strict=True):
        row["player_style_features"] = features
    loader = DataLoader(cast(Any, RallyDataset(test_rallies)), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    if int(getattr(model, "player_style_dim", 0)) <= 0:
        raise ValueError(f"checkpoint does not consume ACTION hidden feature node: {checkpoint_path}")
    probability_parts: list[np.ndarray] = []
    model.eval()
    for batch in loader:
        features = batch["X"].to(device)
        lengths = batch["L"].to(device)
        player_style_features = batch["player_style_features"].to(device)
        if point_structured_decode_enabled(argparse.Namespace(**args)):
            output = model.forward_with_diagnostics(features, lengths, player_style_features=player_style_features)
            scores = structured_point_scores(
                output.point_logits,
                point_classes=labels,
                none_logits=output.point_none_logits,
                depth_logits=output.point_depth_logits,
                side_logits=output.point_side_logits,
                none_weight=float(args.get("point_structured_none_weight", 0.0) or 0.0),
                depth_weight=float(args.get("point_structured_depth_weight", 0.0) or 0.0),
                side_weight=float(args.get("point_structured_side_weight", 0.0) or 0.0),
            )
        else:
            scores = model(features, lengths, player_style_features=player_style_features)
            if isinstance(scores, tuple):
                scores = scores[1]
        rows = torch.arange(int(features.size(0)), device=device)
        selected = scores[rows, lengths - 1]
        probability_parts.append(torch.softmax(selected, dim=-1).detach().cpu().numpy().astype(np.float32))
    return expected_uids, expected_lens, labels, np.vstack(probability_parts).astype(np.float32)


def family_checkpoint(recipe: FinalRecipe, family: str, fold: int) -> Path:
    return recipe.point_vote_checkpoint_dir / family / f"fold{fold}.pt"


def require_inputs(recipe: FinalRecipe) -> None:
    for path in (recipe.test_csv, recipe.action_base_submission_csv, recipe.action_hidden_dir):
        if not path.exists():
            raise FileNotFoundError(path)
    for family in POINT_FAMILY_WEIGHTS:
        for fold in range(recipe.n_folds):
            checkpoint = family_checkpoint(recipe, family, fold)
            if not checkpoint.exists():
                raise FileNotFoundError(f"{family} fold{fold}: {checkpoint}")


def build_family_test_probabilities(recipe: FinalRecipe, device: torch.device) -> tuple[list[int], list[int], list[int], dict[str, np.ndarray]]:
    reference_uids: list[int] | None = None
    reference_lens: list[int] | None = None
    reference_labels: list[int] | None = None
    family_probabilities: dict[str, np.ndarray] = {}
    for family in POINT_FAMILY_WEIGHTS:
        fold_probabilities: list[np.ndarray] = []
        for fold in range(recipe.n_folds):
            checkpoint = family_checkpoint(recipe, family, fold)
            print(f"[final-point] family={family} fold={fold}", flush=True)
            rally_uids, prefix_lens, labels, probabilities = predict_point_probabilities(
                checkpoint,
                recipe.test_csv,
                recipe.action_hidden_dir,
                recipe.batch_size,
                recipe.n_folds,
                device,
            )
            if reference_uids is None:
                reference_uids = rally_uids
                reference_lens = prefix_lens
                reference_labels = labels
            elif rally_uids != reference_uids or prefix_lens != reference_lens or labels != reference_labels:
                raise ValueError(f"prediction alignment mismatch for {family} fold{fold}")
            fold_probabilities.append(probabilities)
        family_probabilities[family] = np.mean(np.stack(fold_probabilities, axis=0), axis=0).astype(np.float32)
    if reference_uids is None or reference_lens is None or reference_labels is None:
        raise ValueError("no POINT family predictions were produced")
    return reference_uids, reference_lens, reference_labels, family_probabilities


def blend_family_probabilities(probabilities: dict[str, np.ndarray]) -> np.ndarray:
    missing = set(POINT_FAMILY_WEIGHTS) - set(probabilities)
    if missing:
        raise ValueError(f"missing POINT family probabilities: {sorted(missing)}")
    total = np.zeros_like(next(iter(probabilities.values())), dtype=np.float64)
    for family, weight in POINT_FAMILY_WEIGHTS.items():
        total += float(weight) * probabilities[family].astype(np.float64)
    return total.astype(np.float32)


def _counts(values: np.ndarray) -> dict[str, int]:
    return {str(int(k)): int(v) for k, v in pd.Series(values.astype(int)).value_counts().sort_index().to_dict().items()}


def write_candidate(
    recipe: FinalRecipe,
    rally_uids: list[int],
    labels: list[int],
    point_probabilities: np.ndarray,
    family_probabilities: dict[str, np.ndarray],
) -> dict[str, object]:
    base = pd.read_csv(recipe.action_base_submission_csv)
    test_rows = pd.read_csv(recipe.test_csv)
    expected_order = [int(value) for value in test_rows.drop_duplicates("rally_uid")["rally_uid"].tolist()]
    if expected_order != rally_uids:
        raise ValueError("model prediction order does not match test CSV")
    if [int(value) for value in base["rally_uid"].tolist()] != rally_uids:
        raise ValueError("base CSV rally_uid order does not match test CSV")
    label_array = np.asarray(labels, dtype=np.int64)
    point_predictions = label_array[np.argmax(point_probabilities, axis=1)].astype(int)
    output = base.copy()
    output["pointId"] = point_predictions
    validate_submission_frame(output)
    validate_submission_matches_test_csv(output, recipe.test_csv)
    recipe.point_vote_submission_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(recipe.point_vote_submission_csv, index=False, lineterminator="\n")
    old_point = base["pointId"].to_numpy(dtype=int)
    winner = output["serverGetPoint"].to_numpy(dtype=float)
    report: dict[str, object] = {
        "base_csv": str(recipe.action_base_submission_csv),
        "output_csv": str(recipe.point_vote_submission_csv),
        "test_csv": str(recipe.test_csv),
        "rows": int(len(output)),
        "unique_rally_uid": int(cast(Any, output["rally_uid"].nunique())),
        "point_classes": [int(value) for value in labels],
        "family_weights": POINT_FAMILY_WEIGHTS,
        "checkpoint_votes": int(recipe.n_folds * len(POINT_FAMILY_WEIGHTS)),
        "changed_point_rows_vs_base": int((point_predictions != old_point).sum()),
        "point_distribution": _counts(point_predictions),
        "family_point_distributions": {
            family: _counts(label_array[np.argmax(matrix, axis=1)]) for family, matrix in family_probabilities.items()
        },
        "serverGetPoint_range": [float(winner.min()), float(winner.max())],
        "action_same_as_base": bool((output["actionId"].to_numpy(dtype=int) == base["actionId"].to_numpy(dtype=int)).all()),
        "winner_same_as_base": bool(np.allclose(output["serverGetPoint"].to_numpy(dtype=float), base["serverGetPoint"].to_numpy(dtype=float), atol=0.0, rtol=0.0)),
    }
    report_path = recipe.point_vote_dir / "submission_actionhidden_oofvote15_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_point_vote_submission(recipe: FinalRecipe, *, cpu: bool = False) -> dict[str, object]:
    require_inputs(recipe)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    rally_uids, _prefix_lens, labels, family_probabilities = build_family_test_probabilities(recipe, device)
    blended = blend_family_probabilities(family_probabilities)
    max_row_sum_error = float(np.max(np.abs(blended.sum(axis=1) - 1.0)))
    if max_row_sum_error > 1e-5:
        raise ValueError(f"blended probability rows do not sum to 1: {max_row_sum_error}")
    return write_candidate(recipe, rally_uids, labels, blended, family_probabilities)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    parser.add_argument("--run-internal", action="store_true", help="Execute the in-module prediction implementation")
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if args.dry_run:
        print(json.dumps({"families": POINT_FAMILY_WEIGHTS, "output_csv": str(recipe.point_vote_submission_csv)}, indent=2, sort_keys=True))
        return
    if not args.run_internal:
        run_commands(build_stage_commands(recipe), dry_run=False)
        return
    print(json.dumps(build_point_vote_submission(recipe, cpu=bool(args.cpu)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
