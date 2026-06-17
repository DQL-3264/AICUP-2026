"""Build the final ACTION point-back/focal-mix submission ."""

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
from workbase.inference.export_weighted_cache_submission import validate_submission_frame, validate_submission_matches_test_csv
from workbase.inference.model_loader import load_nn_model
from workbase.utils.ensemble import align
from .config import ACTION_POINTBACK_WEIGHTS, FinalRecipe
from .predict_point_vote import build_family_test_probabilities, blend_family_probabilities
from .stage_utils import PYTHON, add_recipe_args, module_command, recipe_from_args, run_commands

MODULE_NAME = "action_point_final.predict_action_pointback"
POINT_CLASSES = list(range(10))


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    return [[*module_command(MODULE_NAME, recipe), "--run-internal"]]


def action_checkpoint(recipe: FinalRecipe, member_name: str, fold: int) -> Path:
    if member_name == "baseline25":
        return recipe.action_checkpoint_dir / f"fold{fold}.pt"
    return recipe.action_pointback_checkpoint_dir / member_name / f"fold{fold}.pt"


def require_inputs(recipe: FinalRecipe) -> None:
    for path in (recipe.test_csv, recipe.class3_gate_submission_csv, recipe.action_hidden_dir):
        if not path.exists():
            raise FileNotFoundError(path)
    for member_name in ACTION_POINTBACK_WEIGHTS:
        for fold in range(recipe.n_folds):
            path = action_checkpoint(recipe, member_name, fold)
            if not path.exists():
                raise FileNotFoundError(f"{member_name} fold{fold}: {path}")


def ordered_test_rallies(test_csv: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
    test_rows = pd.read_csv(test_csv)
    feature_columns = [str(value) for value in meta.get("feature_columns", list(cast(dict[Any, Any], meta["cats"]).keys()))]
    unordered = build_test_rallies(test_rows, meta["cats"], feature_columns=feature_columns)
    by_uid = {int(row["rally_uid"]): dict(row) for row in unordered}
    ordered_uids = [int(value) for value in test_rows.drop_duplicates("rally_uid")["rally_uid"].tolist()]
    return [cast(dict[str, Any], by_uid[rally_uid]) for rally_uid in ordered_uids]


def model_uses_player_style(model: torch.nn.Module) -> bool:
    return int(getattr(model, "player_style_dim", 0)) > 0


def build_point_stack_features(recipe: FinalRecipe, device: torch.device) -> tuple[list[int], list[int], np.ndarray]:
    rally_uids, prefix_lens, labels, family_probabilities = build_family_test_probabilities(recipe, device)
    aligned_families = {name: align(probabilities, labels, POINT_CLASSES).astype(np.float32) for name, probabilities in family_probabilities.items()}
    blend = align(blend_family_probabilities(family_probabilities), labels, POINT_CLASSES).astype(np.float32)
    stack = np.concatenate([aligned_families["baseline"], aligned_families["hgt_lite"], aligned_families["interaction_fm"], blend], axis=1).astype(np.float32)
    return rally_uids, prefix_lens, stack


@torch.no_grad()
def predict_action_checkpoint(
    checkpoint_path: Path,
    recipe: FinalRecipe,
    point_stack: np.ndarray | None,
    point_stack_uids: list[int] | None,
    batch_size: int,
    device: torch.device,
) -> tuple[list[int], list[int], list[int], np.ndarray]:
    model, raw_meta = load_nn_model(checkpoint_path, device)
    meta = cast(dict[str, Any], raw_meta)
    labels = [int(value) for value in meta["act_classes"].tolist()]
    test_rallies = ordered_test_rallies(recipe.test_csv, meta)
    rally_uids = [int(row["rally_uid"]) for row in test_rallies]
    prefix_lens = [int(row["L"]) for row in test_rallies]
    if model_uses_player_style(model):
        if point_stack is None or point_stack_uids is None:
            raise ValueError(f"checkpoint requires point stack features: {checkpoint_path}")
        if point_stack_uids != rally_uids:
            raise ValueError(f"point stack rally_uid order mismatch for {checkpoint_path}")
        expected_dim = int(getattr(model, "player_style_dim", 0))
        if point_stack.shape != (len(test_rallies), expected_dim):
            raise ValueError(f"point stack shape {point_stack.shape} does not match expected {(len(test_rallies), expected_dim)}")
        for row, features in zip(test_rallies, point_stack, strict=True):
            row["player_style_features"] = features
    loader = DataLoader(cast(Any, RallyDataset(test_rallies)), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    probability_parts: list[np.ndarray] = []
    model.eval()
    for batch in loader:
        features = batch["X"].to(device)
        lengths = batch["L"].to(device)
        kwargs: dict[str, torch.Tensor] = {}
        if model_uses_player_style(model):
            kwargs["player_style_features"] = batch["player_style_features"].to(device)
        outputs = model(features, lengths, **kwargs)
        action_logits = outputs[0] if isinstance(outputs, tuple) else outputs
        row_indices = torch.arange(int(features.size(0)), device=device)
        selected = action_logits[row_indices, lengths - 1]
        probability_parts.append(torch.softmax(selected, dim=-1).detach().cpu().numpy().astype(np.float32))
    return rally_uids, prefix_lens, labels, np.vstack(probability_parts).astype(np.float32)


def build_action_member_probabilities(recipe: FinalRecipe, device: torch.device, point_stack_uids: list[int], point_stack: np.ndarray, batch_size: int) -> tuple[list[int], list[int], list[int], dict[str, np.ndarray]]:
    reference_uids: list[int] | None = None
    reference_lens: list[int] | None = None
    all_action_classes: set[int] = set()
    raw_member_probabilities: dict[str, list[tuple[np.ndarray, list[int]]]] = {}
    for member_name in ACTION_POINTBACK_WEIGHTS:
        print(f"[final-action] member={member_name}", flush=True)
        fold_outputs: list[tuple[np.ndarray, list[int]]] = []
        for fold in range(recipe.n_folds):
            checkpoint_path = action_checkpoint(recipe, member_name, fold)
            rally_uids, prefix_lens, labels, probabilities = predict_action_checkpoint(
                checkpoint_path,
                recipe,
                point_stack if member_name == "point_oof_stack" else None,
                point_stack_uids if member_name == "point_oof_stack" else None,
                batch_size,
                device,
            )
            if reference_uids is None:
                reference_uids = rally_uids
                reference_lens = prefix_lens
            elif rally_uids != reference_uids or prefix_lens != reference_lens:
                raise ValueError(f"prediction alignment mismatch for {member_name} fold{fold}")
            all_action_classes.update(labels)
            fold_outputs.append((probabilities, labels))
        raw_member_probabilities[member_name] = fold_outputs
    if reference_uids is None or reference_lens is None:
        raise ValueError("no ACTION member predictions were produced")
    action_classes = sorted(all_action_classes)
    member_probabilities: dict[str, np.ndarray] = {}
    for member_name, fold_outputs in raw_member_probabilities.items():
        aligned = [align(probabilities, labels, action_classes) for probabilities, labels in fold_outputs]
        member_probabilities[member_name] = np.mean(np.stack(aligned, axis=0), axis=0).astype(np.float32)
    return reference_uids, reference_lens, action_classes, member_probabilities


def blend_action_probabilities(member_probabilities: dict[str, np.ndarray]) -> np.ndarray:
    missing = set(ACTION_POINTBACK_WEIGHTS) - set(member_probabilities)
    if missing:
        raise ValueError(f"missing ACTION member probabilities: {sorted(missing)}")
    total = np.zeros_like(next(iter(member_probabilities.values())), dtype=np.float64)
    weight_sum = 0.0
    for member_name, weight in ACTION_POINTBACK_WEIGHTS.items():
        weight_sum += float(weight)
        total += float(weight) * member_probabilities[member_name].astype(np.float64)
    if not np.isclose(weight_sum, 1.0):
        raise ValueError(f"member weights must sum to 1, got {weight_sum}")
    return total.astype(np.float32)


def integer_counts(values: np.ndarray) -> dict[str, int]:
    counts = pd.Series(np.asarray(values, dtype=np.int64)).value_counts().sort_index()
    return {str(int(cast(Any, key))): int(cast(Any, value)) for key, value in counts.items()}


def write_candidate(recipe: FinalRecipe, rally_uids: list[int], prefix_lens: list[int], action_classes: list[int], member_probabilities: dict[str, np.ndarray], blended_action: np.ndarray) -> dict[str, object]:
    base = pd.read_csv(recipe.class3_gate_submission_csv)
    test_rows = pd.read_csv(recipe.test_csv)
    expected_uids = [int(value) for value in test_rows.drop_duplicates("rally_uid")["rally_uid"].tolist()]
    if expected_uids != rally_uids:
        raise ValueError("action prediction order does not match test CSV")
    if [int(value) for value in base["rally_uid"].tolist()] != rally_uids:
        raise ValueError("base CSV rally_uid order does not match test CSV")
    row_sums = blended_action.sum(axis=1)
    max_row_sum_error = float(np.max(np.abs(row_sums - 1.0)))
    if max_row_sum_error > 1e-5:
        raise ValueError(f"blended action rows do not sum to 1: {max_row_sum_error}")
    label_array = np.asarray(action_classes, dtype=np.int64)
    action_predictions = label_array[np.argmax(blended_action, axis=1)].astype(int)
    output = base.copy()
    old_action = base["actionId"].to_numpy(dtype=np.int64)
    output["actionId"] = action_predictions
    validate_submission_frame(output)
    validate_submission_matches_test_csv(output, recipe.test_csv)
    recipe.final_submission_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(recipe.final_submission_csv, index=False, lineterminator="\n")
    recipe.action_pointback_probabilities_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(recipe.action_pointback_probabilities_npz),
        baseline25=member_probabilities["baseline25"],
        point_oof_stack=member_probabilities["point_oof_stack"],
        hgtlite=member_probabilities["hgtlite"],
        fttoken=member_probabilities["fttoken"],
        fttoken_focal100=member_probabilities["fttoken_focal100"],
        blended_action=blended_action,
        action_classes=label_array,
        rally_uid=np.asarray(rally_uids, dtype=np.int64),
        prefix_len=np.asarray(prefix_lens, dtype=np.int64),
    )
    winner = output["serverGetPoint"].to_numpy(dtype=float)
    changed = action_predictions != old_action
    report: dict[str, object] = {
        "base_csv": str(recipe.class3_gate_submission_csv),
        "output_csv": str(recipe.final_submission_csv),
        "test_csv": str(recipe.test_csv),
        "probabilities_npz": str(recipe.action_pointback_probabilities_npz),
        "rows": int(len(output)),
        "unique_rally_uid": int(cast(Any, output["rally_uid"].nunique())),
        "action_classes": [int(value) for value in action_classes],
        "member_weights": {member_name: float(weight) for member_name, weight in ACTION_POINTBACK_WEIGHTS.items()},
        "folds_per_member": int(recipe.n_folds),
        "changed_action_rows_vs_base": int(changed.sum()),
        "changed_action_share_vs_base": float(np.mean(changed)),
        "action_distribution": integer_counts(output["actionId"].to_numpy(dtype=np.int64)),
        "member_action_distributions": {member_name: integer_counts(label_array[np.argmax(probabilities, axis=1)]) for member_name, probabilities in member_probabilities.items()},
        "max_action_row_sum_error": max_row_sum_error,
        "point_same_as_base": bool((output["pointId"].to_numpy(dtype=int) == base["pointId"].to_numpy(dtype=int)).all()),
        "winner_same_as_base": bool(np.allclose(output["serverGetPoint"].to_numpy(dtype=float), base["serverGetPoint"].to_numpy(dtype=float), atol=0.0, rtol=0.0)),
        "serverGetPoint_range": [float(winner.min()), float(winner.max())],
    }
    report_path = recipe.action_pointback_dir / "submission_action_pointback_fttoken_focalmix_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_action_pointback_submission(recipe: FinalRecipe, *, batch_size: int, cpu: bool) -> dict[str, object]:
    require_inputs(recipe)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    point_stack_uids, _point_stack_lens, point_stack = build_point_stack_features(recipe, device)
    rally_uids, prefix_lens, action_classes, member_probabilities = build_action_member_probabilities(recipe, device, point_stack_uids, point_stack, batch_size)
    blended_action = blend_action_probabilities(member_probabilities)
    return write_candidate(recipe, rally_uids, prefix_lens, action_classes, member_probabilities, blended_action)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    parser.add_argument("--run-internal", action="store_true")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if args.dry_run:
        print(json.dumps({"weights": ACTION_POINTBACK_WEIGHTS, "output_csv": str(recipe.final_submission_csv)}, indent=2, sort_keys=True))
        return
    if not args.run_internal:
        run_commands(build_stage_commands(recipe), dry_run=False)
        return
    print(json.dumps(build_action_pointback_submission(recipe, batch_size=int(args.batch_size), cpu=bool(args.cpu)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
