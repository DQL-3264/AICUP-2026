"""Apply the final class-3 gate to the POINT vote submission."""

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
from .config import CLASS3_GATE_BASE_PRED_CLASSES, CLASS3_GATE_THRESHOLD, FinalRecipe
from .predict_point_vote import load_test_action_hidden_mean
from .stage_utils import PYTHON, add_recipe_args, fold_checkpoint, module_command, recipe_from_args, run_commands
from .train_class3_gate import POSITIVE_CLASS, build_model, forward_selected_logits, parse_ints

MODULE_NAME = "action_point_final.predict_class3_gate"


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    return [[
        *module_command(MODULE_NAME, recipe),
        "--run-internal",
        "--gate-threshold",
        str(CLASS3_GATE_THRESHOLD),
        "--gate-base-pred-classes",
        ",".join(str(value) for value in CLASS3_GATE_BASE_PRED_CLASSES),
    ]]


def require_inputs(recipe: FinalRecipe) -> None:
    for path in (recipe.test_csv, recipe.point_vote_submission_csv, recipe.action_hidden_dir):
        if not path.exists():
            raise FileNotFoundError(path)
    for fold in range(recipe.n_folds):
        checkpoint = fold_checkpoint(recipe.class3_gate_checkpoint_dir, fold)
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)


def ordered_test_rallies(test_csv: Path, cats: object, feature_columns: list[str] | None) -> list[dict[str, Any]]:
    test_rows = pd.read_csv(test_csv)
    unordered = build_test_rallies(test_rows, cats, feature_columns=feature_columns)
    by_uid = {int(row["rally_uid"]): dict(row) for row in unordered}
    ordered_uids = [int(value) for value in test_rows.drop_duplicates("rally_uid")["rally_uid"].tolist()]
    return [cast(dict[str, Any], by_uid[rally_uid]) for rally_uid in ordered_uids]


@torch.no_grad()
def score_checkpoint(checkpoint_path: Path, recipe: FinalRecipe, batch_size: int, device: torch.device) -> tuple[list[int], list[int], np.ndarray]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    meta = cast(dict[str, Any], checkpoint["meta"])
    raw_args = checkpoint.get("args", {})
    if not isinstance(raw_args, dict):
        raise ValueError(f"checkpoint args must be a dict: {checkpoint_path}")
    model = build_model(argparse.Namespace(**raw_args), meta).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    feature_columns = [str(value) for value in meta.get("feature_columns", list(cast(dict[Any, Any], meta["cats"]).keys()))]
    test_rallies = ordered_test_rallies(recipe.test_csv, meta["cats"], feature_columns)
    expected_uids = [int(row["rally_uid"]) for row in test_rallies]
    expected_lens = [int(row["L"]) for row in test_rallies]
    style = load_test_action_hidden_mean(recipe.action_hidden_dir, expected_uids, expected_lens, recipe.n_folds)
    for row, features in zip(test_rallies, style, strict=True):
        row["player_style_features"] = features
    loader = DataLoader(cast(Any, RallyDataset(test_rallies)), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    scores: list[np.ndarray] = []
    for batch in loader:
        logits, _aux_logits = forward_selected_logits(model, batch, device)
        score = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy().astype(np.float32)
        scores.append(score)
    return expected_uids, expected_lens, np.concatenate(scores).astype(np.float32)


def build_test_scores(recipe: FinalRecipe, batch_size: int, device: torch.device) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    reference_uids: list[int] | None = None
    reference_lens: list[int] | None = None
    fold_scores: list[np.ndarray] = []
    for fold in range(recipe.n_folds):
        checkpoint = fold_checkpoint(recipe.class3_gate_checkpoint_dir, fold)
        print(f"[final-class3] detector fold={fold} checkpoint={checkpoint}", flush=True)
        rally_uids, prefix_lens, scores = score_checkpoint(checkpoint, recipe, batch_size, device)
        if reference_uids is None:
            reference_uids = rally_uids
            reference_lens = prefix_lens
        elif rally_uids != reference_uids or prefix_lens != reference_lens:
            raise ValueError(f"detector test row alignment mismatch for fold{fold}")
        fold_scores.append(scores)
    if reference_uids is None or reference_lens is None:
        raise ValueError("no class3 gate scores were produced")
    score_matrix = np.stack(fold_scores, axis=1).astype(np.float32)
    return reference_uids, reference_lens, score_matrix, score_matrix.mean(axis=1).astype(np.float32)


def apply_class3_gate(base_point: np.ndarray, mean_scores: np.ndarray, *, threshold: float, gate_classes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    old_point = np.asarray(base_point, dtype=np.int64)
    scores = np.asarray(mean_scores, dtype=np.float32)
    eligible = np.isin(old_point, np.asarray(gate_classes, dtype=np.int64))
    overrides = eligible & (scores >= float(threshold))
    new_point = old_point.copy()
    new_point[overrides] = POSITIVE_CLASS
    return new_point.astype(np.int64), overrides.astype(bool)


def value_counts(values: np.ndarray) -> dict[str, int]:
    return {str(int(k)): int(v) for k, v in pd.Series(values.astype(int)).value_counts().sort_index().to_dict().items()}


def write_candidate(recipe: FinalRecipe, gate_classes: tuple[int, ...], threshold: float, rally_uids: list[int], prefix_lens: list[int], score_matrix: np.ndarray, mean_scores: np.ndarray) -> dict[str, object]:
    base = pd.read_csv(recipe.point_vote_submission_csv)
    test_rows = pd.read_csv(recipe.test_csv)
    expected_uids = [int(value) for value in test_rows.drop_duplicates("rally_uid")["rally_uid"].tolist()]
    if expected_uids != rally_uids:
        raise ValueError("detector score order does not match test CSV")
    if [int(value) for value in base["rally_uid"].tolist()] != rally_uids:
        raise ValueError("base CSV rally_uid order does not match test CSV")
    old_point = base["pointId"].to_numpy(dtype=np.int64)
    new_point, overrides = apply_class3_gate(old_point, mean_scores, threshold=threshold, gate_classes=gate_classes)
    eligible = np.isin(old_point, np.asarray(gate_classes, dtype=np.int64))
    output = base.copy()
    output["pointId"] = new_point.astype(int)
    validate_submission_frame(output)
    validate_submission_matches_test_csv(output, recipe.test_csv)
    recipe.class3_gate_submission_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(recipe.class3_gate_submission_csv, index=False, lineterminator="\n")
    score_rows: dict[str, object] = {
        "rally_uid": rally_uids,
        "prefix_len": prefix_lens,
        "base_pointId": old_point.astype(int),
        "class3_score_mean": mean_scores.astype(float),
        "eligible": eligible.astype(int),
        "override_to_3": overrides.astype(int),
    }
    for fold in range(score_matrix.shape[1]):
        score_rows[f"class3_score_fold{fold}"] = score_matrix[:, fold].astype(float)
    scores_csv = recipe.class3_gate_dir / "submission_class3_gnn_gate0944_test_scores.csv"
    scores_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(score_rows).to_csv(scores_csv, index=False, lineterminator="\n")
    changed = new_point != old_point
    winner = output["serverGetPoint"].to_numpy(dtype=float)
    report: dict[str, object] = {
        "base_csv": str(recipe.point_vote_submission_csv),
        "output_csv": str(recipe.class3_gate_submission_csv),
        "test_csv": str(recipe.test_csv),
        "scores_csv": str(scores_csv),
        "rows": int(len(output)),
        "unique_rally_uid": int(cast(Any, output["rally_uid"].nunique())),
        "gate_threshold": float(threshold),
        "gate_base_pred_classes": [int(value) for value in gate_classes],
        "detector_score_policy": "mean_over_final_class3_gate_fold0_to_fold4",
        "changed_point_rows_vs_base": int(changed.sum()),
        "overrides_to_class3": int(overrides.sum()),
        "eligible_rows": int(eligible.sum()),
        "base_point_distribution": value_counts(old_point),
        "output_point_distribution": value_counts(new_point),
        "score_summary": {"min": float(mean_scores.min()), "max": float(mean_scores.max()), "mean": float(mean_scores.mean()), "std": float(mean_scores.std()), "threshold_or_higher": int((mean_scores >= float(threshold)).sum())},
        "serverGetPoint_range": [float(winner.min()), float(winner.max())],
        "action_same_as_base": bool((output["actionId"].to_numpy(dtype=int) == base["actionId"].to_numpy(dtype=int)).all()),
        "winner_same_as_base": bool(np.allclose(output["serverGetPoint"].to_numpy(dtype=float), base["serverGetPoint"].to_numpy(dtype=float), atol=0.0, rtol=0.0)),
    }
    report_path = recipe.class3_gate_dir / "submission_class3_gnn_gate0944_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_class3_gated_submission(recipe: FinalRecipe, *, threshold: float, gate_classes: tuple[int, ...], batch_size: int, cpu: bool) -> dict[str, object]:
    require_inputs(recipe)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    rally_uids, prefix_lens, score_matrix, mean_scores = build_test_scores(recipe, batch_size, device)
    return write_candidate(recipe, gate_classes, threshold, rally_uids, prefix_lens, score_matrix, mean_scores)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    parser.add_argument("--run-internal", action="store_true")
    parser.add_argument("--gate-threshold", type=float, default=CLASS3_GATE_THRESHOLD)
    parser.add_argument("--gate-base-pred-classes", type=parse_ints, default=CLASS3_GATE_BASE_PRED_CLASSES)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if args.dry_run:
        print(json.dumps({"threshold": CLASS3_GATE_THRESHOLD, "output_csv": str(recipe.class3_gate_submission_csv)}, indent=2, sort_keys=True))
        return
    if not args.run_internal:
        run_commands(build_stage_commands(recipe), dry_run=False)
        return
    print(json.dumps(build_class3_gated_submission(recipe, threshold=float(args.gate_threshold), gate_classes=tuple(args.gate_base_pred_classes), batch_size=int(args.batch_size), cpu=bool(args.cpu)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
