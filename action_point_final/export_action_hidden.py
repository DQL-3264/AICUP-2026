"""Export ACTION hidden features for downstream POINT and class3 stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import FinalRecipe
from .stage_utils import PYTHON, add_recipe_args, checkpoint_pattern, module_command, recipe_from_args, run_commands

MODULE_NAME = "action_point_final.export_action_hidden"


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    return [[
        PYTHON,
        "-m",
        "workbase.evaluation.export_gnn_action_features",
        "--clean-rows-csv",
        str(recipe.processed_dir / "clean_rows.csv"),
        "--prefix-samples-csv",
        str(recipe.processed_dir / "prefix_samples.csv"),
        "--test-csv",
        str(recipe.test_csv),
        "--checkpoint-pattern",
        checkpoint_pattern(recipe.action_checkpoint_dir),
        "--n-folds",
        str(recipe.n_folds),
        "--batch-size",
        str(recipe.batch_size),
        "--source-name",
        "final_action",
        "--output-dir",
        str(recipe.action_hidden_dir),
        "--export-all-train-hidden",
    ]]


def _load_hidden_npz(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with np.load(path) as data:
        hidden = data["hidden"].astype(np.float32)
        meta = {name: data[name].copy() for name in data.files if name != "hidden"}
    return hidden, meta


def write_action_hidden_style_csv(recipe: FinalRecipe) -> dict[str, Any]:
    hidden_parts: list[np.ndarray] = []
    reference_meta: dict[str, np.ndarray] | None = None
    for fold in range(recipe.n_folds):
        hidden, meta = _load_hidden_npz(recipe.action_hidden_dir / f"train_all_hidden_fold{fold}.npz")
        if reference_meta is None:
            reference_meta = meta
        else:
            for key, values in reference_meta.items():
                if key in meta and not np.array_equal(values, meta[key]):
                    raise ValueError(f"train_all_hidden_fold{fold}.npz metadata mismatch for {key}")
        hidden_parts.append(hidden)
    if reference_meta is None:
        raise ValueError("no hidden feature folds were exported")
    stacked = np.stack(hidden_parts, axis=0).astype(np.float32)
    mean_hidden = stacked.mean(axis=0).astype(np.float32)
    columns = [f"player_style_action_hidden_{index}" for index in range(mean_hidden.shape[1])]
    output = pd.DataFrame(mean_hidden, columns=columns)
    recipe.action_hidden_style_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(recipe.action_hidden_style_csv, index=False, lineterminator="\n")
    manifest = {
        "source_cache": str(recipe.action_hidden_dir),
        "output_csv": str(recipe.action_hidden_style_csv),
        "aggregation": "mean_over_final_action_gnn_folds",
        "rows": int(len(output)),
        "feature_dim": int(mean_hidden.shape[1]),
        "finite": bool(np.isfinite(mean_hidden).all()),
        "abs_mean": float(np.abs(mean_hidden).mean()),
        "std_mean": float(mean_hidden.std(axis=0).mean()),
    }
    manifest_path = recipe.action_hidden_dir / "player_style_action_hidden_5fold_mean_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    run_commands(build_stage_commands(recipe), dry_run=args.dry_run)
    if not args.dry_run:
        manifest = write_action_hidden_style_csv(recipe)
        print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
