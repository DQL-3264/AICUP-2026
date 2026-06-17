"""Run final action/point prediction from a prepared weights bundle."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
from pathlib import Path
from typing import Protocol, cast

from .build_artifacts import build_final_artifacts
from .config import FinalRecipe
from .prepare_training_data import write_prepared_training_csv
from .stage_utils import PYTHON, module_command

WEIGHTS_STAGE_MODULES = {
    "export_action_hidden": "action_point_final.export_action_hidden",
    "train_point_vote": "action_point_final.train_point_vote",
    "predict_point_vote": "action_point_final.predict_point_vote",
    "predict_class3_gate": "action_point_final.predict_class3_gate",
    "predict_action_pointback": "action_point_final.predict_action_pointback",
    "predict_final": "action_point_final.predict_final",
    "verify": "action_point_final.verify",
}

WEIGHTS_STAGE_NAMES = (
    "prepare_training_data",
    "build_artifacts",
    "fill_base_csv",
    "export_action_hidden",
    "train_point_vote",
    "predict_point_vote",
    "predict_class3_gate",
    "predict_action_pointback",
    "predict_final",
    "verify",
)


class SeedBaseModule(Protocol):
    def seed_base_submission(self, recipe: FinalRecipe, *, dry_run: bool = False) -> dict[str, object]: ...


class StageModule(Protocol):
    def build_command(self, recipe: FinalRecipe | None = None) -> list[str]: ...


def _stage_command(stage: str, recipe: FinalRecipe) -> list[str]:
    if stage == "prepare_training_data":
        return [PYTHON, "-m", "action_point_final.prepare_training_data", "--train-csv", str(recipe.train_csv), "--output-csv", str(recipe.fixed_train_csv)]
    if stage == "build_artifacts":
        return [PYTHON, "-m", "action_point_final.build_artifacts", "--train-csv", str(recipe.train_csv), "--test-csv", str(recipe.test_csv), "--processed-dir", str(recipe.processed_dir), "--generated-root", str(recipe.generated_root)]
    if stage == "fill_base_csv":
        return [PYTHON, "-m", "action_point_final.seed_frozen_base", "--train-csv", str(recipe.train_csv), "--test-csv", str(recipe.test_csv), "--processed-dir", str(recipe.processed_dir), "--generated-root", str(recipe.generated_root)]
    command = module_command(WEIGHTS_STAGE_MODULES[stage], recipe)
    if stage == "train_point_vote":
        command.append("--skip-train")
    return command


def build_dry_run_plan(recipe: FinalRecipe | None = None) -> dict[str, object]:
    recipe = recipe or FinalRecipe()
    stage_outputs = {
        "prepare_training_data": recipe.fixed_train_csv,
        "build_artifacts": recipe.processed_dir,
        "fill_base_csv": recipe.action_base_submission_csv,
        "export_action_hidden": recipe.action_hidden_dir,
        "train_point_vote": recipe.point_vote_style_csv,
        "predict_point_vote": recipe.point_vote_submission_csv,
        "predict_class3_gate": recipe.class3_gate_submission_csv,
        "predict_action_pointback": recipe.final_submission_csv,
        "predict_final": recipe.final_submission_csv,
        "verify": recipe.report_dir / "verification.json",
    }
    return {
        "mode": "weights_only_action_point_prediction",
        "required_inputs": [str(path) for path in recipe.required_input_paths()],
        "weights_manifest": str(recipe.checkpoint_dir / "final_weights_manifest.json"),
        "stages": [
            {"name": stage, "output": str(stage_outputs[stage]), "command": _stage_command(stage, recipe)}
            for stage in WEIGHTS_STAGE_NAMES
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test_new.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/action_point_final/action_transductive"))
    parser.add_argument("--generated-root", type=Path, default=Path("outputs/action_point_final"))
    parser.add_argument("--weights-root", type=Path, default=None, help="Directory containing the checkpoints/ weights bundle")
    parser.add_argument("--stage", choices=("all", *WEIGHTS_STAGE_NAMES), default="all")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def recipe_from_args(args: argparse.Namespace) -> FinalRecipe:
    weights_root = cast(Path | None, args.weights_root)
    return FinalRecipe(
        train_csv=cast(Path, args.train_csv),
        test_csv=cast(Path, args.test_csv),
        processed_dir=cast(Path, args.processed_dir),
        generated_root=cast(Path, args.generated_root),
        checkpoint_root=weights_root / "checkpoints" if weights_root is not None else None,
    )


def run_stage(stage: str, recipe: FinalRecipe) -> None:
    if stage == "prepare_training_data":
        write_prepared_training_csv(recipe.train_csv, recipe.fixed_train_csv)
        return
    if stage == "build_artifacts":
        build_final_artifacts(recipe)
        return
    if stage == "fill_base_csv":
        module = importlib.import_module(f"{__package__}.seed_frozen_base")
        cast(SeedBaseModule, cast(object, module)).seed_base_submission(recipe)
        return
    module = importlib.import_module(WEIGHTS_STAGE_MODULES[stage])
    command = cast(StageModule, cast(object, module)).build_command(recipe)
    if stage == "train_point_vote":
        command.append("--skip-train")
    subprocess.run(command, check=True)


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if cast(bool, args.dry_run):
        print(json.dumps(build_dry_run_plan(recipe), indent=2, sort_keys=True))
        return
    stage_arg = cast(str, args.stage)
    stages = WEIGHTS_STAGE_NAMES if stage_arg == "all" else (stage_arg,)
    for stage in stages:
        run_stage(stage, recipe)


if __name__ == "__main__":
    main()
