"""Final action/point orchestration entrypoint."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

from .build_artifacts import build_final_artifacts
from .config import FinalRecipe
from .prepare_training_data import write_prepared_training_csv
from .stage_utils import PYTHON, module_command

STAGE_MODULES = {
    "seed_neutral_base": "action_point_final.seed_frozen_base",
    "train_action": "action_point_final.train_action",
    "export_action_hidden": "action_point_final.export_action_hidden",
    "train_point_vote": "action_point_final.train_point_vote",
    "predict_point_vote": "action_point_final.predict_point_vote",
    "train_class3_gate": "action_point_final.train_class3_gate",
    "predict_class3_gate": "action_point_final.predict_class3_gate",
    "train_action_pointback": "action_point_final.train_action_pointback",
    "predict_action_pointback": "action_point_final.predict_action_pointback",
    "predict_final": "action_point_final.predict_final",
    "verify": "action_point_final.verify",
}

STAGE_NAMES = (
    "prepare_training_data",
    "build_artifacts",
    *STAGE_MODULES.keys(),
)


def _stage_command(stage: str, recipe: FinalRecipe) -> list[str]:
    if stage == "prepare_training_data":
        return [PYTHON, "-m", "action_point_final.prepare_training_data", "--train-csv", str(recipe.train_csv), "--output-csv", str(recipe.fixed_train_csv)]
    if stage == "build_artifacts":
        return [PYTHON, "-m", "action_point_final.build_artifacts", "--train-csv", str(recipe.train_csv), "--test-csv", str(recipe.test_csv), "--processed-dir", str(recipe.processed_dir), "--generated-root", str(recipe.generated_root)]
    return module_command(STAGE_MODULES[stage], recipe)


def build_dry_run_plan(recipe: FinalRecipe | None = None) -> dict[str, Any]:
    recipe = recipe or FinalRecipe()
    stage_outputs = {
        "prepare_training_data": recipe.fixed_train_csv,
        "build_artifacts": recipe.processed_dir,
        "seed_neutral_base": recipe.action_base_submission_csv,
        "train_action": recipe.action_checkpoint_dir,
        "export_action_hidden": recipe.action_hidden_dir,
        "train_point_vote": recipe.point_vote_checkpoint_dir,
        "predict_point_vote": recipe.point_vote_submission_csv,
        "train_class3_gate": recipe.class3_gate_checkpoint_dir,
        "predict_class3_gate": recipe.class3_gate_submission_csv,
        "train_action_pointback": recipe.action_pointback_checkpoint_dir,
        "predict_action_pointback": recipe.final_submission_csv,
        "predict_final": recipe.final_submission_csv,
        "verify": recipe.report_dir / "verification.json",
    }
    return {
        "required_inputs": [str(path) for path in recipe.required_input_paths()],
        "generated_paths": [str(path) for path in recipe.generated_paths()],
        "stages": [
            {"name": stage, "output": str(stage_outputs[stage]), "command": _stage_command(stage, recipe)}
            for stage in STAGE_NAMES
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run or inspect the final action/point-only rebuild pipeline")
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test_new.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/action_point_final/action_transductive"))
    parser.add_argument("--generated-root", type=Path, default=Path("outputs/action_point_final"))
    parser.add_argument("--trial-epochs", type=int, default=None, help="Override training and pilot epochs for smoke/trial runs")
    parser.add_argument("--stage", choices=("all", *STAGE_NAMES), default="all")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def recipe_from_args(args: argparse.Namespace) -> FinalRecipe:
    return FinalRecipe(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        processed_dir=args.processed_dir,
        generated_root=args.generated_root,
        trial_epochs=args.trial_epochs,
    )


def run_stage(stage: str, recipe: FinalRecipe) -> None:
    if stage == "prepare_training_data":
        write_prepared_training_csv(recipe.train_csv, recipe.fixed_train_csv)
        return
    if stage == "build_artifacts":
        build_final_artifacts(recipe)
        return
    module_name = STAGE_MODULES[stage]
    module = importlib.import_module(module_name)
    command = module.build_command(recipe)
    subprocess.run(command, check=True)


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if args.dry_run:
        print(json.dumps(build_dry_run_plan(recipe), indent=2, sort_keys=True))
        return
    stages = STAGE_NAMES if args.stage == "all" else (args.stage,)
    for stage in stages:
        run_stage(stage, recipe)


if __name__ == "__main__":
    main()
