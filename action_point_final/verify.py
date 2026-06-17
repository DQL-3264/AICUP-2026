"""Verify the rebuilt final submission artifact."""

from __future__ import annotations

import argparse
import json

from .config import FinalRecipe
from .stage_utils import PYTHON, add_recipe_args, module_command, recipe_from_args, run_commands
from .workbase.inference.submission_sanity import build_sanity_report, print_sanity_report

MODULE_NAME = "action_point_final.verify"


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    return [[
        PYTHON,
        "-m",
        "action_point_final.verify",
        "--train-csv",
        str(recipe.train_csv),
        "--test-csv",
        str(recipe.test_csv),
        "--processed-dir",
        str(recipe.processed_dir),
        "--generated-root",
        str(recipe.generated_root),
    ]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if args.dry_run:
        run_commands(build_stage_commands(recipe), dry_run=True)
        return
    report = build_sanity_report(
        submission_csv=recipe.final_submission_csv,
        test_csv=recipe.test_csv,
        artifact_dir=recipe.processed_dir,
        allow_neutral_winner_placeholder=True,
    )
    recipe.report_dir.mkdir(parents=True, exist_ok=True)
    (recipe.report_dir / "verification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print_sanity_report(report)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
