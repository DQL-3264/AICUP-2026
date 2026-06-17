"""Final submission materialization stage."""

from __future__ import annotations

import argparse
import json

from .config import FinalRecipe
from .stage_utils import add_recipe_args, module_command, recipe_from_args

MODULE_NAME = "action_point_final.predict_final"


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    payload = {"output_csv": str(recipe.final_submission_csv)}
    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if not recipe.final_submission_csv.exists():
        raise FileNotFoundError(recipe.final_submission_csv)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
