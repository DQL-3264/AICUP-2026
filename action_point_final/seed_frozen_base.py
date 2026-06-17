"""Seed the final base CSV with neutral action/point placeholders."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import cast

from .config import FinalRecipe
from .stage_utils import add_recipe_args, module_command, recipe_from_args

MODULE_NAME = "action_point_final.seed_frozen_base"
SUBMISSION_COLUMNS = ["rally_uid", "actionId", "pointId", "serverGetPoint"]
NEUTRAL_SERVER_GET_POINT = 0.5


def _read_test_rally_uids(test_csv: Path) -> list[int]:
    with test_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"empty CSV: {test_csv}")
        if "rally_uid" not in reader.fieldnames:
            raise ValueError(f"test CSV missing rally_uid column: {test_csv}")
        rally_uids: list[int] = []
        seen: set[int] = set()
        for row in reader:
            rally_uid = int(row["rally_uid"])
            if rally_uid not in seen:
                seen.add(rally_uid)
                rally_uids.append(rally_uid)
    if not rally_uids:
        raise ValueError(f"test CSV has no rally_uid rows: {test_csv}")
    return rally_uids


def _neutral_rows(rally_uids: list[int]) -> list[dict[str, int | float]]:
    return [
        {
            "rally_uid": rally_uid,
            "actionId": 0,
            "pointId": 0,
            "serverGetPoint": NEUTRAL_SERVER_GET_POINT,
        }
        for rally_uid in rally_uids
    ]


def seed_base_submission(recipe: FinalRecipe, *, dry_run: bool = False) -> dict[str, object]:
    rally_uids = _read_test_rally_uids(recipe.test_csv)
    report: dict[str, object] = {
        "source_csv": str(recipe.test_csv),
        "output_csv": str(recipe.action_base_submission_csv),
        "rows": len(rally_uids),
        "serverGetPoint_policy": "neutral_0p5_placeholder",
    }
    if dry_run:
        return report
    recipe.action_base_submission_csv.parent.mkdir(parents=True, exist_ok=True)
    with recipe.action_base_submission_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUBMISSION_COLUMNS)
        writer.writeheader()
        writer.writerows(_neutral_rows(rally_uids))
    recipe.report_dir.mkdir(parents=True, exist_ok=True)
    (recipe.report_dir / "neutral_base_submission_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    print(json.dumps(seed_base_submission(recipe, dry_run=cast(bool, args.dry_run)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
