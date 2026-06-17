"""Prepare the training CSV for the final action/point recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import FINAL_TRAINING_DATA_RULES, TrainingDataRule


def apply_training_data_rules(
    train_df: pd.DataFrame,
    rules: tuple[TrainingDataRule, ...] = FINAL_TRAINING_DATA_RULES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    prepared = train_df.copy()
    applied: list[str] = []
    for rule in rules:
        mask = (prepared["rally_uid"].astype(int) == rule.rally_uid) & (
            prepared["strikeNumber"].astype(int) == rule.strike_number
        )
        if int(mask.sum()) != 1:
            raise ValueError(f"expected exactly one row for training data rule {rule.label}")
        row_index = prepared.index[mask][0]
        current_action = int(prepared.at[row_index, "actionId"])
        if current_action == rule.new_action_id:
            applied.append(rule.label)
            continue
        if current_action != rule.old_action_id:
            raise ValueError(f"training data rule {rule.label} expected actionId {rule.old_action_id}, got {current_action}")
        prepared.at[row_index, "actionId"] = rule.new_action_id
        applied.append(rule.label)
    report = {
        "rows_processed": len(applied),
        "rules_applied": applied,
    }
    return prepared, report


def write_prepared_training_csv(train_csv: str | Path, output_csv: str | Path) -> dict[str, Any]:
    train_path = Path(train_csv)
    output_path = Path(output_csv)
    prepared, report = apply_training_data_rules(pd.read_csv(train_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False, lineterminator="\n")
    return {**report, "input_csv": str(train_path), "output_csv": str(output_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare the training CSV for the final action/point pipeline")
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/action_point_final/data/train_final_fixed.csv"))
    parser.add_argument("--report-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = write_prepared_training_csv(args.train_csv, args.output_csv)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
