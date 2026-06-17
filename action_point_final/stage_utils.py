"""Shared helpers for final stage wrappers."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import FinalRecipe

PYTHON = os.environ.get("PYTHON_BIN", sys.executable)


def add_recipe_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test_new.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/action_point_final/action_transductive"))
    parser.add_argument("--generated-root", type=Path, default=Path("outputs/action_point_final"))
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--trial-epochs", type=int, default=None, help="Override training and pilot epochs for smoke/trial runs")
    parser.add_argument("--dry-run", action="store_true", help="Print managed commands without executing them")


def recipe_from_args(args: argparse.Namespace) -> FinalRecipe:
    return FinalRecipe(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        processed_dir=args.processed_dir,
        generated_root=args.generated_root,
        checkpoint_root=args.checkpoint_root,
        trial_epochs=args.trial_epochs,
    )


def recipe_cli_args(recipe: FinalRecipe) -> list[str]:
    values = [
        "--train-csv",
        str(recipe.train_csv),
        "--test-csv",
        str(recipe.test_csv),
        "--processed-dir",
        str(recipe.processed_dir),
        "--generated-root",
        str(recipe.generated_root),
    ]
    if recipe.checkpoint_root is not None:
        values.extend(["--checkpoint-root", str(recipe.checkpoint_root)])
    if recipe.trial_epochs is not None:
        values.extend(["--trial-epochs", str(recipe.trial_epochs)])
    return values


def epoch_value(recipe: FinalRecipe, default: int) -> str:
    return str(recipe.trial_epochs if recipe.trial_epochs is not None else default)


def module_command(module_name: str, recipe: FinalRecipe) -> list[str]:
    return [PYTHON, "-m", module_name, *recipe_cli_args(recipe)]


def checkpoint_pattern(directory: Path) -> str:
    return str(directory / "fold{fold}.pt")


def fold_checkpoint(directory: Path, fold: int) -> Path:
    return directory / f"fold{fold}.pt"


def print_commands(commands: Sequence[Sequence[str]]) -> None:
    payload = [list(command) for command in commands]
    print(json.dumps(payload, indent=2))
    for command in payload:
        print(shlex.join(command))


def run_commands(commands: Sequence[Sequence[str]], *, dry_run: bool = False) -> None:
    if dry_run:
        print_commands(commands)
        return
    for command in commands:
        subprocess.run(list(command), check=True)


def single_command_record(name: str, output: Path | str, command: Sequence[str]) -> dict[str, object]:
    return {"name": name, "output": str(output), "command": list(command)}
