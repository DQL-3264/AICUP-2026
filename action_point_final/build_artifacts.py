"""Build final processed artifacts from raw train/test CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

from workbase.data.dataset_builder import build_dataset_artifacts_from_csv
from .config import FinalRecipe
from .prepare_training_data import write_prepared_training_csv


def build_final_artifacts(recipe: FinalRecipe) -> dict[str, Path]:
    write_prepared_training_csv(recipe.train_csv, recipe.fixed_train_csv)
    return build_dataset_artifacts_from_csv(
        train_path=recipe.fixed_train_csv,
        test_path=recipe.test_csv,
        out_dir=recipe.processed_dir,
        n_folds=recipe.n_folds,
        seed=recipe.seed,
        prefix_strategy="all",
        include_test_context_train_prefixes=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build final processed artifacts")
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test_new.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/action_point_final/action_transductive"))
    parser.add_argument("--generated-root", type=Path, default=Path("outputs/action_point_final"))
    return parser


def recipe_from_args(args: argparse.Namespace) -> FinalRecipe:
    return FinalRecipe(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        processed_dir=args.processed_dir,
        generated_root=args.generated_root,
    )


def main() -> None:
    paths = build_final_artifacts(recipe_from_args(build_parser().parse_args()))
    for name, path in sorted(paths.items()):
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
