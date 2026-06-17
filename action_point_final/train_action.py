"""Train the ACTION GNN baseline member used by final action/point project."""

from __future__ import annotations

import argparse

from .config import FinalRecipe
from .stage_utils import PYTHON, add_recipe_args, epoch_value, fold_checkpoint, module_command, recipe_from_args, run_commands

MODULE_NAME = "action_point_final.train_action"


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    commands: list[list[str]] = []
    for fold in range(recipe.n_folds):
        commands.append([
            PYTHON,
            "-m",
            "workbase.training.train_temporal_gnn",
            "--mode",
            "full",
            "--data",
            str(recipe.fixed_train_csv),
            "--data-mode",
            "artifacts",
            "--artifact-dir",
            str(recipe.processed_dir),
            "--fold-idx",
            str(fold),
            "--n-folds",
            str(recipe.n_folds),
            "--model-variant",
            "single_head_temporal_gnn",
            "--target-head",
            "action",
            "--graph-mode",
            "feature_split",
            "--feature-pooling",
            "mean",
            "--feature-split-relation-mode",
            "fixed",
            "--hidden-dim",
            "128",
            "--num-layers",
            "3",
            "--prediction-layers",
            "1,2,3",
            "--dropout",
            "0.1",
            "--include-player-id-features",
            "--player-id-dropout",
            "0.5",
            "--both-player-id-mask-prob",
            "0.3",
            "--epochs",
            epoch_value(recipe, 30),
            "--pilot-epochs",
            epoch_value(recipe, 20),
            "--batch-size",
            str(recipe.batch_size),
            "--early-stopping-patience",
            "12",
            "--seed",
            str(recipe.seed),
            "--save-dir",
            str(recipe.action_checkpoint_dir),
            "--save-name",
            fold_checkpoint(recipe.action_checkpoint_dir, fold).name,
            "--report-tag",
            f"final_action_fold{fold}",
            "--cache-member",
            f"final_action_fold{fold}",
        ])
    return commands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_commands(build_stage_commands(recipe_from_args(args)), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
