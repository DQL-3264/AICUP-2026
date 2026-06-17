"""Train the final ACTION point-back ensemble members."""

from __future__ import annotations

import argparse

from .config import ACTION_POINTBACK_WEIGHTS, FinalRecipe
from .stage_utils import PYTHON, add_recipe_args, epoch_value, module_command, recipe_from_args, run_commands

MODULE_NAME = "action_point_final.train_action_pointback"


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def _action_member_command(recipe: FinalRecipe, member: str, fold: int) -> list[str]:
    save_dir = recipe.action_pointback_checkpoint_dir / member
    command = [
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
        "--include-player-id-features",
        "--player-id-dropout",
        "0.5",
        "--both-player-id-mask-prob",
        "0.3",
        "--hidden-dim",
        "128",
        "--num-layers",
        "3",
        "--prediction-layers",
        "1,2,3",
        "--dropout",
        "0.1",
        "--epochs",
        epoch_value(recipe, 60),
        "--pilot-epochs",
        epoch_value(recipe, 20),
        "--batch-size",
        str(recipe.batch_size),
        "--early-stopping-patience",
        "15",
        "--seed",
        str(recipe.seed),
        "--save-dir",
        str(save_dir),
        "--save-name",
        f"fold{fold}.pt",
        "--report-tag",
        f"final_action_pointback_{member}_fold{fold}",
        "--cache-member",
        f"final_action_pointback_{member}_fold{fold}",
    ]
    if member == "hgtlite":
        command.extend(["--feature-split-relation-mode", "hgt_lite"])
    else:
        command.extend(["--feature-split-relation-mode", "fixed"])
    if member == "fttoken" or member == "fttoken_focal100":
        command.extend(["--feature-token-block", "ft_transformer"])
    if member == "fttoken_focal100":
        command.extend(["--action-loss-type", "focal", "--action-focal-gamma", "1.0"])
    if member == "point_oof_stack":
        command.extend([
            "--include-player-style-features",
            "--player-style-injection",
            "feature_node",
            "--player-style-features-csv",
            str(recipe.point_vote_style_csv),
        ])
    return command


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    commands: list[list[str]] = []
    for member in ACTION_POINTBACK_WEIGHTS:
        if member == "baseline25":
            continue
        for fold in range(recipe.n_folds):
            commands.append(_action_member_command(recipe, member, fold))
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
