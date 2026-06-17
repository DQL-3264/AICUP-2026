"""Train the 15-checkpoint ACTION-hidden POINT vote family and OOF cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from workbase.data.loader import get_dataloaders
from workbase.evaluation.point_structured_decode import structured_point_scores
from workbase.inference.model_loader import load_nn_model
from .workbase.training.train_temporal_gnn import point_structured_decode_enabled
from workbase.utils.ensemble import align
from .config import FinalRecipe, POINT_FAMILY_WEIGHTS
from .stage_utils import PYTHON, add_recipe_args, epoch_value, module_command, recipe_from_args, run_commands

MODULE_NAME = "action_point_final.train_point_vote"
POINT_CLASSES = list(range(10))


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def _point_training_command(recipe: FinalRecipe, family: str, fold: int) -> list[str]:
    relation_mode = "hgt_lite" if family == "hgt_lite" else "fixed"
    interaction_head = "fm" if family == "interaction_fm" else "none"
    save_dir = recipe.point_vote_checkpoint_dir / family
    return [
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
        "point",
        "--graph-mode",
        "feature_split",
        "--feature-pooling",
        "mean",
        "--feature-split-relation-mode",
        relation_mode,
        "--point-interaction-head",
        interaction_head,
        "--include-player-id-features",
        "--player-id-dropout",
        "0.5",
        "--both-player-id-mask-prob",
        "0.3",
        "--include-player-style-features",
        "--player-style-injection",
        "feature_node",
        "--player-style-features-csv",
        str(recipe.action_hidden_style_csv),
        "--hidden-dim",
        "128",
        "--num-layers",
        "3",
        "--prediction-layers",
        "1,2,3",
        "--dropout",
        "0.1",
        "--point-loss-type",
        "focal",
        "--point-focal-gamma",
        "1.5",
        "--point-spatial-none-loss-weight",
        "0.5",
        "--point-spatial-depth-loss-weight",
        "0.5",
        "--point-spatial-side-loss-weight",
        "0.5",
        "--point-structured-decode",
        "--point-structured-none-weight",
        "0.1",
        "--point-structured-depth-weight",
        "0.2",
        "--point-structured-side-weight",
        "0.0",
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
        str(save_dir),
        "--save-name",
        f"fold{fold}.pt",
        "--report-tag",
        f"final_point_{family}_fold{fold}",
        "--cache-member",
        f"final_point_{family}_fold{fold}",
    ]


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    commands: list[list[str]] = []
    for family in POINT_FAMILY_WEIGHTS:
        for fold in range(recipe.n_folds):
            commands.append(_point_training_command(recipe, family, fold))
    return commands


def point_checkpoint(recipe: FinalRecipe, family: str, fold: int) -> Path:
    return recipe.point_vote_checkpoint_dir / family / f"fold{fold}.pt"


def _checkpoint_args(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    raw_args = checkpoint.get("args", {})
    if not isinstance(raw_args, dict):
        raise ValueError(f"checkpoint args must be a dict: {path}")
    return dict(raw_args)


def metadata_for_fold(recipe: FinalRecipe, fold: int) -> pd.DataFrame:
    prefixes = pd.read_csv(recipe.processed_dir / "prefix_samples.csv")
    fold_rows = prefixes[prefixes["fold"].astype(int) == int(fold)].copy().reset_index(drop=True)
    if fold_rows.empty:
        raise ValueError(f"fold {fold} produced empty POINT OOF metadata")
    if "sample_id" not in fold_rows.columns:
        fold_rows["sample_id"] = [
            f"{int(rally_uid)}:{int(context_start)}:{int(prefix_len)}"
            for rally_uid, context_start, prefix_len in zip(
                fold_rows["rally_uid"], fold_rows["context_start"], fold_rows["prefix_len"], strict=True
            )
        ]
    required = ["sample_id", "rally_uid", "fold", "prefix_len", "label_pointId"]
    missing = [column for column in required if column not in fold_rows.columns]
    if missing:
        raise ValueError(f"prefix metadata missing columns: {missing}")
    result = pd.DataFrame({
        "sample_id": fold_rows["sample_id"].astype(str).tolist(),
        "rally_uid": fold_rows["rally_uid"].astype(int).tolist(),
        "fold": fold_rows["fold"].astype(int).tolist(),
        "prefix_len": fold_rows["prefix_len"].astype(int).tolist(),
        "true_point": fold_rows["label_pointId"].astype(int).tolist(),
    })
    return result.reset_index(drop=True)


def _validation_loader(recipe: FinalRecipe, fold: int, model_args: dict[str, Any], batch_size: int) -> tuple[Any, dict[str, Any]]:
    _train_loader, val_loader, raw_meta = get_dataloaders(
        str(recipe.fixed_train_csv),
        batch_size=batch_size,
        val_ratio=float(model_args.get("val_ratio", 0.1)),
        seed=int(model_args.get("seed", recipe.seed)),
        fold_idx=fold,
        n_folds=int(model_args.get("n_folds", recipe.n_folds)),
        data_mode="artifacts",
        artifact_dir=str(recipe.processed_dir),
        point_target_policy=str(model_args.get("point_target_policy", "keep")),
        class_weight_exponent=float(model_args.get("class_weight_exponent", 0.5)),
        prefix_len_filter=model_args.get("prefix_len_filter"),
        prefix_len_min=model_args.get("prefix_len_min"),
        prefix_len_max=model_args.get("prefix_len_max"),
        include_player_id_features=bool(model_args.get("include_player_id_features", True)),
        include_player_style_features=True,
        player_style_features_csv=str(recipe.action_hidden_style_csv),
        prefix_bucket_loss_weighting=model_args.get("prefix_bucket_loss_weighting", "none"),
        train_balance_target=str(model_args.get("train_balance_target", "none")),
        train_balance_target_quantile=float(model_args.get("train_balance_target_quantile", 0.75)),
        train_prefix_len_filter=model_args.get("train_prefix_len_filter"),
        train_prefix_len_min=model_args.get("train_prefix_len_min"),
        train_prefix_len_max=model_args.get("train_prefix_len_max"),
    )
    return val_loader, cast(dict[str, Any], raw_meta)


@torch.no_grad()
def predict_oof_checkpoint(checkpoint_path: Path, recipe: FinalRecipe, fold: int, batch_size: int, device: torch.device) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    model_args = _checkpoint_args(checkpoint_path)
    metadata = metadata_for_fold(recipe, fold)
    val_loader, loader_meta = _validation_loader(recipe, fold, model_args, batch_size)
    model, raw_ckpt_meta = load_nn_model(checkpoint_path, device)
    ckpt_meta = cast(dict[str, Any], raw_ckpt_meta)
    labels = [int(value) for value in ckpt_meta["pt_classes"]]
    loader_labels = [int(value) for value in loader_meta["pt_classes"]]
    if labels != loader_labels:
        raise ValueError(f"point class mismatch for {checkpoint_path}: {labels} != {loader_labels}")
    probabilities: list[np.ndarray] = []
    seen_true: list[int] = []
    model.eval()
    for batch in val_loader:
        features = batch["X"].to(device)
        lengths = batch["L"].to(device)
        player_style_features = batch["player_style_features"].to(device)
        if point_structured_decode_enabled(argparse.Namespace(**model_args)):
            output = model.forward_with_diagnostics(features, lengths, player_style_features=player_style_features)
            scores = structured_point_scores(
                output.point_logits,
                point_classes=labels,
                none_logits=output.point_none_logits,
                depth_logits=output.point_depth_logits,
                side_logits=output.point_side_logits,
                none_weight=float(model_args.get("point_structured_none_weight", 0.0) or 0.0),
                depth_weight=float(model_args.get("point_structured_depth_weight", 0.0) or 0.0),
                side_weight=float(model_args.get("point_structured_side_weight", 0.0) or 0.0),
            )
        else:
            scores = model(features, lengths, player_style_features=player_style_features)
            if isinstance(scores, tuple):
                scores = scores[1]
        rows = torch.arange(int(features.size(0)), device=device)
        selected = scores[rows, lengths - 1]
        probabilities.append(torch.softmax(selected, dim=-1).detach().cpu().numpy().astype(np.float32))
        point_targets = batch["yP"]
        for row_idx in range(int(point_targets.size(0))):
            target_index = int(point_targets[row_idx, int(lengths[row_idx].detach().cpu().item()) - 1].item())
            if target_index < 0:
                raise ValueError(f"invalid POINT target in fold {fold}")
            seen_true.append(labels[target_index])
    expected_true = metadata["true_point"].astype(int).tolist()
    if seen_true != expected_true:
        raise ValueError(f"true POINT label order mismatch for {checkpoint_path}")
    return metadata, np.vstack(probabilities).astype(np.float32), labels


def _style_feature_frame(probabilities: dict[str, np.ndarray], labels: list[int]) -> pd.DataFrame:
    aligned = {family: align(matrix, labels, POINT_CLASSES).astype(np.float32) for family, matrix in probabilities.items()}
    blend = np.zeros_like(next(iter(aligned.values())), dtype=np.float32)
    for family, weight in POINT_FAMILY_WEIGHTS.items():
        blend += float(weight) * aligned[family]
    parts: list[np.ndarray] = []
    columns: list[str] = []
    for family in POINT_FAMILY_WEIGHTS:
        parts.append(aligned[family])
        columns.extend(f"player_style_point_{family}_prob_{label}" for label in POINT_CLASSES)
    parts.append(blend)
    columns.extend(f"player_style_point_blend_prob_{label}" for label in POINT_CLASSES)
    return pd.DataFrame(np.concatenate(parts, axis=1), columns=columns)




def prefix_sample_ids(prefix_samples: pd.DataFrame) -> list[str]:
    if "sample_id" in prefix_samples.columns:
        return [str(value) for value in prefix_samples["sample_id"].tolist()]
    required = ("rally_uid", "context_start", "prefix_len")
    missing = [column for column in required if column not in prefix_samples.columns]
    if missing:
        raise ValueError(f"prefix_samples missing columns for sample_id reconstruction: {missing}")
    return [
        f"{int(rally_uid)}:{int(context_start)}:{int(prefix_len)}"
        for rally_uid, context_start, prefix_len in zip(
            prefix_samples["rally_uid"], prefix_samples["context_start"], prefix_samples["prefix_len"], strict=True
        )
    ]


def align_oof_style_to_prefix_samples(prefix_samples: pd.DataFrame, oof_metadata: pd.DataFrame, oof_style: pd.DataFrame) -> pd.DataFrame:
    if "sample_id" not in oof_metadata.columns:
        raise ValueError("oof_metadata must include sample_id")
    sample_ids = prefix_sample_ids(prefix_samples)
    oof_ids = [str(value) for value in oof_metadata["sample_id"].tolist()]
    if len(set(oof_ids)) != len(oof_ids):
        raise ValueError("oof_metadata sample_id values must be unique")
    lookup = {sample_id: index for index, sample_id in enumerate(oof_ids)}
    source_values = oof_style.to_numpy(dtype=np.float32)
    aligned = np.zeros((len(sample_ids), source_values.shape[1]), dtype=np.float32)
    for row_index, sample_id in enumerate(sample_ids):
        source_index = lookup.get(sample_id)
        if source_index is not None:
            aligned[row_index] = source_values[source_index]
    return pd.DataFrame(aligned, columns=list(oof_style.columns))

def build_point_oof_cache(recipe: FinalRecipe, *, batch_size: int = 512, cpu: bool = False) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    reference_metadata: pd.DataFrame | None = None
    all_classes: set[int] = set()
    family_probabilities: dict[str, list[tuple[np.ndarray, list[int]]]] = {}
    for family in POINT_FAMILY_WEIGHTS:
        family_probabilities[family] = []
        fold_metadata: list[pd.DataFrame] = []
        for fold in range(recipe.n_folds):
            checkpoint = point_checkpoint(recipe, family, fold)
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            meta, probabilities, labels = predict_oof_checkpoint(checkpoint, recipe, fold, batch_size, device)
            fold_metadata.append(meta)
            family_probabilities[family].append((probabilities, labels))
            all_classes.update(labels)
        metadata = pd.concat(fold_metadata, axis=0).reset_index(drop=True)
        if reference_metadata is None:
            reference_metadata = metadata
        elif not metadata.equals(reference_metadata):
            raise ValueError(f"POINT OOF metadata mismatch for family {family}")
    if reference_metadata is None:
        raise ValueError("no POINT OOF metadata was generated")
    labels = sorted(all_classes)
    output_arrays: dict[str, np.ndarray] = {}
    npz_payload: dict[str, np.ndarray] = {"labels": np.asarray(labels, dtype=np.int64)}
    for family, fold_outputs in family_probabilities.items():
        aligned_folds = [align(probabilities, fold_labels, labels) for probabilities, fold_labels in fold_outputs]
        array = np.vstack(aligned_folds).astype(np.float32)
        output_arrays[family] = array
        npz_payload[f"prob_{family}"] = array
    recipe.point_vote_oof_dir.mkdir(parents=True, exist_ok=True)
    reference_metadata.to_csv(recipe.point_vote_oof_dir / "oof_metadata.csv", index=False, lineterminator="\n")
    np.savez_compressed(
        str(recipe.point_vote_oof_dir / "oof_probabilities.npz"),
        labels=npz_payload["labels"],
        prob_baseline=npz_payload["prob_baseline"],
        prob_hgt_lite=npz_payload["prob_hgt_lite"],
        prob_interaction_fm=npz_payload["prob_interaction_fm"],
    )
    oof_style = _style_feature_frame(output_arrays, labels)
    full_prefix_samples = pd.read_csv(recipe.processed_dir / "prefix_samples.csv")
    style = align_oof_style_to_prefix_samples(full_prefix_samples, reference_metadata, oof_style)
    recipe.point_vote_style_csv.parent.mkdir(parents=True, exist_ok=True)
    style.to_csv(recipe.point_vote_style_csv, index=False, lineterminator="\n")
    summary: dict[str, object] = {
        "output_dir": str(recipe.point_vote_oof_dir),
        "oof_rows": int(len(reference_metadata)),
        "style_rows": int(len(style)),
        "zero_filled_test_context_rows": int(len(style) - len(reference_metadata)),
        "labels": [int(value) for value in labels],
        "family_weights": POINT_FAMILY_WEIGHTS,
        "style_csv": str(recipe.point_vote_style_csv),
    }
    (recipe.point_vote_oof_dir / "oof_vote_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    parser.add_argument("--skip-train", action="store_true", help="Only rebuild the OOF cache/style CSV from existing final POINT checkpoints")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if args.dry_run:
        run_commands(build_stage_commands(recipe), dry_run=True)
        print(json.dumps({"oof_dir": str(recipe.point_vote_oof_dir), "style_csv": str(recipe.point_vote_style_csv)}, indent=2, sort_keys=True))
        return
    if not args.skip_train:
        run_commands(build_stage_commands(recipe), dry_run=False)
    print(json.dumps(build_point_oof_cache(recipe, batch_size=int(args.batch_size), cpu=bool(args.cpu)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
