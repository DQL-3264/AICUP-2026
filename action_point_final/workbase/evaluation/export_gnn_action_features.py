"""Export ACTION-only temporal GNN probabilities for downstream point models.

The training table is out-of-fold: checkpoint ``fold=k`` predicts only rows
whose prefix artifact has ``fold == k``. This keeps the exported action
features safe for downstream OOF LightGBM experiments.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

# pyright: reportMissingTypeStubs=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportUnusedCallResult=false

from workbase.data.loader import (
    RallyDataset,
    build_test_rallies,
    build_train_rallies_from_artifacts,
    collate_fn,
)
from workbase.inference.model_loader import load_nn_model

torch: Any = import_module("torch")
DataLoader: Any = getattr(import_module("torch.utils.data"), "DataLoader")
F: Any = import_module("torch.nn.functional")

PROBABILITY_ROW_SUM_TOLERANCE = 1e-5
PROBABILITY_EPSILON = 1e-12
TRAIN_META_COLUMNS = ("sample_id", "rally_uid", "fold", "context_start", "prefix_len")
TEST_META_COLUMNS = ("rally_uid", "prefix_len")


def representation_feature_columns(hidden_dim: int, source_name: str) -> list[str]:
    if hidden_dim < 1:
        raise ValueError("hidden_dim must be >= 1")
    return [f"{source_name}_action_hidden_{index}" for index in range(hidden_dim)]


def representation_feature_frame(hidden: np.ndarray, *, source_name: str) -> pd.DataFrame:
    values = np.asarray(hidden, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("hidden must be a 2D array with at least one feature column")
    if not np.isfinite(values).all():
        raise ValueError("hidden features must be finite")
    return pd.DataFrame(values, columns=representation_feature_columns(int(values.shape[1]), source_name))


def probability_feature_frame(
    probabilities: np.ndarray,
    action_classes: Sequence[int],
    *,
    source_name: str,
) -> pd.DataFrame:
    probs = np.asarray(probabilities, dtype=np.float64)
    classes = [int(value) for value in action_classes]
    if probs.ndim != 2:
        raise ValueError("probabilities must be a 2D array")
    if probs.shape[1] != len(classes):
        raise ValueError("probability class dimension must match action_classes")
    if not np.isfinite(probs).all() or (probs < 0.0).any():
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=PROBABILITY_ROW_SUM_TOLERANCE):
        raise ValueError("probability row sums must be close to 1")

    clipped = np.clip(probs, PROBABILITY_EPSILON, 1.0)
    log_probs = np.log(clipped)
    entropy = -(clipped * log_probs).sum(axis=1)
    if probs.shape[1] > 1:
        entropy = entropy / np.log(float(probs.shape[1]))
        top2 = np.partition(probs, -2, axis=1)[:, -2:]
        top2.sort(axis=1)
        margins = top2[:, 1] - top2[:, 0]
    else:
        entropy = np.zeros(probs.shape[0], dtype=np.float64)
        margins = np.ones(probs.shape[0], dtype=np.float64)
    top1 = probs.max(axis=1)

    columns = [f"{source_name}_action_prob_{label}" for label in classes]
    parts = [probs]
    columns.extend(f"{source_name}_action_logprob_{label}" for label in classes)
    parts.append(log_probs)
    columns.extend([
        f"{source_name}_action_entropy",
        f"{source_name}_action_margin",
        f"{source_name}_action_top1_prob",
    ])
    parts.append(np.column_stack([entropy, margins, top1]))
    return pd.DataFrame(np.concatenate(parts, axis=1), columns=columns)


def validation_prefixes_for_fold(prefixes: pd.DataFrame, fold: int) -> pd.DataFrame:
    if "fold" not in prefixes.columns:
        raise ValueError("prefix_samples must include fold for OOF GNN features")
    selected = prefixes.loc[prefixes["fold"].astype(int) == int(fold)].copy()
    if selected.empty:
        raise ValueError(f"fold {fold} has no validation prefixes")
    return cast(pd.DataFrame, selected.reset_index(drop=True))


def metadata_frame(prefixes: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in ("rally_uid", "fold", "context_start", "prefix_len") if column not in prefixes.columns]
    if missing:
        raise ValueError(f"prefix_samples missing metadata columns: {missing}")
    meta = pd.DataFrame(index=prefixes.index)
    if "sample_id" in prefixes.columns:
        meta["sample_id"] = prefixes["sample_id"].astype(str)
    else:
        meta["sample_id"] = [
            f"{int(rally_uid)}:{int(context_start)}:{int(prefix_len)}"
            for rally_uid, context_start, prefix_len in zip(
                prefixes["rally_uid"], prefixes["context_start"], prefixes["prefix_len"], strict=True
            )
        ]
    meta["rally_uid"] = prefixes["rally_uid"].astype(int)
    meta["fold"] = prefixes["fold"].astype(int)
    meta["context_start"] = prefixes["context_start"].astype(int)
    meta["prefix_len"] = prefixes["prefix_len"].astype(int)
    return meta.loc[:, list(TRAIN_META_COLUMNS)].reset_index(drop=True)


def test_metadata_frame(test_rallies: Sequence[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({
        "rally_uid": [int(row["rally_uid"]) for row in test_rallies],
        "prefix_len": [int(row["L"]) for row in test_rallies],
    }, columns=list(TEST_META_COLUMNS))


def class_index(classes: Sequence[int]) -> dict[int, int]:
    return {int(value): index for index, value in enumerate(classes)}


def action_classes_from_meta(meta: dict[str, Any]) -> list[int]:
    return [int(value) for value in meta["act_classes"]]


def build_rallies_for_prefixes(clean_rows: pd.DataFrame, prefixes: pd.DataFrame, meta: dict[str, Any]) -> list[dict[str, Any]]:
    act_classes = action_classes_from_meta(meta)
    pt_classes = [int(value) for value in meta["pt_classes"]]
    return build_train_rallies_from_artifacts(
        clean_rows,
        prefixes,
        meta["cats"],
        class_index(act_classes),
        class_index(pt_classes),
        point_target_policy="keep",
        feature_columns=meta.get("feature_columns"),
    )


def extract_action_features(
    model: Any,
    rallies: Sequence[dict[str, Any]],
    batch_size: int,
    device: Any,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(RallyDataset(list(rallies)), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    probability_parts: list[np.ndarray] = []
    hidden_parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            features = batch["X"].to(device)
            lengths = batch["L"]
            player_style_features = batch.get("player_style_features")
            if player_style_features is not None:
                output = model.forward_with_diagnostics(features, lengths, player_style_features=player_style_features.to(device))
            else:
                output = model.forward_with_diagnostics(features, lengths)
            if output.target_head != "action":
                raise ValueError("GNN action feature export requires target_head='action'")
            row_indices = torch.arange(features.size(0), device=device)
            last_indices = (lengths.to(device) - 1).long()
            probability_parts.append(
                F.softmax(output.action_logits[row_indices, last_indices], dim=-1).detach().cpu().numpy()
            )
            hidden_parts.append(output.final_layer_features[row_indices, last_indices].detach().cpu().numpy().astype(np.float32))
    if not probability_parts:
        raise ValueError("no GNN features were extracted")
    return np.vstack(probability_parts), np.vstack(hidden_parts)


def extract_action_probabilities(model: Any, rallies: Sequence[dict[str, Any]], batch_size: int, device: Any) -> np.ndarray:
    probabilities, _ = extract_action_features(model, rallies, batch_size, device)
    return probabilities


def save_hidden_npz(path: Path, hidden: np.ndarray, meta: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"hidden": hidden.astype(np.float32)}
    for column in meta.columns:
        values = meta[column].to_numpy()
        payload[column] = values.astype(str) if column == "sample_id" else values.astype(np.int64)
    np.savez_compressed(path, **payload)


def export_gnn_action_features(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_rows = pd.read_csv(args.clean_rows_csv)
    prefixes = pd.read_csv(args.prefix_samples_csv).reset_index(drop=False).rename(columns={"index": "source_index"})
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    train_feature_parts: list[pd.DataFrame] = []
    test_prob_parts: list[np.ndarray] = []
    action_classes: list[int] | None = None
    hidden_dim: int | None = None
    test_meta: pd.DataFrame | None = None
    for fold in range(args.n_folds):
        checkpoint_path = args.checkpoint_pattern.format(fold=fold)
        model, model_meta = load_nn_model(checkpoint_path, device)
        fold_action_classes = action_classes_from_meta(model_meta)
        if action_classes is None:
            action_classes = fold_action_classes
        elif action_classes != fold_action_classes:
            raise ValueError("action class universe mismatch across GNN folds")

        fold_prefixes = validation_prefixes_for_fold(prefixes, fold)
        fold_meta = metadata_frame(fold_prefixes)
        rallies = build_rallies_for_prefixes(clean_rows, fold_prefixes, model_meta)
        probabilities, hidden = extract_action_features(model, rallies, args.batch_size, device)
        if hidden_dim is None:
            hidden_dim = int(hidden.shape[1])
        elif hidden_dim != int(hidden.shape[1]):
            raise ValueError("hidden feature dimension mismatch across GNN folds")
        fold_features = pd.concat(
            [
                fold_prefixes[["source_index"]].reset_index(drop=True),
                fold_meta,
                probability_feature_frame(probabilities, action_classes, source_name=args.source_name),
            ],
            axis=1,
        )
        train_feature_parts.append(fold_features)
        save_hidden_npz(output_dir / f"train_hidden_fold{fold}.npz", hidden, fold_meta)

        if args.export_all_train_hidden:
            all_train_prefixes = prefixes.drop(columns=["source_index"]).reset_index(drop=True)
            all_train_meta = metadata_frame(all_train_prefixes)
            all_train_rallies = build_rallies_for_prefixes(clean_rows, all_train_prefixes, model_meta)
            _all_train_probs, all_train_hidden = extract_action_features(model, all_train_rallies, args.batch_size, device)
            if hidden_dim != int(all_train_hidden.shape[1]):
                raise ValueError("all-train hidden feature dimension mismatch")
            save_hidden_npz(output_dir / f"train_all_hidden_fold{fold}.npz", all_train_hidden, all_train_meta)

        test_df = pd.read_csv(args.test_csv)
        test_rallies = cast(
            list[dict[str, Any]],
            build_test_rallies(test_df, model_meta["cats"], feature_columns=model_meta.get("feature_columns")),
        )
        test_rallies.sort(key=lambda row: int(row["rally_uid"]))
        current_test_meta = test_metadata_frame(test_rallies)
        if test_meta is None:
            test_meta = current_test_meta
        elif not test_meta.equals(current_test_meta):
            raise ValueError("test rally metadata mismatch across GNN folds")
        test_probs, test_hidden = extract_action_features(model, test_rallies, args.batch_size, device)
        if hidden_dim != int(test_hidden.shape[1]):
            raise ValueError("test hidden feature dimension mismatch")
        test_prob_parts.append(test_probs)
        save_hidden_npz(output_dir / f"test_hidden_fold{fold}.npz", test_hidden, current_test_meta)

    if action_classes is None or hidden_dim is None or test_meta is None or not train_feature_parts:
        raise ValueError("no folds were exported")
    train_prob = pd.concat(train_feature_parts, axis=0).sort_values("source_index").reset_index(drop=True)
    train_prob = train_prob.drop(columns=["source_index"])
    test_prob_mean = np.mean(np.stack(test_prob_parts, axis=0), axis=0)
    test_prob = pd.concat(
        [
            test_meta.reset_index(drop=True),
            probability_feature_frame(test_prob_mean, action_classes, source_name=args.source_name),
        ],
        axis=1,
    )
    train_prob_path = output_dir / "train_oof_prob.csv"
    test_prob_path = output_dir / "test_prob_mean.csv"
    train_prob.to_csv(train_prob_path, index=False, lineterminator="\n")
    test_prob.to_csv(test_prob_path, index=False, lineterminator="\n")
    manifest = {
        "clean_rows_csv": str(args.clean_rows_csv),
        "prefix_samples_csv": str(args.prefix_samples_csv),
        "test_csv": str(args.test_csv),
        "checkpoint_pattern": str(args.checkpoint_pattern),
        "source_name": str(args.source_name),
        "n_folds": int(args.n_folds),
        "batch_size": int(args.batch_size),
        "action_classes": action_classes,
        "train_rows": int(len(train_prob)),
        "test_rows": int(len(test_prob)),
        "probability_feature_columns": probability_feature_frame(
            np.full((1, len(action_classes)), 1.0 / len(action_classes)),
            action_classes,
            source_name=args.source_name,
        ).columns.tolist(),
        "hidden_feature_columns": representation_feature_columns(hidden_dim, args.source_name),
        "outputs": {
            "train_oof_prob_csv": str(train_prob_path),
            "test_prob_mean_csv": str(test_prob_path),
            "train_hidden_npz_pattern": str(output_dir / "train_hidden_fold{fold}.npz"),
            "train_all_hidden_npz_pattern": str(output_dir / "train_all_hidden_fold{fold}.npz") if args.export_all_train_hidden else None,
            "test_hidden_npz_pattern": str(output_dir / "test_hidden_fold{fold}.npz"),
        },
    }
    _ = (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export ACTION-only temporal GNN OOF probabilities")
    parser.add_argument("--clean-rows-csv", default="data/processed/prefix_expanded_direct_label_train_only_balanced_testctx_action_transductive/clean_rows.csv")
    parser.add_argument("--prefix-samples-csv", default="data/processed/prefix_expanded_direct_label_train_only_balanced_testctx_action_transductive/prefix_samples.csv")
    parser.add_argument("--test-csv", default="data/test_new.csv")
    parser.add_argument("--checkpoint-pattern", default="outputs/checkpoints/action_temporal_gnn_feature_split_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_es12_p20_e30_20260527.pt")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--source-name", default="gnn")
    parser.add_argument("--output-dir", default="outputs/reports/gnn_action_feature_cache_20260528")
    parser.add_argument("--export-all-train-hidden", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    manifest = export_gnn_action_features(build_parser().parse_args())
    print("train rows:", manifest["train_rows"])
    print("test rows:", manifest["test_rows"])
    print("action classes:", manifest["action_classes"])
    print("outputs:", manifest["outputs"])


if __name__ == "__main__":
    main()
