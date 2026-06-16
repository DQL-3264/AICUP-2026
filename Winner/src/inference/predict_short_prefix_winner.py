"""Run standalone short-prefix LGBM + GNN winner inference.

The model route uses the first one or first two observed strokes:

    prefix_len=1 -> 0.6 LGBM + 0.4 GNN
    prefix_len>=2 -> 0.6 LGBM + 0.4 GNN, then aggression-prior adjustment

Output columns include `rally_uid` and the final `serverGetPoint` probability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from data.tree_features import build_feature_row
from evaluation.blend_lgbm_gnn import aggression_adjust
from features.short_prefix_aggression_features import build_full_aggression_projection
from models.short_prefix_feature_gnn import MAX_PREFIX_LEN, ShortPrefixFeatureTemporalGNN
from paths import ARTIFACTS_DIR, DATA_DIR, OUTPUT_DIR


def normalize_rows(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    rename_map = {}
    if "strickNumber" in out.columns and "strikeNumber" not in out.columns:
        rename_map["strickNumber"] = "strikeNumber"
    if "strickId" in out.columns and "strikeId" not in out.columns:
        rename_map["strickId"] = "strikeId"
    if rename_map:
        out = out.rename(columns=rename_map)
    required = {
        "rally_uid",
        "sex",
        "strikeNumber",
        "scoreSelf",
        "scoreOther",
        "strikeId",
        "handId",
        "strengthId",
        "spinId",
        "pointId",
        "actionId",
        "positionId",
        "gamePlayerId",
        "gamePlayerOtherId",
    }
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(f"input CSV missing required columns: {missing}")
    return out.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)


def build_inference_tables(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    sample_rows = []
    feature_rows = {1: [], 2: []}
    for order, (rally_uid, group) in enumerate(rows.groupby("rally_uid", sort=False)):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if group.empty:
            continue
        route_k = 1 if len(group) == 1 else 2
        context = group.iloc[:route_k]
        feat = build_feature_row(context, target=None, is_training=False)
        feat["row_order"] = int(order)
        feat["rally_uid"] = int(rally_uid)
        feat["fold"] = -1
        feat["prefix_len"] = int(route_k)
        feat["target_strikeNumber"] = int(context["strikeNumber"].max()) + 1
        feature_rows[route_k].append(feat)
        sample_rows.append(
            {
                "row_order": int(order),
                "rally_uid": int(rally_uid),
                "observed_len": int(len(group)),
                "route_k": int(route_k),
            }
        )
    return pd.DataFrame(sample_rows), {k: pd.DataFrame(v) for k, v in feature_rows.items()}


def load_lgbm_manifest(model_dir: Path) -> dict[str, Any]:
    manifest_path = model_dir / "lgbm_model_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing LGBM manifest: {manifest_path}. Run training.train_lgbm first.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def predict_lgbm(sample_table: pd.DataFrame, feature_tables: dict[int, pd.DataFrame], model_dir: Path) -> np.ndarray:
    manifest = load_lgbm_manifest(model_dir)
    pred = np.zeros(len(sample_table), dtype=np.float64)
    for k in [1, 2]:
        features = feature_tables.get(k, pd.DataFrame())
        if features.empty:
            continue
        fold_cols = manifest["feature_columns_by_bucket_fold"][f"k{k}"]
        fold_preds = []
        for fold, columns in sorted(fold_cols.items(), key=lambda item: int(item[0])):
            matrix = features.reindex(columns=columns, fill_value=0).to_numpy(dtype=np.float32, copy=True)
            booster = lgb.Booster(model_file=str(model_dir / f"k{k}_fold{fold}.txt"))
            fold_preds.append(booster.predict(matrix))
        values = np.mean(np.vstack(fold_preds), axis=0)
        pred[features["row_order"].astype(int).to_numpy()] = values
    return pred


def load_gnn_checkpoints(model_dir: Path, device: torch.device) -> list[tuple[ShortPrefixFeatureTemporalGNN, dict[str, Any]]]:
    checkpoints = []
    for path in sorted(model_dir.glob("fold*.pt")):
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=device)
        metadata = checkpoint["metadata"]
        train_args = checkpoint.get("args", {})
        model = ShortPrefixFeatureTemporalGNN(
            metadata["num_tokens"],
            emb_dim=int(train_args.get("emb_dim", 16)),
            hidden=int(train_args.get("hidden_dim", train_args.get("hidden", 64))),
            num_layers=int(train_args.get("num_layers", 2)),
            dropout=float(train_args.get("dropout", 0.15)),
            position_emb_dim=int(train_args.get("position_emb_dim", 8)),
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        checkpoints.append((model, metadata))
    if not checkpoints:
        raise FileNotFoundError(f"no GNN checkpoints found in {model_dir}")
    return checkpoints


def build_gnn_tensor(rows: pd.DataFrame, sample_table: pd.DataFrame, metadata: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    columns = metadata["feature_columns"]
    num_tokens = np.asarray(metadata["num_tokens"], dtype=np.int64)
    x = np.zeros((len(sample_table), MAX_PREFIX_LEN, len(columns)), dtype=np.int64)
    lengths = np.zeros(len(sample_table), dtype=np.int64)
    grouped = {int(uid): group.reset_index(drop=True) for uid, group in rows.groupby("rally_uid", sort=False)}
    for row in sample_table.itertuples(index=False):
        rally = grouped[int(row.rally_uid)]
        route_k = int(row.route_k)
        prefix = rally.iloc[:route_k].copy()
        for column in columns:
            if column not in prefix.columns:
                prefix[column] = 0
        values = prefix[columns].fillna(0).astype(int).to_numpy(dtype=np.int64) + 1
        invalid = (values < 0) | (values >= num_tokens.reshape(1, -1))
        values[invalid] = 0
        x[int(row.row_order), :route_k, :] = values
        lengths[int(row.row_order)] = route_k
    return torch.tensor(x, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


@torch.no_grad()
def predict_gnn(rows: pd.DataFrame, sample_table: pd.DataFrame, model_dir: Path, device: torch.device) -> np.ndarray:
    checkpoints = load_gnn_checkpoints(model_dir, device)
    probs = []
    for model, metadata in checkpoints:
        x, lengths = build_gnn_tensor(rows, sample_table, metadata)
        logits = model(x.to(device), lengths.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.mean(np.vstack(probs), axis=0)


def predict_aggression(
    sample_table: pd.DataFrame,
    feature_tables: dict[int, pd.DataFrame],
    train_rows: pd.DataFrame,
    *,
    prior_alpha: float,
    min_count: int,
) -> np.ndarray:
    pred = np.full(len(sample_table), 0.5, dtype=np.float64)
    k2_features = feature_tables.get(2, pd.DataFrame())
    if not k2_features.empty:
        projection = build_full_aggression_projection(k2_features, train_rows, k=2, alpha=prior_alpha, min_count=min_count)
        pred[k2_features["row_order"].astype(int).to_numpy()] = projection.p_aggression
    return pred


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_DIR / "predictions_short_prefix.csv")
    parser.add_argument("--train-csv", type=Path, default=DATA_DIR / "processed/core/clean_rows.csv")
    parser.add_argument("--lgbm-model-dir", type=Path, default=ARTIFACTS_DIR / "models/lgbm")
    parser.add_argument("--gnn-model-dir", type=Path, default=ARTIFACTS_DIR / "models/gnn")
    parser.add_argument("--lgbm-weight", type=float, default=0.6)
    parser.add_argument("--aggression-alpha", type=float, default=0.28)
    parser.add_argument("--prior-alpha", type=float, default=8.0)
    parser.add_argument("--min-count", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    rows = normalize_rows(pd.read_csv(args.input_csv))
    train_rows = normalize_rows(pd.read_csv(args.train_csv))
    sample_table, feature_tables = build_inference_tables(rows)
    p_lgbm = predict_lgbm(sample_table, feature_tables, args.lgbm_model_dir)
    p_gnn = predict_gnn(rows, sample_table, args.gnn_model_dir, device)
    p_base = args.lgbm_weight * p_lgbm + (1.0 - args.lgbm_weight) * p_gnn
    p_aggr = predict_aggression(
        sample_table,
        feature_tables,
        train_rows,
        prior_alpha=args.prior_alpha,
        min_count=args.min_count,
    )
    p_final = p_base.copy()
    route_k = sample_table["route_k"].astype(int).to_numpy()
    k2 = route_k == 2
    p_final[k2] = aggression_adjust(p_base[k2], p_aggr[k2], args.aggression_alpha)
    out = sample_table[["rally_uid", "observed_len", "route_k"]].copy()
    out["p_lgbm"] = p_lgbm
    out["p_gnn"] = p_gnn
    out["p_base"] = p_base
    out["p_aggression"] = p_aggr
    out["serverGetPoint"] = p_final
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(f"saved {args.output_csv} rows={len(out)}", flush=True)


if __name__ == "__main__":
    main()
