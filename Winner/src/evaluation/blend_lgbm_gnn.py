"""Evaluate short-prefix LGBM + GNN winner blends.

Primary recipe:

    p_base = 0.6 * p_lgbm + 0.4 * p_gnn
    k=1: p_final = p_base
    k=2: p_final = sigmoid(logit(p_base) + alpha * (logit(p_aggression) - logit(0.5)))
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features.short_prefix_aggression_features import (
    KEY_COLUMNS,
    build_fold_local_aggression_projection,
    load_short_feature_rows,
    projection_frame,
)
from paths import ARTIFACTS_DIR, DATA_DIR


ALIGNMENT_COLUMNS = ["rally_uid", "fold", "target_strikeNumber"]


def clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)


def logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = clip_probs(probs, eps)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(values, dtype=np.float64)))


def auc_or_neutral(y_true: pd.Series | np.ndarray, y_prob: pd.Series | np.ndarray) -> float:
    y_array = np.asarray(y_true)
    if len(np.unique(y_array)) < 2:
        return 0.5
    return float(roc_auc_score(y_array, np.asarray(y_prob)))


def _reject_duplicate_keys(frame: pd.DataFrame, label: str) -> None:
    duplicate_count = int(frame.duplicated(ALIGNMENT_COLUMNS).sum())
    if duplicate_count:
        raise ValueError(f"{label} has duplicate alignment keys: {duplicate_count}")


def load_aligned_predictions(lgbm_path: Path, gnn_path: Path) -> pd.DataFrame:
    lgbm = pd.read_csv(lgbm_path)
    gnn = pd.read_csv(gnn_path)
    lgbm = lgbm.loc[(lgbm["variant"] == "baseline") & (lgbm["k"].isin([1, 2]))].copy()
    lgbm = lgbm.rename(columns={"p_winner": "p_lgbm", "k": "prefix_len"})
    gnn = gnn.rename(columns={"p_winner": "p_gnn"}).copy()
    _reject_duplicate_keys(lgbm, "lgbm")
    _reject_duplicate_keys(gnn, "gnn")
    merged = lgbm[ALIGNMENT_COLUMNS + ["prefix_len", "y_winner", "p_lgbm"]].merge(
        gnn[ALIGNMENT_COLUMNS + ["prefix_len", "y_winner", "p_gnn"]],
        on=ALIGNMENT_COLUMNS,
        suffixes=("_lgbm", "_gnn"),
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(lgbm) or len(merged) != len(gnn):
        raise ValueError(f"alignment dropped rows: lgbm={len(lgbm)} gnn={len(gnn)} merged={len(merged)}")
    if not (merged["prefix_len_lgbm"].astype(int) == merged["prefix_len_gnn"].astype(int)).all():
        raise ValueError("prefix length mismatch after alignment")
    if not (merged["y_winner_lgbm"].astype(float) == merged["y_winner_gnn"].astype(float)).all():
        raise ValueError("target mismatch after alignment")
    return pd.DataFrame(
        {
            "rally_uid": merged["rally_uid"].astype(int),
            "fold": merged["fold"].astype(int),
            "prefix_len": merged["prefix_len_lgbm"].astype(int),
            "target_strikeNumber": merged["target_strikeNumber"].astype(int),
            "y_winner": merged["y_winner_lgbm"].astype(float),
            "p_lgbm": merged["p_lgbm"].astype(float),
            "p_gnn": merged["p_gnn"].astype(float),
        }
    )


def blend_predictions(frame: pd.DataFrame, weight: float) -> np.ndarray:
    return weight * frame["p_lgbm"].to_numpy() + (1.0 - weight) * frame["p_gnn"].to_numpy()


def aggression_adjust(base_prob: np.ndarray, aggr_prob: np.ndarray, alpha: float) -> np.ndarray:
    return sigmoid(logit(base_prob) + float(alpha) * (logit(aggr_prob) - logit(np.full(len(aggr_prob), 0.5))))


def metric_row(frame: pd.DataFrame, pred: np.ndarray, *, label: str, weight: float | None = None, alpha: float | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "label": label,
        "n_rows": int(len(frame)),
        "pooled_auc": auc_or_neutral(frame["y_winner"], pred),
        "k1_auc": _prefix_auc(frame, pred, 1),
        "k2_auc": _prefix_auc(frame, pred, 2),
    }
    if weight is not None:
        row["lgbm_weight"] = float(weight)
    if alpha is not None:
        row["alpha"] = float(alpha)
    baseline = auc_or_neutral(frame["y_winner"], frame["p_lgbm"])
    row["delta_pooled_vs_lgbm"] = float(row["pooled_auc"] - baseline)
    return row


def _prefix_auc(frame: pd.DataFrame, pred: np.ndarray, prefix_len: int) -> float:
    mask = frame["prefix_len"].astype(int).to_numpy() == prefix_len
    return auc_or_neutral(frame.loc[mask, "y_winner"], pred[mask])


def parse_float_list(value: str) -> list[float]:
    return sorted(set(float(part.strip()) for part in value.split(",") if part.strip()))


def load_frame(args: argparse.Namespace) -> pd.DataFrame:
    frame = load_aligned_predictions(Path(args.lgbm_oof), Path(args.gnn_oof))
    train_csv = pd.read_csv(args.train_csv)
    projections = []
    for k in [1, 2]:
        features = load_short_feature_rows(Path(args.feature_dir), k)
        projection = build_fold_local_aggression_projection(
            features,
            train_csv,
            k=k,
            alpha=args.prior_alpha,
            min_count=args.min_count,
        )
        projections.append(projection_frame(features, projection))
    aggr = pd.concat(projections, ignore_index=True)
    duplicate_count = int(aggr.duplicated(KEY_COLUMNS).sum())
    if duplicate_count:
        raise ValueError(f"aggression has duplicate keys: {duplicate_count}")
    merged = frame.merge(aggr, on=KEY_COLUMNS, how="inner", validate="one_to_one")
    if len(merged) != len(frame):
        raise ValueError(f"aggression alignment dropped rows: base={len(frame)} merged={len(merged)}")
    return merged


def fixed_sweep(frame: pd.DataFrame, weights: list[float], alphas: list[float]) -> pd.DataFrame:
    rows = [
        metric_row(frame, frame["p_lgbm"].to_numpy(), label="lgbm", weight=1.0),
        metric_row(frame, frame["p_gnn"].to_numpy(), label="gnn", weight=0.0),
    ]
    for weight in weights:
        base = blend_predictions(frame, weight)
        rows.append(metric_row(frame, base, label=f"blend_w{weight:.2f}", weight=weight))
    base = blend_predictions(frame, 0.6)
    rows.append(metric_row(frame, base, label="base_lgbm0p6_gnn0p4", weight=0.6))
    for alpha in alphas:
        pred = base.copy()
        k2 = frame["prefix_len"].astype(int).to_numpy() == 2
        pred[k2] = aggression_adjust(base[k2], frame.loc[k2, "p_aggression"].to_numpy(), alpha)
        rows.append(metric_row(frame, pred, label=f"k2_aggr_alpha_{alpha:g}", weight=0.6, alpha=alpha))
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lgbm-oof", type=Path, default=ARTIFACTS_DIR / "reports/lgbm_retrained/winner_oof_predictions.csv")
    parser.add_argument("--gnn-oof", type=Path, default=ARTIFACTS_DIR / "reports/gnn/oof_predictions.csv")
    parser.add_argument("--feature-dir", type=Path, default=DATA_DIR / "processed/sliding")
    parser.add_argument("--train-csv", type=Path, default=DATA_DIR / "processed/core/clean_rows.csv")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR / "reports/blend_recomputed")
    parser.add_argument("--weights", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    parser.add_argument("--alphas", default="-1,-0.5,-0.25,-0.1,0,0.05,0.1,0.2,0.28,0.3,0.5,0.75,1")
    parser.add_argument("--prior-alpha", type=float, default=8.0)
    parser.add_argument("--min-count", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = load_frame(args)
    weights = parse_float_list(args.weights)
    alphas = parse_float_list(args.alphas)
    metrics = fixed_sweep(frame, weights, alphas)
    base = blend_predictions(frame, 0.6)
    k2 = frame["prefix_len"].astype(int).to_numpy() == 2
    final = base.copy()
    final[k2] = aggression_adjust(base[k2], frame.loc[k2, "p_aggression"].to_numpy(), 0.28)
    out = frame.copy()
    out["p_base_lgbm0p6_gnn0p4"] = base
    out["p_final_k2_aggr_alpha_0p28"] = final
    out.to_csv(args.out_dir / "oof_predictions.csv", index=False)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    summary = {
        "experiment": "winner_lgbm_gnn_short_prefix_blend",
        "recipe": {
            "k1": "0.6 * p_lgbm + 0.4 * p_gnn",
            "k2": "sigmoid(logit(base) + 0.28 * (logit(p_aggression) - logit(0.5)))",
        },
        "inputs": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "n_rows": int(len(frame)),
        "row_counts_by_prefix": frame["prefix_len"].value_counts().sort_index().astype(int).to_dict(),
        "final_metric": metric_row(frame, final, label="final_k1_base_k2_aggr_alpha_0p28", weight=0.6, alpha=0.28),
        "metrics": metrics.to_dict(orient="records"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

