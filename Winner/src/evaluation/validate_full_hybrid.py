"""Validate the full winner hybrid across short and long prefix routes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from paths import ARTIFACTS_DIR


def auc_or_neutral(y_true: pd.Series | np.ndarray, y_prob: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_true)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, np.asarray(y_prob)))


def metric(frame: pd.DataFrame, label: str) -> dict[str, Any]:
    pred = frame["p_final"].to_numpy(dtype=float)
    out: dict[str, Any] = {
        "label": label,
        "n_rows": int(len(frame)),
        "auc": auc_or_neutral(frame["y"], pred),
    }
    for route_name, route_frame in frame.groupby("route", sort=True):
        out[f"{route_name}_n"] = int(len(route_frame))
        out[f"{route_name}_auc"] = auc_or_neutral(route_frame["y"], route_frame["p_final"])
    return out


def load_short(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    pred_col = "p_final_k2_aggr_alpha_0p28"
    if pred_col not in frame.columns:
        raise ValueError(f"short OOF missing {pred_col}: {path}")
    out = pd.DataFrame(
        {
            "sample_idx": np.nan,
            "rally_uid": frame["rally_uid"].astype(int),
            "fold": frame["fold"].astype(int),
            "prefix_len": frame["prefix_len"].astype(int),
            "y": frame["y_winner"].astype(float),
            "p_final": frame[pred_col].astype(float),
            "route": np.where(frame["prefix_len"].astype(int) == 1, "short_k1", "short_k2"),
        }
    )
    return out


def load_long(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    pred_col = "p_nested_grid" if "p_nested_grid" in frame.columns else "p_final"
    if pred_col not in frame.columns:
        raise ValueError(f"long OOF missing p_nested_grid/p_final: {path}")
    return pd.DataFrame(
        {
            "sample_idx": frame["sample_idx"].astype(int),
            "rally_uid": frame["rally_uid"].astype(int),
            "fold": frame["fold"].astype(int),
            "prefix_len": frame["prefix_len"].astype(int),
            "y": frame["yR"].astype(float),
            "p_final": frame[pred_col].astype(float),
            "route": "long_ge3",
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-oof", type=Path, default=ARTIFACTS_DIR / "reports/blend_recomputed/oof_predictions.csv")
    parser.add_argument("--long-oof", type=Path, default=ARTIFACTS_DIR / "reports/long_blend/oof_predictions.csv")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR / "reports/full_hybrid_validation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    short = load_short(args.short_oof)
    long = load_long(args.long_oof)
    all_rows = pd.concat([short, long], ignore_index=True)
    all_rows.to_csv(args.out_dir / "full_oof_predictions.csv", index=False)
    summary = {
        "experiment": "full_winner_prefix_routed_hybrid",
        "inputs": {"short_oof": str(args.short_oof), "long_oof": str(args.long_oof)},
        "routing": {
            "prefix_len=1": "short_k1: LGBM + GNN",
            "prefix_len=2": "short_k2: LGBM + GNN + aggression prior",
            "prefix_len>=3": "long_ge3: TCN-LSTM + Temporal GNN + HMM prior + player/matchup prior",
        },
        "metrics": metric(all_rows, "full_hybrid"),
        "route_counts": all_rows["route"].value_counts().sort_index().astype(int).to_dict(),
        "prefix_counts": all_rows["prefix_len"].value_counts().sort_index().astype(int).to_dict(),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

