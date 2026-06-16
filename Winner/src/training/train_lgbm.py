"""Train 5-fold LightGBM winner models for prefix k=1 and k=2.

This script writes both reusable model weights and OOF predictions:

    artifacts/models/lgbm/k{1,2}_fold{0..4}.txt
    artifacts/models/lgbm/lgbm_model_manifest.json
    artifacts/reports/lgbm_retrained/winner_oof_predictions.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from paths import ARTIFACTS_DIR, DATA_DIR


DROP_COLUMNS = {
    "rally_uid",
    "match",
    "fold",
    "prefix_len",
    "target_action",
    "target_point",
    "target_winner",
    "target_strikeNumber",
    "serverGetPoint",
    "numberGame",
    "rally_id",
}
TARGET_LEAK_COLUMNS = {"target_action", "target_point", "target_winner", "target_strikeNumber", "serverGetPoint"}


def display_path(path: Path) -> str:
    resolved = path.resolve()
    project_root = ARTIFACTS_DIR.parent.resolve()
    try:
        return str(resolved.relative_to(project_root))
    except ValueError:
        return str(path)


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def auc_or_neutral(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def lgb_params(seed: int, num_threads: int) -> dict[str, Any]:
    params: dict[str, Any] = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": seed,
    }
    if num_threads > 0:
        params["num_threads"] = num_threads
    return params


def safe_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        if column in DROP_COLUMNS:
            continue
        if column in TARGET_LEAK_COLUMNS:
            raise ValueError(f"target leakage column selected: {column}")
        if pd.api.types.is_numeric_dtype(frame[column]):
            columns.append(column)
    if not columns:
        raise ValueError("resolved zero LightGBM feature columns")
    return columns


def load_bucket(feature_dir: Path, k: int, max_rows: int = 0) -> pd.DataFrame:
    path = feature_dir / f"firstk_features_k{k}.pkl"
    frame = pd.read_pickle(path).reset_index(drop=True)
    frame = frame.loc[frame["target_strikeNumber"].astype(int) == k + 1].reset_index(drop=True)
    if max_rows > 0:
        parts = []
        per_fold = max(1, max_rows // max(int(frame["fold"].nunique()), 1))
        for _, fold_group in frame.groupby("fold", sort=True):
            parts.append(fold_group.head(per_fold))
        frame = pd.concat(parts, axis=0).head(max_rows).reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"no rows in {path}")
    return frame


def train_bucket(
    frame: pd.DataFrame,
    *,
    k: int,
    folds: list[int],
    model_dir: Path,
    seed: int,
    num_threads: int,
    num_boost_round: int,
    early_stopping_rounds: int,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, list[str]]]:
    fold_values = frame["fold"].astype(int).to_numpy()
    y = frame["target_winner"].to_numpy(dtype=np.int32)
    pred = np.zeros(len(frame), dtype=np.float32)
    covered = np.zeros(len(frame), dtype=bool)
    fold_reports: list[dict[str, Any]] = []
    feature_columns_by_fold: dict[str, list[str]] = {}

    for fold in folds:
        tr_idx = np.flatnonzero(fold_values != fold)
        va_idx = np.flatnonzero(fold_values == fold)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        feat_cols = safe_feature_columns(frame)
        feature_columns_by_fold[str(fold)] = feat_cols
        X_tr = frame.iloc[tr_idx][feat_cols].to_numpy(dtype=np.float32, copy=True)
        X_va = frame.iloc[va_idx][feat_cols].to_numpy(dtype=np.float32, copy=True)
        y_tr = y[tr_idx]
        y_va = y[va_idx]
        model = lgb.train(
            lgb_params(seed + fold, num_threads),
            lgb.Dataset(X_tr, label=y_tr),
            num_boost_round=num_boost_round,
            valid_sets=[lgb.Dataset(X_va, label=y_va)],
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
        )
        fold_pred = model.predict(X_va, num_iteration=model.best_iteration).astype(np.float32)
        pred[va_idx] = fold_pred
        covered[va_idx] = True
        model_path = model_dir / f"k{k}_fold{fold}.txt"
        model.save_model(model_path, num_iteration=model.best_iteration)
        fold_auc = auc_or_neutral(y_va, fold_pred)
        fold_reports.append(
            {
                "fold": int(fold),
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "n_features": int(len(feat_cols)),
                "winner_auc": fold_auc,
                "best_iter": int(model.best_iteration),
                "model_path": display_path(model_path),
            }
        )
        print(f"[lgbm k={k} fold={fold}] auc={fold_auc:.6f} best_iter={model.best_iteration}", flush=True)

    eval_idx = np.flatnonzero(covered)
    predictions = pd.DataFrame(
        {
            "k": int(k),
            "variant": "baseline",
            "fold": frame.iloc[eval_idx]["fold"].astype(int).to_numpy(),
            "rally_uid": frame.iloc[eval_idx]["rally_uid"].astype(int).to_numpy(),
            "target_strikeNumber": frame.iloc[eval_idx]["target_strikeNumber"].astype(int).to_numpy(),
            "y_winner": y[eval_idx],
            "p_winner": pred[eval_idx],
        }
    )
    report = {
        "bucket_k": int(k),
        "variant": "baseline",
        "n_rows": int(len(frame)),
        "n_oof_rows": int(len(eval_idx)),
        "folds": folds,
        "winner_auc": auc_or_neutral(y[eval_idx], pred[eval_idx]),
        "fold_reports": fold_reports,
    }
    return report, predictions, feature_columns_by_fold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=DATA_DIR / "processed/sliding")
    parser.add_argument("--model-dir", type=Path, default=ARTIFACTS_DIR / "models/lgbm")
    parser.add_argument("--report-dir", type=Path, default=ARTIFACTS_DIR / "reports/lgbm_retrained")
    parser.add_argument("--buckets", default="1,2")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--num-boost-round", type=int, default=300)
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    parser.add_argument("--max-rows-per-bucket", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    buckets = parse_int_list(args.buckets)
    folds = parse_int_list(args.folds)
    invalid = sorted(set(buckets) - {1, 2})
    if invalid:
        raise ValueError(f"winner LGBM supports only k=1/2, got {invalid}")

    results: dict[str, Any] = {}
    feature_columns: dict[str, dict[str, list[str]]] = {}
    all_predictions: list[pd.DataFrame] = []
    for k in buckets:
        frame = load_bucket(args.feature_dir, k, max_rows=args.max_rows_per_bucket)
        report, predictions, fold_features = train_bucket(
            frame,
            k=k,
            folds=folds,
            model_dir=args.model_dir,
            seed=args.seed,
            num_threads=args.num_threads,
            num_boost_round=args.num_boost_round,
            early_stopping_rounds=args.early_stopping_rounds,
        )
        results[f"k{k}"] = report
        feature_columns[f"k{k}"] = fold_features
        all_predictions.append(predictions)

    oof = pd.concat(all_predictions, ignore_index=True)
    oof.to_csv(args.report_dir / "winner_oof_predictions.csv", index=False)
    summary = {
        "experiment": "winner_lgbm_short_prefix",
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "results": results,
        "leakage_policy": "target/serverGetPoint columns are dropped from model input; fold is meta only.",
    }
    (args.report_dir / "winner_lgbm_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "model_type": "lightgbm_binary_5fold",
        "buckets": buckets,
        "folds": folds,
        "feature_columns_by_bucket_fold": feature_columns,
        "model_files": {
            f"k{k}": {str(fold): f"artifacts/models/lgbm/k{k}_fold{fold}.txt" for fold in folds}
            for k in buckets
        },
    }
    (args.model_dir / "lgbm_model_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
