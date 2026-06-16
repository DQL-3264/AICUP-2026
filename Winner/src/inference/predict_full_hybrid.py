"""Predict serverGetPoint with the full prefix-routed winner hybrid."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from inference.predict_short_prefix_winner import (
    build_inference_tables,
    normalize_rows,
    predict_aggression,
    predict_gnn as predict_short_gnn,
    predict_lgbm,
)
from evaluation.blend_lgbm_gnn import logit, sigmoid
from long_prefix.long_prefix_feature_gnn import LongPrefixFeatureTemporalGNN
from long_prefix.long_prefix_priors import (
    TACTICAL_CONTEXT_FIELDS,
    build_inference_prefix_frame,
    build_prefix_frame,
    project_full_priors,
)
from long_prefix.sequence_winner_context import CONTEXT_FIELDS
from long_prefix.sequence_winner_data import (
    SequenceWinnerDataset,
    build_full_test_context,
    build_test_samples,
    collate_sequence_winner,
)
from long_prefix.sequence_winner_models import build_model
from paths import ARTIFACTS_DIR, DATA_DIR, OUTPUT_DIR


LONG_WEIGHTS = {"p_d": 0.30, "p_gnn": 0.14, "p_hmm": 0.12, "p_player": 0.44}


def device_from_arg(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


@torch.no_grad()
def predict_sequence_d(samples: list[dict[str, Any]], model_dir: Path, device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(SequenceWinnerDataset(samples), batch_size=batch_size, shuffle=False, collate_fn=collate_sequence_winner)
    fold_probs = []
    for path in sorted(model_dir.glob("d_tcn_lstm_ctx_fold*.pt")):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = build_model("d_tcn_lstm_ctx", dropout=0.2).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        probs = []
        for batch in loader:
            logits = model(batch["cat"].to(device), batch["num"].to(device), batch["ctx"].to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
        fold_probs.append(np.concatenate(probs))
    if not fold_probs:
        raise FileNotFoundError(f"no d_tcn_lstm_ctx checkpoints found in {model_dir}")
    return np.mean(np.vstack(fold_probs), axis=0)


def add_tactical_context(samples: list[dict[str, Any]], prefix_frame: pd.DataFrame) -> None:
    tactical = prefix_frame.set_index("rally_uid")[TACTICAL_CONTEXT_FIELDS]
    for sample in samples:
        extra = tactical.loc[int(sample["rally_uid"])].to_numpy(dtype=np.float32)
        sample["ctx"] = np.concatenate([sample["ctx"].astype(np.float32), extra])


def context_frame(samples: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for sample in samples:
        row: dict[str, float | int] = {"rally_uid": int(sample["rally_uid"])}
        base_ctx = sample["ctx"][: len(CONTEXT_FIELDS)]
        for name, value in zip(CONTEXT_FIELDS, base_ctx, strict=True):
            row[name] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_long_gnn(samples: list[dict[str, Any]], model_dir: Path, device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(SequenceWinnerDataset(samples), batch_size=batch_size, shuffle=False, collate_fn=collate_sequence_winner)
    context_dim = len(CONTEXT_FIELDS) + len(TACTICAL_CONTEXT_FIELDS)
    fold_probs = []
    for path in sorted(model_dir.glob("long_feature_gnn_fold*.pt")):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = LongPrefixFeatureTemporalGNN(max_len=7, dropout=0.15, context_input_dim=context_dim).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        probs = []
        for batch in loader:
            logits = model(batch["cat"].to(device), batch["num"].to(device), batch["ctx"].to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
        fold_probs.append(np.concatenate(probs))
    if not fold_probs:
        raise FileNotFoundError(f"no long_feature_gnn checkpoints found in {model_dir}")
    return np.mean(np.vstack(fold_probs), axis=0)


def predict_long_route(
    test_csv: Path,
    clean_rows_csv: Path,
    prefix_samples_csv: Path,
    sequence_model_dir: Path,
    long_gnn_model_dir: Path,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    context_bundle = build_full_test_context(clean_rows_csv)
    samples = build_test_samples(test_csv, context_bundle, max_len=7)
    if not samples:
        return pd.DataFrame(columns=["rally_uid", "prefix_len", "serverGetPoint"])
    test_rows = normalize_rows(pd.read_csv(test_csv))
    prefix_frame = build_inference_prefix_frame(test_rows)
    tactical_samples = copy.deepcopy(samples)
    add_tactical_context(tactical_samples, prefix_frame)

    p_d = predict_sequence_d(samples, sequence_model_dir, device, batch_size)
    p_gnn = predict_long_gnn(tactical_samples, long_gnn_model_dir, device, batch_size)

    clean_rows = pd.read_csv(clean_rows_csv)
    prefix_samples = pd.read_csv(prefix_samples_csv)
    train_prefix_frame = build_prefix_frame(clean_rows, prefix_samples)
    ctx_frame = context_frame(samples)
    aligned_prefix = prefix_frame.set_index("rally_uid").loc[[int(s["rally_uid"]) for s in samples]].reset_index()
    priors = project_full_priors(train_prefix_frame, aligned_prefix, ctx_frame)
    p_final = sigmoid(
        LONG_WEIGHTS["p_d"] * logit(p_d)
        + LONG_WEIGHTS["p_gnn"] * logit(p_gnn)
        + LONG_WEIGHTS["p_hmm"] * logit(priors.p_hmm)
        + LONG_WEIGHTS["p_player"] * logit(priors.p_player)
    )
    return pd.DataFrame(
        {
            "rally_uid": [int(sample["rally_uid"]) for sample in samples],
            "prefix_len": [int(sample["prefix_len"]) for sample in samples],
            "p_d": p_d,
            "p_gnn": p_gnn,
            "p_hmm": priors.p_hmm,
            "hmm_support": priors.hmm_support,
            "hmm_backoff_level": priors.hmm_backoff_level,
            "p_player": priors.p_player,
            "serverGetPoint": p_final,
            "route": "long_nested_logit_weights_d0.30_gnn0.14_hmm0.12_player0.44",
        }
    )


def predict_short_routes(
    test_csv: Path,
    clean_rows_csv: Path,
    lgbm_model_dir: Path,
    short_gnn_model_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    rows = normalize_rows(pd.read_csv(test_csv))
    train_rows = normalize_rows(pd.read_csv(clean_rows_csv))
    sample_table, feature_tables = build_inference_tables(rows)
    p_lgbm = predict_lgbm(sample_table, feature_tables, lgbm_model_dir)
    p_gnn = predict_short_gnn(rows, sample_table, short_gnn_model_dir, device)
    p_base = 0.6 * p_lgbm + 0.4 * p_gnn
    p_aggr = predict_aggression(sample_table, feature_tables, train_rows, prior_alpha=8.0, min_count=8)
    from evaluation.blend_lgbm_gnn import aggression_adjust

    p_final = p_base.copy()
    route_k = sample_table["route_k"].astype(int).to_numpy()
    k2 = route_k == 2
    p_final[k2] = aggression_adjust(p_base[k2], p_aggr[k2], 0.28)
    out = sample_table.copy()
    out["p_lgbm"] = p_lgbm
    out["p_gnn"] = p_gnn
    out["p_aggression"] = p_aggr
    out["p_base"] = p_base
    out["serverGetPoint"] = p_final
    out["route"] = np.where(out["route_k"].astype(int) == 1, "short_k1_base", "short_k2_aggr_alpha_0.280")
    return out.loc[out["observed_len"].astype(int) <= 2].copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / "raw/test.csv")
    parser.add_argument("--clean-rows-csv", type=Path, default=DATA_DIR / "processed/core/clean_rows.csv")
    parser.add_argument("--prefix-samples-csv", type=Path, default=DATA_DIR / "processed/core/prefix_samples.csv")
    parser.add_argument("--out-csv", type=Path, default=OUTPUT_DIR / "server_get_point_test.csv")
    parser.add_argument("--detail-csv", type=Path, default=OUTPUT_DIR / "server_get_point_test_details.csv")
    parser.add_argument("--lgbm-model-dir", type=Path, default=ARTIFACTS_DIR / "models/lgbm")
    parser.add_argument("--short-gnn-model-dir", type=Path, default=ARTIFACTS_DIR / "models/gnn")
    parser.add_argument("--sequence-model-dir", type=Path, default=ARTIFACTS_DIR / "models/sequence_d")
    parser.add_argument("--long-gnn-model-dir", type=Path, default=ARTIFACTS_DIR / "models/long_gnn")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = device_from_arg(args.device)
    short = predict_short_routes(args.test_csv, args.clean_rows_csv, args.lgbm_model_dir, args.short_gnn_model_dir, device)
    long = predict_long_route(
        args.test_csv,
        args.clean_rows_csv,
        args.prefix_samples_csv,
        args.sequence_model_dir,
        args.long_gnn_model_dir,
        device,
        args.batch_size,
    )
    short_detail = short[
        ["rally_uid", "observed_len", "route", "p_lgbm", "p_gnn", "p_aggression", "p_base", "serverGetPoint"]
    ].rename(columns={"observed_len": "prefix_len"})
    detail = pd.concat([short_detail, long], ignore_index=True, sort=False).sort_values("rally_uid").reset_index(drop=True)
    submission = detail[["rally_uid", "serverGetPoint"]].copy()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out_csv, index=False)
    detail.to_csv(args.detail_csv, index=False)
    print(f"saved {args.out_csv} rows={len(submission)}")
    print(f"saved {args.detail_csv} rows={len(detail)}")
    print(detail["route"].value_counts().to_string())


if __name__ == "__main__":
    main()
