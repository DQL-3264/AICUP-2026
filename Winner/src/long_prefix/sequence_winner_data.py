"""Shared data pipeline for prefix>=3 fixed-window winner models."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from long_prefix.sequence_winner_context import (
    PlayerContextBundle,
    build_fold_context_bundles,
    build_full_context_bundle,
)


VOCAB = {
    "strikeId": (6, 3),
    "actionId": (20, 8),
    "pointId": (11, 6),
    "spinId": (7, 4),
    "strengthId": (5, 3),
    "handId": (4, 3),
    "positionId": (5, 3),
}
CAT_FIELDS = list(VOCAB.keys())
N_NUMERIC_STROKE = 1
MIN_PREFIX_LEN = 3
WINDOW_LEN = 7
DEFAULT_MAX_LEN = WINDOW_LEN
Sample = dict[str, Any]


def _left_pad_window(seq: np.ndarray, window_len: int) -> np.ndarray:
    if len(seq) >= window_len:
        return seq[-window_len:]
    pad_shape = (window_len - len(seq),) + seq.shape[1:]
    return np.concatenate([np.zeros(pad_shape, dtype=seq.dtype), seq], axis=0)


def make_training_windows(seq: np.ndarray, window_len: int = WINDOW_LEN) -> list[tuple[np.ndarray, int]]:
    """Return sliding training windows plus their observed prefix lengths."""
    if len(seq) < window_len:
        return [(_left_pad_window(seq, window_len), len(seq))]
    return [(seq[start : start + window_len], start + window_len) for start in range(len(seq) - window_len + 1)]


def make_last_window(seq: np.ndarray, window_len: int = WINDOW_LEN) -> np.ndarray:
    """Return one left-padded last-window view for evaluation and inference."""
    return _left_pad_window(seq, window_len)


def encode_per_stroke(group_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Encode per-stroke categorical and numeric arrays."""
    n_rows = len(group_df)
    cat = np.zeros((n_rows, len(CAT_FIELDS)), dtype=np.int64)
    num = np.zeros((n_rows, N_NUMERIC_STROKE), dtype=np.float32)
    for idx, field in enumerate(CAT_FIELDS):
        cat[:, idx] = group_df[field].astype(int).to_numpy() + 1
    num[:, 0] = group_df["strikeNumber"].astype(float).clip(0, 40).to_numpy() / 40.0
    return cat, num


def build_train_samples(
    clean_rows_csv: Path,
    prefix_samples_csv: Path,
    max_len: int = DEFAULT_MAX_LEN,
) -> list[Sample]:
    clean = pd.read_csv(clean_rows_csv).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    prefixes = pd.read_csv(prefix_samples_csv)
    fold_bundles = build_fold_context_bundles(clean, prefixes)
    grouped = {int(uid): group.reset_index(drop=True) for uid, group in clean.groupby("rally_uid", sort=False)}
    rally_len = clean.groupby("rally_uid").size().to_dict()

    samples: list[Sample] = []
    for sample_idx, row in prefixes.iterrows():
        prefix_len = int(row["prefix_len"])
        if prefix_len < MIN_PREFIX_LEN:
            continue
        rally_uid = int(row["rally_uid"])
        fold = int(row["fold"])
        rally_group = grouped[rally_uid].iloc[:prefix_len]
        cat_full, num_full = encode_per_stroke(rally_group)
        cat_windows = make_training_windows(cat_full, max_len)
        num_windows = make_training_windows(num_full, max_len)
        bundle = fold_bundles[fold]
        denom = max(int(rally_len[rally_uid]) - 2, 1)
        window_weight = 1.0 / denom / len(cat_windows)
        for window_idx, ((cat, ctx_prefix_len), (num, _)) in enumerate(zip(cat_windows, num_windows)):
            samples.append({
                "sample_idx": int(sample_idx),
                "window_idx": window_idx,
                "rally_uid": rally_uid,
                "prefix_len": prefix_len,
                "fold": fold,
                "cat": cat,
                "num": num,
                "ctx": bundle.vector_for(rally_group.iloc[0], ctx_prefix_len),
                "yR": float(row["label_serverGetPoint"]),
                "weight": window_weight,
            })
    return samples


def build_eval_samples(
    clean_rows_csv: Path,
    prefix_samples_csv: Path,
    max_len: int = DEFAULT_MAX_LEN,
) -> list[Sample]:
    clean = pd.read_csv(clean_rows_csv).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    prefixes = pd.read_csv(prefix_samples_csv)
    fold_bundles = build_fold_context_bundles(clean, prefixes)
    grouped = {int(uid): group.reset_index(drop=True) for uid, group in clean.groupby("rally_uid", sort=False)}
    rally_len = clean.groupby("rally_uid").size().to_dict()

    samples: list[Sample] = []
    for sample_idx, row in prefixes.iterrows():
        prefix_len = int(row["prefix_len"])
        if prefix_len < MIN_PREFIX_LEN:
            continue
        rally_uid = int(row["rally_uid"])
        fold = int(row["fold"])
        rally_group = grouped[rally_uid].iloc[:prefix_len]
        cat_full, num_full = encode_per_stroke(rally_group)
        denom = max(int(rally_len[rally_uid]) - 2, 1)
        samples.append({
            "sample_idx": int(sample_idx),
            "rally_uid": rally_uid,
            "prefix_len": prefix_len,
            "fold": fold,
            "cat": make_last_window(cat_full, max_len),
            "num": make_last_window(num_full, max_len),
            "ctx": fold_bundles[fold].vector_for(rally_group.iloc[0], prefix_len),
            "yR": float(row["label_serverGetPoint"]),
            "weight": 1.0 / denom,
        })
    return samples


def build_test_samples(
    test_csv: Path,
    context_bundle: PlayerContextBundle,
    max_len: int = DEFAULT_MAX_LEN,
) -> list[Sample]:
    frame = pd.read_csv(test_csv).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    samples: list[Sample] = []
    for rally_uid, group in frame.groupby("rally_uid", sort=False):
        group = group.reset_index(drop=True)
        prefix_len = len(group)
        if prefix_len < MIN_PREFIX_LEN:
            continue
        cat_full, num_full = encode_per_stroke(group)
        samples.append({
            "rally_uid": int(rally_uid),
            "prefix_len": int(prefix_len),
            "cat": make_last_window(cat_full, max_len),
            "num": make_last_window(num_full, max_len),
            "ctx": context_bundle.vector_for(group.iloc[0], prefix_len),
        })
    return samples


def build_full_test_context(clean_rows_csv: Path) -> PlayerContextBundle:
    clean = pd.read_csv(clean_rows_csv).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    return build_full_context_bundle(clean)


class SequenceWinnerDataset(Dataset):
    def __init__(self, samples: list[Sample]):
        super().__init__()
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        sample = self.samples[index]
        item = {
            "cat": torch.tensor(sample["cat"], dtype=torch.long),
            "num": torch.tensor(sample["num"], dtype=torch.float32),
            "ctx": torch.tensor(sample["ctx"], dtype=torch.float32),
            "rally_uid": sample["rally_uid"],
            "prefix_len": sample["prefix_len"],
        }
        if "yR" in sample:
            item["yR"] = torch.tensor(sample["yR"], dtype=torch.float32)
            item["w"] = torch.tensor(sample["weight"], dtype=torch.float32)
            item["fold"] = sample["fold"]
            item["sample_idx"] = sample["sample_idx"]
        return item


def collate_sequence_winner(batch: list[Sample]) -> Sample:
    cat = torch.stack([item["cat"] for item in batch])
    num = torch.stack([item["num"] for item in batch])
    ctx = torch.stack([item["ctx"] for item in batch])
    out = {
        "cat": cat,
        "num": num,
        "ctx": ctx,
        "rally_uid": [item["rally_uid"] for item in batch],
        "prefix_len": [item["prefix_len"] for item in batch],
    }
    if "yR" in batch[0]:
        out["yR"] = torch.stack([item["yR"] for item in batch])
        out["w"] = torch.stack([item["w"] for item in batch])
        out["fold"] = [item["fold"] for item in batch]
        out["sample_idx"] = [item["sample_idx"] for item in batch]
    return out


def parse_folds(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def filter_folds(samples: Iterable[Sample], folds: set[int]) -> list[Sample]:
    return [sample for sample in samples if int(sample["fold"]) in folds]
