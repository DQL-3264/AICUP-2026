"""Feature-split GNN for short-prefix winner prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset


BASE_FEATURE_COLUMNS = [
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
]
PLAYER_ID_FEATURE_COLUMNS = ["gamePlayerId", "gamePlayerOtherId"]
MAX_PREFIX_LEN = 2


@dataclass(frozen=True)
class ShortPrefixTensorBundle:
    x: np.ndarray
    lengths: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    prefix_len: np.ndarray
    rally_uid: np.ndarray
    target_strike_number: np.ndarray
    num_tokens: list[int]
    feature_columns: list[str]


def feature_columns(include_player_ids: bool = True) -> list[str]:
    columns = list(BASE_FEATURE_COLUMNS)
    if include_player_ids:
        columns.extend(PLAYER_ID_FEATURE_COLUMNS)
    return columns


def load_short_prefix_bundle(
    clean_rows_csv: Path,
    feature_dir: Path,
    *,
    buckets: list[int] | tuple[int, ...] = (1, 2),
    include_player_ids: bool = True,
    max_rows_per_prefix: int = 0,
) -> ShortPrefixTensorBundle:
    clean = pd.read_csv(clean_rows_csv).sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    columns = feature_columns(include_player_ids)
    num_tokens = [int(clean[column].max()) + 2 for column in columns]
    grouped = {int(uid): group.reset_index(drop=True) for uid, group in clean.groupby("rally_uid", sort=False)}
    frames: list[pd.DataFrame] = []
    for bucket in buckets:
        frame = pd.read_pickle(feature_dir / f"firstk_features_k{bucket}.pkl").reset_index(drop=True)
        frame = frame.loc[frame["target_strikeNumber"].astype(int) == bucket + 1].reset_index(drop=True)
        if max_rows_per_prefix > 0:
            parts = []
            per_fold = max(1, max_rows_per_prefix // max(int(frame["fold"].nunique()), 1))
            for _, fold_group in frame.groupby("fold", sort=True):
                parts.append(fold_group.head(per_fold))
            frame = pd.concat(parts, ignore_index=True).head(max_rows_per_prefix)
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    x = np.zeros((len(rows), MAX_PREFIX_LEN, len(columns)), dtype=np.int64)
    lengths = np.zeros(len(rows), dtype=np.int64)
    for idx, row in enumerate(rows.itertuples(index=False)):
        prefix_len = int(getattr(row, "prefix_len"))
        rally_uid = int(getattr(row, "rally_uid"))
        prefix = grouped[rally_uid].iloc[:prefix_len]
        values = prefix[columns].astype(int).to_numpy(dtype=np.int64) + 1
        x[idx, :prefix_len, :] = values
        lengths[idx] = prefix_len
    return ShortPrefixTensorBundle(
        x=x,
        lengths=lengths,
        y=rows["target_winner"].astype(np.float32).to_numpy(),
        fold=rows["fold"].astype(np.int64).to_numpy(),
        prefix_len=rows["prefix_len"].astype(np.int64).to_numpy(),
        rally_uid=rows["rally_uid"].astype(np.int64).to_numpy(),
        target_strike_number=rows["target_strikeNumber"].astype(np.int64).to_numpy(),
        num_tokens=num_tokens,
        feature_columns=columns,
    )


class ShortPrefixDataset(Dataset):
    def __init__(self, bundle: ShortPrefixTensorBundle, indices: np.ndarray) -> None:
        super().__init__()
        self.bundle = bundle
        self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        source_idx = int(self.indices[index])
        return {
            "x": torch.tensor(self.bundle.x[source_idx], dtype=torch.long),
            "length": torch.tensor(self.bundle.lengths[source_idx], dtype=torch.long),
            "y": torch.tensor(self.bundle.y[source_idx], dtype=torch.float32),
            "idx": torch.tensor(source_idx, dtype=torch.long),
        }


class FeatureSplitGraphLayer(nn.Module):
    """Message passing over feature nodes and previous same feature."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.self_projection = nn.Linear(hidden, hidden)
        self.feature_projection = nn.Linear(hidden, hidden)
        self.previous_same_feature_projection = nn.Linear(hidden, hidden)
        self.update = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n_features = nodes.size(2)
        if n_features > 1:
            feature_context = (nodes.sum(dim=2, keepdim=True) - nodes) / float(n_features - 1)
        else:
            feature_context = torch.zeros_like(nodes)
        previous_same_feature = torch.zeros_like(nodes)
        previous_same_feature[:, 1:] = nodes[:, :-1]
        message = (
            self.self_projection(nodes)
            + self.feature_projection(feature_context)
            + self.previous_same_feature_projection(previous_same_feature)
        )
        updated = self.output_norm(nodes + self.update(message))
        return updated * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=updated.dtype)


class ShortPrefixFeatureTemporalGNN(nn.Module):
    def __init__(
        self,
        num_tokens_per_feature: list[int],
        *,
        emb_dim: int = 16,
        hidden: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        position_emb_dim: int = 8,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.embeddings = nn.ModuleList([
            nn.Embedding(int(num_tokens), emb_dim, padding_idx=0)
            for num_tokens in num_tokens_per_feature
        ])
        self.feature_type_embedding = nn.Embedding(len(num_tokens_per_feature), emb_dim)
        self.node_projection = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.position_embedding = nn.Embedding(MAX_PREFIX_LEN, position_emb_dim)
        self.position_projection = nn.Linear(position_emb_dim, hidden)
        self.graph_layers = nn.ModuleList([
            FeatureSplitGraphLayer(hidden, dropout) for _ in range(num_layers)
        ])
        self.length_embedding = nn.Embedding(MAX_PREFIX_LEN + 1, hidden)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _mask_from_lengths(self, lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
        positions = torch.arange(seq_len, device=lengths.device).unsqueeze(0)
        return positions < lengths.unsqueeze(1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, n_features = x.shape
        embedded = torch.stack([
            embedding(x[:, :, feature_idx]) for feature_idx, embedding in enumerate(self.embeddings)
        ], dim=2)
        feature_ids = torch.arange(n_features, device=x.device)
        feature_types = self.feature_type_embedding(feature_ids).view(1, 1, n_features, -1)
        feature_types = feature_types.expand(batch_size, seq_len, -1, -1)
        nodes = self.node_projection(torch.cat([embedded, feature_types], dim=-1))
        positions = torch.arange(seq_len, device=x.device).clamp(max=MAX_PREFIX_LEN - 1)
        nodes = nodes + self.position_projection(self.position_embedding(positions)).view(1, seq_len, 1, -1)
        mask = self._mask_from_lengths(lengths.to(device=x.device, dtype=torch.long), seq_len)
        nodes = nodes * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=nodes.dtype)
        for layer in self.graph_layers:
            nodes = layer(nodes, mask)
        sequence = nodes.mean(dim=2) * mask.unsqueeze(-1).to(dtype=nodes.dtype)
        gather_index = (lengths.to(device=x.device, dtype=torch.long) - 1).clamp_min(0)
        last_state = sequence[torch.arange(batch_size, device=x.device), gather_index]
        length_context = self.length_embedding(lengths.to(device=x.device, dtype=torch.long).clamp(max=MAX_PREFIX_LEN))
        return self.head(torch.cat([last_state, length_context], dim=-1)).squeeze(-1)


def bundle_metadata(bundle: ShortPrefixTensorBundle) -> dict[str, Any]:
    return {
        "num_tokens": bundle.num_tokens,
        "feature_columns": bundle.feature_columns,
        "max_prefix_len": MAX_PREFIX_LEN,
        "n_rows": int(len(bundle.y)),
    }
