"""Feature-split temporal GNN for prefix>=3 winner prediction."""

from __future__ import annotations

import torch
import torch.nn as nn

from long_prefix.sequence_winner_context import CONTEXT_FIELDS
from long_prefix.sequence_winner_data import CAT_FIELDS, N_NUMERIC_STROKE, VOCAB


class FeatureSplitGraphLayer(nn.Module):
    """Message passing over feature nodes at each timestep and previous timestep."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.same_time_projection = nn.Linear(hidden_dim, hidden_dim)
        self.previous_projection = nn.Linear(hidden_dim, hidden_dim)
        self.update = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n_features = nodes.size(2)
        if n_features > 1:
            same_time = (nodes.sum(dim=2, keepdim=True) - nodes) / float(n_features - 1)
        else:
            same_time = torch.zeros_like(nodes)
        previous = torch.zeros_like(nodes)
        previous[:, 1:] = nodes[:, :-1]
        message = (
            self.self_projection(nodes)
            + self.same_time_projection(same_time)
            + self.previous_projection(previous)
        )
        updated = self.output_norm(nodes + self.update(message))
        return updated * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=updated.dtype)


class LongPrefixFeatureTemporalGNN(nn.Module):
    """Feature graph over a fixed prefix window plus player context."""

    def __init__(
        self,
        *,
        max_len: int = 7,
        emb_dim: int = 16,
        hidden_dim: int = 64,
        context_dim: int = 64,
        context_input_dim: int = len(CONTEXT_FIELDS),
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.max_len = int(max_len)
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, emb_size, padding_idx=0)
            for vocab_size, emb_size in (VOCAB[field] for field in CAT_FIELDS)
        ])
        self.cat_projections = nn.ModuleList([
            nn.Linear(emb_size, hidden_dim)
            for _, emb_size in (VOCAB[field] for field in CAT_FIELDS)
        ])
        self.numeric_projection = nn.Linear(N_NUMERIC_STROKE, hidden_dim)
        self.feature_type_embedding = nn.Embedding(len(CAT_FIELDS) + 1, hidden_dim)
        self.position_embedding = nn.Embedding(self.max_len, hidden_dim)
        self.graph_layers = nn.ModuleList([
            FeatureSplitGraphLayer(hidden_dim, dropout) for _ in range(num_layers)
        ])
        self.context_encoder = nn.Sequential(
            nn.Linear(context_input_dim, context_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(context_dim, context_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim + context_dim),
            nn.Linear(hidden_dim + context_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _mask(cat: torch.Tensor) -> torch.Tensor:
        return cat.sum(dim=-1) > 0

    def forward(self, cat: torch.Tensor, num: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = cat.shape
        feature_nodes = []
        for feature_idx, (embedding, projection) in enumerate(zip(self.cat_embeddings, self.cat_projections, strict=True)):
            feature_nodes.append(projection(embedding(cat[:, :, feature_idx])))
        feature_nodes.append(self.numeric_projection(num))
        nodes = torch.stack(feature_nodes, dim=2)

        feature_ids = torch.arange(nodes.size(2), device=nodes.device)
        nodes = nodes + self.feature_type_embedding(feature_ids).view(1, 1, -1, nodes.size(-1))
        positions = torch.arange(seq_len, device=nodes.device).clamp(max=self.max_len - 1)
        nodes = nodes + self.position_embedding(positions).view(1, seq_len, 1, nodes.size(-1))

        mask = self._mask(cat)
        nodes = nodes * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=nodes.dtype)
        for layer in self.graph_layers:
            nodes = layer(nodes, mask)

        sequence = nodes.mean(dim=2) * mask.unsqueeze(-1).to(dtype=nodes.dtype)
        lengths = mask.sum(dim=1).clamp_min(1)
        last_index = lengths - 1
        sequence_repr = sequence[torch.arange(batch_size, device=nodes.device), last_index]
        context_repr = self.context_encoder(context)
        return self.head(torch.cat([sequence_repr, context_repr], dim=-1)).squeeze(-1)
