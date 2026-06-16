"""Sequence winner models for the long-prefix route."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from long_prefix.sequence_winner_context import CONTEXT_FIELDS
from long_prefix.sequence_winner_data import CAT_FIELDS, N_NUMERIC_STROKE, VOCAB


class StrokeEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embs = nn.ModuleDict({
            field: nn.Embedding(vocab, emb_dim, padding_idx=0)
            for field, (vocab, emb_dim) in VOCAB.items()
        })
        self.output_dim = sum(emb_dim for _, emb_dim in VOCAB.values()) + N_NUMERIC_STROKE

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        parts = [self.embs[field](cat[..., idx]) for idx, field in enumerate(CAT_FIELDS)]
        parts.append(num)
        return torch.cat(parts, dim=-1)


class ContextEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.output_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(len(CONTEXT_FIELDS), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.net(context)


class LSTMPlayerContextWinner(nn.Module):
    """LSTM sequence encoder plus player/context branch."""

    def __init__(self, hidden_dim: int = 64, context_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.stroke_encoder = StrokeEncoder()
        self.lstm = nn.LSTM(
            input_size=self.stroke_encoder.output_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.context_encoder = ContextEncoder(context_dim, dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + context_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, cat: torch.Tensor, num: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.stroke_encoder(cat, num)
        _, (h_n, _) = self.lstm(x)
        sequence_repr = h_n.squeeze(0)
        context_repr = self.context_encoder(context)
        return self.head(torch.cat([sequence_repr, context_repr], dim=-1)).squeeze(-1)


class CausalConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class CausalTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(channels, kernel_size, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            CausalConv1d(channels, kernel_size, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TCNLSTMPlayerContextWinner(nn.Module):
    """Causal TCN front-end, LSTM decision layer, and player/context branch."""

    def __init__(
        self,
        tcn_channels: int = 64,
        lstm_hidden_dim: int = 64,
        context_dim: int = 64,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stroke_encoder = StrokeEncoder()
        self.input_projection = nn.Conv1d(self.stroke_encoder.output_dim, tcn_channels, kernel_size=1)
        self.tcn = nn.Sequential(*[
            CausalTCNBlock(tcn_channels, kernel_size, dilation, dropout) for dilation in dilations
        ])
        self.lstm = nn.LSTM(
            input_size=tcn_channels,
            hidden_size=lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.context_encoder = ContextEncoder(context_dim, dropout)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden_dim + context_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, cat: torch.Tensor, num: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.stroke_encoder(cat, num).transpose(1, 2)
        x = self.input_projection(x)
        x = self.tcn(x).transpose(1, 2)
        _, (h_n, _) = self.lstm(x)
        sequence_repr = h_n.squeeze(0)
        context_repr = self.context_encoder(context)
        return self.head(torch.cat([sequence_repr, context_repr], dim=-1)).squeeze(-1)


def build_model(name: str, dropout: float = 0.2) -> nn.Module:
    if name == "b_lstm_ctx":
        return LSTMPlayerContextWinner(dropout=dropout)
    if name == "d_tcn_lstm_ctx":
        return TCNLSTMPlayerContextWinner(dropout=dropout)
    raise ValueError(f"Unknown sequence winner model: {name}")
