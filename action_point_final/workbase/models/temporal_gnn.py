"""Causal temporal graph network for prefix-level sequence prediction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn



PLAYER_STYLE_RESIDUAL_SCALE = 0.01
TAIL_INTERACTION_MODES = {"none", "pairwise", "pairwise_transition", "pairwise_transition_triple"}
_TAIL_FEATURE_INDEX = {
    "handId": 1,
    "strengthId": 2,
    "spinId": 3,
    "pointId": 4,
    "actionId": 5,
    "positionId": 6,
}
POINT_HEAD_MODES = {"flat", "structured"}
POINT_INTERACTION_HEADS = {"none", "fm", "crossnet"}
FEATURE_SPLIT_RELATION_MODES = {"fixed", "hgt_lite"}
FEATURE_TOKEN_BLOCKS = {"message_passing", "ft_transformer"}


def phase_bucket_ids_from_lengths(lengths: torch.Tensor) -> torch.Tensor:
    if torch.any(lengths <= 0):
        raise ValueError("phase lengths must be positive")
    ids = torch.empty_like(lengths, dtype=torch.long)
    ids[lengths == 1] = 0
    ids[lengths == 2] = 1
    ids[(lengths >= 3) & (lengths <= 5)] = 2
    ids[lengths >= 6] = 3
    return ids


def normalize_prediction_layers(prediction_layers: Sequence[int], num_layers: int) -> tuple[int, ...]:
    layers = tuple(int(layer) for layer in prediction_layers)
    if not layers:
        raise ValueError("prediction_layers must contain at least one layer")
    if len(set(layers)) != len(layers):
        raise ValueError("prediction_layers must not contain duplicates")
    if any(layer < 1 or layer > num_layers for layer in layers):
        raise ValueError("prediction_layers must be 1-based layer numbers within num_layers")
    return tuple(sorted(layers))
_POINT_STRUCTURED_INPUT_NODE_NAMES = (
    "point_none",
    "point_depth",
    "point_side",
    "point_hand",
    "hand_depth",
    "hand_side",
    "action_hand",
    "spin_strength",
    "position_hand",
)
_POINT_NONE_TOKEN_WIDTH = 3
_POINT_DEPTH_TOKEN_WIDTH = 5
_POINT_SIDE_TOKEN_WIDTH = 5


@dataclass(frozen=True)
class _TailInteractionSpec:
    components: tuple[tuple[int, bool], ...]
    token_widths: tuple[int, ...]


def _validate_feature_node_noise(noise_std: float, min_nodes: int, max_nodes: int) -> None:
    if noise_std < 0:
        raise ValueError("feature_node_noise_std must be >= 0")
    if min_nodes < 0 or max_nodes < 0:
        raise ValueError("feature_node_noise node counts must be >= 0")
    if min_nodes > max_nodes:
        raise ValueError("feature_node_noise_min must be <= feature_node_noise_max")


def _validate_feature_node_dropout(dropout_rate: float, max_ratio: float, min_prefix_len: int) -> None:
    if dropout_rate < 0 or dropout_rate > 1:
        raise ValueError("feature_node_dropout_rate must be in [0, 1]")
    if max_ratio < 0 or max_ratio > 1:
        raise ValueError("feature_node_dropout_max_ratio must be in [0, 1]")
    if min_prefix_len < 0:
        raise ValueError("feature_node_dropout_min_prefix_len must be >= 0")


def _validate_feature_pooling(feature_pooling: str) -> None:
    if feature_pooling not in {"mean", "attention"}:
        raise ValueError("feature_pooling must be 'mean' or 'attention'")


def _validate_feature_split_relation_mode(feature_split_relation_mode: str) -> None:
    if feature_split_relation_mode not in FEATURE_SPLIT_RELATION_MODES:
        raise ValueError("feature_split_relation_mode must be 'fixed' or 'hgt_lite'")


def _validate_feature_token_block(feature_token_block: str, feature_token_heads: int, feature_token_ff_mult: float) -> None:
    if feature_token_block not in FEATURE_TOKEN_BLOCKS:
        raise ValueError("feature_token_block must be 'message_passing' or 'ft_transformer'")
    if feature_token_heads < 1:
        raise ValueError("feature_token_heads must be >= 1")
    if feature_token_ff_mult <= 0:
        raise ValueError("feature_token_ff_mult must be > 0")


def _validate_temporal_backbone(temporal_backbone: str, temporal_layers: int) -> None:
    if temporal_backbone not in {"none", "gru"}:
        raise ValueError("temporal_backbone must be 'none' or 'gru'")
    if temporal_layers < 1:
        raise ValueError("temporal_layers must be >= 1")


def _validate_long_context(long_context_mode: str, long_context_window: int) -> None:
    if long_context_mode not in {"none", "prefix_mean", "last_k_message", "last_k_nodes"}:
        raise ValueError("long_context_mode must be 'none', 'prefix_mean', 'last_k_message', or 'last_k_nodes'")
    if long_context_window < 1:
        raise ValueError("long_context_window must be >= 1")


def _validate_player_id_config(feature_count: int, dropout: float, both_mask_prob: float) -> None:
    if feature_count < 0:
        raise ValueError("player_id_feature_count must be >= 0")
    if dropout < 0 or dropout > 1:
        raise ValueError("player_id_dropout must be in [0, 1]")
    if both_mask_prob < 0 or both_mask_prob > 1:
        raise ValueError("both_player_id_mask_prob must be in [0, 1]")


def _validate_player_style_injection(player_style_injection: str) -> None:
    if player_style_injection not in {"broadcast", "feature_node", "residual"}:
        raise ValueError("player_style_injection must be one of: broadcast, feature_node, residual")


def _validate_tail_interaction_mode(tail_interaction_mode: str) -> None:
    if tail_interaction_mode not in TAIL_INTERACTION_MODES:
        raise ValueError(
            "tail_interaction_mode must be one of: none, pairwise, pairwise_transition, "
            "pairwise_transition_triple"
        )


def _validate_point_head_mode(point_head_mode: str, target_head: str, n_pt: int) -> None:
    if point_head_mode not in POINT_HEAD_MODES:
        raise ValueError("point_head_mode must be 'flat' or 'structured'")
    if point_head_mode == "structured" and target_head != "point":
        raise ValueError("point_head_mode='structured' requires target_head='point'")
    if point_head_mode == "structured" and int(n_pt) != 10:
        raise ValueError("point_head_mode='structured' requires the raw pointId 0..9 class space")


def _validate_point_interaction_head(point_interaction_head: str) -> None:
    if point_interaction_head not in POINT_INTERACTION_HEADS:
        raise ValueError("point_interaction_head must be 'none', 'fm', or 'crossnet'")


def _validate_point_structured_input(
    point_structured_input: bool,
    target_head: str,
    graph_mode: str,
    base_feature_count: int,
) -> None:
    if not point_structured_input:
        return
    if target_head != "point":
        raise ValueError("point_structured_input requires target_head='point'")
    if graph_mode != "feature_split":
        raise ValueError("point_structured_input requires graph_mode='feature_split'")
    required_feature_count = max(_TAIL_FEATURE_INDEX.values()) + 1
    if base_feature_count < required_feature_count:
        raise ValueError("point_structured_input requires canonical point/action feature columns")


def _tail_pairwise_components() -> tuple[tuple[str, str], ...]:
    return (
        ("pointId", "handId"),
        ("pointId", "positionId"),
        ("actionId", "handId"),
        ("actionId", "strengthId"),
        ("spinId", "strengthId"),
        ("positionId", "handId"),
    )


def _tail_transition_components() -> tuple[str, ...]:
    return ("pointId", "actionId", "handId")


def _tail_triple_components() -> tuple[tuple[str, str, str], ...]:
    return (
        ("pointId", "handId", "actionId"),
        ("actionId", "spinId", "strengthId"),
        ("pointId", "handId", "positionId"),
    )


def _build_tail_interaction_specs(
    tail_interaction_mode: str,
    num_tokens_per_feature: Sequence[int],
    base_feature_count: int,
) -> tuple[_TailInteractionSpec, ...]:
    if tail_interaction_mode == "none":
        return ()
    required_feature_count = max(_TAIL_FEATURE_INDEX.values()) + 1
    if base_feature_count < required_feature_count:
        raise ValueError("tail_interaction_mode requires canonical point/action feature columns")

    specs: list[_TailInteractionSpec] = []
    for left, right in _tail_pairwise_components():
        feature_indices = (_TAIL_FEATURE_INDEX[left], _TAIL_FEATURE_INDEX[right])
        specs.append(_tail_interaction_spec(feature_indices, (False, False), num_tokens_per_feature))
    if tail_interaction_mode in {"pairwise_transition", "pairwise_transition_triple"}:
        for feature_name in _tail_transition_components():
            feature_idx = _TAIL_FEATURE_INDEX[feature_name]
            specs.append(_tail_interaction_spec((feature_idx, feature_idx), (True, False), num_tokens_per_feature))
    if tail_interaction_mode == "pairwise_transition_triple":
        for first, second, third in _tail_triple_components():
            feature_indices = (_TAIL_FEATURE_INDEX[first], _TAIL_FEATURE_INDEX[second], _TAIL_FEATURE_INDEX[third])
            specs.append(_tail_interaction_spec(feature_indices, (False, False, False), num_tokens_per_feature))
    return tuple(specs)


def _tail_interaction_spec(
    feature_indices: tuple[int, ...],
    previous_flags: tuple[bool, ...],
    num_tokens_per_feature: Sequence[int],
) -> _TailInteractionSpec:
    token_widths = tuple(int(num_tokens_per_feature[index]) + 1 for index in feature_indices)
    return _TailInteractionSpec(
        components=tuple(zip(feature_indices, previous_flags, strict=True)),
        token_widths=token_widths,
    )


def _tail_interaction_cardinality(spec: _TailInteractionSpec) -> int:
    cardinality = 1
    for width in spec.token_widths:
        cardinality *= width
    return cardinality


def _feature_token_width(num_tokens_per_feature: Sequence[int], feature_idx: int) -> int:
    return int(num_tokens_per_feature[feature_idx]) + 1


def _build_point_structured_input_cardinalities(num_tokens_per_feature: Sequence[int]) -> tuple[int, ...]:
    hand_width = _feature_token_width(num_tokens_per_feature, _TAIL_FEATURE_INDEX["handId"])
    point_width = _feature_token_width(num_tokens_per_feature, _TAIL_FEATURE_INDEX["pointId"])
    strength_width = _feature_token_width(num_tokens_per_feature, _TAIL_FEATURE_INDEX["strengthId"])
    spin_width = _feature_token_width(num_tokens_per_feature, _TAIL_FEATURE_INDEX["spinId"])
    action_width = _feature_token_width(num_tokens_per_feature, _TAIL_FEATURE_INDEX["actionId"])
    position_width = _feature_token_width(num_tokens_per_feature, _TAIL_FEATURE_INDEX["positionId"])
    return (
        _POINT_NONE_TOKEN_WIDTH,
        _POINT_DEPTH_TOKEN_WIDTH,
        _POINT_SIDE_TOKEN_WIDTH,
        point_width * hand_width,
        hand_width * _POINT_DEPTH_TOKEN_WIDTH,
        hand_width * _POINT_SIDE_TOKEN_WIDTH,
        action_width * hand_width,
        spin_width * strength_width,
        position_width * hand_width,
    )


def _point_raw_tokens(point_tokens: torch.Tensor) -> torch.Tensor:
    return torch.where(point_tokens > 0, point_tokens - 1, torch.zeros_like(point_tokens))


def _point_none_input_tokens(point_tokens: torch.Tensor) -> torch.Tensor:
    raw_point = _point_raw_tokens(point_tokens)
    tokens = torch.where(raw_point == 0, torch.full_like(point_tokens, 2), torch.ones_like(point_tokens))
    return torch.where(point_tokens > 0, tokens, torch.zeros_like(point_tokens))


def _point_depth_input_tokens(point_tokens: torch.Tensor) -> torch.Tensor:
    raw_point = _point_raw_tokens(point_tokens)
    depth = ((raw_point - 1).clamp(min=0) // 3) + 2
    tokens = torch.where(raw_point == 0, torch.ones_like(point_tokens), depth)
    return torch.where(point_tokens > 0, tokens, torch.zeros_like(point_tokens))


def _point_side_input_tokens(point_tokens: torch.Tensor) -> torch.Tensor:
    raw_point = _point_raw_tokens(point_tokens)
    side = ((raw_point - 1).clamp(min=0) % 3) + 2
    tokens = torch.where(raw_point == 0, torch.ones_like(point_tokens), side)
    return torch.where(point_tokens > 0, tokens, torch.zeros_like(point_tokens))


def _pair_interaction_code(left_tokens: torch.Tensor, right_tokens: torch.Tensor, right_width: int) -> torch.Tensor:
    valid = (left_tokens > 0) & (right_tokens > 0)
    code = left_tokens * int(right_width) + right_tokens
    return torch.where(valid, code, torch.zeros_like(code))


def _structured_point_scores_from_factor_logits(
    none_logits: torch.Tensor,
    depth_logits: torch.Tensor,
    side_logits: torch.Tensor,
) -> torch.Tensor:
    none_log_probs = torch.log_softmax(none_logits, dim=-1)
    depth_log_probs = torch.log_softmax(depth_logits, dim=-1)
    side_log_probs = torch.log_softmax(side_logits, dim=-1)
    scores = none_logits.new_empty(*none_logits.shape[:-1], 10)
    scores[..., 0] = none_log_probs[..., 1]
    landed_scores = none_log_probs[..., 0]
    point_idx = 1
    for depth_idx in range(3):
        for side_idx in range(3):
            scores[..., point_idx] = landed_scores + depth_log_probs[..., depth_idx] + side_log_probs[..., side_idx]
            point_idx += 1
    return scores


def _build_temporal_sequence_layer(
    temporal_backbone: str,
    hidden: int,
    temporal_layers: int,
    dropout: float,
) -> nn.GRU:
    sequence_layer = nn.GRU
    return sequence_layer(
        hidden,
        hidden,
        num_layers=temporal_layers,
        batch_first=True,
        dropout=dropout if temporal_layers > 1 else 0.0,
    )


def _apply_random_feature_node_noise(
    nodes: torch.Tensor,
    mask: torch.Tensor,
    noise_std: float,
    min_nodes: int,
    max_nodes: int,
) -> torch.Tensor:
    if noise_std <= 0 or max_nodes <= 0:
        return nodes
    batch_size, seq_len, n_features, _ = nodes.shape
    n_nodes = seq_len * n_features
    valid_nodes = mask.unsqueeze(-1).expand(-1, -1, n_features).reshape(batch_size, n_nodes)
    valid_counts = valid_nodes.sum(dim=1)
    if min_nodes == max_nodes:
        sampled_counts = torch.full((batch_size,), min_nodes, device=nodes.device, dtype=torch.long)
    else:
        sampled_counts = torch.randint(min_nodes, max_nodes + 1, (batch_size,), device=nodes.device)
    sampled_counts = torch.minimum(sampled_counts, valid_counts)
    max_sampled = int(sampled_counts.max().item())
    if max_sampled <= 0:
        return nodes
    random_scores = torch.rand((batch_size, n_nodes), device=nodes.device)
    random_scores = random_scores.masked_fill(~valid_nodes, -1.0)
    candidate_indices = random_scores.argsort(dim=1, descending=True)[:, :max_sampled]
    active_candidates = torch.arange(max_sampled, device=nodes.device).unsqueeze(0) < sampled_counts.unsqueeze(1)
    selected_nodes = torch.zeros((batch_size, n_nodes), device=nodes.device, dtype=torch.bool)
    selected_nodes.scatter_(1, candidate_indices, active_candidates)
    node_noise_mask = selected_nodes.view(batch_size, seq_len, n_features, 1).to(dtype=nodes.dtype)
    return nodes + torch.randn_like(nodes) * float(noise_std) * node_noise_mask


def _apply_random_feature_node_dropout(
    nodes: torch.Tensor,
    mask: torch.Tensor,
    dropout_rate: float,
    max_ratio: float,
    min_prefix_len: int,
) -> torch.Tensor:
    if dropout_rate <= 0 or max_ratio <= 0:
        return nodes
    batch_size, seq_len, n_features, _ = nodes.shape
    n_nodes = seq_len * n_features
    valid_nodes = mask.unsqueeze(-1).expand(-1, -1, n_features).reshape(batch_size, n_nodes)
    valid_counts = valid_nodes.sum(dim=1)
    prefix_lengths = mask.sum(dim=1)
    sampled_counts = torch.ceil(valid_counts.to(dtype=torch.float32) * float(dropout_rate)).to(dtype=torch.long)
    max_allowed = torch.floor(valid_counts.to(dtype=torch.float32) * float(max_ratio)).to(dtype=torch.long)
    sampled_counts = torch.minimum(sampled_counts, max_allowed)
    sampled_counts = torch.where(
        prefix_lengths >= int(min_prefix_len),
        sampled_counts,
        torch.zeros_like(sampled_counts),
    )
    max_sampled = int(sampled_counts.max().item())
    if max_sampled <= 0:
        return nodes
    random_scores = torch.rand((batch_size, n_nodes), device=nodes.device)
    random_scores = random_scores.masked_fill(~valid_nodes, -1.0)
    candidate_indices = random_scores.argsort(dim=1, descending=True)[:, :max_sampled]
    active_candidates = torch.arange(max_sampled, device=nodes.device).unsqueeze(0) < sampled_counts.unsqueeze(1)
    selected_nodes = torch.zeros((batch_size, n_nodes), device=nodes.device, dtype=torch.bool)
    selected_nodes.scatter_(1, candidate_indices, active_candidates)
    keep_mask = ~selected_nodes.view(batch_size, seq_len, n_features, 1)
    return nodes * keep_mask.to(dtype=nodes.dtype)


class _FeatureAttentionPool(nn.Module):
    """Learned same-strike pooling across feature-typed graph nodes."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.score = nn.Linear(hidden, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(nodes).squeeze(-1)
        weights = self.drop(torch.softmax(scores, dim=2))
        pooled = (nodes * weights.unsqueeze(-1)).sum(dim=2)
        return pooled * mask.unsqueeze(-1).to(dtype=pooled.dtype)


def _pool_feature_nodes(
    nodes: torch.Tensor,
    mask: torch.Tensor,
    feature_pooling: str,
    feature_attention_pool: _FeatureAttentionPool | None,
) -> torch.Tensor:
    if feature_pooling == "mean":
        pooled = nodes.mean(dim=2)
        return pooled * mask.unsqueeze(-1).to(dtype=pooled.dtype)
    if feature_attention_pool is None:
        raise RuntimeError("feature_attention_pool is required for attention pooling")
    return feature_attention_pool(nodes, mask)


class _CausalGraphLayer(nn.Module):
    """Message passing from self, previous strike, and previous same-side strike."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.self_projection = nn.Linear(hidden, hidden)
        self.previous_projection = nn.Linear(hidden, hidden)
        self.same_side_projection = nn.Linear(hidden, hidden)
        self.update = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        previous = torch.zeros_like(sequence)
        previous[:, 1:] = sequence[:, :-1]
        previous_same_side = torch.zeros_like(sequence)
        previous_same_side[:, 2:] = sequence[:, :-2]
        message = (
            self.self_projection(sequence)
            + self.previous_projection(previous)
            + self.same_side_projection(previous_same_side)
        )
        updated = self.output_norm(sequence + self.update(message))
        return updated * mask.unsqueeze(-1).to(dtype=updated.dtype)


class _FeatureSplitGraphLayer(nn.Module):
    """Message passing across feature nodes within each strike plus causal history."""

    def __init__(
        self,
        hidden: int,
        dropout: float,
        last_k_context_window: int = 0,
        last_k_node_window: int = 0,
    ) -> None:
        super().__init__()
        if last_k_context_window < 0 or last_k_node_window < 0:
            raise ValueError("last-k windows must be >= 0")
        self.last_k_context_window = int(last_k_context_window)
        self.last_k_node_window = int(last_k_node_window)
        self.self_projection = nn.Linear(hidden, hidden)
        self.feature_projection = nn.Linear(hidden, hidden)
        self.previous_same_feature_projection = nn.Linear(hidden, hidden)
        self.previous_all_features_projection = nn.Linear(hidden, hidden) if self.last_k_context_window > 0 else None
        self.update = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.output_norm = nn.LayerNorm(hidden)

    def _append_last_k_feature_nodes(self, nodes: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_features = int(nodes.size(2))
        base_valid = mask.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, n_features, -1)
        base_nodes = nodes * base_valid.to(dtype=nodes.dtype)
        if self.last_k_node_window <= 0:
            return base_nodes, base_valid
        node_chunks = [base_nodes]
        valid_chunks = [base_valid]
        for offset in range(1, self.last_k_node_window + 1):
            shifted_nodes = torch.zeros_like(nodes)
            shifted_valid = torch.zeros_like(base_valid)
            shifted_nodes[:, offset:] = nodes[:, :-offset]
            shifted_valid[:, offset:] = base_valid[:, :-offset]
            shifted_valid = shifted_valid & base_valid
            node_chunks.append(shifted_nodes * shifted_valid.to(dtype=nodes.dtype))
            valid_chunks.append(shifted_valid)
        return torch.cat(node_chunks, dim=2), torch.cat(valid_chunks, dim=2)

    def _feature_context(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n_features = nodes.size(2)
        if self.last_k_node_window > 0:
            augmented_nodes, augmented_valid = self._append_last_k_feature_nodes(nodes, mask)
            valid = augmented_valid.to(dtype=nodes.dtype)
            valid_counts = valid.sum(dim=2, keepdim=True)
            valid_sum = (augmented_nodes * valid).sum(dim=2, keepdim=True)
            base_valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=nodes.dtype)
            context = (valid_sum - nodes * base_valid) / (valid_counts - 1.0).clamp_min(1.0)
            context = torch.where(valid_counts > 1, context, torch.zeros_like(context))
            return context * base_valid
        if n_features > 1:
            return (nodes.sum(dim=2, keepdim=True) - nodes) / float(n_features - 1)
        return torch.zeros_like(nodes)

    def _previous_all_feature_context(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.last_k_context_window <= 0:
            return torch.zeros_like(nodes)
        pooled_by_time = nodes.mean(dim=2)
        valid = mask.unsqueeze(-1).to(dtype=nodes.dtype)
        context = torch.zeros_like(pooled_by_time)
        counts = torch.zeros_like(valid)
        for offset in range(1, self.last_k_context_window + 1):
            shifted_context = torch.zeros_like(pooled_by_time)
            shifted_valid = torch.zeros_like(valid)
            shifted_context[:, offset:] = pooled_by_time[:, :-offset]
            shifted_valid[:, offset:] = valid[:, :-offset]
            context = context + shifted_context * shifted_valid
            counts = counts + shifted_valid
        context = context / counts.clamp_min(1.0)
        context = context * valid
        return context.unsqueeze(2).expand(-1, -1, nodes.size(2), -1)

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feature_context = self._feature_context(nodes, mask)
        previous_same_feature = torch.zeros_like(nodes)
        previous_same_feature[:, 1:] = nodes[:, :-1]
        message = (
            self.self_projection(nodes)
            + self.feature_projection(feature_context)
            + self.previous_same_feature_projection(previous_same_feature)
        )
        if self.previous_all_features_projection is not None:
            previous_all_features = self._previous_all_feature_context(nodes, mask)
            message = message + self.previous_all_features_projection(previous_all_features)
        updated = self.output_norm(nodes + self.update(message))
        return updated * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=updated.dtype)


class _FeatureSplitHGTLiteGraphLayer(nn.Module):
    """Typed relation-gated message passing over feature-split nodes."""

    relation_names = (
        "self",
        "same_timestep_context",
        "previous_same_feature",
        "previous_all_features",
        "player_context",
    )

    def __init__(
        self,
        hidden: int,
        dropout: float,
        history_window: int = 1,
        player_context_node_index: int | None = None,
    ) -> None:
        super().__init__()
        if history_window < 1:
            raise ValueError("history_window must be >= 1")
        self.history_window = int(history_window)
        self.player_context_node_index = player_context_node_index
        self.relation_query = nn.Linear(hidden, hidden, bias=False)
        self.relation_projections = nn.ModuleDict({
            relation_name: nn.Linear(hidden, hidden, bias=False)
            for relation_name in self.relation_names
        })
        self.relation_bias = nn.Parameter(torch.zeros(len(self.relation_names)))
        self.update = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.output_norm = nn.LayerNorm(hidden)

    def _same_timestep_context(self, nodes: torch.Tensor) -> torch.Tensor:
        n_features = int(nodes.size(2))
        if n_features <= 1:
            return torch.zeros_like(nodes)
        return (nodes.sum(dim=2, keepdim=True) - nodes) / float(n_features - 1)

    def _previous_same_feature_context(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        previous = torch.zeros_like(nodes)
        previous[:, 1:] = nodes[:, :-1]
        previous_valid = torch.zeros_like(mask)
        previous_valid[:, 1:] = mask[:, :-1]
        return previous * previous_valid.unsqueeze(-1).unsqueeze(-1).to(dtype=nodes.dtype)

    def _previous_all_feature_context(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled_by_time = nodes.mean(dim=2)
        valid = mask.unsqueeze(-1).to(dtype=nodes.dtype)
        context = torch.zeros_like(pooled_by_time)
        counts = torch.zeros_like(valid)
        for offset in range(1, self.history_window + 1):
            shifted_context = torch.zeros_like(pooled_by_time)
            shifted_valid = torch.zeros_like(valid)
            shifted_context[:, offset:] = pooled_by_time[:, :-offset]
            shifted_valid[:, offset:] = valid[:, :-offset]
            context = context + shifted_context * shifted_valid
            counts = counts + shifted_valid
        context = context / counts.clamp_min(1.0)
        context = context * valid
        return context.unsqueeze(2).expand(-1, -1, nodes.size(2), -1)

    def _player_context(self, nodes: torch.Tensor) -> torch.Tensor:
        if self.player_context_node_index is None or self.player_context_node_index >= nodes.size(2):
            return torch.zeros_like(nodes)
        player_node = nodes[:, :, self.player_context_node_index:self.player_context_node_index + 1, :]
        return player_node.expand_as(nodes)

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=nodes.dtype)
        relation_inputs = (
            nodes,
            self._same_timestep_context(nodes),
            self._previous_same_feature_context(nodes, mask),
            self._previous_all_feature_context(nodes, mask),
            self._player_context(nodes),
        )
        messages = torch.stack([
            self.relation_projections[relation_name](relation_input)
            for relation_name, relation_input in zip(self.relation_names, relation_inputs, strict=True)
        ], dim=3)
        query = self.relation_query(nodes).unsqueeze(3)
        scores = (query * messages).mean(dim=-1) + self.relation_bias.view(1, 1, 1, -1)
        weights = torch.softmax(scores, dim=3)
        message = (messages * weights.unsqueeze(-1)).sum(dim=3)
        updated = self.output_norm(nodes + self.update(message))
        return updated * valid


class _FeatureTokenTransformerLayer(nn.Module):
    """FT-Transformer-style same-timestep attention over feature tokens."""

    def __init__(self, hidden: int, dropout: float, num_heads: int, ff_mult: float) -> None:
        super().__init__()
        if hidden % num_heads != 0:
            raise ValueError("hidden must be divisible by feature_token_heads")
        self.attention = nn.MultiheadAttention(hidden, num_heads, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(hidden)
        self.previous_same_feature_projection = nn.Linear(hidden, hidden, bias=False)
        ff_hidden = max(int(round(hidden * float(ff_mult))), hidden)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, ff_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, hidden),
        )
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, n_features, hidden = nodes.shape
        valid = mask.unsqueeze(-1).unsqueeze(-1).to(dtype=nodes.dtype)
        flattened = nodes.reshape(batch_size * seq_len, n_features, hidden)
        attended, _ = self.attention(flattened, flattened, flattened, need_weights=False)
        attended = attended.reshape(batch_size, seq_len, n_features, hidden)
        state = self.attention_norm(nodes + attended)
        previous_same_feature = torch.zeros_like(state)
        previous_same_feature[:, 1:] = state[:, :-1]
        previous_valid = torch.zeros_like(mask)
        previous_valid[:, 1:] = mask[:, :-1]
        previous_delta = self.previous_same_feature_projection(previous_same_feature)
        previous_delta = previous_delta * previous_valid.unsqueeze(-1).unsqueeze(-1).to(dtype=state.dtype)
        state = state + previous_delta
        state = self.output_norm(state + self.ffn(state))
        return state * valid


@dataclass(frozen=True)
class SingleHeadTemporalGraphNetOutput:
    logits: torch.Tensor
    layer_logits: torch.Tensor
    layer_features: torch.Tensor
    gate: torch.Tensor
    target_head: str
    prediction_layers: tuple[int, ...]
    point_none_logits: torch.Tensor | None = None
    point_depth_logits: torch.Tensor | None = None
    point_side_logits: torch.Tensor | None = None
    layer_point_none_logits: torch.Tensor | None = None
    layer_point_depth_logits: torch.Tensor | None = None
    layer_point_side_logits: torch.Tensor | None = None

    @property
    def final_layer_features(self) -> torch.Tensor:
        return self.layer_features[:, -1]

    @property
    def action_logits(self) -> torch.Tensor:
        if self.target_head != "action":
            raise AttributeError("single-head output does not contain action logits")
        return self.logits

    @property
    def point_logits(self) -> torch.Tensor:
        if self.target_head != "point":
            raise AttributeError("single-head output does not contain point logits")
        return self.logits

    @property
    def layer_action_logits(self) -> torch.Tensor:
        if self.target_head != "action":
            raise AttributeError("single-head output does not contain action layer logits")
        return self.layer_logits

    @property
    def layer_point_logits(self) -> torch.Tensor:
        if self.target_head != "point":
            raise AttributeError("single-head output does not contain point layer logits")
        return self.layer_logits

    @property
    def action_gate(self) -> torch.Tensor:
        if self.target_head != "action":
            raise AttributeError("single-head output does not contain action gate")
        return self.gate

    @property
    def point_gate(self) -> torch.Tensor:
        if self.target_head != "point":
            raise AttributeError("single-head output does not contain point gate")
        return self.gate


class _SingleHeadLayerPredictionHead(nn.Module):
    def __init__(self, hidden: int, n_classes: int, gate_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.sequence_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.act_head = nn.Linear(hidden, n_classes)
        self.gate_embedding = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, gate_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.drop(self.sequence_norm(sequence))
        logits = self.act_head(hidden)
        valid = mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        gate_embedding = self.gate_embedding(pooled)
        return logits, gate_embedding


class _PointInteractionPredictionHead(nn.Module):
    def __init__(
        self,
        hidden: int,
        n_classes: int,
        gate_hidden_dim: int,
        dropout: float,
        interaction_head: str,
    ) -> None:
        super().__init__()
        if interaction_head not in {"fm", "crossnet"}:
            raise ValueError("interaction_head must be 'fm' or 'crossnet'")
        self.interaction_head = interaction_head
        self.sequence_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.base_head = nn.Linear(hidden, n_classes)
        self.fm_linear = nn.Linear(hidden, n_classes, bias=False) if interaction_head == "fm" else None
        self.fm_square_linear = nn.Linear(hidden, n_classes, bias=False) if interaction_head == "fm" else None
        self.cross_weight = nn.Linear(hidden, 1, bias=False) if interaction_head == "crossnet" else None
        self.cross_bias = nn.Parameter(torch.zeros(hidden)) if interaction_head == "crossnet" else None
        self.cross_head = nn.Linear(hidden, n_classes, bias=False) if interaction_head == "crossnet" else None
        self.gate_embedding = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, gate_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.drop(self.sequence_norm(sequence))
        logits = self.base_head(hidden)
        if self.interaction_head == "fm":
            if self.fm_linear is None or self.fm_square_linear is None:
                raise RuntimeError("FM interaction layers are not initialized")
            interaction = 0.5 * (self.fm_linear(hidden).square() - self.fm_square_linear(hidden.square()))
            logits = logits + interaction
        else:
            if self.cross_weight is None or self.cross_bias is None or self.cross_head is None:
                raise RuntimeError("CrossNet interaction layers are not initialized")
            crossed = hidden * self.cross_weight(hidden) + self.cross_bias.view(1, 1, -1) + hidden
            logits = logits + self.cross_head(crossed)
        valid = mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        gate_embedding = self.gate_embedding(pooled)
        return logits, gate_embedding


class _PointSpatialAuxiliaryHead(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.sequence_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.none_head = nn.Linear(hidden, 2)
        self.depth_head = nn.Linear(hidden, 3)
        self.side_head = nn.Linear(hidden, 3)

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.drop(self.sequence_norm(sequence))
        return self.none_head(hidden), self.depth_head(hidden), self.side_head(hidden)


class _SingleHeadLayerStructuredPointHead(nn.Module):
    def __init__(self, hidden: int, gate_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.sequence_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.none_head = nn.Linear(hidden, 2)
        self.depth_head = nn.Linear(hidden, 3)
        self.side_head = nn.Linear(hidden, 3)
        self.gate_embedding = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, gate_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.drop(self.sequence_norm(sequence))
        none_logits = self.none_head(hidden)
        depth_logits = self.depth_head(hidden)
        side_logits = self.side_head(hidden)
        point_scores = _structured_point_scores_from_factor_logits(none_logits, depth_logits, side_logits)
        valid = mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        gate_embedding = self.gate_embedding(pooled)
        return point_scores, gate_embedding, none_logits, depth_logits, side_logits


class SingleHeadTemporalGraphNet(nn.Module):
    """Single-head causal GNN over visible prefix strikes or feature nodes."""

    def __init__(
        self,
        num_tokens_per_feature: Sequence[int],
        n_act: int,
        n_pt: int,
        emb_dim: int = 8,
        hidden: int = 48,
        phase_emb_dim: int = 8,
        num_layers: int = 2,
        prediction_layers: Sequence[int] = (1, 2),
        dropout: float = 0.1,
        gate_hidden_dim: int = 32,
        embedding_noise_std: float = 0.0,
        feature_node_noise_std: float = 0.0,
        feature_node_noise_min: int = 0,
        feature_node_noise_max: int = 0,
        feature_node_dropout_rate: float = 0.0,
        feature_node_dropout_max_ratio: float = 0.2,
        feature_node_dropout_min_prefix_len: int = 2,
        graph_mode: str = "temporal",
        feature_pooling: str = "mean",
        feature_split_relation_mode: str = "fixed",
        feature_token_block: str = "message_passing",
        feature_token_heads: int = 4,
        feature_token_ff_mult: float = 2.0,
        temporal_backbone: str = "none",
        temporal_layers: int = 1,
        position_emb_dim: int = 0,
        long_context_mode: str = "none",
        long_context_window: int = 5,
        player_id_feature_count: int = 0,
        player_id_dropout: float = 0.0,
        both_player_id_mask_prob: float = 0.0,
        target_head: str = "action",
        player_style_dim: int = 0,
        player_style_injection: str = "residual",
        tail_interaction_mode: str = "none",
        point_spatial_aux: bool = False,
        point_structured_input: bool = False,
        point_head_mode: str = "flat",
        point_interaction_head: str = "none",
    ) -> None:
        super().__init__()
        if target_head not in {"action", "point"}:
            raise ValueError("target_head must be 'action' or 'point'")
        _validate_point_head_mode(point_head_mode, target_head, int(n_pt))
        _validate_point_interaction_head(point_interaction_head)
        if point_interaction_head != "none" and target_head != "point":
            raise ValueError("point_interaction_head requires target_head='point'")
        if point_interaction_head != "none" and point_head_mode != "flat":
            raise ValueError("point_interaction_head requires point_head_mode='flat'")
        if point_spatial_aux and target_head != "point":
            raise ValueError("point_spatial_aux requires target_head='point'")
        self.target_head = target_head
        self.point_spatial_aux = bool(point_spatial_aux)
        self.point_structured_input = bool(point_structured_input)
        self.point_head_mode = point_head_mode
        self.point_interaction_head = point_interaction_head
        n_classes = n_act if target_head == "action" else n_pt
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if gate_hidden_dim < 1:
            raise ValueError("gate_hidden_dim must be >= 1")
        if embedding_noise_std < 0:
            raise ValueError("embedding_noise_std must be >= 0")
        _validate_feature_node_noise(
            float(feature_node_noise_std),
            int(feature_node_noise_min),
            int(feature_node_noise_max),
        )
        _validate_feature_node_dropout(
            float(feature_node_dropout_rate),
            float(feature_node_dropout_max_ratio),
            int(feature_node_dropout_min_prefix_len),
        )
        if graph_mode not in {"temporal", "feature_split"}:
            raise ValueError("graph_mode must be 'temporal' or 'feature_split'")
        _validate_tail_interaction_mode(tail_interaction_mode)
        if tail_interaction_mode != "none" and graph_mode != "feature_split":
            raise ValueError("tail_interaction_mode requires graph_mode='feature_split'")
        _validate_feature_pooling(feature_pooling)
        _validate_feature_split_relation_mode(feature_split_relation_mode)
        _validate_feature_token_block(feature_token_block, int(feature_token_heads), float(feature_token_ff_mult))
        if feature_split_relation_mode == "hgt_lite" and graph_mode != "feature_split":
            raise ValueError("feature_split_relation_mode='hgt_lite' requires graph_mode='feature_split'")
        if feature_token_block == "ft_transformer" and graph_mode != "feature_split":
            raise ValueError("feature_token_block='ft_transformer' requires graph_mode='feature_split'")
        if feature_token_block == "ft_transformer" and feature_split_relation_mode != "fixed":
            raise ValueError("feature_token_block='ft_transformer' cannot be combined with feature_split_relation_mode='hgt_lite'")
        if feature_token_block == "ft_transformer" and tail_interaction_mode != "none":
            raise ValueError("feature_token_block='ft_transformer' cannot be combined with tail_interaction_mode")
        if point_interaction_head != "none" and feature_split_relation_mode == "hgt_lite":
            raise ValueError("point_interaction_head cannot be combined with feature_split_relation_mode='hgt_lite'")
        if point_interaction_head != "none" and feature_token_block == "ft_transformer":
            raise ValueError("point_interaction_head cannot be combined with feature_token_block='ft_transformer'")
        if graph_mode != "feature_split" and feature_pooling != "mean":
            raise ValueError("feature_pooling='attention' requires graph_mode='feature_split'")
        _validate_temporal_backbone(temporal_backbone, int(temporal_layers))
        if position_emb_dim < 0:
            raise ValueError("position_emb_dim must be >= 0")
        _validate_long_context(long_context_mode, int(long_context_window))
        if long_context_mode in {"last_k_message", "last_k_nodes"} and graph_mode != "feature_split":
            raise ValueError(f"long_context_mode='{long_context_mode}' requires graph_mode='feature_split'")
        if int(player_style_dim) < 0:
            raise ValueError("player_style_dim must be >= 0")
        _validate_player_style_injection(player_style_injection)
        if int(player_style_dim) > 0 and player_style_injection == "feature_node" and graph_mode != "feature_split":
            raise ValueError("player_style_injection='feature_node' requires graph_mode='feature_split'")
        _validate_player_id_config(
            int(player_id_feature_count),
            float(player_id_dropout),
            float(both_player_id_mask_prob),
        )
        self.hidden = int(hidden)
        self.num_layers = int(num_layers)
        self.prediction_layers = normalize_prediction_layers(prediction_layers, self.num_layers)
        self.embedding_noise_std = float(embedding_noise_std)
        self.feature_node_noise_std = float(feature_node_noise_std)
        self.feature_node_noise_min = int(feature_node_noise_min)
        self.feature_node_noise_max = int(feature_node_noise_max)
        self.feature_node_dropout_rate = float(feature_node_dropout_rate)
        self.feature_node_dropout_max_ratio = float(feature_node_dropout_max_ratio)
        self.feature_node_dropout_min_prefix_len = int(feature_node_dropout_min_prefix_len)
        self.graph_mode = graph_mode
        self.feature_pooling = feature_pooling
        self.feature_split_relation_mode = feature_split_relation_mode
        self.feature_token_block = feature_token_block
        self.feature_token_heads = int(feature_token_heads)
        self.feature_token_ff_mult = float(feature_token_ff_mult)
        self.temporal_backbone = temporal_backbone
        self.temporal_layers = int(temporal_layers)
        self.position_emb_dim = int(position_emb_dim)
        self.long_context_mode = long_context_mode
        self.long_context_window = int(long_context_window)
        n_features = len(num_tokens_per_feature)
        self.player_id_feature_count = int(player_id_feature_count)
        if self.player_id_feature_count > n_features:
            raise ValueError("player_id_feature_count cannot exceed feature count")
        self.player_id_dropout = float(player_id_dropout)
        self.both_player_id_mask_prob = float(both_player_id_mask_prob)
        self.player_style_dim = int(player_style_dim)
        self.player_style_injection = player_style_injection
        self.base_feature_count = n_features - self.player_id_feature_count
        if self.base_feature_count < 1:
            raise ValueError("at least one non-player feature is required")
        _validate_point_structured_input(
            self.point_structured_input,
            self.target_head,
            self.graph_mode,
            self.base_feature_count,
        )
        self.tail_interaction_mode = tail_interaction_mode
        self.tail_interaction_specs = _build_tail_interaction_specs(
            self.tail_interaction_mode,
            num_tokens_per_feature,
            self.base_feature_count,
        )
        self.tail_interaction_node_count = len(self.tail_interaction_specs)
        point_structured_input_cardinalities = _build_point_structured_input_cardinalities(
            num_tokens_per_feature,
        ) if self.point_structured_input else ()
        self.point_structured_input_node_count = len(point_structured_input_cardinalities)
        base_tokens = num_tokens_per_feature[:self.base_feature_count]
        player_tokens = num_tokens_per_feature[self.base_feature_count:]
        self.embs = nn.ModuleList([
            nn.Embedding(int(n) + 1, emb_dim, padding_idx=0)
            for n in base_tokens
        ])
        self.player_id_embeddings = nn.ModuleList([
            nn.Embedding(int(n) + 1, emb_dim, padding_idx=0)
            for n in player_tokens
        ])
        self.player_context_projection = nn.Sequential(
            nn.Linear(max(self.player_id_feature_count, 1) * emb_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        ) if self.player_id_feature_count > 0 else None
        style_rng_state = torch.get_rng_state() if self.player_style_dim > 0 else None
        style_projection_dropout: nn.Module = nn.Identity() if player_style_injection == "residual" else nn.Dropout(dropout)
        self.player_style_projection = nn.Sequential(
            nn.LayerNorm(self.player_style_dim),
            nn.Linear(self.player_style_dim, hidden),
            nn.SiLU(),
            style_projection_dropout,
        ) if self.player_style_dim > 0 else None
        self.player_style_residual = nn.Linear(hidden, hidden, bias=False) if (
            self.player_style_dim > 0 and self.player_style_injection == "residual"
        ) else None
        self.player_style_residual_gate = nn.Parameter(torch.zeros(())) if self.player_style_residual is not None else None
        if style_rng_state is not None:
            torch.set_rng_state(style_rng_state)
        self.tail_interaction_embeddings = nn.ModuleList([
            nn.Embedding(_tail_interaction_cardinality(spec), emb_dim, padding_idx=0)
            for spec in self.tail_interaction_specs
        ])
        self.structured_input_embeddings = nn.ModuleList([
            nn.Embedding(cardinality, emb_dim, padding_idx=0)
            for cardinality in point_structured_input_cardinalities
        ])
        node_count = (
            self.base_feature_count
            + (1 if self.player_id_feature_count > 0 else 0)
            + self.point_structured_input_node_count
            + self.tail_interaction_node_count
        )
        self.feature_type_embedding = nn.Embedding(node_count, emb_dim)
        self.feature_node_projection = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.input_projection = nn.Sequential(
            nn.Linear(self.base_feature_count * emb_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.graph_layers = nn.ModuleList([
            self._build_graph_layer(hidden, dropout)
            for _ in range(self.num_layers)
        ])
        self.temporal_sequence_layers = nn.ModuleList([
            _build_temporal_sequence_layer(self.temporal_backbone, hidden, self.temporal_layers, dropout)
            for _ in range(self.num_layers)
        ]) if self.temporal_backbone != "none" else nn.ModuleList()
        self.feature_attention_pool = _FeatureAttentionPool(hidden, dropout) if self.feature_pooling == "attention" else None
        self.position_embedding = nn.Embedding(64, self.position_emb_dim) if self.position_emb_dim > 0 else None
        self.position_projection = nn.Linear(self.position_emb_dim, hidden) if self.position_emb_dim > 0 else None
        self.phase_embedding = nn.Embedding(4, phase_emb_dim)
        self.phase_projection = nn.Linear(phase_emb_dim, hidden)
        self.phase_gate = nn.Linear(hidden + phase_emb_dim, hidden)
        self.long_context_projection = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        ) if self.long_context_mode == "prefix_mean" else None
        if self.point_head_mode == "structured":
            self.prediction_heads = nn.ModuleList([
                _SingleHeadLayerStructuredPointHead(hidden, gate_hidden_dim, dropout)
                for _ in self.prediction_layers
            ])
        elif self.point_interaction_head != "none":
            self.prediction_heads = nn.ModuleList([
                _PointInteractionPredictionHead(
                    hidden,
                    n_classes,
                    gate_hidden_dim,
                    dropout,
                    self.point_interaction_head,
                )
                for _ in self.prediction_layers
            ])
        else:
            self.prediction_heads = nn.ModuleList([
                _SingleHeadLayerPredictionHead(hidden, n_classes, gate_hidden_dim, dropout)
                for _ in self.prediction_layers
            ])
        self.point_spatial_aux_heads = nn.ModuleList([
            _PointSpatialAuxiliaryHead(hidden, dropout)
            for _ in self.prediction_layers
        ]) if self.point_spatial_aux and self.point_head_mode == "flat" else None
        gate_input_dim = gate_hidden_dim * len(self.prediction_layers) + phase_emb_dim + 3
        self.action_gate = self._task_gate(gate_input_dim, gate_hidden_dim, len(self.prediction_layers))

    def _build_graph_layer(self, hidden: int, dropout: float) -> nn.Module:
        if self.graph_mode != "feature_split":
            return _CausalGraphLayer(hidden, dropout)
        if self.feature_token_block == "ft_transformer":
            return _FeatureTokenTransformerLayer(
                hidden,
                dropout,
                self.feature_token_heads,
                self.feature_token_ff_mult,
            )
        if self.feature_split_relation_mode == "hgt_lite":
            history_window = self.long_context_window if self.long_context_mode == "last_k_message" else 1
            player_context_node_index = self.base_feature_count if self.player_id_feature_count > 0 else None
            return _FeatureSplitHGTLiteGraphLayer(
                hidden,
                dropout,
                history_window,
                player_context_node_index,
            )
        return _FeatureSplitGraphLayer(
            hidden,
            dropout,
            self.long_context_window if self.long_context_mode == "last_k_message" else 0,
            self.long_context_window if self.long_context_mode == "last_k_nodes" else 0,
        )

    def _task_gate(self, input_dim: int, hidden_dim: int, n_layers: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_layers),
        )

    def _split_base_and_player_inputs(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.player_id_feature_count == 0:
            return X, None
        base = X[:, :, :self.base_feature_count]
        player_ids = X[:, :, self.base_feature_count:].clone()
        if self.training:
            if self.player_id_dropout > 0:
                keep = torch.rand(player_ids.shape, device=player_ids.device) >= self.player_id_dropout
                player_ids = player_ids * keep.to(dtype=player_ids.dtype)
            if self.both_player_id_mask_prob > 0:
                keep_sample = torch.rand((X.size(0), 1, 1), device=X.device) >= self.both_player_id_mask_prob
                player_ids = player_ids * keep_sample.to(dtype=player_ids.dtype)
        return base, player_ids

    def _embed_player_context(self, player_ids: torch.Tensor | None) -> torch.Tensor | None:
        if player_ids is None or self.player_context_projection is None:
            return None
        embedded = torch.cat([emb(player_ids[:, :, i]) for i, emb in enumerate(self.player_id_embeddings)], dim=-1)
        return self.player_context_projection(embedded)

    def _project_player_style(self, player_style_features: torch.Tensor | None, batch_size: int, device: torch.device) -> torch.Tensor | None:
        if self.player_style_projection is None:
            return None
        if player_style_features is None:
            raise ValueError("player_style_features are required when player_style_dim > 0")
        style = player_style_features.to(device=device, dtype=torch.float32)
        if tuple(style.shape) != (batch_size, self.player_style_dim):
            raise ValueError(
                f"player_style_features must have shape {(batch_size, self.player_style_dim)}, "
                f"got {tuple(style.shape)}"
            )
        return self.player_style_projection(style)

    def _embed(self, X: torch.Tensor) -> torch.Tensor:
        base, _ = self._split_base_and_player_inputs(X)
        embedded = torch.cat([emb(base[:, :, i]) for i, emb in enumerate(self.embs)], dim=-1)
        if self.training and self.embedding_noise_std > 0:
            embedded = embedded + torch.randn_like(embedded) * self.embedding_noise_std
        return embedded

    def _embed_feature_nodes(self, X: torch.Tensor) -> torch.Tensor:
        base, player_ids = self._split_base_and_player_inputs(X)
        embedded = torch.stack([emb(base[:, :, i]) for i, emb in enumerate(self.embs)], dim=2)
        if self.training and self.embedding_noise_std > 0:
            embedded = embedded + torch.randn_like(embedded) * self.embedding_noise_std
        feature_ids = torch.arange(self.base_feature_count, device=X.device)
        feature_types = self.feature_type_embedding(feature_ids).view(1, 1, self.base_feature_count, -1)
        feature_types = feature_types.expand(X.size(0), X.size(1), -1, -1)
        nodes = self.feature_node_projection(torch.cat([embedded, feature_types], dim=-1))
        player_context = self._embed_player_context(player_ids)
        if player_context is not None:
            nodes = torch.cat([nodes, player_context.unsqueeze(2)], dim=2)
        structured_nodes = self._embed_point_structured_input_nodes(base)
        if structured_nodes is not None:
            nodes = torch.cat([nodes, structured_nodes], dim=2)
        tail_nodes = self._embed_tail_interaction_nodes(base)
        if tail_nodes is None:
            return nodes
        return torch.cat([nodes, tail_nodes], dim=2)

    def _embed_point_structured_input_nodes(self, base: torch.Tensor) -> torch.Tensor | None:
        if self.point_structured_input_node_count == 0:
            return None
        codes = self._point_structured_input_codes(base)
        embedded = torch.stack([
            embedding(code)
            for embedding, code in zip(self.structured_input_embeddings, codes, strict=True)
        ], dim=2)
        first_structured_type = self.base_feature_count + (1 if self.player_id_feature_count > 0 else 0)
        feature_ids = torch.arange(
            first_structured_type,
            first_structured_type + self.point_structured_input_node_count,
            device=base.device,
        )
        feature_types = self.feature_type_embedding(feature_ids).view(1, 1, self.point_structured_input_node_count, -1)
        feature_types = feature_types.expand(base.size(0), base.size(1), -1, -1)
        return self.feature_node_projection(torch.cat([embedded, feature_types], dim=-1))

    def _point_structured_input_codes(self, base: torch.Tensor) -> tuple[torch.Tensor, ...]:
        point_tokens = base[:, :, _TAIL_FEATURE_INDEX["pointId"]]
        hand_tokens = base[:, :, _TAIL_FEATURE_INDEX["handId"]]
        strength_tokens = base[:, :, _TAIL_FEATURE_INDEX["strengthId"]]
        spin_tokens = base[:, :, _TAIL_FEATURE_INDEX["spinId"]]
        action_tokens = base[:, :, _TAIL_FEATURE_INDEX["actionId"]]
        position_tokens = base[:, :, _TAIL_FEATURE_INDEX["positionId"]]
        point_none_tokens = _point_none_input_tokens(point_tokens)
        point_depth_tokens = _point_depth_input_tokens(point_tokens)
        point_side_tokens = _point_side_input_tokens(point_tokens)
        hand_embedding = cast(nn.Embedding, self.embs[_TAIL_FEATURE_INDEX["handId"]])
        strength_embedding = cast(nn.Embedding, self.embs[_TAIL_FEATURE_INDEX["strengthId"]])
        hand_width = int(hand_embedding.num_embeddings)
        strength_width = int(strength_embedding.num_embeddings)
        return (
            point_none_tokens,
            point_depth_tokens,
            point_side_tokens,
            _pair_interaction_code(point_tokens, hand_tokens, hand_width),
            _pair_interaction_code(hand_tokens, point_depth_tokens, _POINT_DEPTH_TOKEN_WIDTH),
            _pair_interaction_code(hand_tokens, point_side_tokens, _POINT_SIDE_TOKEN_WIDTH),
            _pair_interaction_code(action_tokens, hand_tokens, hand_width),
            _pair_interaction_code(spin_tokens, strength_tokens, strength_width),
            _pair_interaction_code(position_tokens, hand_tokens, hand_width),
        )

    def _embed_tail_interaction_nodes(self, base: torch.Tensor) -> torch.Tensor | None:
        if self.tail_interaction_node_count == 0:
            return None
        codes = self._tail_interaction_codes(base)
        embedded = torch.stack([
            embedding(code)
            for embedding, code in zip(self.tail_interaction_embeddings, codes, strict=True)
        ], dim=2)
        first_tail_type = (
            self.base_feature_count
            + (1 if self.player_id_feature_count > 0 else 0)
            + self.point_structured_input_node_count
        )
        feature_ids = torch.arange(
            first_tail_type,
            first_tail_type + self.tail_interaction_node_count,
            device=base.device,
        )
        feature_types = self.feature_type_embedding(feature_ids).view(1, 1, self.tail_interaction_node_count, -1)
        feature_types = feature_types.expand(base.size(0), base.size(1), -1, -1)
        return self.feature_node_projection(torch.cat([embedded, feature_types], dim=-1))

    def _tail_interaction_codes(self, base: torch.Tensor) -> list[torch.Tensor]:
        previous_tokens: dict[int, torch.Tensor] = {}
        codes: list[torch.Tensor] = []
        for spec in self.tail_interaction_specs:
            values = [
                self._tail_component_tokens(base, feature_idx, use_previous, previous_tokens)
                for feature_idx, use_previous in spec.components
            ]
            code = values[0]
            valid = values[0] > 0
            for value, width in zip(values[1:], spec.token_widths[1:], strict=True):
                code = code * int(width) + value
                valid = valid & (value > 0)
            codes.append(torch.where(valid, code, torch.zeros_like(code)))
        return codes

    def _tail_component_tokens(
        self,
        base: torch.Tensor,
        feature_idx: int,
        use_previous: bool,
        previous_tokens: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        if not use_previous:
            return base[:, :, feature_idx]
        if feature_idx not in previous_tokens:
            previous = torch.zeros_like(base[:, :, feature_idx])
            previous[:, 1:] = base[:, :-1, feature_idx]
            previous_tokens[feature_idx] = previous
        return previous_tokens[feature_idx]

    def _append_player_style_node(
        self,
        nodes: torch.Tensor,
        player_style_context: torch.Tensor | None,
        position_signal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if player_style_context is None or self.player_style_injection != "feature_node":
            return nodes
        style_node = player_style_context[:, None, None, :].expand(-1, nodes.size(1), 1, -1)
        if position_signal is not None:
            style_node = style_node + position_signal.unsqueeze(2)
        return torch.cat([nodes, style_node], dim=2)

    def _apply_player_style_residual(
        self,
        graph_state: torch.Tensor,
        player_style_context: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if player_style_context is None or self.player_style_injection != "residual":
            return graph_state
        if self.player_style_residual is None or self.player_style_residual_gate is None:
            raise RuntimeError("player_style_residual is required for residual style injection")
        gate = PLAYER_STYLE_RESIDUAL_SCALE * torch.tanh(self.player_style_residual_gate)
        style_delta = self.player_style_residual(player_style_context) * gate
        if self.graph_mode == "feature_split":
            enriched = graph_state + style_delta[:, None, None, :]
            return enriched * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=enriched.dtype)
        enriched = graph_state + style_delta[:, None, :]
        return enriched * mask.unsqueeze(-1).to(dtype=enriched.dtype)

    def _apply_feature_node_noise(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return nodes
        return _apply_random_feature_node_noise(
            nodes,
            mask,
            self.feature_node_noise_std,
            self.feature_node_noise_min,
            self.feature_node_noise_max,
        )

    def _apply_feature_node_dropout(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return nodes
        return _apply_random_feature_node_dropout(
            nodes,
            mask,
            self.feature_node_dropout_rate,
            self.feature_node_dropout_max_ratio,
            self.feature_node_dropout_min_prefix_len,
        )

    def _pool_feature_nodes(self, nodes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return _pool_feature_nodes(nodes, mask, self.feature_pooling, self.feature_attention_pool)

    def _mask_from_lengths(self, lengths: torch.Tensor, seq_len: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        return positions < lengths.to(device=device).unsqueeze(1)

    def _position_signal(self, seq_len: int, device: torch.device) -> torch.Tensor | None:
        if self.position_embedding is None or self.position_projection is None:
            return None
        positions = torch.arange(seq_len, device=device).clamp(max=self.position_embedding.num_embeddings - 1)
        return self.position_projection(self.position_embedding(positions)).unsqueeze(0)

    def _length_features(self, lengths: torch.Tensor, seq_len: int, device: torch.device) -> torch.Tensor:
        values = lengths.to(device=device, dtype=torch.float32).unsqueeze(1)
        return torch.cat([
            (values / float(max(seq_len, 1))).clamp(max=1.0),
            (values == 1).float(),
            (values == 2).float(),
        ], dim=1)

    def _causal_prefix_mean(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).to(dtype=sequence.dtype)
        cumulative = (sequence * valid).cumsum(dim=1)
        counts = valid.cumsum(dim=1).clamp_min(1.0)
        return cumulative / counts

    def _apply_long_context(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.long_context_projection is None:
            return sequence * mask.unsqueeze(-1).to(dtype=sequence.dtype)
        context = self._causal_prefix_mean(sequence, mask)
        context_delta = self.long_context_projection(context)
        enriched = sequence + context_delta
        return enriched * mask.unsqueeze(-1).to(dtype=enriched.dtype)

    def _condition_with_phase(self, sequence: torch.Tensor, phase_emb: torch.Tensor) -> torch.Tensor:
        phase_delta = torch.tanh(self.phase_projection(phase_emb)).unsqueeze(1)
        expanded_phase = phase_emb.unsqueeze(1).expand(-1, sequence.size(1), -1)
        gate = torch.sigmoid(self.phase_gate(torch.cat([sequence, expanded_phase], dim=-1)))
        return sequence + gate * phase_delta

    def _apply_temporal_backbone(self, sequence: torch.Tensor, mask: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self.temporal_backbone == "none":
            return sequence * mask.unsqueeze(-1).to(dtype=sequence.dtype)
        sequence, _ = self.temporal_sequence_layers[layer_idx - 1](sequence)
        return sequence * mask.unsqueeze(-1).to(dtype=sequence.dtype)

    def forward_with_diagnostics(
        self,
        X: torch.Tensor,
        lengths: torch.Tensor,
        phase_bucket_ids: torch.Tensor | None = None,
        player_style_features: torch.Tensor | None = None,
    ) -> SingleHeadTemporalGraphNetOutput:
        _, seq_len, _ = X.shape
        device = X.device
        player_style_context = self._project_player_style(player_style_features, X.size(0), device)
        lengths = lengths.to(device=device, dtype=torch.long)
        mask = self._mask_from_lengths(lengths, seq_len, device)
        if phase_bucket_ids is None:
            phase_bucket_ids = phase_bucket_ids_from_lengths(lengths).to(device)
        else:
            phase_bucket_ids = phase_bucket_ids.to(device=device, dtype=torch.long)
        phase_emb = self.phase_embedding(phase_bucket_ids)

        if self.graph_mode == "feature_split":
            graph_state = self._embed_feature_nodes(X)
            graph_state = graph_state * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=torch.float32)
            position_signal = self._position_signal(seq_len, device)
            if position_signal is not None:
                graph_state = graph_state + position_signal.unsqueeze(2)
            if player_style_context is not None and self.player_style_injection == "broadcast":
                graph_state = graph_state + player_style_context.unsqueeze(1).unsqueeze(2)
            graph_state = self._apply_feature_node_noise(graph_state, mask)
            graph_state = self._apply_feature_node_dropout(graph_state, mask)
            graph_state = self._append_player_style_node(graph_state, player_style_context, position_signal)
            graph_state = self._apply_player_style_residual(graph_state, player_style_context, mask)
        else:
            base, player_ids = self._split_base_and_player_inputs(X)
            embedded = torch.cat([emb(base[:, :, i]) for i, emb in enumerate(self.embs)], dim=-1)
            if self.training and self.embedding_noise_std > 0:
                embedded = embedded + torch.randn_like(embedded) * self.embedding_noise_std
            graph_state = self.input_projection(embedded)
            player_context = self._embed_player_context(player_ids)
            if player_context is not None:
                graph_state = graph_state + player_context
            if player_style_context is not None and self.player_style_injection == "broadcast":
                graph_state = graph_state + player_style_context.unsqueeze(1)
            graph_state = graph_state * mask.unsqueeze(-1).to(dtype=torch.float32)
            position_signal = self._position_signal(seq_len, device)
            if position_signal is not None:
                graph_state = graph_state + position_signal
            graph_state = self._apply_player_style_residual(graph_state, player_style_context, mask)

        logits_by_layer: list[torch.Tensor] = []
        features_by_layer: list[torch.Tensor] = []
        gate_embeddings: list[torch.Tensor] = []
        none_logits_by_layer: list[torch.Tensor] = []
        depth_logits_by_layer: list[torch.Tensor] = []
        side_logits_by_layer: list[torch.Tensor] = []
        prediction_index_by_layer = {layer: index for index, layer in enumerate(self.prediction_layers)}
        for layer_idx, graph_layer in enumerate(self.graph_layers, start=1):
            graph_state = graph_layer(graph_state, mask)
            sequence = self._pool_feature_nodes(graph_state, mask) if self.graph_mode == "feature_split" else graph_state
            sequence = self._apply_temporal_backbone(sequence, mask, layer_idx)
            if layer_idx not in prediction_index_by_layer:
                continue
            prediction_index = prediction_index_by_layer[layer_idx]
            enriched_sequence = self._apply_long_context(sequence, mask)
            conditioned = self._condition_with_phase(enriched_sequence, phase_emb)
            conditioned = conditioned * mask.unsqueeze(-1).to(dtype=conditioned.dtype)
            if self.point_head_mode == "structured":
                logits, gate_embedding, none_logits, depth_logits, side_logits = self.prediction_heads[prediction_index](conditioned, mask)
                none_logits_by_layer.append(none_logits)
                depth_logits_by_layer.append(depth_logits)
                side_logits_by_layer.append(side_logits)
            else:
                logits, gate_embedding = self.prediction_heads[prediction_index](conditioned, mask)
            logits_by_layer.append(logits)
            features_by_layer.append(conditioned)
            gate_embeddings.append(gate_embedding)
            if self.point_spatial_aux_heads is not None:
                none_logits, depth_logits, side_logits = self.point_spatial_aux_heads[prediction_index](conditioned)
                none_logits_by_layer.append(none_logits)
                depth_logits_by_layer.append(depth_logits)
                side_logits_by_layer.append(side_logits)

        layer_logits = torch.stack(logits_by_layer, dim=1)
        layer_features = torch.stack(features_by_layer, dim=1)
        gate_context = torch.cat([
            *gate_embeddings,
            phase_emb,
            self._length_features(lengths, seq_len, device),
        ], dim=1)
        gate = torch.softmax(self.action_gate(gate_context), dim=1)
        logits = (layer_logits * gate.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        layer_point_none_logits = None
        layer_point_depth_logits = None
        layer_point_side_logits = None
        point_none_logits = None
        point_depth_logits = None
        point_side_logits = None
        if none_logits_by_layer:
            layer_point_none_logits = torch.stack(none_logits_by_layer, dim=1)
            layer_point_depth_logits = torch.stack(depth_logits_by_layer, dim=1)
            layer_point_side_logits = torch.stack(side_logits_by_layer, dim=1)
            gate_shape = gate.unsqueeze(-1).unsqueeze(-1)
            point_none_logits = (layer_point_none_logits * gate_shape).sum(dim=1)
            point_depth_logits = (layer_point_depth_logits * gate_shape).sum(dim=1)
            point_side_logits = (layer_point_side_logits * gate_shape).sum(dim=1)
        return SingleHeadTemporalGraphNetOutput(
            logits=logits,
            layer_logits=layer_logits,
            layer_features=layer_features,
            gate=gate,
            target_head=self.target_head,
            prediction_layers=self.prediction_layers,
            point_none_logits=point_none_logits,
            point_depth_logits=point_depth_logits,
            point_side_logits=point_side_logits,
            layer_point_none_logits=layer_point_none_logits,
            layer_point_depth_logits=layer_point_depth_logits,
            layer_point_side_logits=layer_point_side_logits,
        )

    def forward(
        self,
        X: torch.Tensor,
        lengths: torch.Tensor,
        player_style_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_diagnostics(
            X,
            lengths,
            player_style_features=player_style_features,
        ).logits
