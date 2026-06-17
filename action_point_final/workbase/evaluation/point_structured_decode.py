"""Structured POINT spatial decoding utilities."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from workbase.data.constants import (
    IGNORE_INDEX,
    POINT_SPATIAL_DEPTH_TARGETS,
    POINT_SPATIAL_NONE_TARGETS,
    POINT_SPATIAL_SIDE_TARGETS,
)


def _point_classes_tensor(point_classes: Sequence[int], device: torch.device) -> torch.Tensor:
    values = torch.tensor([int(value) for value in point_classes], device=device, dtype=torch.long)
    if values.numel() == 0:
        raise ValueError("point_classes must not be empty")
    if bool(((values < 0) | (values >= len(POINT_SPATIAL_NONE_TARGETS))).any().item()):
        raise ValueError("point_classes must contain raw pointId labels in 0..9")
    return values


def _class_targets(point_classes: torch.Tensor, targets: Sequence[int]) -> torch.Tensor:
    lookup = torch.tensor([int(value) for value in targets], device=point_classes.device, dtype=torch.long)
    return lookup[point_classes]


def _class_broadcast(values: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    return values.view(*([1] * (scores.ndim - 1)), values.numel()).to(dtype=scores.dtype)


def _require_aux_logits(name: str, logits: torch.Tensor | None) -> torch.Tensor:
    if logits is None:
        raise ValueError(f"{name} are required when the corresponding structured decode weight is positive")
    return logits


def structured_point_scores(
    point_logits: torch.Tensor,
    point_classes: Sequence[int],
    *,
    none_logits: torch.Tensor | None = None,
    depth_logits: torch.Tensor | None = None,
    side_logits: torch.Tensor | None = None,
    none_weight: float = 0.0,
    depth_weight: float = 0.0,
    side_weight: float = 0.0,
) -> torch.Tensor:
    """Combine raw pointId logits with spatial factor logits.

    The returned tensor has the same shape as ``point_logits`` and can be used
    as class scores for argmax or cross-entropy. Spatial additions are aligned
    by raw pointId class labels, not by class index position.
    """
    if point_logits.ndim < 1:
        raise ValueError("point_logits must include a class dimension")
    point_class_values = _point_classes_tensor(point_classes, point_logits.device)
    if point_logits.size(-1) != point_class_values.numel():
        raise ValueError("point_logits last dimension must match point_classes length")

    scores = torch.log_softmax(point_logits, dim=-1)
    none_targets = _class_targets(point_class_values, POINT_SPATIAL_NONE_TARGETS)
    depth_targets = _class_targets(point_class_values, POINT_SPATIAL_DEPTH_TARGETS)
    side_targets = _class_targets(point_class_values, POINT_SPATIAL_SIDE_TARGETS)

    if none_weight > 0.0:
        aux_log_probs = torch.log_softmax(_require_aux_logits("none_logits", none_logits), dim=-1)
        scores = scores + float(none_weight) * aux_log_probs.index_select(-1, none_targets)

    if depth_weight > 0.0:
        aux_log_probs = torch.log_softmax(_require_aux_logits("depth_logits", depth_logits), dim=-1)
        valid = depth_targets != IGNORE_INDEX
        class_scores = aux_log_probs.index_select(-1, depth_targets.clamp_min(0))
        scores = scores + float(depth_weight) * class_scores * _class_broadcast(valid, scores)

    if side_weight > 0.0:
        aux_log_probs = torch.log_softmax(_require_aux_logits("side_logits", side_logits), dim=-1)
        valid = side_targets != IGNORE_INDEX
        class_scores = aux_log_probs.index_select(-1, side_targets.clamp_min(0))
        scores = scores + float(side_weight) * class_scores * _class_broadcast(valid, scores)

    return scores
