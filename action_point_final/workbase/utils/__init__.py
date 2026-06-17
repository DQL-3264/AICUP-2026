"""Utility helpers shared across training, inference, and evaluation."""

from collections.abc import Iterable, Mapping

import numpy as np

PHASE_BUCKETS = ("1", "2", "3-5", "6+")
_PHASE_ALIASES = {
    "1": ("1",),
    "2": ("2",),
    "3-5": ("3-5",),
    "3_5": ("3-5",),
    "3to5": ("3-5",),
    "6+": ("6+",),
    ">=6": ("6+",),
    "ge6": ("6+",),
    "3+": ("3-5", "6+"),
    ">=3": ("3-5", "6+"),
    "ge3": ("3-5", "6+"),
}


def phase_bucket_from_length(length: int) -> str:
    value = int(length)
    if value <= 0:
        raise ValueError("phase length must be positive")
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    if value <= 5:
        return "3-5"
    return "6+"


def parse_phase_weights(value: str) -> dict[str, float]:
    if not value:
        return {}
    weights: dict[str, float] = {}
    for item in value.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"phase tree weight must use phase=weight format: {item!r}")
        label, raw_weight = item.split("=", 1)
        keys = _PHASE_ALIASES.get(label.strip().lower())
        if keys is None:
            raise ValueError(f"unknown phase tree weight key: {label!r}")
        weight = float(raw_weight.strip())
        if weight < 0.0 or weight > 1.0:
            raise ValueError(f"phase tree weight must be between 0 and 1: {item!r}")
        for key in keys:
            weights[key] = weight
    return weights


def phase_weight_vector(lengths: Iterable[int], default_weight: float, phase_weights: Mapping[str, float]) -> np.ndarray:
    length_list = list(lengths)
    weights = np.full(len(length_list), float(default_weight), dtype=np.float64)
    for index, length in enumerate(length_list):
        key = phase_bucket_from_length(int(length))
        if key in phase_weights:
            weights[index] = float(phase_weights[key])
    return weights

__all__ = [
    "PHASE_BUCKETS",
    "parse_phase_weights",
    "phase_bucket_from_length",
    "phase_weight_vector",
]
