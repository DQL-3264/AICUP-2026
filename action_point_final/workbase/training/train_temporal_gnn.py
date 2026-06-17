"""Train final single-head temporal GNN candidates."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np

from workbase.data.constants import (
    IGNORE_INDEX,
    POINT_SPATIAL_DEPTH_TARGETS,
    POINT_SPATIAL_NONE_TARGETS,
    POINT_SPATIAL_SIDE_TARGETS,
)
from workbase.data.loader import get_dataloaders
from workbase.evaluation.point_structured_decode import structured_point_scores
from workbase.evaluation.prediction_cache import (
    DEFAULT_CACHE_ROOT,
    PredictionCachePaths,
    cache_paths,
    validate_cache_metadata,
)

torch = import_module("torch")
nn = import_module("torch.nn")
F = import_module("torch.nn.functional")
_temporal_gnn_module: Any = import_module("workbase.models.temporal_gnn")
SingleHeadTemporalGraphNet: Any = getattr(_temporal_gnn_module, "SingleHeadTemporalGraphNet")
normalize_prediction_layers: Any = getattr(_temporal_gnn_module, "normalize_prediction_layers")


def parse_prediction_layers(raw_layers: str | list[int] | tuple[int, ...], num_layers: int) -> tuple[int, ...]:
    if isinstance(raw_layers, str):
        layers = tuple(int(item.strip()) for item in raw_layers.split(",") if item.strip())
    else:
        layers = tuple(int(item) for item in raw_layers)
    return normalize_prediction_layers(layers, num_layers)


def auxiliary_weight_for_epoch(args: argparse.Namespace, epoch: int, total_epochs: int) -> float:
    if total_epochs <= 1:
        return float(args.aux_loss_end)
    progress = (epoch - 1) / max(total_epochs - 1, 1)
    start = float(args.aux_loss_start)
    end = float(args.aux_loss_end)
    return round(start + (end - start) * progress, 12)


def learning_rate_for_epoch(args: argparse.Namespace, epoch: int, total_epochs: int) -> float:
    if args.lr_schedule == "constant" or total_epochs <= 1:
        return float(args.lr)
    progress = (epoch - 1) / max(total_epochs - 1, 1)
    low_factor = float(args.lr_low_factor)
    if progress <= 0.5:
        factor = low_factor + (1.0 - low_factor) * (progress / 0.5)
    else:
        factor = low_factor + (1.0 - low_factor) * ((1.0 - progress) / 0.5)
    return round(float(args.lr) * factor, 12)


def set_optimizer_lr(optimizer: Any, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def point_spatial_aux_enabled(args: argparse.Namespace) -> bool:
    return any(
        float(getattr(args, name, 0.0)) > 0.0
        for name in (
            "point_spatial_none_loss_weight",
            "point_spatial_depth_loss_weight",
            "point_spatial_side_loss_weight",
        )
    )


def point_structured_decode_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "point_structured_decode", False))


def point_structured_loss_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "point_structured_loss", False))


def point_class3_auxiliary_loss_enabled(args: argparse.Namespace) -> bool:
    return float(getattr(args, "point_class3_aux_weight", 0.0)) > 0.0


def point_spatial_targets(point_targets: Any) -> tuple[Any, Any, Any]:
    device = point_targets.device
    valid = point_targets != IGNORE_INDEX
    lookup_index = point_targets.clamp(min=0)
    none_lookup = torch.tensor(POINT_SPATIAL_NONE_TARGETS, device=device, dtype=torch.long)
    depth_lookup = torch.tensor(POINT_SPATIAL_DEPTH_TARGETS, device=device, dtype=torch.long)
    side_lookup = torch.tensor(POINT_SPATIAL_SIDE_TARGETS, device=device, dtype=torch.long)
    none_targets = none_lookup[lookup_index]
    depth_targets = depth_lookup[lookup_index]
    side_targets = side_lookup[lookup_index]
    ignore = torch.full_like(point_targets, IGNORE_INDEX)
    return (
        torch.where(valid, none_targets, ignore),
        torch.where(valid, depth_targets, ignore),
        torch.where(valid, side_targets, ignore),
    )


def model_config(args: argparse.Namespace) -> dict[str, object]:
    prediction_layers = parse_prediction_layers(args.prediction_layers, args.num_layers)
    return {
        "model_variant": str(args.model_variant),
        "target_head": str(args.target_head),
        "emb_dim": int(args.emb_dim),
        "hidden_dim": int(args.hidden_dim),
        "phase_emb_dim": int(args.phase_emb_dim),
        "num_layers": int(args.num_layers),
        "rnn_type": str(args.rnn_type),
        "prediction_layers": list(prediction_layers),
        "dropout": float(args.dropout),
        "gate_hidden_dim": int(args.gate_hidden_dim),
        "embedding_noise_std": float(args.embedding_noise_std),
        "feature_node_noise_std": float(args.feature_node_noise_std),
        "feature_node_noise_min": int(args.feature_node_noise_min),
        "feature_node_noise_max": int(args.feature_node_noise_max),
        "feature_node_dropout_rate": float(args.feature_node_dropout_rate),
        "feature_node_dropout_max_ratio": float(args.feature_node_dropout_max_ratio),
        "feature_node_dropout_min_prefix_len": int(args.feature_node_dropout_min_prefix_len),
        "position_emb_dim": int(args.position_emb_dim),
        "long_context_mode": str(args.long_context_mode),
        "long_context_window": int(args.long_context_window),
        "graph_mode": str(args.graph_mode),
        "feature_pooling": str(args.feature_pooling),
        "feature_split_relation_mode": str(args.feature_split_relation_mode),
        "feature_token_block": str(args.feature_token_block),
        "feature_token_heads": int(args.feature_token_heads),
        "feature_token_ff_mult": float(args.feature_token_ff_mult),
        "temporal_backbone": str(args.temporal_backbone),
        "temporal_layers": int(args.temporal_layers),
        "include_player_id_features": bool(args.include_player_id_features),
        "include_player_style_features": bool(args.include_player_style_features),
        "player_style_features_csv": str(args.player_style_features_csv) if args.player_style_features_csv else None,
        "player_style_dim": int(getattr(args, "player_style_dim", 0)),
        "player_style_injection": str(args.player_style_injection),
        "player_style_freeze_epochs": int(args.player_style_freeze_epochs),
        "player_id_dropout": float(args.player_id_dropout),
        "both_player_id_mask_prob": float(args.both_player_id_mask_prob),
        "tail_interaction_mode": str(args.tail_interaction_mode),
        "point_spatial_aux": point_spatial_aux_enabled(args),
        "point_structured_input": bool(args.point_structured_input),
        "point_head_mode": str(args.point_head_mode),
        "point_interaction_head": str(args.point_interaction_head),
    }


def validate_training_args(args: argparse.Namespace) -> None:
    if args.class_weight_exponent < 0:
        raise ValueError("class_weight_exponent must be nonnegative")
    if float(args.action_focal_gamma) < 0.0:
        raise ValueError("action_focal_gamma must be nonnegative")
    if float(args.point_focal_gamma) < 0.0:
        raise ValueError("point_focal_gamma must be nonnegative")
    if int(args.long_context_window) < 1:
        raise ValueError("long_context_window must be >= 1")
    if float(args.point_class_balanced_beta) < 0.0 or float(args.point_class_balanced_beta) >= 1.0:
        raise ValueError("point_class_balanced_beta must be in [0, 1)")
    if float(args.point_class3_aux_weight) < 0.0:
        raise ValueError("point_class3_aux_weight must be nonnegative")
    if float(args.point_class3_aux_pos_weight) < 0.0:
        raise ValueError("point_class3_aux_pos_weight must be nonnegative")
    if point_class3_auxiliary_loss_enabled(args) and args.target_head != "point":
        raise ValueError("point_class3_aux_weight requires --target-head point")
    for name in (
        "point_spatial_none_loss_weight",
        "point_spatial_depth_loss_weight",
        "point_spatial_side_loss_weight",
    ):
        if float(getattr(args, name, 0.0)) < 0.0:
            raise ValueError(f"{name} must be nonnegative")
    for name in (
        "point_structured_none_weight",
        "point_structured_depth_weight",
        "point_structured_side_weight",
    ):
        if float(getattr(args, name, 0.0)) < 0.0:
            raise ValueError(f"{name} must be nonnegative")
    if args.model_variant == "single_head_temporal_gnn" and args.target_head not in {"action", "point"}:
        raise ValueError("single_head_temporal_gnn requires --target-head action or point")
    if point_spatial_aux_enabled(args) and (
        args.model_variant != "single_head_temporal_gnn" or args.target_head != "point"
    ):
        raise ValueError("point spatial auxiliary loss requires single_head_temporal_gnn with --target-head point")
    if point_structured_loss_enabled(args) and not point_structured_decode_enabled(args):
        raise ValueError("point structured loss requires --point-structured-decode")
    if point_structured_decode_enabled(args):
        if args.model_variant != "single_head_temporal_gnn" or args.target_head != "point":
            raise ValueError("point structured decode requires single_head_temporal_gnn with --target-head point")
        if args.point_head_mode == "structured":
            raise ValueError("point structured decode is only valid with --point-head-mode flat")
        if not point_spatial_aux_enabled(args):
            raise ValueError("point structured decode requires point spatial auxiliary heads")
    if args.point_structured_input:
        if args.model_variant != "single_head_temporal_gnn" or args.target_head != "point":
            raise ValueError("point structured input requires single_head_temporal_gnn with --target-head point")
        if args.graph_mode != "feature_split":
            raise ValueError("point structured input requires --graph-mode feature_split")
    if args.point_head_mode == "structured":
        if args.model_variant != "single_head_temporal_gnn" or args.target_head != "point":
            raise ValueError("point structured head requires single_head_temporal_gnn with --target-head point")
    if args.point_interaction_head != "none":
        if args.model_variant != "single_head_temporal_gnn" or args.target_head != "point":
            raise ValueError("point_interaction_head requires single_head_temporal_gnn with --target-head point")
        if args.point_head_mode != "flat":
            raise ValueError("point_interaction_head requires --point-head-mode flat")
        if args.feature_split_relation_mode == "hgt_lite":
            raise ValueError("point_interaction_head cannot be combined with feature_split_relation_mode='hgt_lite'")
        if args.feature_token_block == "ft_transformer":
            raise ValueError("point_interaction_head cannot be combined with feature_token_block='ft_transformer'")
    if (
        args.model_variant == "single_head_temporal_gnn"
        and args.include_player_style_features
        and args.player_style_injection == "feature_node"
        and args.graph_mode != "feature_split"
    ):
        raise ValueError("player_style_injection='feature_node' requires --graph-mode feature_split")
    if args.player_id_dropout < 0 or args.player_id_dropout > 1:
        raise ValueError("player_id_dropout must be in [0, 1]")
    if args.both_player_id_mask_prob < 0 or args.both_player_id_mask_prob > 1:
        raise ValueError("both_player_id_mask_prob must be in [0, 1]")
    if args.tail_interaction_mode != "none" and args.model_variant != "single_head_temporal_gnn":
        raise ValueError("tail_interaction_mode requires --model-variant single_head_temporal_gnn")
    if args.tail_interaction_mode != "none" and args.graph_mode != "feature_split":
        raise ValueError("tail_interaction_mode requires --graph-mode feature_split")
    if args.long_context_mode in {"last_k_message", "last_k_nodes"} and args.graph_mode != "feature_split":
        raise ValueError(f"long_context_mode='{args.long_context_mode}' requires --graph-mode feature_split")
    if args.feature_split_relation_mode == "hgt_lite":
        if args.model_variant != "single_head_temporal_gnn":
            raise ValueError("feature_split_relation_mode='hgt_lite' requires --model-variant single_head_temporal_gnn")
        if args.graph_mode != "feature_split":
            raise ValueError("feature_split_relation_mode='hgt_lite' requires --graph-mode feature_split")
    if args.feature_token_block == "ft_transformer":
        if args.model_variant != "single_head_temporal_gnn":
            raise ValueError("feature_token_block='ft_transformer' requires --model-variant single_head_temporal_gnn")
        if args.graph_mode != "feature_split":
            raise ValueError("feature_token_block='ft_transformer' requires --graph-mode feature_split")
        if args.feature_split_relation_mode == "hgt_lite":
            raise ValueError("feature_token_block='ft_transformer' cannot be combined with feature_split_relation_mode='hgt_lite'")
        if args.tail_interaction_mode != "none":
            raise ValueError("feature_token_block='ft_transformer' cannot be combined with tail_interaction_mode")
    if int(args.feature_token_heads) < 1:
        raise ValueError("feature_token_heads must be >= 1")
    if float(args.feature_token_ff_mult) <= 0.0:
        raise ValueError("feature_token_ff_mult must be > 0")


def build_model(args: argparse.Namespace, meta: dict[str, Any]) -> Any:
    config = model_config(args)
    validate_training_args(args)
    return SingleHeadTemporalGraphNet(
        num_tokens_per_feature=meta["num_tokens"],
        n_act=meta["n_act"],
        n_pt=meta["n_pt"],
        emb_dim=config["emb_dim"],
        hidden=config["hidden_dim"],
        phase_emb_dim=config["phase_emb_dim"],
        num_layers=config["num_layers"],
        prediction_layers=cast(list[int], config["prediction_layers"]),
        dropout=config["dropout"],
        gate_hidden_dim=config["gate_hidden_dim"],
        embedding_noise_std=config["embedding_noise_std"],
        feature_node_noise_std=config["feature_node_noise_std"],
        feature_node_noise_min=config["feature_node_noise_min"],
        feature_node_noise_max=config["feature_node_noise_max"],
        feature_node_dropout_rate=config["feature_node_dropout_rate"],
        feature_node_dropout_max_ratio=config["feature_node_dropout_max_ratio"],
        feature_node_dropout_min_prefix_len=config["feature_node_dropout_min_prefix_len"],
        graph_mode=config["graph_mode"],
        feature_pooling=config["feature_pooling"],
        feature_split_relation_mode=config["feature_split_relation_mode"],
        feature_token_block=config["feature_token_block"],
        feature_token_heads=config["feature_token_heads"],
        feature_token_ff_mult=config["feature_token_ff_mult"],
        temporal_backbone=config["temporal_backbone"],
        temporal_layers=config["temporal_layers"],
        position_emb_dim=config["position_emb_dim"],
        long_context_mode=config["long_context_mode"],
        long_context_window=config["long_context_window"],
        player_id_feature_count=2 if config["include_player_id_features"] else 0,
        player_id_dropout=config["player_id_dropout"],
        both_player_id_mask_prob=config["both_player_id_mask_prob"],
        target_head=config["target_head"],
        player_style_dim=int(meta.get("player_style_dim", config["player_style_dim"])) if config["include_player_style_features"] else 0,
        player_style_injection=config["player_style_injection"],
        tail_interaction_mode=config["tail_interaction_mode"],
        point_spatial_aux=config["point_spatial_aux"],
        point_structured_input=config["point_structured_input"],
        point_head_mode=config["point_head_mode"],
        point_interaction_head=config["point_interaction_head"],
    )

def load_resume_checkpoint(model: Any, resume_from: str, device: Any) -> dict[str, Any]:
    checkpoint = torch.load(Path(resume_from), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return cast(dict[str, Any], checkpoint)


def save_training_checkpoint(
    save_path: Path,
    model: Any,
    meta: dict[str, Any],
    args: argparse.Namespace,
    metadata: dict[str, object],
) -> None:
    checkpoint_args = {**vars(args), **model_config(args)}
    torch.save({
        "model_state": model.state_dict(),
        "meta": {key: value for key, value in meta.items() if key not in ("act_weights", "pt_weights")},
        "args": checkpoint_args,
        "cache_metadata": metadata,
    }, save_path)


def build_losses(args: argparse.Namespace, meta: dict[str, Any], device: Any) -> tuple[Any, Any]:
    action_weight = None if args.no_class_weight else meta["act_weights"].to(device)
    point_weight = None if args.no_class_weight else meta["pt_weights"].to(device)
    return (
        nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, weight=action_weight),
        nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, weight=point_weight),
    )


def selected_target_head(args: argparse.Namespace) -> str:
    return cast(str, args.target_head)


def sample_loss_weight_enabled(args: argparse.Namespace) -> bool:
    return bool(args.use_sample_loss_weight or args.prefix_bucket_loss_weighting != "none")


def _batch_player_style_features(batch: dict[str, Any], device: Any) -> Any | None:
    if "player_style_features" not in batch:
        return None
    return batch["player_style_features"].to(device)


def _model_uses_player_style(model: Any) -> bool:
    return int(getattr(model, "player_style_dim", 0)) > 0


def _diagnostic_forward(model: Any, X: Any, L: Any, batch: dict[str, Any], device: Any) -> Any:
    kwargs: dict[str, Any] = {}
    if _model_uses_player_style(model):
        kwargs["player_style_features"] = _batch_player_style_features(batch, device)
    return model.forward_with_diagnostics(X, L, **kwargs)


def _model_forward(model: Any, X: Any, L: Any, batch: dict[str, Any], device: Any) -> Any:
    kwargs: dict[str, Any] = {}
    if _model_uses_player_style(model):
        kwargs["player_style_features"] = _batch_player_style_features(batch, device)
    return model(X, L, **kwargs)

def set_player_style_trainable(model: Any, trainable: bool) -> None:
    for name, parameter in model.named_parameters():
        if name.startswith("player_style_"):
            parameter.requires_grad = trainable


def early_stopping_enabled(args: argparse.Namespace) -> bool:
    return int(args.early_stopping_patience) > 0


def metric_improved(metric_value: float, best_score: float, min_delta: float = 0.0) -> bool:
    return metric_value > best_score + max(float(min_delta), 0.0)


def should_stop_early(args: argparse.Namespace, epochs_without_improvement: int) -> bool:
    return early_stopping_enabled(args) and epochs_without_improvement >= int(args.early_stopping_patience)


def compute_task_loss(
    args: argparse.Namespace,
    loss_a: Any,
    loss_p: Any,
    aux_action: Any,
    aux_point: Any,
    n_prediction_layers: int,
    aux_weight: float,
    point_spatial_aux: Any | None = None,
) -> Any:
    target_head = selected_target_head(args)
    n_layers = max(n_prediction_layers, 1)
    if target_head == "action":
        return loss_a + aux_weight * (aux_action / n_layers)
    if target_head == "point":
        spatial_aux = 0.0 if point_spatial_aux is None else point_spatial_aux
        return loss_p + aux_weight * (aux_point / n_layers) + spatial_aux
    raise ValueError("target_head must be action or point")


def _diagnostic_layer_count(output: Any, target_head: str) -> int:
    if hasattr(output, "layer_logits"):
        return int(output.layer_logits.size(1))
    if target_head == "point":
        return int(output.layer_point_logits.size(1))
    return int(output.layer_action_logits.size(1))


def checkpoint_selection_metric(args: argparse.Namespace, val_metrics: dict[str, float]) -> tuple[str, float]:
    target_head = selected_target_head(args)
    if target_head == "action":
        return "action_f1", float(val_metrics["action_f1"])
    if target_head == "point":
        return "point_f1", float(val_metrics["point_f1"])
    raise ValueError("target_head must be action or point")


def _weighted_mean(per_sample_loss: Any, sample_weights: Any | None) -> Any:
    if sample_weights is None:
        return per_sample_loss.mean()
    weights = sample_weights.to(device=per_sample_loss.device, dtype=per_sample_loss.dtype)
    return (per_sample_loss * weights).sum() / weights.sum().clamp_min(1e-8)


def _ce_sequence_loss(ce_loss: Any, logits: Any, targets: Any, sample_weights: Any | None = None) -> Any:
    batch_size, seq_len, n_classes = logits.shape
    if sample_weights is None:
        return ce_loss(logits.reshape(batch_size * seq_len, n_classes), targets.reshape(batch_size * seq_len))
    flat_loss = F.cross_entropy(
        logits.reshape(batch_size * seq_len, n_classes),
        targets.reshape(batch_size * seq_len),
        ignore_index=IGNORE_INDEX,
        weight=ce_loss.weight,
        reduction="none",
    ).reshape(batch_size, seq_len)
    valid_targets = (targets != IGNORE_INDEX).to(dtype=flat_loss.dtype)
    per_sample_loss = flat_loss.sum(dim=1) / valid_targets.sum(dim=1).clamp_min(1.0)
    return _weighted_mean(per_sample_loss, sample_weights)


def effective_number_class_weights(class_counts: Any, beta: float) -> Any:
    if beta < 0.0 or beta >= 1.0:
        raise ValueError("point_class_balanced_beta must be in [0, 1)")
    counts = torch.as_tensor(class_counts, dtype=torch.float64).clamp_min(1.0)
    if beta == 0.0:
        weights = torch.ones_like(counts)
    else:
        beta_value = torch.tensor(float(beta), dtype=torch.float64, device=counts.device)
        weights = (1.0 - beta_value) / (1.0 - torch.pow(beta_value, counts))
    weights = weights / weights.mean().clamp_min(1e-12)
    return weights.to(dtype=torch.float32)


def point_training_class_weight(args: argparse.Namespace, meta: dict[str, Any], device: Any) -> Any | None:
    if args.no_class_weight:
        return None
    if args.point_loss_type == "class_balanced_focal":
        if "pt_counts" not in meta:
            raise ValueError("class_balanced_focal requires point class counts in loader metadata")
        return effective_number_class_weights(
            meta["pt_counts"],
            float(args.point_class_balanced_beta),
        ).to(device)
    return meta["pt_weights"].to(device)


def _focal_sequence_loss(
    logits: Any,
    targets: Any,
    gamma: float,
    class_weight: Any | None = None,
    sample_weights: Any | None = None,
) -> Any:
    batch_size, seq_len, n_classes = logits.shape
    flat_targets = targets.reshape(batch_size * seq_len)
    flat_logits = logits.reshape(batch_size * seq_len, n_classes)
    log_probs = F.log_softmax(flat_logits, dim=-1)
    safe_targets = flat_targets.clamp_min(0)
    flat_loss = F.nll_loss(
        log_probs,
        flat_targets,
        ignore_index=IGNORE_INDEX,
        weight=class_weight,
        reduction="none",
    )
    target_probs = log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1).exp()
    valid_targets = flat_targets != IGNORE_INDEX
    focal_weight = torch.pow((1.0 - target_probs).clamp_min(0.0), float(gamma))
    flat_loss = flat_loss * focal_weight * valid_targets.to(dtype=flat_loss.dtype)
    if sample_weights is None:
        if class_weight is None:
            normalizer = valid_targets.to(dtype=flat_loss.dtype).sum()
        else:
            weights = class_weight.to(device=flat_loss.device, dtype=flat_loss.dtype)
            normalizer = (weights[safe_targets] * valid_targets.to(dtype=flat_loss.dtype)).sum()
        return flat_loss.sum() / normalizer.clamp_min(1e-8)

    per_timestep_loss = flat_loss.reshape(batch_size, seq_len)
    valid_per_timestep = valid_targets.reshape(batch_size, seq_len).to(dtype=per_timestep_loss.dtype)
    per_sample_loss = per_timestep_loss.sum(dim=1) / valid_per_timestep.sum(dim=1).clamp_min(1.0)
    return _weighted_mean(per_sample_loss, sample_weights)


def _point_sequence_loss(
    args: argparse.Namespace,
    ce_loss: Any,
    logits: Any,
    targets: Any,
    sample_weights: Any | None = None,
    point_class_weight: Any | None = None,
) -> Any:
    if args.point_loss_type == "ce":
        return _ce_sequence_loss(ce_loss, logits, targets, sample_weights=sample_weights)
    class_weight = ce_loss.weight if point_class_weight is None else point_class_weight
    return _focal_sequence_loss(
        logits,
        targets,
        float(args.point_focal_gamma),
        class_weight=class_weight,
        sample_weights=sample_weights,
    )


def _action_sequence_loss(
    args: argparse.Namespace,
    ce_loss: Any,
    logits: Any,
    targets: Any,
    sample_weights: Any | None = None,
) -> Any:
    if args.action_loss_type == "ce":
        return _ce_sequence_loss(ce_loss, logits, targets, sample_weights=sample_weights)
    return _focal_sequence_loss(
        logits,
        targets,
        float(args.action_focal_gamma),
        class_weight=ce_loss.weight,
        sample_weights=sample_weights,
    )


def point_class3_auxiliary_loss(
    args: argparse.Namespace,
    logits: Any,
    targets: Any,
    point_classes: Any,
    sample_weights: Any | None = None,
) -> Any:
    loss_weight = float(getattr(args, "point_class3_aux_weight", 0.0))
    zero = logits.new_zeros(())
    if loss_weight <= 0.0:
        return zero

    class_values = [int(value) for value in point_classes]
    if len(class_values) != int(logits.size(-1)):
        raise ValueError("point_classes length must match point logit dimension")
    try:
        class3_index = class_values.index(3)
    except ValueError as exc:
        raise ValueError("point_class3_aux_weight requires point class 3 in point_classes") from exc

    rest_mask = torch.ones(int(logits.size(-1)), dtype=torch.bool, device=logits.device)
    rest_mask[class3_index] = False
    class3_logits = logits[..., class3_index]
    rest_logits = logits[..., rest_mask]
    binary_logits = class3_logits - torch.logsumexp(rest_logits, dim=-1)
    binary_targets = (targets == class3_index).to(device=logits.device, dtype=logits.dtype)
    valid_targets = targets != IGNORE_INDEX

    pos_weight_value = float(getattr(args, "point_class3_aux_pos_weight", 0.0))
    pos_weight = None
    if pos_weight_value > 0.0:
        pos_weight = torch.tensor(pos_weight_value, device=logits.device, dtype=logits.dtype)
    timestep_loss = F.binary_cross_entropy_with_logits(
        binary_logits,
        binary_targets,
        pos_weight=pos_weight,
        reduction="none",
    ) * valid_targets.to(device=logits.device, dtype=logits.dtype)
    if sample_weights is None:
        mean_loss = timestep_loss.sum() / valid_targets.to(device=logits.device, dtype=logits.dtype).sum().clamp_min(1.0)
    else:
        per_sample_loss = timestep_loss.sum(dim=1) / valid_targets.to(device=logits.device, dtype=logits.dtype).sum(dim=1).clamp_min(1.0)
        mean_loss = _weighted_mean(per_sample_loss, sample_weights)
    return loss_weight * mean_loss


def point_logits_for_decode(args: argparse.Namespace, output: Any, point_classes: Any) -> Any:
    if not point_structured_decode_enabled(args):
        return output.point_logits
    return structured_point_scores(
        output.point_logits,
        point_classes=[int(value) for value in point_classes],
        none_logits=output.point_none_logits,
        depth_logits=output.point_depth_logits,
        side_logits=output.point_side_logits,
        none_weight=float(getattr(args, "point_structured_none_weight", 0.0)),
        depth_weight=float(getattr(args, "point_structured_depth_weight", 0.0)),
        side_weight=float(getattr(args, "point_structured_side_weight", 0.0)),
    )


def point_logits_for_loss(args: argparse.Namespace, output: Any, point_classes: Any | None = None) -> Any:
    if not point_structured_loss_enabled(args):
        return output.point_logits
    if point_classes is None:
        point_classes = range(int(output.point_logits.size(-1)))
    return point_logits_for_decode(args, output, point_classes)


def point_spatial_aux_loss(
    args: argparse.Namespace,
    output: Any,
    point_targets: Any,
    sample_weights: Any | None = None,
) -> Any:
    return point_spatial_aux_loss_components(
        args,
        output,
        point_targets,
        sample_weights=sample_weights,
    )["total"]


def point_spatial_aux_loss_components(
    args: argparse.Namespace,
    output: Any,
    point_targets: Any,
    sample_weights: Any | None = None,
) -> dict[str, Any]:
    zero = point_targets.new_zeros((), dtype=torch.float32)
    if not point_spatial_aux_enabled(args):
        return {"none": zero, "depth": zero, "side": zero, "total": zero}
    none_logits = getattr(output, "point_none_logits", None)
    depth_logits = getattr(output, "point_depth_logits", None)
    side_logits = getattr(output, "point_side_logits", None)
    if none_logits is None or depth_logits is None or side_logits is None:
        raise RuntimeError("point spatial auxiliary loss requires point_spatial_aux model outputs")

    none_targets, depth_targets, side_targets = point_spatial_targets(point_targets)
    ce_aux = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    none_weight = float(args.point_spatial_none_loss_weight)
    depth_weight = float(args.point_spatial_depth_loss_weight)
    side_weight = float(args.point_spatial_side_loss_weight)
    none_loss = none_logits.new_zeros(())
    depth_loss = none_logits.new_zeros(())
    side_loss = none_logits.new_zeros(())
    if none_weight > 0.0:
        none_loss = none_weight * _ce_sequence_loss(ce_aux, none_logits, none_targets, sample_weights=sample_weights)
    if depth_weight > 0.0:
        depth_loss = depth_weight * _ce_sequence_loss(ce_aux, depth_logits, depth_targets, sample_weights=sample_weights)
    if side_weight > 0.0:
        side_loss = side_weight * _ce_sequence_loss(ce_aux, side_logits, side_targets, sample_weights=sample_weights)
    return {
        "none": none_loss,
        "depth": depth_loss,
        "side": side_loss,
        "total": none_loss + depth_loss + side_loss,
    }


def _format_point_spatial_aux_components(components: dict[str, Any] | None) -> str:
    if not components:
        return ""
    values = {
        name: float(value.detach().cpu().item())
        for name, value in components.items()
    }
    return (
        f" point_aux={values['total']:.4f}"
        f" point_none={values['none']:.4f}"
        f" point_depth={values['depth']:.4f}"
        f" point_side={values['side']:.4f}"
    )


def _format_point_class3_aux_component(value: Any | None) -> str:
    if value is None:
        return ""
    return f" point_class3_aux={float(value.detach().cpu().item()):.4f}"


def _point_spatial_aux_component_values(components: dict[str, Any] | None) -> dict[str, float] | None:
    if not components:
        return None
    return {
        name: float(value.detach().cpu().item())
        for name, value in components.items()
    }


def train_one_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    device: Any,
    ce_action: Any,
    ce_point: Any,
    args: argparse.Namespace,
    epoch: int,
    total_batches: int,
    aux_weight: float,
    point_classes: Any | None = None,
    point_class_weight: Any | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    total_point_aux_components = {"none": 0.0, "depth": 0.0, "side": 0.0, "total": 0.0}
    total_point_class3_aux = 0.0
    point_aux_seen = False
    point_class3_aux_seen = False
    for batch_idx, batch in enumerate(loader, start=1):
        X = batch["X"].to(device)
        L = batch["L"].to(device)
        yA = batch["yA"].to(device)
        yP = batch["yP"].to(device)
        sample_weights = None
        if sample_loss_weight_enabled(args):
            if "loss_weight" not in batch:
                raise RuntimeError("--use-sample-loss-weight requires artifact batches with loss_weight")
            sample_weights = batch["loss_weight"].to(device)

        output = _diagnostic_forward(model, X, L, batch, device)
        target_head = selected_target_head(args)
        loss_a = loss_p = None
        aux_action = aux_point = None
        point_aux = None
        point_aux_components = None
        point_class3_aux = None
        if target_head == "action":
            loss_a = _action_sequence_loss(args, ce_action, output.action_logits, yA, sample_weights=sample_weights)
            aux_action = sum(_action_sequence_loss(args, ce_action, output.layer_action_logits[:, idx], yA, sample_weights=sample_weights) for idx in range(output.layer_action_logits.size(1)))
        if target_head == "point":
            loss_p = _point_sequence_loss(
                args,
                ce_point,
                point_logits_for_loss(args, output, point_classes),
                yP,
                sample_weights=sample_weights,
                point_class_weight=point_class_weight,
            )
            aux_point = sum(_ce_sequence_loss(ce_point, output.layer_point_logits[:, idx], yP, sample_weights=sample_weights) for idx in range(output.layer_point_logits.size(1)))
            point_aux_components = point_spatial_aux_loss_components(args, output, yP, sample_weights=sample_weights)
            point_aux = point_aux_components["total"]
            if point_class3_auxiliary_loss_enabled(args):
                if point_classes is None:
                    raise RuntimeError("point class3 auxiliary loss requires point_classes")
                point_class3_aux = point_class3_auxiliary_loss(
                    args,
                    output.point_logits,
                    yP,
                    point_classes,
                    sample_weights=sample_weights,
                )
                point_aux = point_aux + point_class3_aux
        loss = compute_task_loss(
            args,
            loss_a,
            loss_p,
            aux_action,
            aux_point,
            _diagnostic_layer_count(output, target_head),
            aux_weight,
            point_spatial_aux=point_aux,
        )
        batch_size = X.size(0)
        point_aux_values = _point_spatial_aux_component_values(point_aux_components)
        if point_aux_values is not None:
            point_aux_seen = True
            for name, value in point_aux_values.items():
                total_point_aux_components[name] += value * batch_size
        if point_class3_aux is not None:
            point_class3_aux_seen = True
            total_point_class3_aux += float(point_class3_aux.detach().cpu().item()) * batch_size

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += float(loss.item()) * batch_size
        n_batches += batch_size
        if args.log_every_batches > 0 and (
            batch_idx == 1 or batch_idx % args.log_every_batches == 0 or batch_idx == total_batches
        ):
            print(
                f"  epoch {epoch} batch {batch_idx}/{total_batches} | "
                f"loss={float(loss.item()):.4f} aux_w={aux_weight:.4f}"
                f"{_format_point_spatial_aux_components(point_aux_components)}"
                f"{_format_point_class3_aux_component(point_class3_aux)}",
                flush=True,
            )
    if point_aux_seen:
        mean_components = {
            name: value / max(n_batches, 1)
            for name, value in total_point_aux_components.items()
        }
        print(
            f"Epoch {epoch:3d} train spatial aux | "
            f"point_aux={mean_components['total']:.4f} "
            f"point_none={mean_components['none']:.4f} "
            f"point_depth={mean_components['depth']:.4f} "
            f"point_side={mean_components['side']:.4f}",
            flush=True,
        )
    if point_class3_aux_seen:
        print(
            f"Epoch {epoch:3d} train class3 aux | "
            f"point_class3_aux={total_point_class3_aux / max(n_batches, 1):.4f}",
            flush=True,
        )
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model: Any, loader: Any, device: Any, act_classes: Any, pt_classes: Any, args: argparse.Namespace) -> dict[str, float]:
    from workbase.evaluation.metrics import macro_f1_score

    model.eval()
    target_head = selected_target_head(args)
    all_a_true: list[int] = []
    all_a_pred: list[int] = []
    all_p_true: list[int] = []
    all_p_pred: list[int] = []
    total_val_loss = 0.0
    n_val_samples = 0
    ce_action = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    ce_point = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    for batch in loader:
        X = batch["X"].to(device)
        L = batch["L"].to(device)
        yA = batch["yA"]
        yP = batch["yP"]
        yA_device = yA.to(device)
        yP_device = yP.to(device)

        if target_head == "point" and point_structured_decode_enabled(args):
            if not hasattr(model, "forward_with_diagnostics"):
                raise RuntimeError("point structured decode requires diagnostic model outputs")
            diagnostic_output = _diagnostic_forward(model, X, L, batch, device)
            act_logits = None
            pt_logits = point_logits_for_decode(args, diagnostic_output, pt_classes)
            val_loss = _ce_sequence_loss(ce_point, pt_logits, yP_device)
        else:
            outputs = _model_forward(model, X, L, batch, device)
            if target_head == "action":
                act_logits = outputs
                pt_logits = None
                val_loss = _action_sequence_loss(args, ce_action, act_logits, yA_device)
            elif target_head == "point":
                act_logits = None
                pt_logits = outputs
                val_loss = _ce_sequence_loss(ce_point, pt_logits, yP_device)
            else:
                raise ValueError("single-head GNN variants require --target-head action or point")
        total_val_loss += float(val_loss.detach().cpu().item()) * X.size(0)
        n_val_samples += X.size(0)
        for i in range(X.size(0)):
            last_t = int(L[i].item()) - 1
            if last_t < 0:
                continue
            a_true_idx = int(yA[i, last_t].item())
            p_true_idx = int(yP[i, last_t].item())
            if target_head == "action" and a_true_idx != IGNORE_INDEX:
                assert act_logits is not None
                a_pred_idx = int(act_logits[i, last_t].argmax().item())
                all_a_true.append(int(act_classes[a_true_idx]))
                all_a_pred.append(int(act_classes[a_pred_idx]))
            if pt_logits is not None and target_head == "point" and p_true_idx != IGNORE_INDEX:
                p_pred_idx = int(pt_logits[i, last_t].argmax().item())
                all_p_true.append(int(pt_classes[p_true_idx]))
                all_p_pred.append(int(pt_classes[p_pred_idx]))
    val_loss_value = total_val_loss / max(n_val_samples, 1)
    if target_head == "action":
        action_f1 = float(macro_f1_score(np.array(all_a_true), np.array(all_a_pred)))
        return {"action_f1": action_f1, "point_f1": 0.0, "overall_score": 0.4 * action_f1 + 0.1, "val_loss": val_loss_value}
    if target_head == "point":
        point_f1 = float(macro_f1_score(np.array(all_p_true), np.array(all_p_pred)))
        return {"action_f1": 0.0, "point_f1": point_f1, "overall_score": 0.4 * point_f1 + 0.1, "val_loss": val_loss_value}
    raise ValueError("target_head must be action or point")


def build_cache_metadata(
    args: argparse.Namespace,
    paths: PredictionCachePaths,
    classes: dict[str, list[object]],
    command_line: str | None = None,
) -> dict[str, object]:
    report_path = Path("outputs/reports") / f"{args.report_tag}_single_head_temporal_gnn.json"
    command = command_line if command_line is not None else " ".join(shlex.quote(item) for item in sys.argv)
    metadata: dict[str, object] = {
        "cache_root": str(paths.root),
        "member_name": paths.member,
        "artifact_dir": str(args.artifact_dir),
        "fold_policy": f"match_group_kfold_seed{args.seed}_n{args.n_folds}",
        "target_policy": str(args.point_target_policy),
        "calibration_status": "uncalibrated_single_head_temporal_gnn",
        "class_order": classes,
        "report_paths": [str(report_path)],
        "command_line": command,
        "architecture": {**model_config(args), "pilot_epochs": args.pilot_epochs},
        "target_head": args.target_head,
        "raw_player_id_features": bool(args.include_player_id_features),
        "player_style_features": bool(args.include_player_style_features),
        "player_style_features_csv": str(args.player_style_features_csv) if args.player_style_features_csv else None,
        "class_weight_policy": "none" if args.no_class_weight else "artifact_inverse_frequency",
        "class_weight_exponent": float(args.class_weight_exponent),
        "action_loss": {
            "type": str(args.action_loss_type),
            "gamma": float(args.action_focal_gamma),
        },
        "point_loss": {
            "type": str(args.point_loss_type),
            "gamma": float(args.point_focal_gamma),
            "beta": float(args.point_class_balanced_beta),
        },
        "point_class3_auxiliary_loss": {
            "weight": float(args.point_class3_aux_weight),
            "pos_weight": float(args.point_class3_aux_pos_weight),
            "target_class": 3,
        },
        "train_balance_target": str(args.train_balance_target),
        "train_balance_target_quantile": float(args.train_balance_target_quantile),
        "validation_balance_policy": "natural_fold_no_resampling",
        "sample_loss_weight": sample_loss_weight_enabled(args),
        "prefix_bucket_loss_weighting": str(args.prefix_bucket_loss_weighting),
        "point_spatial_auxiliary_loss": {
            "none": float(args.point_spatial_none_loss_weight),
            "depth": float(args.point_spatial_depth_loss_weight),
            "side": float(args.point_spatial_side_loss_weight),
        },
        "point_structured_decode": {
            "enabled": point_structured_decode_enabled(args),
            "loss_enabled": point_structured_loss_enabled(args),
            "none": float(getattr(args, "point_structured_none_weight", 0.0)),
            "depth": float(getattr(args, "point_structured_depth_weight", 0.0)),
            "side": float(getattr(args, "point_structured_side_weight", 0.0)),
        },
        "point_structured_input": bool(args.point_structured_input),
        "point_head_mode": str(args.point_head_mode),
        "point_interaction_head": str(args.point_interaction_head),
        "auxiliary_loss_schedule": {
            "start": float(args.aux_loss_start),
            "end": float(args.aux_loss_end),
        },
        "batch_size": int(args.batch_size),
        "log_every_batches": int(args.log_every_batches),
        "lr_schedule": {
            "name": args.lr_schedule,
            "base_lr": args.lr,
            "low_factor": args.lr_low_factor,
        },
        "early_stopping": {
            "patience": int(args.early_stopping_patience),
            "min_delta": float(args.early_stopping_min_delta),
        },
    }
    if args.resume_from:
        metadata["resume_from_checkpoint"] = str(args.resume_from)
    if args.prefix_len_filter is not None or args.prefix_len_min is not None or args.prefix_len_max is not None:
        metadata["prefix_len_filter"] = {
            "exact": args.prefix_len_filter,
            "min": args.prefix_len_min,
            "max": args.prefix_len_max,
        }
    if args.train_prefix_len_filter is not None or args.train_prefix_len_min is not None or args.train_prefix_len_max is not None:
        metadata["train_prefix_len_filter"] = {
            "exact": args.train_prefix_len_filter,
            "min": args.train_prefix_len_min,
            "max": args.train_prefix_len_max,
            "scope": "train_only",
        }
    return metadata


def validate_cache_export_dry_run(
    paths: PredictionCachePaths,
    metadata: dict[str, object],
    classes: dict[str, list[object]],
) -> dict[str, object]:
    return validate_cache_metadata(metadata, paths, classes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train final single-head temporal GNN candidate")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--pilot-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--lr-schedule", choices=["constant", "low_high_low"], default="constant")
    parser.add_argument("--lr-low-factor", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--emb-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--phase-emb-dim", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--rnn-type", choices=["gru", "lstm"], default="gru")
    parser.add_argument("--prediction-layers", type=str, default="1,3")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--gate-hidden-dim", type=int, default=64)
    parser.add_argument("--embedding-noise-std", type=float, default=0.0)
    parser.add_argument("--feature-node-noise-std", type=float, default=0.0)
    parser.add_argument("--feature-node-noise-min", type=int, default=0)
    parser.add_argument("--feature-node-noise-max", type=int, default=0)
    parser.add_argument("--feature-node-dropout-rate", type=float, default=0.0)
    parser.add_argument("--feature-node-dropout-max-ratio", type=float, default=0.2)
    parser.add_argument("--feature-node-dropout-min-prefix-len", type=int, default=2)
    parser.add_argument("--include-player-id-features", action="store_true")
    parser.add_argument("--include-player-style-features", action="store_true")
    parser.add_argument("--player-style-features-csv", type=str, default=None)
    parser.add_argument("--player-style-injection", choices=["residual", "feature_node", "broadcast"], default="residual")
    parser.add_argument("--player-style-freeze-epochs", type=int, default=0)
    parser.add_argument("--player-id-dropout", type=float, default=0.0)
    parser.add_argument("--both-player-id-mask-prob", type=float, default=0.0)
    parser.add_argument("--position-emb-dim", type=int, default=0)
    parser.add_argument("--long-context-mode", choices=["none", "prefix_mean", "last_k_message", "last_k_nodes"], default="none")
    parser.add_argument("--long-context-window", type=int, default=5)
    parser.add_argument("--graph-mode", choices=["temporal", "feature_split"], default="temporal")
    parser.add_argument("--tail-interaction-mode", choices=["none", "pairwise", "pairwise_transition", "pairwise_transition_triple"], default="none")
    parser.add_argument("--feature-pooling", choices=["mean", "attention"], default="mean")
    parser.add_argument("--feature-split-relation-mode", choices=["fixed", "hgt_lite"], default="fixed")
    parser.add_argument("--feature-token-block", choices=["message_passing", "ft_transformer"], default="message_passing")
    parser.add_argument("--feature-token-heads", type=int, default=4)
    parser.add_argument("--feature-token-ff-mult", type=float, default=2.0)
    parser.add_argument("--temporal-backbone", choices=["none", "gru"], default="none")
    parser.add_argument("--temporal-layers", type=int, default=1)
    parser.add_argument("--target-head", choices=["action", "point"], default="action")
    parser.add_argument("--point-spatial-none-loss-weight", type=float, default=0.0)
    parser.add_argument("--point-spatial-depth-loss-weight", type=float, default=0.0)
    parser.add_argument("--point-spatial-side-loss-weight", type=float, default=0.0)
    parser.add_argument("--point-structured-decode", action="store_true")
    parser.add_argument("--point-structured-loss", action="store_true")
    parser.add_argument("--point-structured-input", action="store_true")
    parser.add_argument("--point-head-mode", choices=["flat", "structured"], default="flat")
    parser.add_argument("--point-interaction-head", choices=["none", "fm", "crossnet"], default="none")
    parser.add_argument("--point-structured-none-weight", type=float, default=0.0)
    parser.add_argument("--point-structured-depth-weight", type=float, default=0.0)
    parser.add_argument("--point-structured-side-weight", type=float, default=0.0)
    parser.add_argument("--aux-loss-start", type=float, default=0.2)
    parser.add_argument("--aux-loss-end", type=float, default=0.05)
    parser.add_argument("--model-variant", choices=["single_head_temporal_gnn"], default="single_head_temporal_gnn")
    parser.add_argument("--data", type=str, default="data/train.csv")
    parser.add_argument("--data-mode", choices=["raw", "artifacts"], default="artifacts")
    parser.add_argument("--artifact-dir", type=str, default="data/processed/start_prefix_core_test_new")
    parser.add_argument("--clean-rows-csv", type=str, default=None)
    parser.add_argument("--prefix-samples-csv", type=str, default=None)
    parser.add_argument("--point-target-policy", choices=["keep"], default="keep")
    parser.add_argument("--prefix-len-filter", type=int, default=None)
    parser.add_argument("--prefix-len-min", type=int, default=None)
    parser.add_argument("--prefix-len-max", type=int, default=None)
    parser.add_argument("--train-prefix-len-filter", type=int, default=None)
    parser.add_argument("--train-prefix-len-min", type=int, default=None)
    parser.add_argument("--train-prefix-len-max", type=int, default=None)
    parser.add_argument("--train-balance-target", choices=["none", "action", "point"], default="none")
    parser.add_argument("--train-balance-target-quantile", type=float, default=0.75)
    parser.add_argument("--save-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--save-name", type=str, default="single_head_temporal_gnn_start_prefix_core.pt")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Strict-load model_state from this checkpoint before training")
    parser.add_argument("--report-tag", type=str, default="start_prefix_core")
    parser.add_argument("--cache-root", type=str, default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--cache-member", type=str, default="nn_single_head_temporal_gnn")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--class-weight-exponent", type=float, default=0.5)
    parser.add_argument("--action-loss-type", choices=["ce", "focal"], default="ce")
    parser.add_argument("--action-focal-gamma", type=float, default=1.0)
    parser.add_argument("--point-loss-type", choices=["ce", "focal", "class_balanced_focal"], default="ce")
    parser.add_argument("--point-focal-gamma", type=float, default=1.0)
    parser.add_argument("--point-class-balanced-beta", type=float, default=0.999)
    parser.add_argument("--point-class3-aux-weight", type=float, default=0.0)
    parser.add_argument("--point-class3-aux-pos-weight", type=float, default=0.0)
    parser.add_argument("--use-sample-loss-weight", action="store_true")
    parser.add_argument("--prefix-bucket-loss-weighting", choices=["none", "equal"], default="none")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after this many validation epochs without metric improvement; 0 disables")
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0,
                        help="Minimum validation metric gain required to reset early stopping")
    parser.add_argument("--dry-run-cache", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--log-every-batches", type=int, default=20)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold-idx", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    validate_training_args(args)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, raw_meta = get_dataloaders(
        args.data,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        fold_idx=args.fold_idx,
        n_folds=args.n_folds,
        data_mode=args.data_mode,
        artifact_dir=args.artifact_dir,
        clean_rows_csv=args.clean_rows_csv,
        prefix_samples_csv=args.prefix_samples_csv,
        point_target_policy=args.point_target_policy,
        class_weight_exponent=args.class_weight_exponent,
        prefix_len_filter=args.prefix_len_filter,
        prefix_len_min=args.prefix_len_min,
        prefix_len_max=args.prefix_len_max,
        include_loss_weight=sample_loss_weight_enabled(args),
        prefix_bucket_loss_weighting=args.prefix_bucket_loss_weighting,
        include_player_id_features=args.include_player_id_features,
        include_player_style_features=args.include_player_style_features,
        player_style_features_csv=args.player_style_features_csv,
        train_balance_target=args.train_balance_target,
        train_balance_target_quantile=args.train_balance_target_quantile,
        train_prefix_len_filter=args.train_prefix_len_filter,
        train_prefix_len_min=args.train_prefix_len_min,
        train_prefix_len_max=args.train_prefix_len_max,
    )
    meta = cast(dict[str, Any], raw_meta)
    args.player_style_dim = int(meta.get("player_style_dim", 0)) if args.include_player_style_features else 0
    classes: dict[str, list[object]] = {
        "action_classes": [int(value) for value in meta["act_classes"].tolist()],
        "point_classes": [int(value) for value in meta["pt_classes"].tolist()],
    }
    paths = cache_paths(args.cache_member, args.cache_root)
    metadata = build_cache_metadata(args, paths, classes)
    if args.dry_run_cache:
        validated = validate_cache_export_dry_run(paths, metadata, classes)
        print(f"Cache dry-run valid: member={validated['member_name']} root={validated['cache_root']}")
        print(f"Classes: action={classes['action_classes']} point={classes['point_classes']}")
        return

    model = build_model(args, meta).to(device)
    if args.resume_from:
        load_resume_checkpoint(model, args.resume_from, device)
        print(f"Resumed model weights from: {args.resume_from}", flush=True)
    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"{args.model_variant} | emb={args.emb_dim} hidden={args.hidden_dim} "
        f"layers={args.num_layers} rnn_type={args.rnn_type} target_head={args.target_head} "
        f"prediction_layers={parse_prediction_layers(args.prediction_layers, args.num_layers)} "
        f"graph_mode={args.graph_mode} embedding_noise_std={args.embedding_noise_std} "
        f"feature_node_noise=({args.feature_node_noise_std}, "
        f"{args.feature_node_noise_min}-{args.feature_node_noise_max}) "
        f"feature_node_dropout=({args.feature_node_dropout_rate}, "
        f"max_ratio={args.feature_node_dropout_max_ratio}, "
        f"min_prefix_len={args.feature_node_dropout_min_prefix_len}) "
        f"player_id_features={args.include_player_id_features} "
        f"player_id_dropout={args.player_id_dropout} "
        f"both_player_id_mask_prob={args.both_player_id_mask_prob} "
        f"tail_interaction_mode={args.tail_interaction_mode} "
        f"player_style_injection={args.player_style_injection} "
        f"feature_pooling={args.feature_pooling} "
        f"feature_split_relation_mode={args.feature_split_relation_mode} "
        f"feature_token_block={args.feature_token_block} "
        f"feature_token_heads={args.feature_token_heads} "
        f"feature_token_ff_mult={args.feature_token_ff_mult} "
        f"temporal_backbone={args.temporal_backbone} "
        f"temporal_layers={args.temporal_layers} "
        f"long_context_mode={args.long_context_mode} "
        f"long_context_window={args.long_context_window} "
        f"class_weight_exponent={args.class_weight_exponent} "
        f"action_loss=({args.action_loss_type}, gamma={args.action_focal_gamma}) "
        f"point_loss=({args.point_loss_type}, gamma={args.point_focal_gamma}, "
        f"beta={args.point_class_balanced_beta}) "
        f"point_class3_aux=({args.point_class3_aux_weight}, "
        f"pos_weight={args.point_class3_aux_pos_weight}) "
        f"point_spatial_aux=({args.point_spatial_none_loss_weight}, "
        f"{args.point_spatial_depth_loss_weight}, {args.point_spatial_side_loss_weight}) "
        f"point_structured_decode=({point_structured_decode_enabled(args)}, "
        f"loss={point_structured_loss_enabled(args)}, "
        f"{args.point_structured_none_weight}, {args.point_structured_depth_weight}, "
        f"{args.point_structured_side_weight}) "
        f"point_structured_input={args.point_structured_input} "
        f"point_head_mode={args.point_head_mode} "
        f"point_interaction_head={args.point_interaction_head} "
        f"sample_loss_weight={sample_loss_weight_enabled(args)} "
        f"params={n_params:,}"
    )
    ce_action, ce_point = build_losses(args, meta, device)
    point_class_weight = point_training_class_weight(args, meta, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    os.makedirs(args.save_dir, exist_ok=True)
    best_score = 0.0
    best_metric_name = "overall_score"
    epochs = 1 if args.quick else args.pilot_epochs if args.mode == "pilot" else args.epochs
    total_batches = len(train_loader)
    epochs_without_improvement = 0
    if args.resume_from:
        val_metrics = validate(model, val_loader, device, meta["act_classes"], meta["pt_classes"], args)
        best_metric_name, best_score = checkpoint_selection_metric(args, val_metrics)
        save_path = Path(args.save_dir) / args.save_name
        save_training_checkpoint(save_path, model, meta, args, metadata)
        print(
            f"Resume baseline | {best_metric_name}={best_score:.4f} | "
            f"action_f1={val_metrics['action_f1']:.4f} | "
            f"point_f1={val_metrics['point_f1']:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"score={val_metrics['overall_score']:.4f}",
            flush=True,
        )
    for epoch in range(1, epochs + 1):
        if _model_uses_player_style(model):
            set_player_style_trainable(model, epoch > int(args.player_style_freeze_epochs))
        current_lr = learning_rate_for_epoch(args, epoch, epochs)
        set_optimizer_lr(optimizer, current_lr)
        aux_weight = auxiliary_weight_for_epoch(args, epoch, epochs)
        print(f"Epoch {epoch:3d} start | lr={current_lr:.6g} | aux_w={aux_weight:.4f} | batches={total_batches}", flush=True)
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            ce_action,
            ce_point,
            args,
            epoch,
            total_batches,
            aux_weight,
            point_classes=meta["pt_classes"],
            point_class_weight=point_class_weight,
        )
        val_metrics = validate(model, val_loader, device, meta["act_classes"], meta["pt_classes"], args)
        print(
            f"Epoch {epoch:3d} | lr={current_lr:.6g} | loss={train_loss:.4f} | "
            f"action_f1={val_metrics['action_f1']:.4f} | "
            f"point_f1={val_metrics['point_f1']:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"score={val_metrics['overall_score']:.4f}"
        )
        metric_name, metric_value = checkpoint_selection_metric(args, val_metrics)
        best_metric_name = metric_name
        if metric_improved(metric_value, best_score, min_delta=args.early_stopping_min_delta):
            best_score = metric_value
            epochs_without_improvement = 0
            save_path = Path(args.save_dir) / args.save_name
            save_training_checkpoint(save_path, model, meta, args, metadata)
            print(f"  >> New best {best_metric_name}: {best_score:.4f}")
        else:
            epochs_without_improvement += 1
            if should_stop_early(args, epochs_without_improvement):
                print(
                    f"Early stopping at epoch {epoch}: no {best_metric_name} improvement "
                    f"for {epochs_without_improvement} epochs "
                    f"(patience={int(args.early_stopping_patience)}, "
                    f"min_delta={float(args.early_stopping_min_delta):.6g})",
                    flush=True,
                )
                break
    print(f"\nTraining complete. Best {best_metric_name}: {best_score:.4f}")


if __name__ == "__main__":
    main()
