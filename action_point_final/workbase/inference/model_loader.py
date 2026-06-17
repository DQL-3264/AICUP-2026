"""Common utilities for loading final single-head temporal GNN models."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from typing import Any

import torch


SUPPORTED_SINGLE_HEAD_VARIANTS = {"single_head_temporal_gnn", "action_temporal_gnn"}


def _single_head_temporal_gnn_kwargs(
    meta: Mapping[str, Any],
    args: Mapping[str, Any],
    state_dict: Mapping[str, object],
) -> tuple[Any, dict[str, Any], str]:
    model_variant = str(args.get("model_variant", "single_head_temporal_gnn"))
    if model_variant not in SUPPORTED_SINGLE_HEAD_VARIANTS:
        raise ValueError(f"unsupported final checkpoint variant: {model_variant}")
    if any(key.startswith("aggregate_projection.") for key in state_dict):
        raise ValueError("final does not support tree aggregate feature checkpoints")

    temporal_gnn_module = import_module("workbase.models.temporal_gnn")
    cls = temporal_gnn_module.SingleHeadTemporalGraphNet
    num_layers = int(args.get("num_layers", 2))
    default_feature_pooling = "attention" if any(key.startswith("feature_attention_pool.") for key in state_dict) else "mean"
    player_id_enabled = bool(args.get("include_player_id_features", False)) or any(key.startswith("player_id_embeddings.") for key in state_dict)
    point_spatial_aux_enabled = (
        bool(args.get("point_spatial_aux", False))
        or bool(args.get("point_spatial_aux_enabled", False))
        or any(key.startswith("point_spatial_aux_heads.") for key in state_dict)
    )
    default_feature_token_block = "ft_transformer" if any(key.startswith("graph_layers.0.attention.") for key in state_dict) else "message_passing"
    player_style_enabled = bool(args.get("include_player_style_features", False)) or any(key.startswith("player_style_projection.") for key in state_dict)
    target_head = "action" if model_variant == "action_temporal_gnn" else args.get("target_head", "action")
    kwargs: dict[str, Any] = dict(
        num_tokens_per_feature=meta["num_tokens"],
        n_act=meta["n_act"],
        n_pt=meta["n_pt"],
        emb_dim=args.get("emb_dim", 8),
        hidden=args.get("hidden_dim", args.get("hidden", 48)),
        phase_emb_dim=args.get("phase_emb_dim", 8),
        num_layers=num_layers,
        prediction_layers=parse_prediction_layers(args.get("prediction_layers", [1, 2]), num_layers),
        dropout=args.get("dropout", 0.1),
        gate_hidden_dim=args.get("gate_hidden_dim", 32),
        embedding_noise_std=args.get("embedding_noise_std", 0.0),
        feature_node_noise_std=args.get("feature_node_noise_std", 0.0),
        feature_node_noise_min=args.get("feature_node_noise_min", 0),
        feature_node_noise_max=args.get("feature_node_noise_max", 0),
        feature_node_dropout_rate=args.get("feature_node_dropout_rate", 0.0),
        feature_node_dropout_max_ratio=args.get("feature_node_dropout_max_ratio", 0.2),
        feature_node_dropout_min_prefix_len=args.get("feature_node_dropout_min_prefix_len", 2),
        graph_mode=args.get("graph_mode", "temporal"),
        feature_pooling=args.get("feature_pooling", default_feature_pooling),
        feature_split_relation_mode=args.get("feature_split_relation_mode", "hgt_lite" if any(key.startswith("graph_layers.0.relation_query.") for key in state_dict) else "fixed"),
        feature_token_block=args.get("feature_token_block", default_feature_token_block),
        feature_token_heads=args.get("feature_token_heads", 4),
        feature_token_ff_mult=args.get("feature_token_ff_mult", 2.0),
        temporal_backbone=args.get("temporal_backbone", "none"),
        temporal_layers=args.get("temporal_layers", 1),
        position_emb_dim=args.get("position_emb_dim", 0),
        long_context_mode=args.get("long_context_mode", "none"),
        long_context_window=args.get("long_context_window", 5),
        player_id_feature_count=2 if player_id_enabled else 0,
        player_id_dropout=args.get("player_id_dropout", 0.0),
        both_player_id_mask_prob=args.get("both_player_id_mask_prob", 0.0),
        target_head=target_head,
        player_style_dim=int(args.get("player_style_dim", meta.get("player_style_dim", 0))) if player_style_enabled else 0,
        player_style_injection=str(args.get("player_style_injection", "broadcast")),
        tail_interaction_mode=args.get("tail_interaction_mode", "none"),
        point_spatial_aux=point_spatial_aux_enabled,
        point_structured_input=args.get("point_structured_input", False),
        point_head_mode=args.get("point_head_mode", "flat"),
        point_interaction_head=args.get("point_interaction_head", "none"),
    )
    return cls, kwargs, cls.__name__


def parse_prediction_layers(raw_layers: str | list[int] | tuple[int, ...], num_layers: int) -> tuple[int, ...]:
    temporal_gnn_module = import_module("workbase.models.temporal_gnn")
    return temporal_gnn_module.normalize_prediction_layers(
        tuple(int(item.strip()) for item in raw_layers.split(",") if item.strip())
        if isinstance(raw_layers, str)
        else tuple(int(item) for item in raw_layers),
        num_layers,
    )


def load_nn_model(ckpt_path: str, device: torch.device) -> tuple[torch.nn.Module, Mapping[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cls, kwargs, tag = _single_head_temporal_gnn_kwargs(ckpt["meta"], ckpt["args"], ckpt["model_state"])
    model = cls(**kwargs).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  [{tag}] {ckpt_path}")
    return model, ckpt["meta"]
