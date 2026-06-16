from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from models.short_prefix_feature_gnn import (
    FeatureSplitGraphLayer,
    ShortPrefixFeatureTemporalGNN,
    load_short_prefix_bundle,
)


def test_feature_split_layer_masks_padded_timestep() -> None:
    layer = FeatureSplitGraphLayer(hidden=8, dropout=0.0)
    nodes = torch.randn(2, 2, 3, 8)
    mask = torch.tensor([[True, False], [True, True]])
    out = layer(nodes, mask)

    assert out.shape == nodes.shape
    assert torch.allclose(out[0, 1], torch.zeros_like(out[0, 1]))


def test_short_prefix_model_forward_shape_and_finite_logits() -> None:
    model = ShortPrefixFeatureTemporalGNN([4, 5, 6], emb_dim=4, hidden=8, num_layers=2, dropout=0.0)
    x = torch.tensor([[[1, 2, 3], [0, 0, 0]], [[1, 2, 3], [2, 3, 4]]], dtype=torch.long)
    lengths = torch.tensor([1, 2], dtype=torch.long)
    logits = model(x, lengths)

    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_bundle_loader_builds_prefix_one_and_two_tensors(tmp_path) -> None:
    clean = pd.DataFrame(
        [
            _row(1, 1, 10, 20, 1),
            _row(1, 2, 20, 10, 1),
            _row(2, 1, 30, 40, 0),
            _row(2, 2, 40, 30, 0),
        ]
    )
    clean_path = tmp_path / "clean.csv"
    clean.to_csv(clean_path, index=False)
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    pd.DataFrame(
        [{"rally_uid": 1, "fold": 0, "prefix_len": 1, "target_strikeNumber": 2, "target_winner": 1}]
    ).to_pickle(feature_dir / "firstk_features_k1.pkl")
    pd.DataFrame(
        [{"rally_uid": 2, "fold": 1, "prefix_len": 2, "target_strikeNumber": 3, "target_winner": 0}]
    ).to_pickle(feature_dir / "firstk_features_k2.pkl")

    bundle = load_short_prefix_bundle(clean_path, feature_dir, include_player_ids=False)

    assert bundle.x.shape == (2, 2, 11)
    assert bundle.lengths.tolist() == [1, 2]
    assert np.all(bundle.x[0, 1] == 0)
    assert np.any(bundle.x[1, 1] != 0)
    assert bundle.y.tolist() == [1.0, 0.0]


def _row(rally_uid: int, strike_number: int, player: int, other: int, winner: int) -> dict[str, int]:
    return {
        "rally_uid": rally_uid,
        "sex": 1,
        "strikeNumber": strike_number,
        "scoreSelf": 0,
        "scoreOther": 0,
        "strikeId": 1,
        "handId": 1,
        "strengthId": 1,
        "spinId": 1,
        "pointId": 1,
        "actionId": 1,
        "positionId": 1,
        "gamePlayerId": player,
        "gamePlayerOtherId": other,
        "serverGetPoint": winner,
    }
