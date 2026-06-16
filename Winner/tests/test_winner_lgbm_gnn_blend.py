from __future__ import annotations

import pandas as pd

from evaluation.blend_lgbm_gnn import (
    blend_predictions,
    load_aligned_predictions,
    metric_row,
)


def test_load_aligned_predictions_filters_baseline_and_aligns_keys(tmp_path) -> None:
    lgbm_path = tmp_path / "lgbm.csv"
    gnn_path = tmp_path / "gnn.csv"
    pd.DataFrame(
        [
            {"k": 1, "variant": "baseline", "fold": 0, "rally_uid": 1, "target_strikeNumber": 2, "y_winner": 1, "p_winner": 0.8},
            {"k": 1, "variant": "graph", "fold": 0, "rally_uid": 1, "target_strikeNumber": 2, "y_winner": 1, "p_winner": 0.1},
            {"k": 2, "variant": "baseline", "fold": 1, "rally_uid": 2, "target_strikeNumber": 3, "y_winner": 0, "p_winner": 0.2},
        ]
    ).to_csv(lgbm_path, index=False)
    pd.DataFrame(
        [
            {"prefix_len": 1, "fold": 0, "rally_uid": 1, "target_strikeNumber": 2, "y_winner": 1, "p_winner": 0.7},
            {"prefix_len": 2, "fold": 1, "rally_uid": 2, "target_strikeNumber": 3, "y_winner": 0, "p_winner": 0.3},
        ]
    ).to_csv(gnn_path, index=False)

    aligned = load_aligned_predictions(lgbm_path, gnn_path)

    assert aligned.shape[0] == 2
    assert aligned["p_lgbm"].tolist() == [0.8, 0.2]
    assert aligned["p_gnn"].tolist() == [0.7, 0.3]
    assert aligned["prefix_len"].tolist() == [1, 2]


def test_load_aligned_predictions_rejects_target_mismatch(tmp_path) -> None:
    lgbm_path = tmp_path / "lgbm.csv"
    gnn_path = tmp_path / "gnn.csv"
    pd.DataFrame(
        [{"k": 1, "variant": "baseline", "fold": 0, "rally_uid": 1, "target_strikeNumber": 2, "y_winner": 1, "p_winner": 0.8}]
    ).to_csv(lgbm_path, index=False)
    pd.DataFrame(
        [{"prefix_len": 1, "fold": 0, "rally_uid": 1, "target_strikeNumber": 2, "y_winner": 0, "p_winner": 0.7}]
    ).to_csv(gnn_path, index=False)

    try:
        load_aligned_predictions(lgbm_path, gnn_path)
    except ValueError as exc:
        assert "target mismatch" in str(exc)
    else:
        raise AssertionError("expected target mismatch to be rejected")


def test_blend_weight_endpoints_match_inputs() -> None:
    frame = pd.DataFrame({"p_lgbm": [0.1, 0.9], "p_gnn": [0.8, 0.2]})

    assert blend_predictions(frame, 1.0).tolist() == [0.1, 0.9]
    assert blend_predictions(frame, 0.0).tolist() == [0.8, 0.2]


def test_metric_row_reports_pooled_and_prefix_auc() -> None:
    frame = pd.DataFrame(
        {
            "prefix_len": [1, 1, 2, 2],
            "y_winner": [0, 1, 0, 1],
            "p_lgbm": [0.1, 0.9, 0.2, 0.8],
            "p_gnn": [0.2, 0.8, 0.3, 0.7],
        }
    )

    row = metric_row(frame, frame["p_lgbm"].to_numpy(), label="lgbm")

    assert row["pooled_auc"] == 1.0
    assert row["k1_auc"] == 1.0
    assert row["k2_auc"] == 1.0
