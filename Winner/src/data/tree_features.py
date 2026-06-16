"""Feature engineering for LightGBM tree models.

Each training sample = (context, target) pair.
Context: strikes 1..k of a rally.
Target: actionId / pointId / serverGetPoint of strike k+1.

Features are constructed as a flat dense vector per sample:
  - Last strike features (11 cols, raw category IDs)
  - Per-feature histograms over all context strikes
  - Last-2-strikes lookback features
  - Context meta (context_len, next_strikeNumber, next_strikeId)
  - Rally-level features
"""

from importlib import import_module
from pathlib import Path
from typing import Any

np: Any = import_module("numpy")
pd: Any = import_module("pandas")

from data.constants import CAT_VALUES, HIST_COLS, STRIKE_NUMBER_MAX


# Horizontal mirror mapping for 3x3 grid (1-3, 4-6, 7-9) and positions (1-3)
MIRROR_POINT = {0: 0, 1: 3, 2: 2, 3: 1, 4: 6, 5: 5, 6: 4, 7: 9, 8: 8, 9: 7}
MIRROR_POS = {0: 0, 1: 3, 2: 2, 3: 1}

# 2D Coordinates for PointId (x: width 0-2, y: depth 0-2)
POINT_COORDS = {
    0: (1.5, 1.5), 
    1: (0, 0), 2: (1, 0), 3: (2, 0),
    4: (0, 1), 5: (1, 1), 6: (2, 1),
    7: (0, 2), 8: (1, 2), 9: (2, 2)
}


def _get_coord(p):
    return POINT_COORDS.get(int(p), (1.5, 1.5))


def _mirror_p(p, h):
    """Mirror pointId if strike was a Backhand (handId=2)."""
    return MIRROR_POINT.get(int(p), int(p)) if int(h) == 2 else int(p)


def _mirror_pos(p, h):
    """Mirror positionId if strike was a Backhand."""
    return MIRROR_POS.get(int(p), int(p)) if int(h) == 2 else int(p)


def _infer_next_strike_id(last_strike_id):
    """Next strike's strikeId based on alternation rule."""
    if last_strike_id == 1:
        return 2
    return 4


def build_feature_row(context_df, target=None, is_training=False):
    """Build a flat feature dict for one sample.

    context_df: rows of the rally up to strike k (inclusive)
    target: optional dict with actionId, pointId, serverGetPoint (for training)
    is_training: if True, applies data augmentation (jittering, masking)
    """
    n = len(context_df)
    last = context_df.iloc[-1]
    second_last = context_df.iloc[-2] if n >= 2 else last

    feat = {}
    
    import numpy as np
    mask_history = is_training and np.random.rand() < 0.15

    for col in ["sex", "handId", "strengthId", "spinId", "pointId",
                "actionId", "positionId", "strikeId",
                "scoreSelf", "scoreOther", "strikeNumber"]:
        feat[f"last_{col}"] = int(last[col])

    for col in ["handId", "spinId", "pointId", "actionId", "strikeId"]:
        feat[f"prev_{col}"] = int(second_last[col])

    feat["context_len"] = n
    feat["next_strikeNumber"] = min(int(last["strikeNumber"]) + 1, STRIKE_NUMBER_MAX)
    feat["next_strikeId"] = _infer_next_strike_id(int(last["strikeId"]))

    # Iterate over known values only (skip always-zero bins for non-contiguous IDs)
    for col in HIST_COLS:
        vals = context_df[col].values
        values = CAT_VALUES[col]
        counts = {v: int((vals == v).sum()) for v in values}
        total = sum(counts.values()) or 1
        for v in values:
            feat[f"hist_{col}_{v}"] = 0 if mask_history else counts[v]
            feat[f"pct_{col}_{v}"] = 0.0 if mask_history else (counts[v] / total)

    feat["scoreSelf_max"] = int(context_df["scoreSelf"].max())
    feat["scoreOther_max"] = int(context_df["scoreOther"].max())
    feat["score_diff"] = int(last["scoreSelf"]) - int(last["scoreOther"])
    feat["strikeNumber_max"] = int(min(context_df["strikeNumber"].max(), STRIKE_NUMBER_MAX))

    # Avoid raw player IDs in tree features.
    feat["last_striker_side"] = int(last["strikeNumber"]) % 2

    lp_rel = _mirror_p(last["pointId"], last["handId"])
    lpos_rel = _mirror_pos(last["positionId"], last["handId"])
    pp_rel = _mirror_p(second_last["pointId"], second_last["handId"])
    
    feat["last_pointId_rel"] = lp_rel
    feat["last_positionId_rel"] = lpos_rel
    feat["prev_pointId_rel"] = pp_rel

    feat["last_depth_zone"] = (lp_rel - 1) // 3 if lp_rel > 0 else -1
    feat["last_width_zone"] = (lp_rel - 1) % 3 if lp_rel > 0 else -1

    c_last = _get_coord(last["pointId"])
    c_prev = _get_coord(second_last["pointId"])
    dx = abs(c_last[0] - c_prev[0])
    dy = abs(c_last[1] - c_prev[1])
    
    if is_training:
        dx += np.random.normal(0, 0.1)
        dy += np.random.normal(0, 0.1)
        
    feat["disp_x"] = dx
    feat["disp_y"] = dy
    feat["manhattan_dist"] = dx + dy

    vals_a = context_df["actionId"].values
    vals_p = context_df["pointId"].values
    vals_s = context_df["spinId"].values
    vals_r = context_df["strengthId"].values
    vals_h = context_df["handId"].values
    vals_sid = context_df["strikeId"].values

    s_self = int(last["scoreSelf"])
    s_other = int(last["scoreOther"])
    feat["score_total"] = s_self + s_other
    feat["score_max"] = max(s_self, s_other)
    feat["score_min"] = min(s_self, s_other)
    feat["score_leading"] = int(s_self > s_other)
    feat["is_deuce"] = int(s_self >= 10 and s_other >= 10 and abs(s_self - s_other) <= 1)
    feat["is_match_point"] = int((s_self >= 10 and s_self - s_other >= 1)
                                   or (s_other >= 10 and s_other - s_self >= 1))
    feat["is_close_game"] = int(s_self + s_other >= 15 and abs(s_self - s_other) <= 2)

    action_changes = int((np.diff(vals_a) != 0).sum()) if n >= 2 else 0
    feat["action_change_count"] = action_changes
    feat["action_change_rate"] = action_changes / max(n - 1, 1)

    feat["unique_actions"] = int(len(set(vals_a)))
    feat["unique_points"] = int(len(set(vals_p)))
    feat["unique_spins"] = int(len(set(vals_s)))

    streak = 1
    for j in range(len(vals_a) - 2, -1, -1):
        if vals_a[j] == vals_a[-1]:
            streak += 1
        else:
            break
    feat["consecutive_same_action"] = streak

    feat["spin_max"] = int(vals_s.max())
    feat["spin_mean"] = float(vals_s.mean())
    feat["strength_max"] = int(vals_r.max())
    feat["strength_mean"] = float(vals_r.mean())

    feat["phase_early"] = int(n <= 2)
    feat["phase_mid"] = int(3 <= n <= 5)
    feat["phase_long"] = int(n >= 6)

    first = context_df.iloc[0]
    feat["serve_actionId"] = int(first["actionId"])
    feat["serve_pointId"] = int(first["pointId"])
    feat["serve_spinId"] = int(first["spinId"])
    feat["serve_strengthId"] = int(first["strengthId"])
    feat["serve_handId"] = int(first["handId"])

    if n >= 2:
        rcv = context_df.iloc[1]
        feat["recv_actionId"] = int(rcv["actionId"])
        feat["recv_pointId"] = int(rcv["pointId"])
        feat["recv_spinId"] = int(rcv["spinId"])
        feat["recv_handId"] = int(rcv["handId"])
    else:
        feat["recv_actionId"] = 0
        feat["recv_pointId"] = 0
        feat["recv_spinId"] = 0
        feat["recv_handId"] = 0

    feat["last_handId_x_strikeId"] = int(last["handId"]) * 10 + int(last["strikeId"])
    feat["last_spin_x_strength"] = int(last["spinId"]) * 10 + int(last["strengthId"])
    feat["last_pointId_x_handId"] = int(last["pointId"]) * 10 + int(last["handId"])
    feat["last_spin_x_str_x_pt"] = int(last["spinId"]) * 100 + int(last["strengthId"]) * 10 + lp_rel

    if n >= 2:
        feat["prev_to_last_action"] = int(second_last["actionId"]) * 100 + int(last["actionId"])
        feat["prev_to_last_point"] = int(second_last["pointId"]) * 100 + int(last["pointId"])
        feat["spin_transition"] = int(second_last["spinId"]) * 10 + int(last["spinId"])
        feat["strength_transition"] = int(second_last["strengthId"]) * 10 + int(last["strengthId"])
    else:
        feat["prev_to_last_action"] = -1
        feat["prev_to_last_point"] = -1
        feat["spin_transition"] = -1
        feat["strength_transition"] = -1

    sid3 = vals_sid[-3:] if n >= 3 else np.concatenate([np.zeros(3 - n, dtype=int), vals_sid])
    feat["strikeId_last3_code"] = int(sid3[0]) * 100 + int(sid3[1]) * 10 + int(sid3[2])

    if "numberGame" in context_df.columns:
        feat["numberGame"] = int(last["numberGame"])
    if "rally_id" in context_df.columns:
        feat["rally_id"] = int(last["rally_id"])

    if target is not None:
        feat["target_action"] = target["actionId"]
        feat["target_point"] = target["pointId"]
        feat["target_winner"] = target["serverGetPoint"]

    return feat


ONEHOT_COLS = {
    "last_sex": "sex", "last_handId": "handId", "last_strengthId": "strengthId",
    "last_spinId": "spinId", "last_pointId": "pointId", "last_actionId": "actionId",
    "last_positionId": "positionId", "last_strikeId": "strikeId",
    "prev_handId": "handId", "prev_spinId": "spinId", "prev_pointId": "pointId",
    "prev_actionId": "actionId", "prev_strikeId": "strikeId",
    "next_strikeId": "strikeId",
    "serve_actionId": "actionId", "serve_pointId": "pointId",
    "serve_spinId": "spinId", "serve_strengthId": "strengthId", "serve_handId": "handId",
    "recv_actionId": "actionId", "recv_pointId": "pointId",
    "recv_spinId": "spinId", "recv_handId": "handId",
}


def expand_onehot(df):
    """One-hot encode simple categorical integer columns (in-place, returns df).

    Uses CAT_VALUES as the exhaustive value set so train/test column layouts
    match even if test lacks some values. Interaction codes (e.g.
    last_pointId_x_handId) are left as int — their cardinality is too high.
    """
    new_cols = {}
    cols_to_drop = []
    for col, base in ONEHOT_COLS.items():
        if col not in df.columns:
            continue
        vals = CAT_VALUES[base]
        arr = df[col].values
        for v in vals:
            new_cols[f"{col}_oh_{v}"] = (arr == v).astype(np.int8)
        cols_to_drop.append(col)
    df = df.drop(columns=cols_to_drop)
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def build_train_features(train_csv, use_all_positions=True, max_rally_length=None):
    """Scan train CSV and build feature rows for all valid (context, target) pairs.

    Args:
      use_all_positions: if True, each rally of length N → N-1 samples.
      max_rally_length: if set, drop rallies with strike count > this value
        Long rallies can be dropped when a bounded training set is needed.
    """
    df = pd.read_csv(train_csv)
    df["strikeNumber"] = df["strikeNumber"].clip(0, STRIKE_NUMBER_MAX)

    rows = []
    n_dropped_long = 0
    for rally_uid, group in df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        n = len(group)
        if n < 2:
            continue
        if max_rally_length is not None and n > max_rally_length:
            n_dropped_long += 1
            continue

        # Valid target positions exclude invalid pointId=0 labels.
        valid_ks = [k for k in range(1, n) if group["pointId"].iloc[k] != 0]
        if not valid_ks:
            continue

        ks_to_use = valid_ks if use_all_positions else [valid_ks[-1]]

        match_id = int(group["match"].iloc[0])

        for k in ks_to_use:
            context = group.iloc[:k]
            target = {
                "actionId": int(group["actionId"].iloc[k]),
                "pointId": int(group["pointId"].iloc[k]),
                "serverGetPoint": int(group["serverGetPoint"].iloc[0]),
            }
            feat = build_feature_row(context, target, is_training=True)
            feat["rally_uid"] = int(rally_uid)
            feat["match"] = match_id
            rows.append(feat)

    if max_rally_length is not None:
        print(f"[FILTER] Dropped {n_dropped_long} rallies with length > {max_rally_length}")
    return pd.DataFrame(rows)


def build_train_features_from_artifacts(
    clean_rows_csv: str | Path,
    prefix_samples_csv: str | Path,
    point_target_policy: str = "drop_invalid",
):
    """Build the Tree training table from dataset-builder artifacts.

    回傳欄位維持 trainer 期待：features + `rally_uid`, `match`, `fold`,
    `target_action`, `target_point`, `target_winner`。不輸出 label/mask 欄位，
    且 trainer 會將 `fold` 視為 meta 欄位而非模型輸入。
    """
    raise NotImplementedError(
        "Use build_short_prefix_features.py "
        "for winner LGBM/GNN data preparation."
    )


def build_test_features(test_csv, player_style_stats=None, online_blend_smooth=0.0):
    """Build feature rows for test — all strikes are context, predict next.

    Args:
        online_blend_smooth: forwarded to ``build_test_player_style_features``.
            When > 0, mixes train-time player style with each rally's own
            observed strokes.
    """
    df = pd.read_csv(test_csv)
    df["strikeNumber"] = df["strikeNumber"].clip(0, STRIKE_NUMBER_MAX)

    rows = []
    for rally_uid, group in df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        feat = build_feature_row(group, target=None)
        feat["rally_uid"] = int(rally_uid)
        rows.append(feat)

    features = pd.DataFrame(rows)
    if player_style_stats is not None:
        raise NotImplementedError("Player-style test features are outside this LGBM+GNN winner package.")
    return features
