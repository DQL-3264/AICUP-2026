"""Fold-local long-prefix winner priors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from long_prefix.sequence_winner_context import CONTEXT_FIELDS


STRICT_ATTACK_ACTIONS = {2, 3, 4, 5, 6, 7}
AGGRESSIVE_ACTIONS = {1, 2, 3, 4, 5, 6, 7}
KILL_ACTION = 3

TACTICAL_CONTEXT_FIELDS = [
    "first_attack_side",
    "first_attack_action_group",
    "first_attack_strike_bin",
    "first_aggr_side",
    "first_aggr_action_group",
    "first_aggr_strike_bin",
    "last_aggr_side",
    "server_attack_count",
    "receiver_attack_count",
    "server_aggr_count",
    "receiver_aggr_count",
    "attack_balance_bin",
    "aggr_balance_bin",
    "server_kill_seen",
    "receiver_kill_seen",
]


@dataclass(frozen=True)
class PriorResult:
    p_hmm: np.ndarray
    hmm_support: np.ndarray
    hmm_backoff_level: np.ndarray
    p_player: np.ndarray


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-values))


def logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def blend_equal_logit(*probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    stacked = np.vstack([logit(prob, eps=eps) for prob in probs])
    return sigmoid(stacked.mean(axis=0))


def build_prefix_frame(clean_rows: pd.DataFrame, prefix_samples: pd.DataFrame) -> pd.DataFrame:
    clean = clean_rows.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    grouped = {int(uid): group.reset_index(drop=True) for uid, group in clean.groupby("rally_uid", sort=False)}
    rows: list[dict[str, Any]] = []
    for sample_idx, row in prefix_samples.reset_index(drop=True).iterrows():
        prefix_len = int(row["prefix_len"])
        if prefix_len < 3:
            continue
        rally_uid = int(row["rally_uid"])
        group = grouped[rally_uid].iloc[:prefix_len].reset_index(drop=True)
        last = group.iloc[-1]
        prev = group.iloc[-2]
        serve = group.iloc[0]
        phase = _phase(prefix_len)
        tactical = _prefix_tactical_features(group)
        rows.append(
            {
                "sample_idx": int(sample_idx),
                "rally_uid": rally_uid,
                "match": int(row["match"]),
                "fold": int(row["fold"]),
                "prefix_len": prefix_len,
                "yR": float(row["label_serverGetPoint"]),
                "phase": phase,
                "last_action": int(last["actionId"]),
                "last_point_zone": _point_zone(int(last["pointId"])),
                "last_spin": int(last["spinId"]),
                "last_strength": int(last["strengthId"]),
                "prev_action": int(prev["actionId"]),
                "prev_point_zone": _point_zone(int(prev["pointId"])),
                "serve_spin": int(serve["spinId"]),
                "serve_point_zone": _point_zone(int(serve["pointId"])),
                **tactical,
            }
        )
    return pd.DataFrame(rows)


def build_inference_prefix_frame(test_rows: pd.DataFrame) -> pd.DataFrame:
    """Build long-prefix state rows for unlabeled test rallies."""
    clean = test_rows.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for sample_idx, (rally_uid, group) in enumerate(clean.groupby("rally_uid", sort=False)):
        group = group.reset_index(drop=True)
        prefix_len = len(group)
        if prefix_len < 3:
            continue
        last = group.iloc[-1]
        prev = group.iloc[-2]
        serve = group.iloc[0]
        rows.append(
            {
                "sample_idx": int(sample_idx),
                "rally_uid": int(rally_uid),
                "match": int(serve.get("match", -1)),
                "fold": -1,
                "prefix_len": prefix_len,
                "yR": np.nan,
                "phase": _phase(prefix_len),
                "last_action": int(last["actionId"]),
                "last_point_zone": _point_zone(int(last["pointId"])),
                "last_spin": int(last["spinId"]),
                "last_strength": int(last["strengthId"]),
                "prev_action": int(prev["actionId"]),
                "prev_point_zone": _point_zone(int(prev["pointId"])),
                "serve_spin": int(serve["spinId"]),
                "serve_point_zone": _point_zone(int(serve["pointId"])),
                **_prefix_tactical_features(group),
            }
        )
    return pd.DataFrame(rows)


def project_fold_local_priors(prefix_frame: pd.DataFrame, eval_context: pd.DataFrame, *, alpha: float = 8.0, min_count: int = 8) -> PriorResult:
    fold_values = prefix_frame["fold"].astype(int).to_numpy()
    y = prefix_frame["yR"].astype(float).to_numpy()
    p_hmm = np.zeros(len(prefix_frame), dtype=np.float64)
    support = np.zeros(len(prefix_frame), dtype=np.int32)
    backoff = np.zeros(len(prefix_frame), dtype=np.int8)
    p_player = np.zeros(len(prefix_frame), dtype=np.float64)

    ctx_names = list(CONTEXT_FIELDS)
    ctx = eval_context[ctx_names].to_numpy(dtype=np.float64)
    ctx_index = {name: idx for idx, name in enumerate(ctx_names)}
    bt_prob = sigmoid(ctx[:, ctx_index["beta_diff"]])
    observed = np.clip(ctx[:, ctx_index["srv_observed_winrate"]], 1e-6, 1.0 - 1e-6)
    srv_total = np.clip(ctx[:, ctx_index["srv_winrate_total"]], 1e-6, 1.0 - 1e-6)
    p_player[:] = np.clip(0.45 * bt_prob + 0.35 * observed + 0.20 * srv_total, 1e-6, 1.0 - 1e-6)

    for fold in sorted(prefix_frame["fold"].astype(int).unique()):
        train_mask = fold_values != fold
        val_mask = fold_values == fold
        tables = _fit_hmm_tables(prefix_frame.loc[train_mask], y[train_mask], alpha=alpha, min_count=min_count)
        priors, supports, levels = _project_hmm(prefix_frame.loc[val_mask], tables)
        p_hmm[val_mask] = priors
        support[val_mask] = supports
        backoff[val_mask] = levels
    return PriorResult(p_hmm=p_hmm, hmm_support=support, hmm_backoff_level=backoff, p_player=p_player)


def project_full_priors(
    train_prefix_frame: pd.DataFrame,
    inference_prefix_frame: pd.DataFrame,
    inference_context: pd.DataFrame,
    *,
    alpha: float = 8.0,
    min_count: int = 8,
) -> PriorResult:
    """Project priors for inference using all training prefix states."""
    y = train_prefix_frame["yR"].astype(float).to_numpy()
    tables = _fit_hmm_tables(train_prefix_frame, y, alpha=alpha, min_count=min_count)
    p_hmm, support, backoff = _project_hmm(inference_prefix_frame, tables)

    ctx_names = list(CONTEXT_FIELDS)
    ctx = inference_context[ctx_names].to_numpy(dtype=np.float64)
    ctx_index = {name: idx for idx, name in enumerate(ctx_names)}
    bt_prob = sigmoid(ctx[:, ctx_index["beta_diff"]])
    observed = np.clip(ctx[:, ctx_index["srv_observed_winrate"]], 1e-6, 1.0 - 1e-6)
    srv_total = np.clip(ctx[:, ctx_index["srv_winrate_total"]], 1e-6, 1.0 - 1e-6)
    p_player = np.clip(0.45 * bt_prob + 0.35 * observed + 0.20 * srv_total, 1e-6, 1.0 - 1e-6)
    return PriorResult(p_hmm=p_hmm, hmm_support=support, hmm_backoff_level=backoff, p_player=p_player)


def _phase(prefix_len: int) -> str:
    if prefix_len <= 5:
        return "3_5"
    if prefix_len <= 9:
        return "6_9"
    return "10p"


def _point_zone(point_id: int) -> int:
    if point_id <= 0:
        return 0
    if point_id <= 3:
        return 1
    if point_id <= 6:
        return 2
    return 3


def _side_code(player_id: int, server_id: int) -> int:
    return 1 if int(player_id) == int(server_id) else -1


def _action_group(action_id: int) -> int:
    if action_id == 1:
        return 1
    if action_id == KILL_ACTION:
        return 3
    if action_id in STRICT_ATTACK_ACTIONS:
        return 2
    return 0


def _strike_bin(strike_number: int) -> int:
    if strike_number <= 0:
        return 0
    if strike_number == 2:
        return 1
    if strike_number == 3:
        return 2
    if strike_number <= 5:
        return 3
    return 4


def _balance_bin(server_count: int, receiver_count: int) -> int:
    diff = int(server_count) - int(receiver_count)
    if diff > 0:
        return 1
    if diff < 0:
        return -1
    return 0


def _first_action_features(group: pd.DataFrame, actions: set[int], server_id: int) -> tuple[int, int, int]:
    hits = group.loc[group["actionId"].astype(int).isin(actions)]
    if hits.empty:
        return 0, 0, 0
    hit = hits.iloc[0]
    action_id = int(hit["actionId"])
    return (
        _side_code(int(hit["gamePlayerId"]), server_id),
        _action_group(action_id),
        _strike_bin(int(hit["strikeNumber"])),
    )


def _prefix_tactical_features(group: pd.DataFrame) -> dict[str, int]:
    server_id = int(group.iloc[0]["gamePlayerId"])
    attack_side, attack_group, attack_strike = _first_action_features(group, STRICT_ATTACK_ACTIONS, server_id)
    aggr_side, aggr_group, aggr_strike = _first_action_features(group, AGGRESSIVE_ACTIONS, server_id)
    attack_rows = group.loc[group["actionId"].astype(int).isin(STRICT_ATTACK_ACTIONS)]
    aggr_rows = group.loc[group["actionId"].astype(int).isin(AGGRESSIVE_ACTIONS)]
    kill_rows = group.loc[group["actionId"].astype(int) == KILL_ACTION]

    def count_side(rows: pd.DataFrame, side: int) -> int:
        if rows.empty:
            return 0
        return sum(1 for player_id in rows["gamePlayerId"] if _side_code(int(player_id), server_id) == side)

    server_attack = count_side(attack_rows, 1)
    receiver_attack = count_side(attack_rows, -1)
    server_aggr = count_side(aggr_rows, 1)
    receiver_aggr = count_side(aggr_rows, -1)
    if aggr_rows.empty:
        last_aggr_side = 0
    else:
        last_aggr_side = _side_code(int(aggr_rows.iloc[-1]["gamePlayerId"]), server_id)
    return {
        "first_attack_side": attack_side,
        "first_attack_action_group": attack_group,
        "first_attack_strike_bin": attack_strike,
        "first_aggr_side": aggr_side,
        "first_aggr_action_group": aggr_group,
        "first_aggr_strike_bin": aggr_strike,
        "last_aggr_side": last_aggr_side,
        "server_attack_count": server_attack,
        "receiver_attack_count": receiver_attack,
        "server_aggr_count": server_aggr,
        "receiver_aggr_count": receiver_aggr,
        "attack_balance_bin": _balance_bin(server_attack, receiver_attack),
        "aggr_balance_bin": _balance_bin(server_aggr, receiver_aggr),
        "server_kill_seen": int(count_side(kill_rows, 1) > 0),
        "receiver_kill_seen": int(count_side(kill_rows, -1) > 0),
    }


def _state_keys(row: pd.Series) -> list[tuple[Any, ...]]:
    return [
        (
            "attack_last2",
            row["phase"],
            int(row["first_aggr_side"]),
            int(row["first_aggr_action_group"]),
            int(row["first_aggr_strike_bin"]),
            int(row["last_aggr_side"]),
            int(row["attack_balance_bin"]),
            int(row["prev_action"]),
            int(row["last_action"]),
        ),
        (
            "attack_summary",
            row["phase"],
            int(row["first_aggr_side"]),
            int(row["first_aggr_action_group"]),
            int(row["aggr_balance_bin"]),
            int(row["server_kill_seen"]),
            int(row["receiver_kill_seen"]),
        ),
        (
            "strict_attack_summary",
            row["phase"],
            int(row["first_attack_side"]),
            int(row["first_attack_action_group"]),
            int(row["first_attack_strike_bin"]),
        ),
        (
            "last2",
            row["phase"],
            int(row["prev_action"]),
            int(row["prev_point_zone"]),
            int(row["last_action"]),
            int(row["last_point_zone"]),
            int(row["serve_spin"]),
            int(row["serve_point_zone"]),
        ),
        ("last2_basic", row["phase"], int(row["prev_action"]), int(row["last_action"])),
        ("last1", row["phase"], int(row["last_action"]), int(row["last_point_zone"])),
        ("phase", row["phase"]),
        ("global",),
    ]


def _fit_hmm_tables(frame: pd.DataFrame, y: np.ndarray, *, alpha: float, min_count: int) -> dict[tuple[Any, ...], tuple[float, int]]:
    global_rate = float((y.sum() + alpha * 0.5) / (len(y) + alpha)) if len(y) else 0.5
    accum: dict[tuple[Any, ...], list[float]] = {}
    for row, target in zip(frame.itertuples(index=False), y, strict=True):
        series = pd.Series(row._asdict())
        for key in _state_keys(series):
            bucket = accum.setdefault(key, [0.0, 0.0])
            bucket[0] += float(target)
            bucket[1] += 1.0
    out: dict[tuple[Any, ...], tuple[float, int]] = {("global",): (global_rate, int(len(y)))}
    for key, (wins, count) in accum.items():
        if key == ("global",):
            continue
        n = int(count)
        if n < min_count:
            continue
        out[key] = (float((wins + alpha * global_rate) / (count + alpha)), n)
    return out


def _project_hmm(frame: pd.DataFrame, tables: dict[tuple[Any, ...], tuple[float, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    priors = np.zeros(len(frame), dtype=np.float64)
    supports = np.zeros(len(frame), dtype=np.int32)
    levels = np.zeros(len(frame), dtype=np.int8)
    for out_idx, (_, row) in enumerate(frame.iterrows()):
        for level, key in enumerate(_state_keys(row)):
            if key in tables:
                priors[out_idx], supports[out_idx] = tables[key]
                levels[out_idx] = level
                break
    return priors, supports, levels
