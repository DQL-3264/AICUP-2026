"""Fold-local tactical winner priors for short-prefix rows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


AGGRESSIVE_ACTIONS = {1, 2, 3, 4, 5, 6, 7}
STRICT_ATTACK_ACTIONS = {2, 3, 4, 5, 6, 7}
KILL_ACTION = 3
KEY_COLUMNS = ["rally_uid", "fold", "target_strikeNumber"]


@dataclass(frozen=True)
class AggressionProjection:
    p_aggression: np.ndarray
    support: np.ndarray
    backoff_level: np.ndarray
    server_first_aggr_rate: np.ndarray
    receiver_first_aggr_rate: np.ndarray
    server_kill_rate: np.ndarray
    receiver_kill_rate: np.ndarray
    recv_is_aggressive: np.ndarray
    recv_is_attack: np.ndarray
    recv_is_kill: np.ndarray


def load_short_feature_rows(feature_dir: Path, k: int) -> pd.DataFrame:
    frame = pd.read_pickle(feature_dir / f"firstk_features_k{k}.pkl").reset_index(drop=True)
    frame = frame.loc[frame["target_strikeNumber"].astype(int) == k + 1].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"no rows for k={k}")
    return frame


def build_fold_local_aggression_projection(
    features: pd.DataFrame,
    train_csv: pd.DataFrame,
    *,
    k: int,
    alpha: float = 8.0,
    min_count: int = 8,
) -> AggressionProjection:
    n_rows = len(features)
    p_aggression = np.zeros(n_rows, dtype=np.float64)
    support = np.zeros(n_rows, dtype=np.int32)
    backoff_level = np.zeros(n_rows, dtype=np.int8)
    server_first_aggr_rate = np.zeros(n_rows, dtype=np.float64)
    receiver_first_aggr_rate = np.zeros(n_rows, dtype=np.float64)
    server_kill_rate = np.zeros(n_rows, dtype=np.float64)
    receiver_kill_rate = np.zeros(n_rows, dtype=np.float64)
    recv_is_aggressive = np.zeros(n_rows, dtype=np.float64)
    recv_is_attack = np.zeros(n_rows, dtype=np.float64)
    recv_is_kill = np.zeros(n_rows, dtype=np.float64)

    fold_values = features["fold"].astype(int).to_numpy()
    for fold in sorted(features["fold"].astype(int).unique()):
        mask = fold_values == fold
        train_uids = features.loc[~mask, "rally_uid"].astype(int).unique()
        train_rows = train_csv.loc[train_csv["rally_uid"].astype(int).isin(set(train_uids))]
        tables = _fit_tables(train_rows, k=k, alpha=alpha, min_count=min_count)
        projection = _project(features.loc[mask], tables, k=k)
        p_aggression[mask] = projection.p_aggression
        support[mask] = projection.support
        backoff_level[mask] = projection.backoff_level
        server_first_aggr_rate[mask] = projection.server_first_aggr_rate
        receiver_first_aggr_rate[mask] = projection.receiver_first_aggr_rate
        server_kill_rate[mask] = projection.server_kill_rate
        receiver_kill_rate[mask] = projection.receiver_kill_rate
        recv_is_aggressive[mask] = projection.recv_is_aggressive
        recv_is_attack[mask] = projection.recv_is_attack
        recv_is_kill[mask] = projection.recv_is_kill
    return AggressionProjection(
        p_aggression=p_aggression,
        support=support,
        backoff_level=backoff_level,
        server_first_aggr_rate=server_first_aggr_rate,
        receiver_first_aggr_rate=receiver_first_aggr_rate,
        server_kill_rate=server_kill_rate,
        receiver_kill_rate=receiver_kill_rate,
        recv_is_aggressive=recv_is_aggressive,
        recv_is_attack=recv_is_attack,
        recv_is_kill=recv_is_kill,
    )


def build_full_aggression_projection(
    features: pd.DataFrame,
    train_csv: pd.DataFrame,
    *,
    k: int,
    alpha: float = 8.0,
    min_count: int = 8,
) -> AggressionProjection:
    """Project aggression priors using all available train rows.

    This is intended for test/inference. Validation should use
    `build_fold_local_aggression_projection` to avoid fold leakage.
    """
    tables = _fit_tables(train_csv, k=k, alpha=alpha, min_count=min_count)
    return _project(features.reset_index(drop=True), tables, k=k)


def projection_frame(features: pd.DataFrame, projection: AggressionProjection) -> pd.DataFrame:
    out = features[KEY_COLUMNS].copy()
    out["p_aggression"] = projection.p_aggression
    out["aggression_support"] = projection.support
    out["aggression_backoff_level"] = projection.backoff_level
    out["server_first_aggr_rate"] = projection.server_first_aggr_rate
    out["receiver_first_aggr_rate"] = projection.receiver_first_aggr_rate
    out["server_kill_rate"] = projection.server_kill_rate
    out["receiver_kill_rate"] = projection.receiver_kill_rate
    out["recv_is_aggressive"] = projection.recv_is_aggressive
    out["recv_is_attack"] = projection.recv_is_attack
    out["recv_is_kill"] = projection.recv_is_kill
    return out


def _fit_tables(train_rows: pd.DataFrame, *, k: int, alpha: float, min_count: int) -> dict[str, Any]:
    events = _build_events(train_rows)
    global_rate = float((events["serverGetPoint"].sum() + alpha * 0.5) / (len(events) + alpha)) if len(events) else 0.5
    tables: dict[str, Any] = {"global": _aggregate(events, global_rate, alpha, min_count)}
    for key_name in ["s1", "s2", "s2_tactical"]:
        if key_name in events.columns:
            tables[key_name] = {
                key: _aggregate(group, global_rate, alpha, min_count)
                for key, group in events.groupby(key_name, sort=False)
            }
    return tables


def _aggregate(group: pd.DataFrame, global_rate: float, alpha: float, min_count: int) -> dict[str, float | int]:
    n = int(len(group))
    used = n >= min_count
    denom = n + alpha
    return {
        "p_winner": float((group["serverGetPoint"].sum() + alpha * global_rate) / denom) if used else global_rate,
        "support": n if used else 0,
        "server_first_aggr_rate": _smoothed_mean(group["server_first_aggr"], 0.5, alpha) if used else 0.5,
        "receiver_first_aggr_rate": _smoothed_mean(group["receiver_first_aggr"], 0.5, alpha) if used else 0.5,
        "server_kill_rate": _smoothed_mean(group["server_kill"], 0.5, alpha) if used else 0.5,
        "receiver_kill_rate": _smoothed_mean(group["receiver_kill"], 0.5, alpha) if used else 0.5,
    }


def _smoothed_mean(values: pd.Series, prior: float, alpha: float) -> float:
    return float((values.astype(float).sum() + alpha * prior) / (len(values) + alpha)) if len(values) else prior


def _project(features: pd.DataFrame, tables: dict[str, Any], *, k: int) -> AggressionProjection:
    rows = []
    for _, row in features.iterrows():
        if k == 1:
            keys = [("s1", _s1_key(row)), ("global", "global")]
        elif k == 2:
            keys = [("s2_tactical", _s2_tactical_key(row)), ("s2", _s2_key(row)), ("s1", _s1_from_k2_row(row)), ("global", "global")]
        else:
            raise ValueError(f"short aggression supports only k=1/2, got {k}")
        record = None
        level = 0
        for level, (table_name, key) in enumerate(keys):
            table = tables[table_name]
            if table_name == "global":
                record = table
                break
            if key in table:
                record = table[key]
                break
        if record is None:
            record = tables["global"]
        recv_action = int(row.get("last_actionId", 0)) if k == 2 else 0
        rows.append(
            {
                "p_aggression": float(record["p_winner"]),
                "support": int(record["support"]),
                "backoff_level": int(level),
                "server_first_aggr_rate": float(record["server_first_aggr_rate"]),
                "receiver_first_aggr_rate": float(record["receiver_first_aggr_rate"]),
                "server_kill_rate": float(record["server_kill_rate"]),
                "receiver_kill_rate": float(record["receiver_kill_rate"]),
                "recv_is_aggressive": float(recv_action in AGGRESSIVE_ACTIONS),
                "recv_is_attack": float(recv_action in STRICT_ATTACK_ACTIONS),
                "recv_is_kill": float(recv_action == KILL_ACTION),
            }
        )
    frame = pd.DataFrame(rows)
    return AggressionProjection(
        p_aggression=frame["p_aggression"].to_numpy(dtype=np.float64),
        support=frame["support"].to_numpy(dtype=np.int32),
        backoff_level=frame["backoff_level"].to_numpy(dtype=np.int8),
        server_first_aggr_rate=frame["server_first_aggr_rate"].to_numpy(dtype=np.float64),
        receiver_first_aggr_rate=frame["receiver_first_aggr_rate"].to_numpy(dtype=np.float64),
        server_kill_rate=frame["server_kill_rate"].to_numpy(dtype=np.float64),
        receiver_kill_rate=frame["receiver_kill_rate"].to_numpy(dtype=np.float64),
        recv_is_aggressive=frame["recv_is_aggressive"].to_numpy(dtype=np.float64),
        recv_is_attack=frame["recv_is_attack"].to_numpy(dtype=np.float64),
        recv_is_kill=frame["recv_is_kill"].to_numpy(dtype=np.float64),
    )


def _build_events(train_rows: pd.DataFrame) -> pd.DataFrame:
    events = []
    clean = train_rows.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)
    for rally_uid, group in clean.groupby("rally_uid", sort=False):
        group = group.reset_index(drop=True)
        if group.empty:
            continue
        serve = group.iloc[0]
        receive = group.iloc[1] if len(group) >= 2 else None
        server_id = int(serve["gamePlayerId"])
        first_aggr = _first_side(group, AGGRESSIVE_ACTIONS, server_id)
        first_kill = _first_side(group, {KILL_ACTION}, server_id)
        event: dict[str, Any] = {
            "rally_uid": int(rally_uid),
            "serverGetPoint": int(serve["serverGetPoint"]),
            "s1": _serve_key(serve),
            "server_first_aggr": int(first_aggr == 1),
            "receiver_first_aggr": int(first_aggr == -1),
            "server_kill": int(first_kill == 1),
            "receiver_kill": int(first_kill == -1),
        }
        if receive is not None:
            event["s2"] = _s2_key_from_rows(serve, receive)
            event["s2_tactical"] = _s2_tactical_key_from_rows(serve, receive)
        events.append(event)
    return pd.DataFrame(events)


def _first_side(group: pd.DataFrame, actions: set[int], server_id: int) -> int:
    hits = group.loc[group["actionId"].astype(int).isin(actions)]
    if hits.empty:
        return 0
    hitter = int(hits.iloc[0]["gamePlayerId"])
    return 1 if hitter == server_id else -1


def _zone(point_id: int) -> int:
    point_id = int(point_id)
    if point_id <= 0:
        return 0
    if point_id <= 3:
        return 1
    if point_id <= 6:
        return 2
    return 3


def _action_group(action_id: int) -> int:
    action_id = int(action_id)
    if action_id == 1:
        return 1
    if action_id == KILL_ACTION:
        return 3
    if action_id in STRICT_ATTACK_ACTIONS:
        return 2
    return 0


def _serve_key(row: pd.Series) -> tuple[int, int, int, int, int]:
    return (int(row["actionId"]), int(row["spinId"]), int(row["strengthId"]), _zone(int(row["pointId"])), int(row["handId"]))


def _s1_key(row: pd.Series) -> tuple[int, int, int, int, int]:
    return (int(row["last_actionId"]), int(row["last_spinId"]), int(row["last_strengthId"]), _zone(int(row["last_pointId"])), int(row["last_handId"]))


def _s1_from_k2_row(row: pd.Series) -> tuple[int, int, int, int, int]:
    return (int(row["prev_actionId"]), int(row["prev_spinId"]), 0, _zone(int(row["prev_pointId"])), int(row["prev_handId"]))


def _s2_key(row: pd.Series) -> tuple[int, int, int, int, int, int]:
    return (int(row["prev_spinId"]), _zone(int(row["prev_pointId"])), int(row["last_actionId"]), _zone(int(row["last_pointId"])), int(row["prev_handId"]), int(row["last_handId"]))


def _s2_tactical_key(row: pd.Series) -> tuple[int, int, int, int, int, int]:
    return (int(row["prev_spinId"]), _zone(int(row["prev_pointId"])), _action_group(int(row["last_actionId"])), _zone(int(row["last_pointId"])), int(row["prev_handId"]), int(row["last_handId"]))


def _s2_key_from_rows(serve: pd.Series, receive: pd.Series) -> tuple[int, int, int, int, int, int]:
    return (int(serve["spinId"]), _zone(int(serve["pointId"])), int(receive["actionId"]), _zone(int(receive["pointId"])), int(serve["handId"]), int(receive["handId"]))


def _s2_tactical_key_from_rows(serve: pd.Series, receive: pd.Series) -> tuple[int, int, int, int, int, int]:
    return (int(serve["spinId"]), _zone(int(serve["pointId"])), _action_group(int(receive["actionId"])), _zone(int(receive["pointId"])), int(serve["handId"]), int(receive["handId"]))
