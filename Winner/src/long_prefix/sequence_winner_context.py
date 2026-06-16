"""Fold-safe player context features for prefix>=3 sequence winner models.

The functions here deliberately separate OOF train context from test context:
validation fold samples receive player/matchup statistics fit only on the other
folds, while test samples use a bundle fit on the full training set.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression


BASE_CONTEXT_FIELDS = [
    "sex",
    "numberGame",
    "scoreSelf",
    "scoreOther",
    "score_diff",
    "score_sum",
    "is_deuce",
    "is_close_score",
    "prefix_len",
]

PLAYER_CONTEXT_FIELDS = [
    "srv_beta",
    "rcv_beta",
    "beta_diff",
    "srv_winrate_total",
    "rcv_winrate_total",
    "srv_winrate_as_server",
    "rcv_winrate_as_receiver",
    "srv_n_total",
    "rcv_n_total",
    "srv_unseen",
    "rcv_unseen",
    "srv_wilson_lb",
    "srv_wilson_ub",
    "rcv_wilson_lb",
    "rcv_wilson_ub",
    "srv_recent_form",
    "rcv_recent_form",
    "pair_seen",
    "pair_n",
    "srv_observed_winrate",
    "pair_BTdiff_x_n",
    "ratio_obs_vs_BT",
]

CONTEXT_FIELDS = BASE_CONTEXT_FIELDS + PLAYER_CONTEXT_FIELDS


@dataclass(frozen=True)
class PlayerProfile:
    n_as_srv: int
    n_as_rcv: int
    n_total: int
    winrate_as_srv: float
    winrate_as_rcv: float
    winrate_total: float
    wilson_lb_srv: float
    wilson_ub_srv: float
    wilson_lb_rcv: float
    wilson_ub_rcv: float
    recent_form_last20: float
    unseen: int


@dataclass(frozen=True)
class MatchupProfile:
    pair_n_total: int
    pair_seen: int
    winrate_low_serves_high: float
    winrate_high_serves_low: float


@dataclass(frozen=True)
class PlayerContextBundle:
    beta_by_player: dict[int, float]
    profiles: dict[int, PlayerProfile]
    matchups: dict[tuple[int, int], MatchupProfile]
    global_server_winrate: float

    def vector_for(self, serve_row: pd.Series, prefix_len: int) -> np.ndarray:
        """Return context vector for a rally prefix serve row."""
        score_self = float(serve_row.get("scoreSelf", 0.0))
        score_other = float(serve_row.get("scoreOther", 0.0))
        score_diff = score_self - score_other
        score_sum = score_self + score_other
        base_values = [
            float(serve_row.get("sex", 1.0)),
            float(serve_row.get("numberGame", 1.0)),
            score_self,
            score_other,
            score_diff,
            score_sum,
            float(score_self >= 10 and score_other >= 10 and abs(score_diff) <= 1),
            float(abs(score_diff) <= 2 and score_sum >= 10),
            float(prefix_len),
        ]

        srv_id = int(serve_row["gamePlayerId"])
        rcv_id = int(serve_row["gamePlayerOtherId"])
        srv_beta = float(self.beta_by_player.get(srv_id, 0.0))
        rcv_beta = float(self.beta_by_player.get(rcv_id, 0.0))
        beta_diff = srv_beta - rcv_beta

        srv_profile = self._profile(srv_id)
        rcv_profile = self._profile(rcv_id)
        matchup = self._matchup(srv_id, rcv_id)
        observed = self._served_matchup_winrate(srv_id, rcv_id, matchup)
        bt_pred = 1.0 / (1.0 + np.exp(-beta_diff))

        player_values = [
            srv_beta,
            rcv_beta,
            beta_diff,
            srv_profile.winrate_total,
            rcv_profile.winrate_total,
            srv_profile.winrate_as_srv,
            rcv_profile.winrate_as_rcv,
            float(srv_profile.n_total),
            float(rcv_profile.n_total),
            float(srv_profile.unseen),
            float(rcv_profile.unseen),
            srv_profile.wilson_lb_srv,
            srv_profile.wilson_ub_srv,
            rcv_profile.wilson_lb_rcv,
            rcv_profile.wilson_ub_rcv,
            srv_profile.recent_form_last20,
            rcv_profile.recent_form_last20,
            float(matchup.pair_seen),
            float(matchup.pair_n_total),
            observed,
            beta_diff * np.log1p(matchup.pair_n_total),
            observed / max(bt_pred, 1e-6),
        ]
        return np.array(base_values + player_values, dtype=np.float32)

    def _profile(self, player_id: int) -> PlayerProfile:
        fallback = PlayerProfile(
            n_as_srv=0,
            n_as_rcv=0,
            n_total=0,
            winrate_as_srv=self.global_server_winrate,
            winrate_as_rcv=1.0 - self.global_server_winrate,
            winrate_total=0.5,
            wilson_lb_srv=0.0,
            wilson_ub_srv=1.0,
            wilson_lb_rcv=0.0,
            wilson_ub_rcv=1.0,
            recent_form_last20=0.5,
            unseen=1,
        )
        return self.profiles.get(player_id, fallback)

    def _matchup(self, srv_id: int, rcv_id: int) -> MatchupProfile:
        low, high = sorted((srv_id, rcv_id))
        return self.matchups.get((low, high), MatchupProfile(0, 0, 0.5, 0.5))

    @staticmethod
    def _served_matchup_winrate(srv_id: int, rcv_id: int, matchup: MatchupProfile) -> float:
        if srv_id <= rcv_id:
            return matchup.winrate_low_serves_high
        return matchup.winrate_high_serves_low


def build_full_context_bundle(clean_rows: pd.DataFrame) -> PlayerContextBundle:
    """Fit player context from all provided clean rows."""
    serves = _serve_rows(clean_rows)
    return PlayerContextBundle(
        beta_by_player=_fit_bt_betas(serves),
        profiles=_fit_player_profiles(serves),
        matchups=_fit_matchups(serves),
        global_server_winrate=float(serves["serverGetPoint"].mean()) if len(serves) else 0.5,
    )


def build_fold_context_bundles(
    clean_rows: pd.DataFrame,
    prefix_samples: pd.DataFrame,
) -> dict[int, PlayerContextBundle]:
    """Fit one train-only context bundle per validation fold."""
    match_fold = prefix_samples[["match", "fold"]].drop_duplicates()
    bundles: dict[int, PlayerContextBundle] = {}
    for fold in sorted(match_fold["fold"].dropna().astype(int).unique()):
        val_matches = set(match_fold.loc[match_fold["fold"].astype(int) == fold, "match"].astype(int))
        fit_rows = clean_rows.loc[~clean_rows["match"].astype(int).isin(val_matches)]
        bundles[fold] = build_full_context_bundle(fit_rows)
    return bundles


def _serve_rows(clean_rows: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "rally_uid",
        "match",
        "gamePlayerId",
        "gamePlayerOtherId",
        "serverGetPoint",
        "sex",
    ]
    return clean_rows.loc[clean_rows["strikeNumber"].astype(int) == 1, cols].copy()


def _fit_bt_betas(serves: pd.DataFrame) -> dict[int, float]:
    if len(serves) == 0 or serves["serverGetPoint"].nunique() < 2:
        return {}
    players = sorted(set(serves["gamePlayerId"].astype(int)) | set(serves["gamePlayerOtherId"].astype(int)))
    player_to_col = {player_id: col for col, player_id in enumerate(players)}
    n = len(serves)
    rows = np.repeat(np.arange(n), 2)
    cols = np.empty(2 * n, dtype=int)
    data = np.empty(2 * n, dtype=float)
    srv = serves["gamePlayerId"].astype(int).map(player_to_col).to_numpy()
    rcv = serves["gamePlayerOtherId"].astype(int).map(player_to_col).to_numpy()
    cols[0::2] = srv
    cols[1::2] = rcv
    data[0::2] = 1.0
    data[1::2] = -1.0
    matrix = sp.csr_matrix((data, (rows, cols)), shape=(n, len(players)))
    model = LogisticRegression(C=0.3, max_iter=2000, solver="lbfgs")
    model.fit(matrix, serves["serverGetPoint"].astype(int).to_numpy())
    return {int(player_id): float(beta) for player_id, beta in zip(players, model.coef_[0])}


def _fit_player_profiles(serves: pd.DataFrame) -> dict[int, PlayerProfile]:
    profiles: dict[int, PlayerProfile] = {}
    players = sorted(set(serves["gamePlayerId"].astype(int)) | set(serves["gamePlayerOtherId"].astype(int)))
    for player_id in players:
        as_srv = serves.loc[serves["gamePlayerId"].astype(int) == player_id]
        as_rcv = serves.loc[serves["gamePlayerOtherId"].astype(int) == player_id]
        n_srv = len(as_srv)
        n_rcv = len(as_rcv)
        n_total = n_srv + n_rcv
        wins_srv = int(as_srv["serverGetPoint"].sum())
        wins_rcv = int((1 - as_rcv["serverGetPoint"].astype(int)).sum())
        wins_total = wins_srv + wins_rcv
        recent = _recent_form(as_srv, as_rcv, _shrink(wins_total, n_total))
        profiles[player_id] = PlayerProfile(
            n_as_srv=n_srv,
            n_as_rcv=n_rcv,
            n_total=n_total,
            winrate_as_srv=_shrink(wins_srv, n_srv),
            winrate_as_rcv=_shrink(wins_rcv, n_rcv),
            winrate_total=_shrink(wins_total, n_total),
            wilson_lb_srv=_wilson_ci(wins_srv, n_srv)[0],
            wilson_ub_srv=_wilson_ci(wins_srv, n_srv)[1],
            wilson_lb_rcv=_wilson_ci(wins_rcv, n_rcv)[0],
            wilson_ub_rcv=_wilson_ci(wins_rcv, n_rcv)[1],
            recent_form_last20=recent,
            unseen=int(n_total < 10),
        )
    return profiles


def _fit_matchups(serves: pd.DataFrame) -> dict[tuple[int, int], MatchupProfile]:
    pair_counts = (
        serves.groupby(["gamePlayerId", "gamePlayerOtherId"])["serverGetPoint"]
        .agg(["sum", "count"])
        .reset_index()
    )
    matchups: dict[tuple[int, int], MatchupProfile] = {}
    seen: set[tuple[int, int]] = set()
    for row in pair_counts.itertuples(index=False):
        srv_id = int(row.gamePlayerId)
        rcv_id = int(row.gamePlayerOtherId)
        low, high = sorted((srv_id, rcv_id))
        key = (low, high)
        if key in seen:
            continue
        seen.add(key)
        low_serves = pair_counts.loc[
            (pair_counts["gamePlayerId"].astype(int) == low)
            & (pair_counts["gamePlayerOtherId"].astype(int) == high)
        ]
        high_serves = pair_counts.loc[
            (pair_counts["gamePlayerId"].astype(int) == high)
            & (pair_counts["gamePlayerOtherId"].astype(int) == low)
        ]
        low_n = int(low_serves["count"].sum()) if len(low_serves) else 0
        low_w = int(low_serves["sum"].sum()) if len(low_serves) else 0
        high_n = int(high_serves["count"].sum()) if len(high_serves) else 0
        high_w = int(high_serves["sum"].sum()) if len(high_serves) else 0
        total_n = low_n + high_n
        matchups[key] = MatchupProfile(
            pair_n_total=total_n,
            pair_seen=int(total_n >= 5),
            winrate_low_serves_high=_shrink(low_w, low_n),
            winrate_high_serves_low=_shrink(high_w, high_n),
        )
    return matchups


def _wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    spread = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return float(max(0.0, centre - spread)), float(min(1.0, centre + spread))


def _shrink(wins: int, n: int, prior_n: float = 10.0, prior_p: float = 0.5) -> float:
    return float((wins + prior_n * prior_p) / (n + prior_n)) if n > 0 else prior_p


def _recent_form(as_srv: pd.DataFrame, as_rcv: pd.DataFrame, fallback: float) -> float:
    plays: list[pd.DataFrame] = []
    if len(as_srv):
        plays.append(as_srv[["rally_uid", "serverGetPoint"]].assign(won=as_srv["serverGetPoint"].astype(int)))
    if len(as_rcv):
        plays.append(as_rcv[["rally_uid", "serverGetPoint"]].assign(won=1 - as_rcv["serverGetPoint"].astype(int)))
    if not plays:
        return fallback
    merged = pd.concat(plays, ignore_index=True).sort_values("rally_uid").tail(20)
    if len(merged) < 5:
        return fallback
    return float(merged["won"].mean())
