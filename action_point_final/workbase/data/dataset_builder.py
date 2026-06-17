"""可重複的資料集建置流程。"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from workbase.data.constants import CAT_VALUES, STRIKE_NUMBER_MAX

np: Any = import_module("numpy")
pd: Any = import_module("pandas")
_model_selection: Any = import_module("sklearn.model_selection")
GroupKFold: Any = _model_selection.GroupKFold
GroupShuffleSplit: Any = _model_selection.GroupShuffleSplit


STRICT_PADDING_COLUMNS = ["actionId", "pointId", "handId", "strengthId", "spinId"]
META_COLUMNS = ["sample_id", "rally_uid", "match", "fold", "context_start", "prefix_len", "target_strikeNumber"]
LOSS_WEIGHT_COLUMN = "loss_weight"
LOSS_WEIGHT_MAX = 20.0
PHASE_PREFIX_SAMPLING_WEIGHT_MAX = 10.0
POINT_CLASS_BALANCE_TARGET_QUANTILE = 0.75
PREFIX_LOSS_WEIGHT_POLICIES = {"none", "rally_equal"}
SINGLE_HOLDOUT_VAL_FOLD = 0
SINGLE_HOLDOUT_TRAIN_FOLD = 1
SERVE_ONLY_ACTION_IDS = {15, 16}
LABEL_COLUMNS = [
    "label_actionId",
    "label_pointId",
    "label_serverGetPoint",
    "valid_action_target",
    "valid_winner_target",
]
TEST_REQUIRED_COLUMNS = [
    "rally_uid",
    "match",
    "numberGame",
    "rally_id",
    "strikeNumber",
    "sex",
    "gamePlayerId",
    "gamePlayerOtherId",
    "handId",
    "strengthId",
    "spinId",
    "positionId",
    "strikeId",
    "scoreSelf",
    "scoreOther",
    "actionId",
    "pointId",
]
REQUIRED_COLUMNS = [*TEST_REQUIRED_COLUMNS, "serverGetPoint"]
FORBIDDEN_INPUT_COLUMNS = {"serverGetPoint"}
PLAYER_STYLE_HISTOGRAMS = {
    "action": ("actionId", CAT_VALUES["actionId"]),
    "point": ("pointId", CAT_VALUES["pointId"]),
    "hand": ("handId", CAT_VALUES["handId"]),
    "spin": ("spinId", CAT_VALUES["spinId"]),
    "strength": ("strengthId", CAT_VALUES["strengthId"]),
}


def _validate_columns(df: Any, required_columns: list[str] | None = None) -> None:
    required = required_columns or REQUIRED_COLUMNS
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"缺少必要欄位: {missing}")


def _stable_dataframe_hash(df: Any) -> str:
    ordered = df.sort_index(axis=1).reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(ordered, index=True).to_numpy(dtype=np.uint64)
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _target_point_label(value: Any) -> int:
    if pd.isna(value):
        raise ValueError("pointId target contains a missing value")
    return int(value)


def _valid_action_target(action_id: Any, target_strike_number: Any) -> bool:
    action = int(action_id)
    strike_number = int(target_strike_number)
    return not (action in SERVE_ONLY_ACTION_IDS and strike_number != 1)


def clean_rows(df: Any, required_columns: list[str] | None = None) -> tuple[Any, dict[str, int]]:
    """清理原始逐拍資料，僅移除嚴格 padding 列。"""
    _validate_columns(df, required_columns)
    work = df.copy()
    work["strikeNumber"] = work["strikeNumber"].clip(0, STRIKE_NUMBER_MAX)
    work["player_side"] = (work["strikeNumber"] - 1) % 2

    strict_padding_mask = (work[STRICT_PADDING_COLUMNS] == 0).all(axis=1)
    clean = work.loc[~strict_padding_mask].copy()
    clean = clean.sort_values(["rally_uid", "strikeNumber"]).reset_index(drop=True)

    report = {
        "input_rows": int(len(df)),
        "output_rows": int(len(clean)),
        "strict_padding_rows_dropped": int(strict_padding_mask.sum()),
        "non_padding_point_zero_rows": int((clean["pointId"] == 0).sum()),
    }
    return clean, report


def filter_rallies_by_max_length(clean_rows_df: Any, max_rally_length: int | None = None) -> tuple[Any, dict[str, int]]:
    """Drop train rallies longer than the observed test surface limit."""
    _validate_columns(clean_rows_df)
    if max_rally_length is None:
        return clean_rows_df.copy(), {}
    if max_rally_length < 2:
        raise ValueError("max_rally_length 必須 >= 2")

    rally_lengths = clean_rows_df.groupby("rally_uid").size()
    long_rallies = rally_lengths.loc[rally_lengths > max_rally_length]
    if long_rallies.empty:
        return clean_rows_df.copy(), {
            "max_train_rally_length": int(max_rally_length),
            "rallies_dropped_by_max_length": 0,
            "rows_dropped_by_max_length": 0,
        }

    keep = ~clean_rows_df["rally_uid"].isin(long_rallies.index)
    filtered = clean_rows_df.loc[keep].copy().reset_index(drop=True)
    return filtered, {
        "max_train_rally_length": int(max_rally_length),
        "rallies_dropped_by_max_length": int(len(long_rallies)),
        "rows_dropped_by_max_length": int(long_rallies.sum()),
    }


def build_rally_table(clean_rows_df: Any) -> Any:
    """彙整 rally 層級索引，作為 split-before-augmentation 的基礎。"""
    _validate_columns(clean_rows_df)
    grouped = clean_rows_df.groupby("rally_uid", sort=True)
    rally_table = grouped.agg(
        match=("match", "first"),
        match_nunique=("match", "nunique"),
        numberGame=("numberGame", "first"),
        numberGame_nunique=("numberGame", "nunique"),
        rally_id=("rally_id", "first"),
        rally_id_nunique=("rally_id", "nunique"),
        n_strikes=("strikeNumber", "count"),
        min_strikeNumber=("strikeNumber", "min"),
        max_strikeNumber=("strikeNumber", "max"),
        serverGetPoint=("serverGetPoint", "first"),
        serverGetPoint_nunique=("serverGetPoint", "nunique"),
    ).reset_index()

    invariant_columns = {
        "match": "match_nunique",
        "numberGame": "numberGame_nunique",
        "rally_id": "rally_id_nunique",
        "serverGetPoint": "serverGetPoint_nunique",
    }
    for name, nunique_col in invariant_columns.items():
        bad = rally_table.loc[rally_table[nunique_col] > 1, "rally_uid"].tolist()
        if bad:
            preview = ", ".join(str(int(uid)) for uid in bad[:5])
            raise ValueError(f"rally-level 欄位 {name} 在同一 rally 不一致: {preview}")

    return rally_table.astype({"rally_uid": "int64", "match": "int64"})


def build_fold_assignments(
    rally_table: Any,
    n_folds: int = 5,
    seed: int = 42,
) -> Any:
    """依 match 分組建立 fold，確保同場比賽不跨 fold。"""
    required = ["rally_uid", "match"]
    _validate_columns(rally_table, required)
    if n_folds < 1:
        raise ValueError("n_folds 必須 >= 1")

    assignments = rally_table[required].copy().sort_values(["match", "rally_uid"])
    unique_matches = assignments["match"].nunique()
    effective_folds = min(n_folds, unique_matches, len(assignments))
    if effective_folds < 2:
        assignments["fold"] = 0
        return assignments.reset_index(drop=True)

    assignments["fold"] = -1
    splitter = GroupKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
    x = assignments[["rally_uid"]]
    groups = assignments["match"]
    for fold_id, (_, val_idx) in enumerate(splitter.split(x, groups=groups)):
        assignments.iloc[val_idx, assignments.columns.get_loc("fold")] = fold_id

    return assignments.sort_values("rally_uid").reset_index(drop=True)


def validate_train_complement_class_coverage(
    prefix_samples: Any,
    label_columns: tuple[str, ...] = ("label_actionId", "label_pointId", "label_serverGetPoint"),
) -> dict[str, object]:
    """Ensure every validation fold leaves every observed class in its train complement."""
    required = {"fold", *label_columns}
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 train complement class coverage 必要欄位: {missing}")

    folds = sorted(int(value) for value in prefix_samples["fold"].dropna().unique())
    report: dict[str, object] = {
        "folds": folds,
        "label_columns": list(label_columns),
        "class_fold_coverage": {},
        "missing_train_complement_classes": [],
    }
    if len(folds) < 2:
        return report

    missing_complements: list[dict[str, object]] = []
    class_fold_coverage: dict[str, dict[str, int]] = {}
    fold_values = prefix_samples["fold"].astype(int)
    for label_column in label_columns:
        label_source = prefix_samples
        if label_column == "label_actionId" and "valid_action_target" in prefix_samples.columns:
            label_source = prefix_samples.loc[prefix_samples["valid_action_target"].astype(bool)]
        labels = sorted(int(value) for value in label_source[label_column].dropna().astype(int).unique())
        class_fold_coverage[label_column] = {}
        for label in labels:
            label_mask = prefix_samples[label_column].astype(int) == label
            if label_column == "label_actionId" and "valid_action_target" in prefix_samples.columns:
                label_mask = label_mask & prefix_samples["valid_action_target"].astype(bool)
            present_folds = sorted(int(value) for value in fold_values.loc[label_mask].unique())
            class_fold_coverage[label_column][str(label)] = len(present_folds)
            for val_fold in folds:
                train_has_label = bool((label_mask & (fold_values != val_fold)).any())
                if not train_has_label:
                    missing_complements.append({
                        "validation_fold": int(val_fold),
                        "label_column": label_column,
                        "label_value": int(label),
                        "class_present_folds": present_folds,
                    })

    report["class_fold_coverage"] = class_fold_coverage
    report["missing_train_complement_classes"] = missing_complements
    if missing_complements:
        preview = "; ".join(
            f"fold {item['validation_fold']} train lacks {item['label_column']}={item['label_value']}"
            for item in missing_complements[:5]
        )
        raise ValueError(f"train complement class coverage failed: {preview}")
    return report


def build_single_holdout_assignments(
    rally_table: Any,
    holdout_ratio: float = 0.1,
    seed: int = 42,
) -> Any:
    """Create one match-safe validation holdout with fold 0 as validation."""
    required = ["rally_uid", "match"]
    _validate_columns(rally_table, required)
    if not 0.0 < holdout_ratio < 1.0:
        raise ValueError("holdout_ratio 必須在 (0, 1) 之間")

    assignments = rally_table[required].copy().sort_values(["match", "rally_uid"])
    unique_matches = assignments["match"].nunique()
    if unique_matches < 2 or len(assignments) < 2:
        assignments["fold"] = SINGLE_HOLDOUT_VAL_FOLD
        return assignments.reset_index(drop=True)

    assignments["fold"] = SINGLE_HOLDOUT_TRAIN_FOLD
    splitter = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    x = assignments[["rally_uid"]]
    groups = assignments["match"]
    _, val_idx = next(splitter.split(x, groups=groups))
    assignments.iloc[val_idx, assignments.columns.get_loc("fold")] = SINGLE_HOLDOUT_VAL_FOLD
    return assignments.sort_values("rally_uid").reset_index(drop=True)


def build_prefix_samples(clean_rows_df: Any, fold_assignments: Any) -> Any:
    """將每個 rally 展開成 prefix -> 下一拍 target 的樣本表。"""
    _validate_columns(clean_rows_df)
    fold_lookup = fold_assignments.set_index("rally_uid")[["match", "fold"]].to_dict("index")
    rows: list[dict[str, object]] = []

    for rally_uid, group in clean_rows_df.groupby("rally_uid", sort=True):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if len(group) < 2 or rally_uid not in fold_lookup:
            continue
        split_info = fold_lookup[rally_uid]
        for prefix_len in range(1, len(group)):
            target = group.iloc[prefix_len]
            label_point = _target_point_label(target["pointId"])
            valid_action_target = _valid_action_target(target["actionId"], target["strikeNumber"])
            rows.append({
                "sample_id": f"{int(rally_uid)}:{prefix_len}",
                "rally_uid": int(rally_uid),
                "match": int(split_info["match"]),
                "fold": int(split_info["fold"]),
                "context_start": 0,
                "prefix_len": int(prefix_len),
                "target_strikeNumber": int(target["strikeNumber"]),
                "label_actionId": int(target["actionId"]),
                "label_pointId": label_point,
                "label_serverGetPoint": int(group["serverGetPoint"].iloc[0]),
                "valid_action_target": valid_action_target,
                "valid_winner_target": True,
            })

    return pd.DataFrame(rows)


def build_single_prefix_samples(
    clean_rows_df: Any,
    fold_assignments: Any,
    target_context_distribution: dict[int, float],
    seed: int = 42,
) -> Any:
    """每個 rally 只取一個從第 1 拍開始的 prefix 樣本。

    prefix_len 依 test context 長度分布抽樣，並受限於該 rally 可用的
    下一拍 target 位置。這保留 test-time「每 rally 一筆 context」表面，
    但仍可在後續 balance step 複製或下採樣樣本。
    """
    _validate_columns(clean_rows_df)
    fold_lookup = fold_assignments.set_index("rally_uid")[["match", "fold"]].to_dict("index")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for rally_uid, group in clean_rows_df.groupby("rally_uid", sort=True):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if len(group) < 2 or rally_uid not in fold_lookup:
            continue
        max_prefix_len = len(group) - 1
        available_distribution = {
            int(length): float(weight)
            for length, weight in target_context_distribution.items()
            if 1 <= int(length) <= max_prefix_len and float(weight) > 0
        }
        if not available_distribution:
            available_distribution = {max_prefix_len: 1.0}
        lengths = np.asarray(sorted(available_distribution), dtype=int)
        weights = np.asarray([available_distribution[int(length)] for length in lengths], dtype=float)
        prefix_len = int(rng.choice(lengths, p=weights / weights.sum()))

        split_info = fold_lookup[rally_uid]
        target = group.iloc[prefix_len]
        label_point = _target_point_label(target["pointId"])
        valid_action_target = _valid_action_target(target["actionId"], target["strikeNumber"])
        rows.append({
            "sample_id": f"{int(rally_uid)}:single{prefix_len}",
            "rally_uid": int(rally_uid),
            "match": int(split_info["match"]),
            "fold": int(split_info["fold"]),
            "context_start": 0,
            "prefix_len": int(prefix_len),
            "target_strikeNumber": int(target["strikeNumber"]),
            "label_actionId": int(target["actionId"]),
            "label_pointId": label_point,
            "label_serverGetPoint": int(group["serverGetPoint"].iloc[0]),
            "valid_action_target": valid_action_target,
            "valid_winner_target": True,
        })

    return pd.DataFrame(rows)


def build_sliding_window_prefix_samples(clean_rows_df: Any, fold_assignments: Any) -> Any:
    """將每個 rally 展開成所有連續短窗 -> 下一拍 target 的樣本表。"""
    _validate_columns(clean_rows_df)
    fold_lookup = fold_assignments.set_index("rally_uid")[["match", "fold"]].to_dict("index")
    rows: list[dict[str, object]] = []

    for rally_uid, group in clean_rows_df.groupby("rally_uid", sort=True):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if len(group) < 2 or rally_uid not in fold_lookup:
            continue
        split_info = fold_lookup[rally_uid]
        for target_index in range(1, len(group)):
            target = group.iloc[target_index]
            label_point = _target_point_label(target["pointId"])
            valid_action_target = _valid_action_target(target["actionId"], target["strikeNumber"])
            for context_start in range(0, target_index):
                prefix_len = target_index - context_start
                rows.append({
                    "sample_id": f"{int(rally_uid)}:s{context_start}:l{prefix_len}",
                    "rally_uid": int(rally_uid),
                    "match": int(split_info["match"]),
                    "fold": int(split_info["fold"]),
                    "context_start": int(context_start),
                    "prefix_len": int(prefix_len),
                    "target_strikeNumber": int(target["strikeNumber"]),
                    "label_actionId": int(target["actionId"]),
                    "label_pointId": label_point,
                    "label_serverGetPoint": int(group["serverGetPoint"].iloc[0]),
                    "valid_action_target": valid_action_target,
                    "valid_winner_target": True,
                })

    return pd.DataFrame(rows)


def build_test_prefix_samples(test_rows_df: Any) -> Any:
    """建立 test 每個 rally 的單一完整 context 樣本。"""
    _validate_columns(test_rows_df, TEST_REQUIRED_COLUMNS)
    rows: list[dict[str, object]] = []
    for rally_uid, group in test_rows_df.groupby("rally_uid", sort=True):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if group.empty:
            continue
        last_strike = int(group["strikeNumber"].iloc[-1])
        rows.append({
            "sample_id": f"{int(rally_uid)}:test",
            "rally_uid": int(rally_uid),
            "match": int(group["match"].iloc[0]),
            "prefix_len": int(len(group)),
            "target_strikeNumber": min(last_strike + 1, STRIKE_NUMBER_MAX),
        })
    return pd.DataFrame(rows)


def build_test_context_train_prefix_samples(test_rows_df: Any, train_fold: int = -1) -> Any:
    """Build train-only prefix targets from visible test context rows.

    For a test context with ``L`` visible strikes, this emits ``L - 1`` rows:
    strikes ``1..k`` predict the already-visible strike ``k + 1``. It never
    creates a sample for the hidden submission target after the final context
    strike.
    """
    _validate_columns(test_rows_df, TEST_REQUIRED_COLUMNS)
    rows: list[dict[str, object]] = []
    for rally_uid, group in test_rows_df.groupby("rally_uid", sort=True):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if len(group) < 2:
            continue
        for prefix_len in range(1, len(group)):
            target = group.iloc[prefix_len]
            label_point = _target_point_label(target["pointId"])
            valid_action_target = _valid_action_target(target["actionId"], target["strikeNumber"])
            rows.append({
                "sample_id": f"{int(rally_uid)}:testctx:{prefix_len}",
                "rally_uid": int(rally_uid),
                "match": int(group["match"].iloc[0]),
                "fold": int(train_fold),
                "context_start": 0,
                "prefix_len": int(prefix_len),
                "target_strikeNumber": int(target["strikeNumber"]),
                "label_actionId": int(target["actionId"]),
                "label_pointId": label_point,
                "label_serverGetPoint": 0,
                "valid_action_target": valid_action_target,
                "valid_winner_target": False,
                "sample_source": "test_new_visible_context",
            })
    return pd.DataFrame(rows)


def build_context_length_distribution(rows_df: Any) -> dict[int, float]:
    """計算每個 rally 已知 context 長度分布。"""
    _validate_columns(rows_df, TEST_REQUIRED_COLUMNS)
    lengths = rows_df.groupby("rally_uid").size()
    counts = lengths.value_counts(normalize=True).sort_index()
    return {int(k): float(v) for k, v in counts.items()}


def _allocate_counts(target_distribution: dict[int, float], n_samples: int) -> dict[int, int]:
    weights = {int(k): float(v) for k, v in target_distribution.items() if v > 0}
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("target_distribution 必須至少包含一個正權重")

    raw_counts = {k: n_samples * weight / total_weight for k, weight in weights.items()}
    counts = {k: int(np.floor(v)) for k, v in raw_counts.items()}
    remaining = n_samples - sum(counts.values())
    order = sorted(raw_counts, key=lambda k: (raw_counts[k] - counts[k], raw_counts[k]), reverse=True)
    for key in order[:remaining]:
        counts[key] += 1
    return counts


def _available_target_distribution(prefix_samples: Any, target_distribution: dict[int, float]) -> dict[int, float]:
    available = set(int(v) for v in prefix_samples["prefix_len"].unique())
    filtered = {int(k): float(v) for k, v in target_distribution.items() if int(k) in available and v > 0}
    if not filtered:
        raise ValueError("target_distribution 沒有任何可用的 prefix_len")
    return filtered


def resample_prefixes_to_distribution(
    prefix_samples: Any,
    target_distribution: dict[int, float],
    n_samples: int | None = None,
    seed: int = 42,
) -> Any:
    """依目標 prefix_len 分布重採樣 validation prefix。"""
    if "prefix_len" not in prefix_samples.columns:
        raise ValueError("prefix_samples 必須包含 prefix_len 欄位")
    if n_samples is None:
        n_samples = len(prefix_samples)
    if n_samples < 1:
        return prefix_samples.iloc[0:0].copy()

    rng = np.random.default_rng(seed)
    available_distribution = _available_target_distribution(prefix_samples, target_distribution)
    allocated = _allocate_counts(available_distribution, n_samples)
    sampled_parts: list[Any] = []

    for prefix_len, count in allocated.items():
        if count <= 0:
            continue
        pool = prefix_samples.loc[prefix_samples["prefix_len"] == prefix_len]
        if pool.empty:
            continue
        replace = count > len(pool)
        chosen = rng.choice(pool.index.to_numpy(), size=count, replace=replace)
        sampled_parts.append(pool.loc[chosen])

    if not sampled_parts:
        return prefix_samples.iloc[0:0].copy()
    sampled = pd.concat(sampled_parts, axis=0).sample(frac=1.0, random_state=seed)
    return sampled.reset_index(drop=True)


def augment_prefixes_to_distribution(
    prefix_samples: Any,
    target_distribution: dict[int, float],
    augmentation_multiplier: float = 2.0,
    seed: int = 42,
) -> Any:
    """保留原始 prefix，額外依目標 context 分布抽樣擴增。"""
    if augmentation_multiplier < 1.0:
        raise ValueError("augmentation_multiplier 必須 >= 1.0")
    if prefix_samples.empty:
        return prefix_samples.copy()

    extra_count = int(round(len(prefix_samples) * (augmentation_multiplier - 1.0)))
    original = prefix_samples.copy().reset_index(drop=True)
    if extra_count <= 0:
        return original

    extras = resample_prefixes_to_distribution(
        prefix_samples,
        target_distribution=target_distribution,
        n_samples=extra_count,
        seed=seed,
    ).copy()
    extras = extras.reset_index(drop=True)
    extras["sample_id"] = [f"{sample_id}:aug{idx}" for idx, sample_id in enumerate(extras["sample_id"])]
    return pd.concat([original, extras], axis=0).reset_index(drop=True)


def _bool_series(values: Any) -> Any:
    if values.dtype == bool:
        return values.astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    return normalized.isin(["true", "1", "yes", "y"])


def prefix_len_bucket(prefix_len: int) -> str:
    if prefix_len == 1:
        return "prefix_len_eq_1"
    if prefix_len == 2:
        return "prefix_len_eq_2"
    return "prefix_len_ge_3"


def phase_bucket_from_prefix_len(prefix_len: int) -> str:
    if prefix_len == 1:
        return "receive_next"
    if prefix_len == 2:
        return "third_ball_next"
    return "rally_next"


def add_phase_prefix_metadata(prefix_samples: Any) -> Any:
    """Annotate prefix samples with coarse next-phase / prefix buckets."""
    if "prefix_len" not in prefix_samples.columns:
        raise ValueError("prefix_samples 必須包含 prefix_len 欄位")
    annotated = prefix_samples.copy().reset_index(drop=True)
    prefix_lengths = annotated["prefix_len"].astype(int)
    annotated["prefix_len_bucket"] = [prefix_len_bucket(int(value)) for value in prefix_lengths]
    annotated["next_phase"] = [phase_bucket_from_prefix_len(int(value)) for value in prefix_lengths]
    return annotated


def _balanced_inverse_frequency(labels: Any) -> Any:
    counts = labels.value_counts()
    if counts.empty:
        return pd.Series([], index=labels.index, dtype=float)
    n_classes = len(counts)
    n_samples = len(labels)
    return labels.map(lambda value: n_samples / (n_classes * counts[value])).astype(float)


def compute_target_balance_sampling_weights(prefix_samples: Any) -> Any:
    """Compute composite inverse-frequency sampling weights for all targets.

    The score averages action, point, and winner inverse-frequency weights.
    """
    required = {
        "label_actionId",
        "label_pointId",
        "label_serverGetPoint",
    }
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 target balance 必要欄位: {missing}")
    if prefix_samples.empty:
        return np.array([], dtype=float)

    components = pd.DataFrame(index=prefix_samples.index)
    components["action"] = _balanced_inverse_frequency(prefix_samples["label_actionId"].astype(int))
    components["winner"] = _balanced_inverse_frequency(prefix_samples["label_serverGetPoint"].astype(int))

    components["point"] = _balanced_inverse_frequency(prefix_samples["label_pointId"].astype(int))

    weights = components.mean(axis=1).fillna(1.0)
    return weights.to_numpy(dtype=float)


def compute_phase_prefix_sampling_weights(prefix_samples: Any) -> Any:
    """Compute sampling weights for phase/prefix data augmentation.

    The weighting is intentionally used only for selecting duplicated training
    samples. It balances coarse prefix buckets plus phase-specific action and
    point combinations.
    """
    required = {
        "prefix_len",
        "label_actionId",
        "label_pointId",
    }
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 phase-prefix balance 必要欄位: {missing}")
    if prefix_samples.empty:
        return np.array([], dtype=float)

    annotated = add_phase_prefix_metadata(prefix_samples)
    components = pd.DataFrame(index=annotated.index)
    components["prefix"] = _balanced_inverse_frequency(annotated["prefix_len_bucket"])
    phase_action_key = (
        annotated["next_phase"].astype(str)
        + "|action="
        + annotated["label_actionId"].astype(int).astype(str)
    )
    components["phase_action"] = _balanced_inverse_frequency(phase_action_key)

    phase_point_key = (
        annotated["next_phase"].astype(str)
        + "|point="
        + annotated["label_pointId"].astype(int).astype(str)
    )
    components["phase_point"] = _balanced_inverse_frequency(phase_point_key)

    weights = components.mean(axis=1).fillna(1.0)
    return _capped_mean_one(weights.to_numpy(dtype=float), max_weight=PHASE_PREFIX_SAMPLING_WEIGHT_MAX)


def _normalized_mean_one(weights: Any) -> Any:
    array = np.asarray(weights, dtype=float)
    if len(array) == 0:
        return array
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("loss weights must be finite and nonnegative")
    mean = float(array.mean())
    if mean <= 0:
        raise ValueError("loss weights mean must be positive")
    return array / mean


def _capped_mean_one(weights: Any, max_weight: float = LOSS_WEIGHT_MAX) -> Any:
    array = np.asarray(weights, dtype=float)
    if len(array) == 0:
        return array
    if max_weight <= 1.0:
        raise ValueError("max loss weight must be > 1")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("loss weights must be finite and nonnegative")
    if float(array.sum()) <= 0:
        raise ValueError("loss weights sum must be positive")

    high = 1.0
    while float(np.minimum(array * high, max_weight).mean()) < 1.0:
        high *= 2.0
    low = 0.0
    for _ in range(80):
        mid = (low + high) / 2.0
        if float(np.minimum(array * mid, max_weight).mean()) < 1.0:
            low = mid
        else:
            high = mid
    return np.minimum(array * high, max_weight)


def _target_event_keys(prefix_samples: Any) -> Any:
    required = {"rally_uid", "prefix_len"}
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 target event 必要欄位: {missing}")
    context_start = (
        prefix_samples["context_start"].fillna(0).astype(int)
        if "context_start" in prefix_samples.columns
        else pd.Series(0, index=prefix_samples.index, dtype=int)
    )
    target_index = context_start + prefix_samples["prefix_len"].astype(int)
    return prefix_samples["rally_uid"].astype(str) + ":" + target_index.astype(str)


def compute_window_balance_loss_weights(prefix_samples: Any) -> Any:
    """Weight sliding windows so each underlying target event contributes equally."""
    if prefix_samples.empty:
        return np.array([], dtype=float)
    target_keys = _target_event_keys(prefix_samples)
    windows_per_target = target_keys.map(target_keys.value_counts()).astype(float)
    weights = 1.0 / windows_per_target
    return _normalized_mean_one(weights.to_numpy(dtype=float))


def compute_sliding_window_balanced_loss_weights(prefix_samples: Any) -> Any:
    """Combine duplicate-window balance with target inverse-frequency balance."""
    window_weights = compute_window_balance_loss_weights(prefix_samples)
    target_weights = _normalized_mean_one(compute_target_balance_sampling_weights(prefix_samples))
    return _capped_mean_one(window_weights * target_weights)


def add_sliding_window_balanced_loss_weights(prefix_samples: Any) -> Any:
    """Return prefixes with a train-time loss weight column for sliding windows."""
    weighted = prefix_samples.copy().reset_index(drop=True)
    weighted[LOSS_WEIGHT_COLUMN] = compute_sliding_window_balanced_loss_weights(weighted)
    return weighted


def add_window_balance_loss_weights(prefix_samples: Any) -> Any:
    """Return prefixes with duplicate-window loss weights only."""
    weighted = prefix_samples.copy().reset_index(drop=True)
    weighted[LOSS_WEIGHT_COLUMN] = compute_window_balance_loss_weights(weighted)
    return weighted


def compute_rally_equal_loss_weights(prefix_samples: Any) -> Any:
    """Weight prefix rows so each rally contributes equal total weight."""
    required = {"rally_uid"}
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 rally-equal loss weight 必要欄位: {missing}")
    if prefix_samples.empty:
        return np.array([], dtype=float)

    rows_per_rally = prefix_samples["rally_uid"].map(prefix_samples["rally_uid"].value_counts()).astype(float)
    weights = 1.0 / rows_per_rally
    return _normalized_mean_one(weights.to_numpy(dtype=float))


def add_rally_equal_loss_weights(prefix_samples: Any) -> Any:
    """Return prefixes with per-rally equal contribution loss weights."""
    weighted = prefix_samples.copy().reset_index(drop=True)
    weighted[LOSS_WEIGHT_COLUMN] = compute_rally_equal_loss_weights(weighted)
    return weighted


def apply_prefix_loss_weight_policy(prefix_samples: Any, policy: str) -> Any:
    """Attach optional train-time loss weights after prefix sampling."""
    if policy not in PREFIX_LOSS_WEIGHT_POLICIES:
        raise ValueError(f"prefix_loss_weight_policy 必須是 {sorted(PREFIX_LOSS_WEIGHT_POLICIES)}")
    if policy == "none":
        return prefix_samples.copy().reset_index(drop=True)
    if LOSS_WEIGHT_COLUMN in prefix_samples.columns:
        raise ValueError(f"prefix_samples 已包含 {LOSS_WEIGHT_COLUMN}，不可再套用 {policy} policy")
    if policy == "rally_equal":
        return add_rally_equal_loss_weights(prefix_samples)
    raise AssertionError(f"unhandled prefix_loss_weight_policy={policy!r}")


def _point_balance_target_count(counts: Any, target_quantile: float) -> int:
    if not 0.0 < target_quantile <= 1.0:
        raise ValueError("target_quantile 必須在 (0, 1] 之間")
    positive_counts = counts[counts > 0].astype(int)
    if positive_counts.empty:
        raise ValueError("point class balance 至少需要一個有效 point class")
    return max(1, int(round(float(np.quantile(positive_counts.to_numpy(dtype=float), target_quantile)))))


def _balance_label_classes_one_group(
    prefix_samples: Any,
    label_column: str,
    target_quantile: float,
    rng: Any,
    suffix: str,
    suffix_start: int,
) -> tuple[Any, int, dict[str, object]]:
    invalid_action_prefixes = pd.DataFrame()
    balance_source = prefix_samples
    if label_column == "label_actionId" and "valid_action_target" in prefix_samples.columns:
        valid_mask = prefix_samples["valid_action_target"].astype(bool)
        balance_source = prefix_samples.loc[valid_mask].copy()
        invalid_action_prefixes = prefix_samples.loc[~valid_mask].copy().reset_index(drop=True)

    if balance_source.empty:
        return prefix_samples.copy().reset_index(drop=True), suffix_start, {
            "target_count": 0,
            "rows_before": 0,
            "rows_after": 0,
            "class_counts_before": {},
            "invalid_action_rows_preserved": int(len(invalid_action_prefixes)),
        }

    class_counts = balance_source[label_column].astype(int).value_counts().sort_index()
    target_count = _point_balance_target_count(class_counts, target_quantile)
    class_parts: list[Any] = []
    for label_value in sorted(int(value) for value in class_counts.index):
        class_rows = balance_source.loc[balance_source[label_column].astype(int) == label_value]
        balanced_class, suffix_start = _resample_class_to_count(
            class_rows,
            target_count=target_count,
            rng=rng,
            suffix=suffix,
            suffix_start=suffix_start,
        )
        class_parts.append(balanced_class)

    balanced = pd.concat([*class_parts, invalid_action_prefixes], axis=0).sample(
        frac=1.0,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).reset_index(drop=True)
    stats: dict[str, object] = {
        "target_count": int(target_count),
        "class_counts_before": {str(int(k)): int(v) for k, v in class_counts.items()},
        "rows_before": int(len(balance_source)),
        "rows_after": int(len(balanced) - len(invalid_action_prefixes)),
        "invalid_action_rows_preserved": int(len(invalid_action_prefixes)),
    }
    return balanced, suffix_start, stats


def balance_prefixes_by_label_class(
    prefix_samples: Any,
    label_column: str,
    suffix: str,
    target_quantile: float = POINT_CLASS_BALANCE_TARGET_QUANTILE,
    seed: int = 42,
) -> Any:
    """Balance one target label column within each fold by resampling classes."""
    required = {"sample_id", label_column}
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 class balance 必要欄位: {missing}")
    if prefix_samples.empty:
        return prefix_samples.copy()

    rng = np.random.default_rng(seed)
    if "fold" not in prefix_samples.columns:
        balanced, _, _ = _balance_label_classes_one_group(
            prefix_samples,
            label_column=label_column,
            target_quantile=target_quantile,
            rng=rng,
            suffix=suffix,
            suffix_start=0,
        )
        return balanced.reset_index(drop=True)

    balanced_parts: list[Any] = []
    suffix_start = 0
    for _, fold_prefixes in prefix_samples.groupby("fold", sort=True):
        balanced_fold, suffix_start, _ = _balance_label_classes_one_group(
            fold_prefixes,
            label_column=label_column,
            target_quantile=target_quantile,
            rng=rng,
            suffix=suffix,
            suffix_start=suffix_start,
        )
        balanced_parts.append(balanced_fold)
    return pd.concat(balanced_parts, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def balance_prefixes_by_action_class(
    prefix_samples: Any,
    target_quantile: float = POINT_CLASS_BALANCE_TARGET_QUANTILE,
    seed: int = 42,
) -> Any:
    """Balance ``label_actionId`` classes fold-locally for action-head training."""
    return balance_prefixes_by_label_class(
        prefix_samples,
        label_column="label_actionId",
        suffix="acb",
        target_quantile=target_quantile,
        seed=seed,
    )


def _resample_class_to_count(rows: Any, target_count: int, rng: Any, suffix: str, suffix_start: int) -> tuple[Any, int]:
    if target_count < 1:
        raise ValueError("target_count 必須 >= 1")
    if rows.empty:
        return rows.copy().reset_index(drop=True), suffix_start
    if len(rows) > target_count:
        chosen = rng.choice(rows.index.to_numpy(), size=target_count, replace=False)
        return rows.loc[chosen].copy().reset_index(drop=True), suffix_start
    if len(rows) == target_count:
        return rows.copy().reset_index(drop=True), suffix_start

    extra_count = target_count - len(rows)
    chosen = rng.choice(rows.index.to_numpy(), size=extra_count, replace=True)
    extras = rows.loc[chosen].copy().reset_index(drop=True)
    extras["sample_id"] = [
        f"{sample_id}:{suffix}{suffix_start + idx}"
        for idx, sample_id in enumerate(extras["sample_id"])
    ]
    balanced = pd.concat([rows.copy().reset_index(drop=True), extras], axis=0).reset_index(drop=True)
    return balanced, suffix_start + extra_count


def _balance_point_classes_one_group(prefix_samples: Any, target_quantile: float, rng: Any, suffix_start: int) -> tuple[Any, int, dict[str, object]]:
    if prefix_samples.empty:
        return prefix_samples.copy().reset_index(drop=True), suffix_start, {
            "target_count": 0,
            "point_rows_before": 0,
            "point_rows_after": 0,
        }

    point_counts = prefix_samples["label_pointId"].astype(int).value_counts().sort_index()
    target_count = _point_balance_target_count(point_counts, target_quantile)
    class_parts: list[Any] = []
    for point_id in sorted(int(value) for value in point_counts.index):
        class_rows = prefix_samples.loc[prefix_samples["label_pointId"].astype(int) == point_id]
        balanced_class, suffix_start = _resample_class_to_count(
            class_rows,
            target_count=target_count,
            rng=rng,
            suffix="pcb",
            suffix_start=suffix_start,
        )
        class_parts.append(balanced_class)

    balanced = pd.concat(class_parts, axis=0).sample(
        frac=1.0,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).reset_index(drop=True)
    stats: dict[str, object] = {
        "target_count": int(target_count),
        "point_class_counts_before": {str(int(k)): int(v) for k, v in point_counts.items()},
        "point_rows_before": int(len(prefix_samples)),
        "point_rows_after": int(len(balanced)),
    }
    return balanced, suffix_start, stats


def balance_prefixes_by_point_class(
    prefix_samples: Any,
    target_quantile: float = POINT_CLASS_BALANCE_TARGET_QUANTILE,
    seed: int = 42,
) -> Any:
    """Fully balance point classes with minority duplication and light majority reduction."""
    required = {"sample_id", "label_pointId"}
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 point class balance 必要欄位: {missing}")
    if prefix_samples.empty:
        return prefix_samples.copy()

    rng = np.random.default_rng(seed)
    if "fold" not in prefix_samples.columns:
        balanced, _, _ = _balance_point_classes_one_group(
            prefix_samples,
            target_quantile=target_quantile,
            rng=rng,
            suffix_start=0,
        )
        return balanced.reset_index(drop=True)

    balanced_parts: list[Any] = []
    suffix_start = 0
    for _, fold_prefixes in prefix_samples.groupby("fold", sort=True):
        balanced_fold, suffix_start, _ = _balance_point_classes_one_group(
            fold_prefixes,
            target_quantile=target_quantile,
            rng=rng,
            suffix_start=suffix_start,
        )
        balanced_parts.append(balanced_fold)
    return pd.concat(balanced_parts, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def balance_prefixes_by_prefix_bucket_point_class(
    prefix_samples: Any,
    target_quantile: float = POINT_CLASS_BALANCE_TARGET_QUANTILE,
    seed: int = 42,
) -> Any:
    """Balance point classes within each fold and prefix-length bucket."""
    required = {"sample_id", "prefix_len", "label_pointId"}
    missing = sorted(required - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 prefix-bucket point balance 必要欄位: {missing}")
    if prefix_samples.empty:
        return add_phase_prefix_metadata(prefix_samples)

    annotated = add_phase_prefix_metadata(prefix_samples)
    rng = np.random.default_rng(seed)
    group_columns = ["prefix_len_bucket"]
    if "fold" in annotated.columns:
        group_columns = ["fold", *group_columns]

    balanced_parts: list[Any] = []
    suffix_start = 0
    for _, group_prefixes in annotated.groupby(group_columns, sort=True):
        balanced_group, suffix_start, _ = _balance_point_classes_one_group(
            group_prefixes,
            target_quantile=target_quantile,
            rng=rng,
            suffix_start=suffix_start,
        )
        balanced_parts.append(balanced_group)
    return pd.concat(balanced_parts, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _sample_phase_prefix_extras(prefix_samples: Any, extra_count: int, rng: Any, suffix_start: int) -> Any:
    if extra_count <= 0:
        return prefix_samples.iloc[0:0].copy().reset_index(drop=True)
    weights = compute_phase_prefix_sampling_weights(prefix_samples)
    weight_sum = float(weights.sum())
    if weight_sum <= 0:
        raise ValueError("phase-prefix balance 權重總和必須大於 0")
    chosen = rng.choice(
        prefix_samples.index.to_numpy(),
        size=extra_count,
        replace=True,
        p=weights / weight_sum,
    )
    extras = prefix_samples.loc[chosen].copy().reset_index(drop=True)
    extras["sample_id"] = [
        f"{sample_id}:ppb{suffix_start + idx}"
        for idx, sample_id in enumerate(extras["sample_id"])
    ]
    return extras


def augment_prefixes_by_phase_prefix_balance(
    prefix_samples: Any,
    augmentation_multiplier: float = 1.5,
    seed: int = 42,
) -> Any:
    """Preserve originals and add fold-local phase/prefix balanced extras."""
    if augmentation_multiplier < 1.0:
        raise ValueError("augmentation_multiplier 必須 >= 1.0")
    annotated = add_phase_prefix_metadata(prefix_samples)
    original = annotated.reset_index(drop=True)
    extra_count = int(round(len(annotated) * (augmentation_multiplier - 1.0)))
    if extra_count <= 0 or annotated.empty:
        return original

    rng = np.random.default_rng(seed)
    if "fold" not in annotated.columns:
        extras = _sample_phase_prefix_extras(annotated, extra_count, rng, 0)
        return pd.concat([original, extras], axis=0).reset_index(drop=True)

    extra_parts: list[Any] = []
    suffix_start = 0
    for _, fold_prefixes in annotated.groupby("fold", sort=True):
        fold_extra_count = int(round(len(fold_prefixes) * (augmentation_multiplier - 1.0)))
        fold_extras = _sample_phase_prefix_extras(fold_prefixes, fold_extra_count, rng, suffix_start)
        suffix_start += len(fold_extras)
        extra_parts.append(fold_extras)

    extras = pd.concat(extra_parts, axis=0) if extra_parts else annotated.iloc[0:0].copy()
    return pd.concat([original, extras], axis=0).reset_index(drop=True)


def apply_prefix_strategy(
    prefix_samples: Any,
    test_context_distribution: dict[int, float],
    prefix_strategy: str,
    augmentation_multiplier: float,
    seed: int,
    balance_target_quantile: float = POINT_CLASS_BALANCE_TARGET_QUANTILE,
) -> Any:
    if prefix_strategy == "all":
        return prefix_samples.copy().reset_index(drop=True)
    if prefix_strategy == "test_context_augmented":
        return augment_prefixes_to_distribution(
            prefix_samples,
            target_distribution=test_context_distribution,
            augmentation_multiplier=augmentation_multiplier,
            seed=seed,
        )
    if prefix_strategy in {"action_class_balanced", "single_prefix_action_class_balanced"}:
        return balance_prefixes_by_action_class(
            prefix_samples,
            target_quantile=balance_target_quantile,
            seed=seed,
        )
    if prefix_strategy in {"point_class_balanced", "single_prefix_point_class_balanced", "sliding_point_class_balanced"}:
        return balance_prefixes_by_point_class(
            prefix_samples,
            target_quantile=balance_target_quantile,
            seed=seed,
        )
    if prefix_strategy == "sliding_point_class_balanced_weighted":
        return balance_prefixes_by_point_class(
            add_window_balance_loss_weights(prefix_samples),
            target_quantile=balance_target_quantile,
            seed=seed,
        )
    if prefix_strategy == "sliding_prefix_bucket_point_class_balanced":
        return balance_prefixes_by_prefix_bucket_point_class(
            prefix_samples,
            target_quantile=balance_target_quantile,
            seed=seed,
        )
    if prefix_strategy == "phase_prefix_balanced":
        return augment_prefixes_by_phase_prefix_balance(
            prefix_samples,
            augmentation_multiplier=augmentation_multiplier,
            seed=seed,
        )
    if prefix_strategy == "sliding_windows":
        return prefix_samples.copy().reset_index(drop=True)
    if prefix_strategy == "sliding_windows_balanced":
        return add_sliding_window_balanced_loss_weights(prefix_samples)
    raise ValueError(f"unknown prefix_strategy: {prefix_strategy}")


def build_feature_matrix(
    clean_rows_df: Any,
    prefix_samples: Any,
    include_player_style_features: bool = False,
    player_style_feature_method: str = "stats",
    player_style_n_prototypes: int = 8,
    seed: int = 42,
) -> Any:
    raise RuntimeError("Final does not vendor tabular feature-matrix builders")

def _sample_context_start(sample: Any) -> int:
    if "context_start" not in sample.index or pd.isna(sample["context_start"]):
        return 0
    return int(sample["context_start"])


def _empty_player_style_stats() -> dict[str, float]:
    stats: dict[str, float] = {
        "n_strikes": 0.0,
        "n_matches": 0.0,
    }
    for short_name, (_, values) in PLAYER_STYLE_HISTOGRAMS.items():
        for value in values:
            stats[f"{short_name}_pct_{value}"] = 0.0
    return stats


def _fit_player_style_stats(rows_df: Any) -> dict[int, dict[str, float]]:
    """Fit per-player distribution stats from already-selected rows only."""
    stats_by_player: dict[int, dict[str, float]] = {}
    if rows_df.empty:
        return stats_by_player

    for player_id, group in rows_df.groupby("gamePlayerId", sort=True):
        stats = _empty_player_style_stats()
        n_strikes = int(len(group))
        stats["n_strikes"] = float(n_strikes)
        stats["n_matches"] = float(group["match"].nunique())
        denom = max(n_strikes, 1)
        for short_name, (column, values) in PLAYER_STYLE_HISTOGRAMS.items():
            value_counts = group[column].value_counts().to_dict()
            for value in values:
                stats[f"{short_name}_pct_{value}"] = float(value_counts.get(value, 0) / denom)
        stats_by_player[int(player_id)] = stats
    return stats_by_player


def _prefixed_player_style(prefix: str, stats: dict[str, float]) -> dict[str, float]:
    return {f"player_style_{prefix}_{name}": value for name, value in stats.items()}


def _lookup_player_style(stats_by_player: dict[int, dict[str, float]], player_id: int) -> dict[str, float]:
    return stats_by_player.get(player_id, _empty_player_style_stats())


def _player_style_stat_names() -> list[str]:
    return list(_empty_player_style_stats().keys())


def _stats_vector(stats: dict[str, float]) -> Any:
    return np.array([float(stats[name]) for name in _player_style_stat_names()], dtype=np.float32)


def _fit_player_style_stats_for_player(rows_df: Any, player_id: int) -> dict[str, float]:
    player_rows = rows_df.loc[rows_df["gamePlayerId"].astype(int) == int(player_id)]
    if player_rows.empty:
        return _empty_player_style_stats()
    fitted = _fit_player_style_stats(player_rows)
    return fitted.get(int(player_id), _empty_player_style_stats())


def _prototype_columns(prefix: str, n_prototypes: int) -> list[str]:
    return [f"player_style_{prefix}_proto_{index:02d}" for index in range(int(n_prototypes))]


def _empty_prototype_features(prefix: str, n_prototypes: int) -> dict[str, float]:
    return {column: 0.0 for column in _prototype_columns(prefix, n_prototypes)}


def _fit_player_style_prototype_model(rows_df: Any, n_prototypes: int, seed: int) -> dict[str, Any]:
    if n_prototypes < 1:
        raise ValueError("n_prototypes must be >= 1")
    stats_by_player = _fit_player_style_stats(rows_df)
    if not stats_by_player:
        return {"n_prototypes": int(n_prototypes), "scaler": None, "centers": np.zeros((0, 0), dtype=np.float32)}

    values = np.stack([_stats_vector(stats) for _, stats in sorted(stats_by_player.items())]).astype(np.float32)
    effective_clusters = min(int(n_prototypes), len(values))
    preprocessing = import_module("sklearn.preprocessing")
    cluster_mod = import_module("sklearn.cluster")
    scaler = preprocessing.StandardScaler()
    scaled = scaler.fit_transform(values)
    if effective_clusters == 1:
        centers = np.mean(scaled, axis=0, keepdims=True)
    else:
        kmeans = cluster_mod.KMeans(n_clusters=effective_clusters, random_state=int(seed), n_init=10)
        kmeans.fit(scaled)
        centers = kmeans.cluster_centers_
    return {"n_prototypes": int(n_prototypes), "scaler": scaler, "centers": centers.astype(np.float32)}


def _encode_player_style_prototype(prefix: str, stats: dict[str, float], model: dict[str, Any]) -> dict[str, float]:
    n_prototypes = int(model["n_prototypes"])
    features = _empty_prototype_features(prefix, n_prototypes)
    centers = model["centers"]
    scaler = model["scaler"]
    if float(stats.get("n_strikes", 0.0)) <= 0.0 or scaler is None or centers.size == 0:
        return features
    vector = scaler.transform(_stats_vector(stats).reshape(1, -1)).astype(np.float32)
    distances = np.linalg.norm(centers - vector, axis=1)
    scores = -distances
    scores = scores - float(scores.max())
    weights = np.exp(scores)
    weights = weights / max(float(weights.sum()), 1e-12)
    columns = _prototype_columns(prefix, n_prototypes)
    for index, weight in enumerate(weights.tolist()):
        features[columns[index]] = float(weight)
    return features


def build_player_style_lookup(clean_rows_df: Any) -> dict[int, dict[str, float]]:
    """Fit final player style lookup from all available training clean rows."""
    _validate_columns(clean_rows_df)
    return _fit_player_style_stats(clean_rows_df)


def build_test_player_style_features(test_rows_df: Any, player_style_stats: dict[int, dict[str, float]]) -> Any:
    """Build test-time player style features using a prefit training lookup."""
    _validate_columns(test_rows_df, TEST_REQUIRED_COLUMNS)
    rows: list[dict[str, float]] = []
    for _, group in test_rows_df.groupby("rally_uid", sort=True):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if group.empty:
            continue
        last = group.iloc[-1]
        next_player_id = int(last["gamePlayerOtherId"])
        opponent_player_id = int(last["gamePlayerId"])
        row = {}
        row.update(_prefixed_player_style("next", _lookup_player_style(player_style_stats, next_player_id)))
        row.update(_prefixed_player_style("opp", _lookup_player_style(player_style_stats, opponent_player_id)))
        rows.append(row)
    return pd.DataFrame(rows)


def build_test_player_style_prototype_features(
    test_rows_df: Any,
    clean_rows_df: Any,
    n_prototypes: int = 8,
    seed: int = 42,
    context_scope: str = "global_test_visible",
) -> Any:
    """Build test-time prototype style features from visible test context.

    Prototypes are fitted from training clean rows. By default, player summaries
    are aggregated from the whole visible test set before per-rally lookup, so a
    train-unseen player can use behavior observed in other test rows.
    """
    if context_scope not in {"sample", "global_test_visible"}:
        raise ValueError("context_scope must be one of: sample, global_test_visible")
    _validate_columns(test_rows_df, TEST_REQUIRED_COLUMNS)
    _validate_columns(clean_rows_df)
    model = _fit_player_style_prototype_model(clean_rows_df, n_prototypes, seed)
    global_test_stats = _fit_player_style_stats(test_rows_df) if context_scope == "global_test_visible" else {}
    rows: list[dict[str, float]] = []
    for _, group in test_rows_df.groupby("rally_uid", sort=True):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if group.empty:
            continue
        last = group.iloc[-1]
        next_player_id = int(last["gamePlayerOtherId"])
        opponent_player_id = int(last["gamePlayerId"])
        next_stats = (
            global_test_stats.get(next_player_id, _empty_player_style_stats())
            if context_scope == "global_test_visible"
            else _fit_player_style_stats_for_player(group, next_player_id)
        )
        opp_stats = (
            global_test_stats.get(opponent_player_id, _empty_player_style_stats())
            if context_scope == "global_test_visible"
            else _fit_player_style_stats_for_player(group, opponent_player_id)
        )
        row = {}
        row.update(_encode_player_style_prototype(
            "next",
            next_stats,
            model,
        ))
        row.update(_encode_player_style_prototype(
            "opp",
            opp_stats,
            model,
        ))
        rows.append(row)
    return pd.DataFrame(rows)


def build_fold_safe_player_style_features(clean_rows_df: Any, prefix_samples: Any) -> Any:
    """Build out-of-fold player style features aligned to ``prefix_samples``.

    For a sample in fold F, player priors are fitted only from rows whose rally
    belongs to folds other than F. This prevents validation-fold action/point
    distributions from leaking back into validation features. Raw player IDs are
    used only for lookup and are never emitted as feature columns.
    """
    _validate_columns(clean_rows_df)
    required_prefix_cols = {"rally_uid", "match", "fold", "prefix_len"}
    missing = sorted(required_prefix_cols - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 player-style 必要欄位: {missing}")

    fold_by_rally = prefix_samples[["rally_uid", "fold"]].drop_duplicates("rally_uid")
    clean_with_fold = clean_rows_df.merge(fold_by_rally, on="rally_uid", how="left", validate="many_to_one")
    if clean_with_fold["fold"].isna().any():
        fold_by_match = prefix_samples[["match", "fold"]].drop_duplicates()
        fold_counts_by_match = fold_by_match.groupby("match")["fold"].nunique()
        conflicting_matches = fold_counts_by_match.loc[fold_counts_by_match > 1].index.tolist()
        if conflicting_matches:
            preview = ", ".join(str(int(match)) for match in conflicting_matches[:5])
            raise ValueError(f"prefix_samples 的同一 match 出現在多個 fold: {preview}")

        match_to_fold = fold_by_match.drop_duplicates("match").set_index("match")["fold"]
        missing_mask = clean_with_fold["fold"].isna()
        clean_with_fold.loc[missing_mask, "fold"] = clean_with_fold.loc[missing_mask, "match"].map(match_to_fold)

    clean_with_fold = clean_with_fold.loc[clean_with_fold["fold"].notna()].copy()

    grouped = {
        int(rally_uid): group.sort_values("strikeNumber").reset_index(drop=True)
        for rally_uid, group in clean_rows_df.groupby("rally_uid", sort=True)
    }
    stats_by_fold: dict[int, dict[int, dict[str, float]]] = {}
    for fold in sorted(int(value) for value in prefix_samples["fold"].unique()):
        fit_rows = clean_with_fold.loc[clean_with_fold["fold"].astype(int) != fold]
        stats_by_fold[fold] = _fit_player_style_stats(fit_rows)

    rows: list[dict[str, float]] = []
    output_index: list[object] = []
    for index, sample in prefix_samples.iterrows():
        rally_uid = int(sample["rally_uid"])
        context_start = _sample_context_start(sample)
        prefix_len = int(sample["prefix_len"])
        sample_fold = int(sample["fold"])
        if rally_uid not in grouped:
            raise ValueError(f"prefix sample references missing rally_uid={rally_uid}")
        context = grouped[rally_uid].iloc[context_start:context_start + prefix_len]
        if len(context) != prefix_len or context.empty:
            raise ValueError(f"sample {sample.get('sample_id', rally_uid)!r} context 長度不一致")
        last = context.iloc[-1]
        next_player_id = int(last["gamePlayerOtherId"])
        opponent_player_id = int(last["gamePlayerId"])
        fold_stats = stats_by_fold[sample_fold]
        row = {}
        row.update(_prefixed_player_style("next", _lookup_player_style(fold_stats, next_player_id)))
        row.update(_prefixed_player_style("opp", _lookup_player_style(fold_stats, opponent_player_id)))
        rows.append(row)
        output_index.append(index)

    features = pd.DataFrame(rows)
    features.index = output_index
    forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(features.columns)
    if forbidden:
        raise ValueError(f"player style 特徵包含禁止輸入欄位: {sorted(forbidden)}")
    raw_id_columns = [col for col in features.columns if "gamePlayerId" in col or "gamePlayerOtherId" in col]
    if raw_id_columns:
        raise ValueError(f"player style 特徵包含 raw player id 欄位: {raw_id_columns}")
    return features


def build_fold_safe_player_style_prototype_features(
    clean_rows_df: Any,
    prefix_samples: Any,
    n_prototypes: int = 8,
    seed: int = 42,
    context_scope: str = "global_fold_visible",
) -> Any:
    """Build fold-safe prototype style features aligned to ``prefix_samples``.

    For validation fold F, prototypes are fitted only from rows in folds other
    than F. By default player summaries are aggregated from all rows visible in
    the sample's fold before per-sample lookup, matching the test-time global
    visible style workflow while preserving fold-local prototype fitting.
    """
    if context_scope not in {"sample", "global_fold_visible"}:
        raise ValueError("context_scope must be one of: sample, global_fold_visible")
    _validate_columns(clean_rows_df)
    required_prefix_cols = {"rally_uid", "match", "fold", "prefix_len"}
    missing = sorted(required_prefix_cols - set(prefix_samples.columns))
    if missing:
        raise ValueError(f"prefix_samples 缺少 player-style prototype 必要欄位: {missing}")

    fold_by_rally = prefix_samples[["rally_uid", "fold"]].drop_duplicates("rally_uid")
    clean_with_fold = clean_rows_df.merge(fold_by_rally, on="rally_uid", how="left", validate="many_to_one")
    if clean_with_fold["fold"].isna().any():
        fold_by_match = prefix_samples[["match", "fold"]].drop_duplicates()
        fold_counts_by_match = fold_by_match.groupby("match")["fold"].nunique()
        conflicting_matches = fold_counts_by_match.loc[fold_counts_by_match > 1].index.tolist()
        if conflicting_matches:
            preview = ", ".join(str(int(match)) for match in conflicting_matches[:5])
            raise ValueError(f"prefix_samples 的同一 match 出現在多個 fold: {preview}")
        match_to_fold = fold_by_match.drop_duplicates("match").set_index("match")["fold"]
        missing_mask = clean_with_fold["fold"].isna()
        clean_with_fold.loc[missing_mask, "fold"] = clean_with_fold.loc[missing_mask, "match"].map(match_to_fold)
    clean_with_fold = clean_with_fold.loc[clean_with_fold["fold"].notna()].copy()

    grouped = {
        int(rally_uid): group.sort_values("strikeNumber").reset_index(drop=True)
        for rally_uid, group in clean_rows_df.groupby("rally_uid", sort=True)
    }
    model_by_fold: dict[int, dict[str, Any]] = {}
    visible_stats_by_fold: dict[int, dict[int, dict[str, float]]] = {}
    for fold in sorted(int(value) for value in prefix_samples["fold"].unique()):
        fit_rows = clean_with_fold.loc[clean_with_fold["fold"].astype(int) != fold]
        model_by_fold[fold] = _fit_player_style_prototype_model(fit_rows, n_prototypes, seed)
        visible_rows = clean_with_fold.loc[clean_with_fold["fold"].astype(int) == fold]
        visible_stats_by_fold[fold] = _fit_player_style_stats(visible_rows)

    rows: list[dict[str, float]] = []
    output_index: list[object] = []
    for index, sample in prefix_samples.iterrows():
        rally_uid = int(sample["rally_uid"])
        context_start = _sample_context_start(sample)
        prefix_len = int(sample["prefix_len"])
        sample_fold = int(sample["fold"])
        if rally_uid not in grouped:
            raise ValueError(f"prefix sample references missing rally_uid={rally_uid}")
        context = grouped[rally_uid].iloc[context_start:context_start + prefix_len]
        if len(context) != prefix_len or context.empty:
            raise ValueError(f"sample {sample.get('sample_id', rally_uid)!r} context 長度不一致")
        last = context.iloc[-1]
        next_player_id = int(last["gamePlayerOtherId"])
        opponent_player_id = int(last["gamePlayerId"])
        model = model_by_fold[sample_fold]
        visible_stats = visible_stats_by_fold[sample_fold]
        if context_scope == "global_fold_visible":
            next_stats = visible_stats.get(next_player_id, _empty_player_style_stats())
            opp_stats = visible_stats.get(opponent_player_id, _empty_player_style_stats())
        else:
            next_stats = _fit_player_style_stats_for_player(context, next_player_id)
            opp_stats = _fit_player_style_stats_for_player(context, opponent_player_id)
        row = {}
        row.update(_encode_player_style_prototype(
            "next",
            next_stats,
            model,
        ))
        row.update(_encode_player_style_prototype(
            "opp",
            opp_stats,
            model,
        ))
        rows.append(row)
        output_index.append(index)

    features = pd.DataFrame(rows)
    features.index = output_index
    forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(features.columns)
    if forbidden:
        raise ValueError(f"player style prototype 特徵包含禁止輸入欄位: {sorted(forbidden)}")
    raw_id_columns = [col for col in features.columns if "gamePlayerId" in col or "gamePlayerOtherId" in col]
    if raw_id_columns:
        raise ValueError(f"player style prototype 特徵包含 raw player id 欄位: {raw_id_columns}")
    return features


def build_model_tables(
    clean_rows_df: Any,
    prefix_samples: Any,
    point_target_policy: str = "keep",
    include_player_style_features: bool = False,
    player_style_feature_method: str = "stats",
    player_style_n_prototypes: int = 8,
    seed: int = 42,
) -> tuple[Any, Any, Any]:
    """分離模型輸入特徵、label 與 meta，避免 label 欄位誤入模型。"""
    all_features = build_feature_matrix(
        clean_rows_df,
        prefix_samples,
        include_player_style_features=include_player_style_features,
        player_style_feature_method=player_style_feature_method,
        player_style_n_prototypes=player_style_n_prototypes,
        seed=seed,
    )
    selected = prefix_samples.copy()
    if "context_start" not in selected.columns:
        selected["context_start"] = 0
    features = all_features.loc[selected.index].copy()
    labels = selected[LABEL_COLUMNS].copy()
    meta = selected[META_COLUMNS].copy()
    if LOSS_WEIGHT_COLUMN in selected.columns:
        meta[LOSS_WEIGHT_COLUMN] = selected[LOSS_WEIGHT_COLUMN].astype(float)
    labels.index = selected.index
    meta.index = selected.index
    return features, labels, meta


def build_experiment_manifest(
    train_path: Path,
    test_path: Path,
    clean_report: dict[str, int],
    rally_table: Any,
    fold_assignments: Any,
    prefix_samples: Any,
    test_prefix_samples: Any,
    test_context_distribution: dict[int, float],
    n_folds: int,
    seed: int,
    prefix_strategy: str = "all",
    base_prefix_sample_count: int | None = None,
    augmentation_multiplier: float = 1.0,
    balance_target_quantile: float = POINT_CLASS_BALANCE_TARGET_QUANTILE,
    split_policy: str = "match_group_kfold",
    holdout_ratio: float = 0.1,
    include_player_style_features: bool = False,
    player_style_feature_method: str = "stats",
    player_style_n_prototypes: int = 8,
    prefix_loss_weight_policy: str = "none",
    train_complement_class_coverage: dict[str, object] | None = None,
    enforce_train_complement_class_coverage: bool = False,
) -> dict[str, object]:
    """建立可追溯的資料產物 manifest。"""
    effective_folds = int(fold_assignments["fold"].nunique()) if not fold_assignments.empty else 0
    invalid_action_targets = int((~prefix_samples["valid_action_target"].astype(bool)).sum()) if "valid_action_target" in prefix_samples.columns else 0
    prefix_sampling: dict[str, object] = {
        "strategy": prefix_strategy,
        "base_prefix_samples": int(
            len(prefix_samples) if base_prefix_sample_count is None else base_prefix_sample_count
        ),
        "augmentation_multiplier": float(augmentation_multiplier),
    }
    if prefix_strategy in {
        "single_prefix_action_class_balanced",
        "single_prefix_point_class_balanced",
        "single_prefix_winner_class_balanced",
        "action_class_balanced",
        "point_class_balanced",
        "winner_class_balanced",
        "sliding_point_class_balanced",
        "sliding_point_class_balanced_weighted",
        "sliding_prefix_bucket_point_class_balanced",
    }:
        label_by_strategy = {
            "single_prefix_action_class_balanced": "label_actionId",
            "single_prefix_point_class_balanced": "label_pointId",
            "single_prefix_winner_class_balanced": "label_serverGetPoint",
            "action_class_balanced": "label_actionId",
            "point_class_balanced": "label_pointId",
            "winner_class_balanced": "label_serverGetPoint",
            "sliding_point_class_balanced": "label_pointId",
            "sliding_point_class_balanced_weighted": "label_pointId",
            "sliding_prefix_bucket_point_class_balanced": "label_pointId",
        }
        class_balance: dict[str, object] = {
            "target": label_by_strategy[prefix_strategy],
            "target_count": "per-fold quantile of target class counts",
            "target_quantile": float(balance_target_quantile),
            "minority_policy": "preserve originals and duplicate with replacement up to target_count",
            "majority_policy": "sample without replacement down to target_count",
            "fold_local": True,
        }
        if prefix_strategy.startswith("single_prefix_"):
            class_balance["base_context_policy"] = "one_test_context_matched_prefix_per_rally"
        if prefix_strategy == "sliding_prefix_bucket_point_class_balanced":
            class_balance.update({
                "prefix_buckets": ["prefix_len_eq_1", "prefix_len_eq_2", "prefix_len_ge_3"],
                "within_prefix_len_bucket": True,
                "target_count": "per-fold and per-prefix-bucket quantile of point class counts",
            })
        balance_manifest_key = (
            "class_balance"
            if prefix_strategy in {
                "action_class_balanced",
                "winner_class_balanced",
                "single_prefix_action_class_balanced",
                "single_prefix_winner_class_balanced",
            }
            else "point_class_balance"
        )
        prefix_sampling[balance_manifest_key] = class_balance
    if prefix_strategy == "sliding_point_class_balanced":
        prefix_sampling["window_policy"] = "all_contiguous_windows_before_point_class_balance"
    if prefix_strategy == "sliding_prefix_bucket_point_class_balanced":
        prefix_sampling["window_policy"] = "all_contiguous_windows_before_prefix_bucket_point_class_balance"
    if prefix_strategy == "sliding_point_class_balanced_weighted":
        prefix_sampling["window_policy"] = "all_contiguous_windows_before_point_class_balance"
        prefix_sampling["loss_weighting"] = {
            "column": LOSS_WEIGHT_COLUMN,
            "policy": "window_balance_before_point_class_balance",
            "window_balance": "inverse_windows_per_target_event",
            "normalization": "mean_one_before_point_class_balance",
            "intended_usage": "train-time sample loss weighting",
        }
    if prefix_strategy == "phase_prefix_balanced":
        prefix_sampling["phase_prefix_balance"] = {
            "prefix_buckets": ["prefix_len_eq_1", "prefix_len_eq_2", "prefix_len_ge_3"],
            "phase_buckets": ["receive_next", "third_ball_next", "rally_next"],
            "components": ["prefix_bucket", "next_phase_x_action", "next_phase_x_point"],
            "fold_local": True,
            "max_sampling_weight": PHASE_PREFIX_SAMPLING_WEIGHT_MAX,
            "intended_usage": "data augmentation only; no train-time row weight emitted",
        }
    if prefix_strategy.startswith("single_prefix_"):
        prefix_sampling["context_policy"] = {
            "prefix_expansion": False,
            "samples_per_rally_before_balance": 1,
            "context_start": 0,
            "prefix_len_source": "sampled_from_test_context_distribution_with_per_rally_length_cap",
            "target_policy": "next_clean_row_after_selected_prefix",
        }
    if clean_report.get("max_train_rally_length") is not None:
        prefix_sampling["train_rally_length_filter"] = {
            "max_train_rally_length": int(clean_report["max_train_rally_length"]),
            "applied_at": "before_fold_assignment_and_prefix_expansion",
            "scope": "train_clean_rows_only",
            "drop_policy": "drop_entire_rally_when_clean_length_exceeds_limit",
        }
    if prefix_strategy == "sliding_windows_balanced":
        prefix_sampling["loss_weighting"] = {
            "column": LOSS_WEIGHT_COLUMN,
            "window_balance": "inverse_windows_per_target_event",
            "target_balance": "mean_inverse_frequency_action_point_winner",
            "normalization": "mean_one",
            "max_weight": LOSS_WEIGHT_MAX,
            "intended_usage": "train-time sample/loss weighting only",
        }
    if prefix_loss_weight_policy == "rally_equal":
        prefix_sampling["loss_weighting"] = {
            "column": LOSS_WEIGHT_COLUMN,
            "policy": "rally_equal",
            "row_weight": "inverse_prefix_rows_per_rally",
            "normalization": "mean_one",
            "intended_usage": "train-time sample/loss weighting only; validation rows remain natural",
        }

    folds: dict[str, object] = {
        "n_folds": int(n_folds),
        "effective_folds": effective_folds,
        "seed": int(seed),
        "group_column": "match",
        "split_policy": split_policy,
    }
    if split_policy == "match_group_holdout":
        folds.update({
            "holdout_ratio": float(holdout_ratio),
            "holdout_fold": SINGLE_HOLDOUT_VAL_FOLD,
            "train_fold": SINGLE_HOLDOUT_TRAIN_FOLD,
        })
    if train_complement_class_coverage is not None:
        folds["train_complement_class_coverage"] = train_complement_class_coverage
        folds["enforce_train_complement_class_coverage"] = bool(enforce_train_complement_class_coverage)

    route_fields: dict[str, object] = {}
    if prefix_strategy.startswith("single_prefix_"):
        route_fields = {
            "dataset_route": "single_prefix_test_context_matched",
            "context_policy": "one_prefix_per_train_rally_sampled_from_test_context_distribution",
            "context_start_policy": "zero_based_rally_start_only",
            "target_policy": "next_clean_row_after_selected_prefix",
            "split_policy": "match_group_kfold_before_single_prefix_sampling"
            if split_policy == "match_group_kfold"
            else "match_group_holdout_before_single_prefix_sampling",
            "test_surface": str(test_path),
        }

    manifest: dict[str, object] = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        **route_fields,
        "inputs": {
            "train_path": str(train_path),
            "test_path": str(test_path),
        },
        "hashes": {
            "rally_table": _stable_dataframe_hash(rally_table),
            "fold_assignments": _stable_dataframe_hash(fold_assignments),
            "prefix_samples": _stable_dataframe_hash(prefix_samples),
            "test_prefix_samples": _stable_dataframe_hash(test_prefix_samples),
        },
        "cleaning": clean_report,
        "folds": folds,
        "rows": {
            "rallies": int(len(rally_table)),
            "prefix_samples": int(len(prefix_samples)),
            "test_prefix_samples": int(len(test_prefix_samples)),
        },
        "targets": {
            "point_target_policy": "point_labels_are_direct_integers",
            "action_target_policy": "serve_only_action_ids_15_16_are_context_only_when_target_strike_is_not_first",
            "invalid_action_targets": invalid_action_targets,
            "invalid_action_target_policy": "preserve_rows_for_point_winner_and_context_but_ignore_action_loss",
        },
        "prefix_sampling": prefix_sampling,
        "leakage_guards": {
            "forbidden_input_columns": sorted(FORBIDDEN_INPUT_COLUMNS),
            "split_before_prefix_expansion": True,
            "grouped_by_match": True,
            "player_style_out_of_fold": bool(include_player_style_features),
            "context_start_zero_only": bool(prefix_strategy.startswith("single_prefix_")),
            "test_contexts_from_data_test_new": bool(prefix_strategy.startswith("single_prefix_")),
            "raw_player_id_features": False,
            "player_style_feature_method": player_style_feature_method if include_player_style_features else "none",
            "player_style_n_prototypes": int(player_style_n_prototypes) if include_player_style_features else 0,
            "player_style_context_scope": "global_fold_visible" if include_player_style_features and player_style_feature_method == "prototype" else "out_of_fold_lookup" if include_player_style_features else "none",
        },
        "test_context_distribution": test_context_distribution,
        "artifacts": {},
    }
    return _json_ready(manifest)


def write_dataset_artifacts(
    out_dir: Path,
    clean_rows_df: Any,
    rally_table: Any,
    fold_assignments: Any,
    prefix_samples: Any,
    test_prefix_samples: Any,
    manifest: dict[str, object],
    clean_test_rows_df: Any | None = None,
    player_style_features_df: Any | None = None,
) -> dict[str, Path]:
    """將資料集建置產物寫入目錄，並補上 artifact hash。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "clean_rows": clean_rows_df,
        "rally_table": rally_table,
        "fold_assignments": fold_assignments,
        "prefix_samples": prefix_samples,
        "test_prefix_samples": test_prefix_samples,
    }
    if clean_test_rows_df is not None:
        tables["clean_test_rows"] = clean_test_rows_df
    if player_style_features_df is not None:
        tables["player_style_features"] = player_style_features_df
    else:
        stale_player_style_path = out_dir / "player_style_features.csv"
        if stale_player_style_path.exists():
            stale_player_style_path.unlink()

    paths: dict[str, Path] = {}
    artifact_meta: dict[str, dict[str, str]] = {}
    for name, table in tables.items():
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=False, lineterminator="\n")
        paths[name] = path
        artifact_meta[name] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    manifest_to_write = dict(manifest)
    manifest_to_write["artifacts"] = artifact_meta
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(_json_ready(manifest_to_write), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    paths["manifest"] = manifest_path
    return paths


def build_dataset_artifacts_from_csv(
    train_path: Path,
    test_path: Path,
    out_dir: Path,
    n_folds: int = 5,
    seed: int = 42,
    prefix_strategy: str = "all",
    augmentation_multiplier: float = 1.0,
    balance_target_quantile: float = POINT_CLASS_BALANCE_TARGET_QUANTILE,
    split_policy: str = "match_group_kfold",
    holdout_ratio: float = 0.1,
    max_train_rally_length: int | None = None,
    include_player_style_features: bool = False,
    player_style_feature_method: str = "stats",
    player_style_n_prototypes: int = 8,
    prefix_loss_weight_policy: str = "none",
    enforce_train_complement_class_coverage: bool = False,
    include_test_context_train_prefixes: bool = False,
) -> dict[str, Path]:
    """從 train/test CSV 建立第一階段資料產物。"""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    clean_train, clean_report = clean_rows(train_df)
    clean_train, length_filter_report = filter_rallies_by_max_length(clean_train, max_train_rally_length)
    clean_report = {**clean_report, **length_filter_report, "output_rows_after_length_filter": int(len(clean_train))}
    clean_test, test_clean_report = clean_rows(test_df, TEST_REQUIRED_COLUMNS)
    rally_table = build_rally_table(clean_train)
    if split_policy == "match_group_kfold":
        fold_assignments = build_fold_assignments(rally_table, n_folds=n_folds, seed=seed)
    elif split_policy == "match_group_holdout":
        fold_assignments = build_single_holdout_assignments(rally_table, holdout_ratio=holdout_ratio, seed=seed)
    else:
        raise ValueError("split_policy 必須是 'match_group_kfold' 或 'match_group_holdout'")
    test_prefix_samples = build_test_prefix_samples(clean_test)
    test_context_distribution = build_context_length_distribution(clean_test)
    if prefix_strategy in {
        "sliding_windows",
        "sliding_windows_balanced",
        "sliding_point_class_balanced",
        "sliding_point_class_balanced_weighted",
        "sliding_prefix_bucket_point_class_balanced",
    }:
        base_prefix_samples = build_sliding_window_prefix_samples(clean_train, fold_assignments)
    elif prefix_strategy in {
        "single_prefix_action_class_balanced",
        "single_prefix_point_class_balanced",
        "single_prefix_winner_class_balanced",
    }:
        base_prefix_samples = build_single_prefix_samples(
            clean_train,
            fold_assignments,
            target_context_distribution=test_context_distribution,
            seed=seed,
        )
    else:
        base_prefix_samples = build_prefix_samples(clean_train, fold_assignments)
    train_complement_class_coverage = None
    try:
        train_complement_class_coverage = validate_train_complement_class_coverage(base_prefix_samples)
    except ValueError:
        if enforce_train_complement_class_coverage:
            raise
    prefix_samples = apply_prefix_strategy(
        base_prefix_samples,
        test_context_distribution=test_context_distribution,
        prefix_strategy=prefix_strategy,
        augmentation_multiplier=augmentation_multiplier,
        seed=seed,
        balance_target_quantile=balance_target_quantile,
    )
    prefix_samples = apply_prefix_loss_weight_policy(prefix_samples, prefix_loss_weight_policy)
    clean_rows_for_artifacts = clean_train
    test_context_train_prefixes = pd.DataFrame()
    if include_test_context_train_prefixes:
        test_context_train_prefixes = build_test_context_train_prefix_samples(clean_test)
        if not test_context_train_prefixes.empty:
            prefix_samples = pd.concat([prefix_samples, test_context_train_prefixes], ignore_index=True)
            prefix_samples["sample_source"] = prefix_samples["sample_source"].fillna("train")
            clean_test_for_training = clean_test.copy()
            if "serverGetPoint" not in clean_test_for_training.columns:
                clean_test_for_training["serverGetPoint"] = 0
            clean_test_for_training = clean_test_for_training[clean_train.columns]
            clean_rows_for_artifacts = pd.concat([clean_train, clean_test_for_training], ignore_index=True)
    player_style_features = None
    if include_player_style_features:
        if player_style_feature_method == "stats":
            player_style_features = build_fold_safe_player_style_features(clean_rows_for_artifacts, prefix_samples)
        elif player_style_feature_method == "prototype":
            player_style_features = build_fold_safe_player_style_prototype_features(
                clean_rows_for_artifacts,
                prefix_samples,
                n_prototypes=player_style_n_prototypes,
                seed=seed,
            )
        else:
            raise ValueError("player_style_feature_method must be one of: stats, prototype")
    manifest = build_experiment_manifest(
        train_path=train_path,
        test_path=test_path,
        clean_report=clean_report,
        rally_table=rally_table,
        fold_assignments=fold_assignments,
        prefix_samples=prefix_samples,
        test_prefix_samples=test_prefix_samples,
        test_context_distribution=test_context_distribution,
        n_folds=n_folds,
        seed=seed,
        prefix_strategy=prefix_strategy,
        base_prefix_sample_count=len(base_prefix_samples),
        augmentation_multiplier=augmentation_multiplier,
        balance_target_quantile=balance_target_quantile,
        split_policy=split_policy,
        holdout_ratio=holdout_ratio,
        include_player_style_features=include_player_style_features,
        player_style_feature_method=player_style_feature_method,
        player_style_n_prototypes=player_style_n_prototypes,
        prefix_loss_weight_policy=prefix_loss_weight_policy,
        train_complement_class_coverage=train_complement_class_coverage,
        enforce_train_complement_class_coverage=enforce_train_complement_class_coverage,
    )
    inputs = dict(manifest["inputs"]) if isinstance(manifest["inputs"], dict) else {}
    inputs["train_sha256"] = _file_sha256(train_path)
    inputs["test_sha256"] = _file_sha256(test_path)
    manifest["inputs"] = inputs
    manifest["test_cleaning"] = _json_ready(test_clean_report)
    if include_test_context_train_prefixes:
        prefix_sampling = dict(cast(dict[str, object], manifest.get("prefix_sampling", {})))
        prefix_sampling["test_context_train_prefixes"] = {
            "source": "data_test_new_visible_context_only",
            "rows_added": int(len(test_context_train_prefixes)),
            "fold": -1,
            "target_policy": "next_visible_context_row_only_not_hidden_submission_target",
        }
        manifest["prefix_sampling"] = prefix_sampling
        leakage_guards = dict(cast(dict[str, object], manifest.get("leakage_guards", {})))
        leakage_guards["test_context_train_prefixes"] = True
        leakage_guards["test_context_train_prefixes_train_only"] = True
        leakage_guards["test_contexts_from_data_test_new"] = True
        leakage_guards["hidden_test_targets_used"] = False
        manifest["leakage_guards"] = leakage_guards
        rows = dict(cast(dict[str, object], manifest.get("rows", {})))
        rows["train_clean_rows"] = int(len(clean_train))
        rows["clean_rows_including_test_context"] = int(len(clean_rows_for_artifacts))
        rows["test_context_train_prefix_samples"] = int(len(test_context_train_prefixes))
        manifest["rows"] = rows
    return write_dataset_artifacts(
        out_dir=out_dir,
        clean_rows_df=clean_rows_for_artifacts,
        rally_table=rally_table,
        fold_assignments=fold_assignments,
        prefix_samples=prefix_samples,
        test_prefix_samples=test_prefix_samples,
        clean_test_rows_df=clean_test,
        player_style_features_df=player_style_features,
        manifest=manifest,
    )


def main() -> None:
    """命令列入口：建立可重複資料產物。"""
    parser = argparse.ArgumentParser(description="建立 AI CUP 桌球資料處理產物")
    parser.add_argument("--train-csv", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test_new.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/core"))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument(
        "--split-policy",
        choices=["match_group_kfold", "match_group_holdout"],
        default="match_group_kfold",
    )
    parser.add_argument("--holdout-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prefix-strategy",
        choices=[
            "all",
            "test_context_augmented",
            "single_prefix_action_class_balanced",
            "single_prefix_point_class_balanced",
            "single_prefix_winner_class_balanced",
            "action_class_balanced",
            "point_class_balanced",
            "winner_class_balanced",
            "sliding_point_class_balanced",
            "sliding_point_class_balanced_weighted",
            "sliding_prefix_bucket_point_class_balanced",
            "phase_prefix_balanced",
            "sliding_windows",
            "sliding_windows_balanced",
        ],
        default="all",
    )
    parser.add_argument("--augmentation-multiplier", type=float, default=1.0)
    parser.add_argument("--balance-target-quantile", type=float, default=POINT_CLASS_BALANCE_TARGET_QUANTILE)
    parser.add_argument("--max-train-rally-length", type=int, default=None)
    parser.add_argument("--prefix-loss-weight-policy", choices=sorted(PREFIX_LOSS_WEIGHT_POLICIES), default="none")
    parser.add_argument("--include-player-style-features", action="store_true")
    parser.add_argument("--player-style-feature-method", choices=["stats", "prototype"], default="stats")
    parser.add_argument("--player-style-n-prototypes", type=int, default=8)
    parser.add_argument("--enforce-train-complement-class-coverage", action="store_true")
    parser.add_argument("--include-test-context-train-prefixes", action="store_true")
    args = parser.parse_args()

    paths = build_dataset_artifacts_from_csv(
        train_path=args.train_csv,
        test_path=args.test_csv,
        out_dir=args.out_dir,
        n_folds=args.n_folds,
        seed=args.seed,
        split_policy=args.split_policy,
        holdout_ratio=args.holdout_ratio,
        prefix_strategy=args.prefix_strategy,
        augmentation_multiplier=args.augmentation_multiplier,
        balance_target_quantile=args.balance_target_quantile,
        max_train_rally_length=args.max_train_rally_length,
        include_player_style_features=args.include_player_style_features,
        player_style_feature_method=args.player_style_feature_method,
        player_style_n_prototypes=args.player_style_n_prototypes,
        prefix_loss_weight_policy=args.prefix_loss_weight_policy,
        enforce_train_complement_class_coverage=args.enforce_train_complement_class_coverage,
        include_test_context_train_prefixes=args.include_test_context_train_prefixes,
    )
    print(f"已建立資料產物：{paths['manifest']}")


if __name__ == "__main__":
    main()
