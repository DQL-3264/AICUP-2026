"""Data loader for AI CUP 2026 pingpong — Phase 1 rewrite.

Key changes vs v1:
  - Features encoded as integer category IDs (for nn.Embedding), not float
  - Per-strike teacher forcing: each rally produces N-1 (input, target) pairs
    at the sequence level — model outputs (B, T, C) and loss is per-position
  - strikeNumber clipped to [0, 40]
  - positionId naturally handled (0 after strike 2, embedding learns this)
  - Style Encoder support preserved but off by default
"""
# pyright: reportMissingTypeStubs=false, reportUnknownVariableType=false, reportUnusedImport=false, reportAny=false, reportMissingParameterType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportImplicitStringConcatenation=false, reportExplicitAny=false, reportUnusedFunction=false, reportUnannotatedClassAttribute=false, reportUnknownLambdaType=false, reportUnusedCallResult=false, reportUnusedParameter=false

import json
from pathlib import Path
from importlib import import_module
from typing import Any

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from workbase.data.constants import (
    FEATURES, HANDID_FEAT_IDX, PLAYER_ID_FEATURES, STRIKE_NUMBER_MAX, PAD_TOKEN, IGNORE_INDEX
)
from workbase.data.dataset_builder import (
    POINT_CLASS_BALANCE_TARGET_QUANTILE,
    SERVE_ONLY_ACTION_IDS,
    balance_prefixes_by_action_class,
    balance_prefixes_by_point_class,
)
from workbase.evaluation.prediction_cache import validate_auxiliary_label_visibility
from workbase.utils import PHASE_BUCKETS, phase_bucket_from_length

try:
    torch = import_module("torch")
    DataLoader = getattr(import_module("torch.utils.data"), "DataLoader")
except ModuleNotFoundError:
    torch = None
    DataLoader = None


METHOD_A_SHORT_PREFIX_LENS = (1, 2)
METHOD_A_SHORT_LOSS_WEIGHT = 2.0
METHOD_A_GENERAL_LOSS_WEIGHT = 0.5
METHOD_A_WEAK_POINT_CLASSES = frozenset({1, 3, 4, 7})
METHOD_A_PREFIX_VISIBLE_AUXILIARY_LABELS = frozenset({
    "phase_bucket",
    "phase_bucket_idx",
    "weak_point_class",
    "receiver_next",
    "receive_next_proxy",
    "next_player_seen_proxy",
    "opp_player_seen_proxy",
    "label_actionId",
    "label_pointId",
    "label_serverGetPoint",
})


# ─── Category encoding ──────────────────────────────────────

def _feature_columns(include_player_id_features=False):
    columns = list(FEATURES)
    if include_player_id_features:
        columns.extend(PLAYER_ID_FEATURES)
    return columns

def _add_computed_features(df):
    """Add computed features to DataFrame before encoding."""
    df = df.copy()
    df["strikeNumber"] = df["strikeNumber"].clip(0, STRIKE_NUMBER_MAX)
    df["player_side"] = (df["strikeNumber"] - 1) % 2  # 0=server, 1=receiver
    return df


def build_category_maps(train_csv, include_player_id_features=False):
    """Scan train.csv to build {col: sorted unique values} and class mappings.

    Returns:
        cats: dict[col -> list of unique values]
        num_tokens: list[int] — num_categories + 1 (for padding) per feature
        act_classes: sorted np array of unique actionId values
        pt_classes: sorted np array of unique pointId values
    """
    return build_category_maps_from_rows(
        pd.read_csv(train_csv),
        include_player_id_features=include_player_id_features,
    )


def build_category_maps_from_rows(rows_df, include_player_id_features=False):
    """Build feature category maps from already-cleaned strike rows."""
    df = _add_computed_features(rows_df)
    cats = {}
    feature_columns = _feature_columns(include_player_id_features)
    missing = sorted(set(feature_columns) - set(df.columns))
    if missing:
        raise ValueError(f"rows_df missing NN feature columns: {missing}")
    for col in feature_columns:
        cats[col] = sorted(df[col].unique())
    num_tokens = [len(cats[col]) + 1 for col in feature_columns]  # +1 for padding idx 0
    act_classes = np.sort(df["actionId"].unique())
    pt_classes = np.sort(df["pointId"].unique())
    return cats, num_tokens, act_classes, pt_classes


def _parse_bool_value(value: Any, field_name: str = "boolean value") -> bool:
    if pd.isna(value):
        raise ValueError(f"{field_name} contains a missing boolean value")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        if value in (0, 1):
            return bool(value)
    if isinstance(value, (float, np.floating)):
        if value in (0.0, 1.0):
            return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"{field_name} must be a boolean-like value, got {value!r}")


def _valid_action_targets(prefixes):
    if "valid_action_target" not in prefixes.columns:
        return pd.Series(True, index=prefixes.index, dtype=bool)
    return pd.Series(
        [_parse_bool_value(value, field_name="valid_action_target") for value in prefixes["valid_action_target"].tolist()],
        index=prefixes.index,
        dtype=bool,
    )


def build_target_maps_from_prefix_samples(prefix_samples_df, point_target_policy="keep"):
    """Build target class maps from dataset-builder prefix samples."""
    prefixes = prefix_samples_df.copy()

    valid_action_targets = _valid_action_targets(prefixes)
    act_labels = prefixes.loc[valid_action_targets, "label_actionId"].dropna().astype(int)
    if act_labels.empty:
        raise ValueError("prefix_samples_df contains no valid action labels")

    if prefixes["label_pointId"].isna().any():
        raise ValueError("prefix_samples_df contains missing point labels")
    point_labels = prefixes["label_pointId"].astype(int)
    if point_labels.empty:
        raise ValueError("prefix_samples_df contains no point labels")

    act_classes = np.sort(act_labels.unique())
    pt_classes = np.sort(point_labels.unique())
    act_to_idx = {v: i for i, v in enumerate(act_classes)}
    pt_to_idx = {v: i for i, v in enumerate(pt_classes)}
    return act_classes, pt_classes, act_to_idx, pt_to_idx


def encode_features(df, cats, feature_columns=None):
    """Encode each feature to sequential integer codes (1-indexed, 0=padding)."""
    columns = list(feature_columns) if feature_columns is not None else list(cats.keys())
    out = np.zeros((len(df), len(columns)), dtype=np.int64)
    for i, col in enumerate(columns):
        cat_to_code = {v: idx + 1 for idx, v in enumerate(cats[col])}
        out[:, i] = df[col].map(cat_to_code).fillna(0).astype(np.int64)
    return out


def _scalar_int(value: Any) -> int:
    return int(value)


def _scalar_float(value: Any) -> float:
    return float(value)


def _scalar_bool(value: Any) -> bool:
    return bool(value)


def _sample_context_start(sample) -> int:
    if "context_start" not in sample.index:
        return 0
    value = sample["context_start"]
    if pd.isna(value):
        return 0
    return _scalar_int(value)


def _optional_bool(sample, column: str) -> bool | None:
    if column not in sample.index or pd.isna(sample[column]):
        return None
    return _parse_bool_value(sample[column], field_name=column)


def _derive_receiver_next(sample, prefix_len: int) -> bool:
    if "receiver_next" in sample.index and not pd.isna(sample["receiver_next"]):
        return _parse_bool_value(sample["receiver_next"], field_name="receiver_next")
    if "receive_next_proxy" in sample.index and not pd.isna(sample["receive_next_proxy"]):
        return _parse_bool_value(sample["receive_next_proxy"], field_name="receive_next_proxy")
    if "target_strikeNumber" in sample.index and not pd.isna(sample["target_strikeNumber"]):
        return _scalar_int(sample["target_strikeNumber"]) % 2 == 0
    return (prefix_len + 1) % 2 == 0


def _method_a_metadata(sample, prefix_len: int) -> dict[str, object]:
    label_point = _scalar_int(sample["label_pointId"])
    phase_bucket = phase_bucket_from_length(prefix_len)
    short_eligible = prefix_len in METHOD_A_SHORT_PREFIX_LENS
    receiver_next = _derive_receiver_next(sample, prefix_len)
    default_loss_weight = METHOD_A_SHORT_LOSS_WEIGHT if short_eligible else METHOD_A_GENERAL_LOSS_WEIGHT
    loss_weight = _scalar_float(sample["loss_weight"]) if "loss_weight" in sample.index and not pd.isna(sample["loss_weight"]) else default_loss_weight
    metadata: dict[str, object] = {
        "prefix_len": prefix_len,
        "phase_bucket": phase_bucket,
        "phase_bucket_idx": PHASE_BUCKETS.index(phase_bucket),
        "loss_weight": loss_weight,
        "short_prefix_loss_eligible": short_eligible,
        "general_loss_row": not short_eligible,
        "fallback_row": False,
        "weak_point_class": label_point in METHOD_A_WEAK_POINT_CLASSES,
        "receiver_next": receiver_next,
        "receive_next_proxy": receiver_next,
    }
    for column in ("next_player_seen_proxy", "opp_player_seen_proxy"):
        value = _optional_bool(sample, column)
        if value is not None:
            metadata[column] = value
    return metadata


# ─── Dataset ─────────────────────────────────────────────────

class RallyDataset:
    """Per-strike teacher forcing dataset.

    Train: X = encoded strikes 1..N-1, yA/yP = class indices of strikes 2..N
    Test:  X = encoded strikes 1..N (all available), predict next unseen strike
    """

    def __init__(self, rallies):
        self.rallies = rallies

    def __len__(self):
        return len(self.rallies)

    def __getitem__(self, idx):
        torch_mod = _require_torch()
        r = self.rallies[idx]
        X = torch_mod.tensor(r["X"], dtype=torch_mod.long)
        item = {"X": X, "L": r["L"]}

        if "yA" in r:
            item["yA"] = torch_mod.tensor(r["yA"], dtype=torch_mod.long)
            item["yP"] = torch_mod.tensor(r["yP"], dtype=torch_mod.long)
            item["yR"] = torch_mod.tensor(r["yR"], dtype=torch_mod.float32)
            if "aux_yA" in r:
                item["aux_yA"] = torch_mod.tensor(r["aux_yA"], dtype=torch_mod.long)
                item["aux_yP"] = torch_mod.tensor(r["aux_yP"], dtype=torch_mod.long)
            if any(key in r for key in ("prefix_len", "loss_weight", "phase_bucket", "player_style_features")):
                for key in (
                    "sample_id", "rally_uid", "fold", "prefix_len", "phase_bucket",
                    "phase_bucket_idx", "loss_weight", "short_prefix_loss_eligible",
                    "general_loss_row", "fallback_row",
                    "weak_point_class", "receiver_next", "receive_next_proxy",
                    "next_player_seen_proxy", "opp_player_seen_proxy", "player_style_features",
                ):
                    if key in r:
                        item[key] = r[key]
        else:
            item["rally_uid"] = r["rally_uid"]
            if "player_style_features" in r:
                item["player_style_features"] = r["player_style_features"]

        return item


class ArtifactPrefixDataset:
    """Lazy artifact-prefix dataset for large sliding-window NN artifacts."""

    def __init__(
        self,
        prefixes,
        encoded_grouped,
        act_to_idx,
        pt_to_idx,
        include_loss_weight=False,
    ):
        self.records = list(prefixes.reset_index(drop=True).itertuples(index=False))
        self.encoded_grouped = encoded_grouped
        self.act_to_idx = act_to_idx
        self.pt_to_idx = pt_to_idx
        self.include_loss_weight = include_loss_weight
        self.has_context_start = "context_start" in prefixes.columns
        self.has_fold = "fold" in prefixes.columns

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        torch_mod = _require_torch()
        sample = self.records[idx]
        rally_uid = int(getattr(sample, "rally_uid"))
        context_start = int(getattr(sample, "context_start", 0)) if self.has_context_start else 0
        prefix_len = int(getattr(sample, "prefix_len"))
        if prefix_len < 1:
            raise ValueError(f"prefix_len must be >= 1 for sample {getattr(sample, 'sample_id', rally_uid)!r}")
        if rally_uid not in self.encoded_grouped:
            raise ValueError(f"prefix sample references missing rally_uid={rally_uid}")

        encoded_context = self.encoded_grouped[rally_uid][context_start:context_start + prefix_len]
        if len(encoded_context) != prefix_len:
            raise ValueError(
                f"sample {getattr(sample, 'sample_id', rally_uid)!r} expected {prefix_len} "
                f"context rows, found {len(encoded_context)}"
            )

        yA = np.full(prefix_len, IGNORE_INDEX, dtype=np.int64)
        yP = np.full(prefix_len, IGNORE_INDEX, dtype=np.int64)
        label_action = int(getattr(sample, "label_actionId"))
        valid_action_target = _parse_bool_value(
            getattr(sample, "valid_action_target", True),
            field_name=f"valid_action_target for sample {getattr(sample, 'sample_id', rally_uid)!r}",
        )
        if valid_action_target:
            if label_action not in self.act_to_idx:
                raise ValueError(f"unknown action label {label_action} for sample {getattr(sample, 'sample_id', rally_uid)!r}")
            yA[-1] = self.act_to_idx[label_action]

        label_point = int(getattr(sample, "label_pointId"))
        if label_point not in self.pt_to_idx:
            raise ValueError(f"unknown point label {label_point} for sample {getattr(sample, 'sample_id', rally_uid)!r}")
        yP[-1] = self.pt_to_idx[label_point]

        item = {
            "X": torch_mod.tensor(encoded_context, dtype=torch_mod.long),
            "L": len(encoded_context),
            "yA": torch_mod.tensor(yA, dtype=torch_mod.long),
            "yP": torch_mod.tensor(yP, dtype=torch_mod.long),
            "yR": torch_mod.tensor(float(getattr(sample, "label_serverGetPoint")), dtype=torch_mod.float32),
        }
        if self.include_loss_weight:
            loss_weight_value = getattr(sample, "loss_weight")
            if bool(pd.isna(loss_weight_value)):
                raise ValueError("include_loss_weight requires prefix_samples_df loss_weight column")
            item["sample_id"] = str(getattr(sample, "sample_id", f"{rally_uid}:{prefix_len}"))
            item["rally_uid"] = rally_uid
            item["prefix_len"] = prefix_len
            item["loss_weight"] = float(loss_weight_value)
            if self.has_fold:
                fold_value = float(getattr(sample, "fold"))
                if not np.isnan(fold_value):
                    item["fold"] = int(fold_value)
        return item


def collate_fn(batch):
    """Pad X, yA, yP to same length within batch."""
    torch_mod = _require_torch()
    Xs = [item["X"] for item in batch]
    Ls = torch_mod.tensor([item["L"] for item in batch], dtype=torch_mod.long)
    max_len = max(x.size(0) for x in Xs)

    X_padded = torch_mod.zeros(len(batch), max_len, Xs[0].size(1), dtype=torch_mod.long)
    for i, x in enumerate(Xs):
        X_padded[i, :x.size(0)] = x

    result = {"X": X_padded, "L": Ls}

    if "yA" in batch[0]:
        yA_padded = torch_mod.full((len(batch), max_len), IGNORE_INDEX, dtype=torch_mod.long)
        yP_padded = torch_mod.full((len(batch), max_len), IGNORE_INDEX, dtype=torch_mod.long)
        for i, item in enumerate(batch):
            n = item["yA"].size(0)
            yA_padded[i, :n] = item["yA"]
            yP_padded[i, :n] = item["yP"]
        result["yA"] = yA_padded
        result["yP"] = yP_padded
        result["yR"] = torch_mod.stack([item["yR"] for item in batch])
        if "aux_yA" in batch[0]:
            aux_yA_padded = torch_mod.full((len(batch), max_len), IGNORE_INDEX, dtype=torch_mod.long)
            aux_yP_padded = torch_mod.full((len(batch), max_len), IGNORE_INDEX, dtype=torch_mod.long)
            for i, item in enumerate(batch):
                n = item["aux_yA"].size(0)
                aux_yA_padded[i, :n] = item["aux_yA"]
                aux_yP_padded[i, :n] = item["aux_yP"]
            result["aux_yA"] = aux_yA_padded
            result["aux_yP"] = aux_yP_padded
        if "sample_id" in batch[0]:
            result["sample_id"] = [item["sample_id"] for item in batch]
            if "rally_uid" in batch[0]:
                result["rally_uid"] = torch_mod.tensor([item["rally_uid"] for item in batch], dtype=torch_mod.long)
            if "prefix_len" in batch[0]:
                result["prefix_len"] = torch_mod.tensor([item["prefix_len"] for item in batch], dtype=torch_mod.long)
            if "phase_bucket" in batch[0]:
                result["phase_bucket"] = [item["phase_bucket"] for item in batch]
            for key, dtype in (
                ("phase_bucket_idx", torch_mod.long),
                ("loss_weight", torch_mod.float32),
                ("short_prefix_loss_eligible", torch_mod.bool),
                ("general_loss_row", torch_mod.bool),
                ("fallback_row", torch_mod.bool),
                ("weak_point_class", torch_mod.bool),
                ("receiver_next", torch_mod.bool),
            ):
                if key in batch[0]:
                    result[key] = torch_mod.tensor([item[key] for item in batch], dtype=dtype)
            if "fold" in batch[0]:
                result["fold"] = torch_mod.tensor([item["fold"] for item in batch], dtype=torch_mod.long)
            for key in ("receive_next_proxy", "next_player_seen_proxy", "opp_player_seen_proxy"):
                if key in batch[0]:
                    result[key] = torch_mod.tensor([item[key] for item in batch], dtype=torch_mod.bool)
            if "player_style_features" in batch[0]:
                result["player_style_features"] = torch_mod.tensor(
                    np.stack([item["player_style_features"] for item in batch]),
                    dtype=torch_mod.float32,
                )
    else:
        result["rally_uids"] = [item["rally_uid"] for item in batch]
        if "player_style_features" in batch[0]:
            result["player_style_features"] = torch_mod.tensor(
                np.stack([item["player_style_features"] for item in batch]),
                dtype=torch_mod.float32,
            )

    return result


def _require_torch():
    if torch is None or DataLoader is None:
        raise ModuleNotFoundError(
            "PyTorch is required for RallyDataset/DataLoader usage. "
            "Pure artifact construction helpers remain available without torch."
        )
    return torch


def _require_data_loader():
    if DataLoader is None:
        raise ModuleNotFoundError(
            "PyTorch is required for DataLoader usage. "
            "Install torch before training NN models."
        )
    return DataLoader


# ─── Rally construction ──────────────────────────────────────

def build_train_rallies(df, cats, act_to_idx, pt_to_idx, feature_columns=None):
    """Build training rallies with per-strike targets."""
    df = _add_computed_features(df)
    rallies = []

    for _, group in df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber")
        if len(group) < 2:
            continue

        encoded = encode_features(group, cats, feature_columns)
        X = encoded[:-1]  # strikes 1..N-1

        raw_A = group["actionId"].values[1:]
        raw_P = group["pointId"].values[1:]

        yA = np.array([act_to_idx.get(v, IGNORE_INDEX) for v in raw_A], dtype=np.int64)
        yP = np.array([pt_to_idx.get(v, IGNORE_INDEX) for v in raw_P], dtype=np.int64)
        yR = float(group["serverGetPoint"].iloc[0])

        rallies.append({"X": X, "yA": yA, "yP": yP, "yR": yR, "L": len(X)})

    return rallies


def _read_dataframe(value):
    if isinstance(value, (str, Path)):
        return pd.read_csv(value)
    return value.copy()


def _encoded_grouped_contexts(clean, cats, feature_columns):
    grouped = {}
    for _, group in clean.groupby("rally_uid"):
        rally_key = _scalar_int(group["rally_uid"].iloc[0])
        grouped[rally_key] = group.sort_values("strikeNumber")
    return {
        rally_uid: encode_features(group, cats, feature_columns)
        for rally_uid, group in grouped.items()
    }


def _filter_prefixes_for_point_policy(prefixes, point_target_policy):
    return prefixes


def _target_indices_from_prefixes(prefixes, label_column, label_to_idx):
    if label_column == "label_actionId":
        valid_action_targets = _valid_action_targets(prefixes)
        return np.array([
            label_to_idx.get(int(value), IGNORE_INDEX) if bool(valid) else IGNORE_INDEX
            for value, valid in zip(prefixes[label_column].tolist(), valid_action_targets.tolist(), strict=True)
        ], dtype=np.int64)
    return np.array([label_to_idx.get(int(value), IGNORE_INDEX) for value in prefixes[label_column].tolist()], dtype=np.int64)


def build_train_rallies_from_artifacts(
    clean_rows_df,
    prefix_samples_df,
    cats,
    act_to_idx,
    pt_to_idx,
    point_target_policy="keep",
    include_method_a_metadata=False,
    auxiliary_label_columns=None,
    feature_columns=None,
    include_player_style_features=False,
    include_prefix_explosion_aux=False,
    include_loss_weight=False,
):
    """Build NN training samples from dataset-builder artifacts.

    Each ``prefix_samples`` row becomes one teacher-forcing sequence. The context
    contains strikes ``1..prefix_len`` and the next-strike target is placed only
    at ``last_t = prefix_len - 1``; earlier timesteps stay ``IGNORE_INDEX``.
    """
    if include_method_a_metadata:
        labels = list(auxiliary_label_columns) if auxiliary_label_columns is not None else sorted(METHOD_A_PREFIX_VISIBLE_AUXILIARY_LABELS)
        validate_auxiliary_label_visibility(labels, METHOD_A_PREFIX_VISIBLE_AUXILIARY_LABELS)
    clean = _add_computed_features(_read_dataframe(clean_rows_df))
    prefixes = _read_dataframe(prefix_samples_df)
    grouped = {}
    for _, group in clean.groupby("rally_uid"):
        rally_key = _scalar_int(group["rally_uid"].iloc[0])
        grouped[rally_key] = group.sort_values("strikeNumber")
    encoded_grouped = {
        rally_uid: encode_features(group, cats, feature_columns)
        for rally_uid, group in grouped.items()
    }
    prefixes = prefixes.reset_index(drop=True)

    if not include_method_a_metadata and not include_prefix_explosion_aux and not include_player_style_features:
        rallies = []
        has_context_start = "context_start" in prefixes.columns
        has_fold = "fold" in prefixes.columns
        has_loss_weight = include_loss_weight
        if has_loss_weight and "loss_weight" not in prefixes.columns:
            raise ValueError("include_loss_weight requires prefix_samples_df loss_weight column")

        for sample in prefixes.itertuples(index=False):
            rally_uid = int(getattr(sample, "rally_uid"))
            context_start = int(getattr(sample, "context_start", 0)) if has_context_start else 0
            prefix_len = int(getattr(sample, "prefix_len"))
            if prefix_len < 1:
                raise ValueError(f"prefix_len must be >= 1 for sample {getattr(sample, 'sample_id', rally_uid)!r}")
            if rally_uid not in grouped:
                raise ValueError(f"prefix sample references missing rally_uid={rally_uid}")

            encoded_context = encoded_grouped[rally_uid][context_start:context_start + prefix_len]
            if len(encoded_context) != prefix_len:
                raise ValueError(
                    f"sample {getattr(sample, 'sample_id', rally_uid)!r} expected {prefix_len} "
                    f"context rows, found {len(encoded_context)}"
                )

            yA = np.full(prefix_len, IGNORE_INDEX, dtype=np.int64)
            yP = np.full(prefix_len, IGNORE_INDEX, dtype=np.int64)
            label_action = int(getattr(sample, "label_actionId"))
            valid_action_target = _parse_bool_value(
                getattr(sample, "valid_action_target", True),
                field_name=f"valid_action_target for sample {getattr(sample, 'sample_id', rally_uid)!r}",
            )
            if valid_action_target:
                if label_action not in act_to_idx:
                    raise ValueError(
                        f"unknown action label {label_action} for sample "
                        f"{getattr(sample, 'sample_id', rally_uid)!r}"
                    )
                yA[-1] = act_to_idx[label_action]

            label_point = int(getattr(sample, "label_pointId"))
            if label_point not in pt_to_idx:
                raise ValueError(
                    f"unknown point label {label_point} for sample "
                    f"{getattr(sample, 'sample_id', rally_uid)!r}"
                )
            yP[-1] = pt_to_idx[label_point]

            fast_rally: dict[str, object] = {
                "X": encoded_context,
                "yA": yA,
                "yP": yP,
                "yR": float(getattr(sample, "label_serverGetPoint")),
                "L": len(encoded_context),
                "rally_uid": rally_uid,
                "sample_id": str(getattr(sample, "sample_id", f"{rally_uid}:{prefix_len}")),
            }
            if context_start:
                fast_rally["context_start"] = context_start
            if has_loss_weight:
                loss_weight_value = getattr(sample, "loss_weight")
                if bool(pd.isna(loss_weight_value)):
                    raise ValueError("include_loss_weight requires prefix_samples_df loss_weight column")
                fast_rally["prefix_len"] = prefix_len
                fast_rally["loss_weight"] = float(loss_weight_value)
            if has_fold:
                fold_value = float(getattr(sample, "fold"))
                if not np.isnan(fold_value):
                    fast_rally["fold"] = int(fold_value)
            rallies.append(fast_rally)

        return rallies

    rallies = []

    for _, sample in prefixes.iterrows():
        rally_uid = _scalar_int(sample["rally_uid"])
        context_start = _sample_context_start(sample)
        prefix_len = _scalar_int(sample["prefix_len"])
        if prefix_len < 1:
            raise ValueError(f"prefix_len must be >= 1 for sample {sample.get('sample_id', rally_uid)!r}")
        if rally_uid not in grouped:
            raise ValueError(f"prefix sample references missing rally_uid={rally_uid}")

        encoded_context = encoded_grouped[rally_uid][context_start:context_start + prefix_len]
        visible_context = grouped[rally_uid].iloc[context_start:context_start + prefix_len]
        if len(encoded_context) != prefix_len:
            raise ValueError(
                f"sample {sample.get('sample_id', rally_uid)!r} expected {prefix_len} "
                f"context rows, found {len(encoded_context)}"
            )

        yA = np.full(prefix_len, IGNORE_INDEX, dtype=np.int64)
        yP = np.full(prefix_len, IGNORE_INDEX, dtype=np.int64)
        label_action = _scalar_int(sample["label_actionId"])
        valid_action_target = _parse_bool_value(
            sample["valid_action_target"] if "valid_action_target" in sample.index else True,
            field_name=f"valid_action_target for sample {sample.get('sample_id', rally_uid)!r}",
        )
        if valid_action_target:
            if label_action not in act_to_idx:
                raise ValueError(
                    f"unknown action label {label_action} for sample "
                    f"{sample.get('sample_id', rally_uid)!r}"
                )
            yA[-1] = act_to_idx[label_action]

        label_point = _scalar_int(sample["label_pointId"])
        if label_point not in pt_to_idx:
            raise ValueError(
                f"unknown point label {label_point} for sample "
                f"{sample.get('sample_id', rally_uid)!r}"
            )
        yP[-1] = pt_to_idx[label_point]

        aux_yA = None
        aux_yP = None
        if include_prefix_explosion_aux:
            target_start = context_start + 1
            target_end = context_start + prefix_len + 1
            visible_raw_actions = grouped[rally_uid]["actionId"].astype(int).to_numpy()[target_start:target_end]
            visible_raw_points = grouped[rally_uid]["pointId"].astype(int).to_numpy()[target_start:target_end]
            aux_yA = np.array([
                act_to_idx.get(value, IGNORE_INDEX)
                if not (value in SERVE_ONLY_ACTION_IDS and int(strike_number) != 1)
                else IGNORE_INDEX
                for value, strike_number in zip(
                    visible_raw_actions,
                    grouped[rally_uid]["strikeNumber"].astype(int).to_numpy()[target_start:target_end],
                    strict=True,
                )
            ], dtype=np.int64)
            aux_yP = np.array([pt_to_idx.get(value, IGNORE_INDEX) for value in visible_raw_points], dtype=np.int64)

        rally: dict[str, object] = {
            "X": encoded_context,
            "yA": yA,
            "yP": yP,
            "yR": _scalar_float(sample["label_serverGetPoint"]),
            "L": len(encoded_context),
            "rally_uid": rally_uid,
            "sample_id": str(sample.get("sample_id", f"{rally_uid}:{prefix_len}")),
        }
        if context_start:
            rally["context_start"] = context_start
        if aux_yA is not None and aux_yP is not None:
            rally["aux_yA"] = aux_yA
            rally["aux_yP"] = aux_yP
        if include_method_a_metadata:
            rally.update(_method_a_metadata(sample, prefix_len))
            rally["X_visible_context"] = encoded_context.copy()
            rally["visible_strike_numbers"] = visible_context["strikeNumber"].astype(int).to_numpy()
        if include_loss_weight:
            if "loss_weight" not in sample.index:
                raise ValueError("include_loss_weight requires prefix_samples_df loss_weight column")
            loss_weight_value = sample["loss_weight"]
            if bool(pd.isna(loss_weight_value)):
                raise ValueError("include_loss_weight requires prefix_samples_df loss_weight column")
            rally["prefix_len"] = prefix_len
            rally["loss_weight"] = _scalar_float(loss_weight_value)
        if include_player_style_features:
            if "player_style_features" not in sample.index:
                raise ValueError("include_player_style_features requires player_style_features column")
            rally["player_style_features"] = np.asarray(sample["player_style_features"], dtype=np.float32)
        if "fold" in sample.index:
            fold_value = _scalar_float(sample["fold"])
            if not np.isnan(fold_value):
                rally["fold"] = _scalar_int(fold_value)
        rallies.append(rally)

    return rallies


def build_test_rallies(df, cats, feature_columns=None):
    """Build test rallies — all strikes as context, no targets."""
    df = _add_computed_features(df)
    rallies = []

    for rally_uid, group in df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber")
        encoded = encode_features(group, cats, feature_columns)
        rallies.append({
            "rally_uid": int(rally_uid),
            "X": encoded,
            "L": len(encoded),
        })

    return rallies


# ─── Dataloaders ─────────────────────────────────────────────

def compute_class_counts(values, num_classes):
    return np.bincount(values[values >= 0], minlength=num_classes).astype(np.int64)


def compute_class_weights(values, num_classes, exponent=0.5):
    """Inverse-frequency class weights with configurable softening."""
    return _compute_class_weights(values, num_classes, exponent=exponent)


def _compute_class_weights(values, num_classes, exponent=0.5):
    if exponent < 0:
        raise ValueError("class weight exponent must be nonnegative")
    torch_mod = _require_torch()
    counts = compute_class_counts(values, num_classes).astype(np.float64) + 1
    weights = (counts.sum() / (num_classes * counts)) ** float(exponent)
    weights = np.clip(weights, 0.1, 10.0)
    return torch_mod.tensor(weights, dtype=torch_mod.float32)


def _resolve_artifact_paths(artifact_dir, clean_rows_csv, prefix_samples_csv):
    if artifact_dir is not None:
        base = Path(artifact_dir)
        clean_rows_csv = clean_rows_csv or base / "clean_rows.csv"
        prefix_samples_csv = prefix_samples_csv or base / "prefix_samples.csv"
    if clean_rows_csv is None or prefix_samples_csv is None:
        raise ValueError(
            "artifact mode requires --artifact-dir or both "
            "--clean-rows-csv and --prefix-samples-csv"
        )
    return Path(clean_rows_csv), Path(prefix_samples_csv)


def _resolve_player_style_features_path(artifact_dir, player_style_features_csv=None):
    if player_style_features_csv is not None:
        return Path(player_style_features_csv)
    if artifact_dir is None:
        return None
    path = Path(artifact_dir) / "player_style_features.csv"
    return path if path.exists() else None


def _read_artifact_manifest(artifact_dir):
    if artifact_dir is None:
        return {}
    manifest_path = Path(artifact_dir) / "manifest.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _attach_player_style_features(prefixes, player_style_features):
    if len(prefixes) != len(player_style_features):
        raise ValueError(
            "player_style_features.csv row count must match prefix_samples.csv "
            f"({len(player_style_features)} != {len(prefixes)})"
        )
    style_columns = [str(col) for col in player_style_features.columns]
    forbidden = [col for col in style_columns if "gamePlayerId" in col or "gamePlayerOtherId" in col or "serverGetPoint" in col]
    if forbidden:
        raise ValueError(f"player style features contain forbidden columns: {forbidden}")
    if not style_columns or not all(col.startswith("player_style_") for col in style_columns):
        raise ValueError("player_style_features.csv must contain only player_style_* columns")
    joined = prefixes.reset_index(drop=True).copy()
    style = player_style_features.reset_index(drop=True).astype(np.float32)
    joined["player_style_features"] = [row.astype(np.float32) for row in style.to_numpy(dtype=np.float32)]
    return joined, style_columns


def filter_prefix_samples_by_prefix_len(prefixes, prefix_len_filter=None, prefix_len_min=None, prefix_len_max=None):
    if prefix_len_filter is None and prefix_len_min is None and prefix_len_max is None:
        return prefixes.copy()
    if "prefix_len" not in prefixes.columns:
        raise ValueError("prefix_samples_df must include prefix_len to filter by prefix length")
    if prefix_len_filter is not None and (prefix_len_min is not None or prefix_len_max is not None):
        raise ValueError("prefix_len_filter cannot be combined with prefix_len_min or prefix_len_max")

    prefix_lengths = prefixes["prefix_len"].astype(int)
    if prefix_len_filter is not None:
        target_prefix_len = int(prefix_len_filter)
        if target_prefix_len < 1:
            raise ValueError("prefix_len_filter must be >= 1")
        mask = prefix_lengths == target_prefix_len
        description = f"prefix_len_filter={target_prefix_len}"
    else:
        min_len = int(prefix_len_min) if prefix_len_min is not None else None
        max_len = int(prefix_len_max) if prefix_len_max is not None else None
        if min_len is not None and min_len < 1:
            raise ValueError("prefix_len_min must be >= 1")
        if max_len is not None and max_len < 1:
            raise ValueError("prefix_len_max must be >= 1")
        if min_len is not None and max_len is not None and min_len > max_len:
            raise ValueError("prefix_len_min must be <= prefix_len_max")
        mask = pd.Series(True, index=prefixes.index)
        if min_len is not None:
            mask &= prefix_lengths >= min_len
        if max_len is not None:
            mask &= prefix_lengths <= max_len
        description = f"prefix_len_min={min_len}, prefix_len_max={max_len}"

    filtered = prefixes[mask].copy()
    if filtered.empty:
        raise ValueError(f"{description} produced no artifact prefixes")
    return filtered


def _prefix_loss_bucket(prefix_len: int) -> str:
    value = int(prefix_len)
    if value <= 0:
        raise ValueError("prefix_len must be positive for prefix bucket weighting")
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    return "3+"


def compute_prefix_bucket_loss_weights(prefixes):
    """Return mean-one weights that equalize prefix_len buckets 1, 2, and >=3."""
    if "prefix_len" not in prefixes.columns:
        raise ValueError("prefix_samples_df must include prefix_len for prefix bucket weighting")
    if prefixes.empty:
        return np.array([], dtype=np.float64)
    buckets = prefixes["prefix_len"].astype(int).map(_prefix_loss_bucket)
    counts = buckets.value_counts().astype(float)
    n_buckets = float(len(counts))
    n_rows = float(len(prefixes))
    weights = buckets.map(lambda bucket: n_rows / (n_buckets * counts[bucket]))
    return weights.to_numpy(dtype=np.float64)


def _apply_prefix_bucket_loss_weighting(prefixes, policy):
    if policy in (None, "none"):
        return prefixes.copy()
    if policy != "equal":
        raise ValueError("prefix_bucket_loss_weighting must be one of: none, equal")
    weighted = prefixes.copy().reset_index(drop=True)
    weighted["loss_weight"] = compute_prefix_bucket_loss_weights(weighted)
    return weighted



def _split_artifact_prefixes(prefixes, val_ratio, seed, fold_idx):
    if "fold" not in prefixes.columns:
        raise ValueError(
            "artifact prefix_samples.csv must include a fold column; "
            "build artifacts with dataset_builder before NN training"
        )
    effective_fold = 0 if fold_idx is None else fold_idx
    train_prefixes = prefixes[prefixes["fold"] != effective_fold].copy()
    val_prefixes = prefixes[prefixes["fold"] == effective_fold].copy()
    if train_prefixes.empty or val_prefixes.empty:
        raise ValueError(f"fold {effective_fold} produced empty train/val artifact split")
    print(f"[Artifact fold {effective_fold}] train samples={len(train_prefixes)}, val samples={len(val_prefixes)}")
    return train_prefixes, val_prefixes, effective_fold


def balance_train_prefixes_for_target(
    train_prefixes,
    train_balance_target="none",
    target_quantile=POINT_CLASS_BALANCE_TARGET_QUANTILE,
    seed=42,
):
    """Apply head-specific resampling to train prefixes only."""
    if train_balance_target in (None, "none"):
        return train_prefixes.copy().reset_index(drop=True)
    if train_balance_target == "action":
        return balance_prefixes_by_action_class(train_prefixes, target_quantile=target_quantile, seed=seed)
    if train_balance_target == "point":
        return balance_prefixes_by_point_class(train_prefixes, target_quantile=target_quantile, seed=seed)
    raise ValueError("train_balance_target must be one of: none, action, point")


def get_dataloaders(train_csv, batch_size=64, val_ratio=0.1, seed=42,
                    num_workers=0, fold_idx=None, n_folds=5,
                    data_mode="raw", artifact_dir=None, clean_rows_csv=None,
                    prefix_samples_csv=None, point_target_policy="keep",
                    class_weight_exponent=0.5,
                    prefix_len_filter=None, prefix_len_min=None, prefix_len_max=None,
                    include_method_a_metadata=False,
                    include_player_id_features=False,
                    include_player_style_features=False,
                    player_style_features_csv=None,
                    include_prefix_explosion_aux=False,
                     include_loss_weight=False,
                     prefix_bucket_loss_weighting=None,
                     train_balance_target="none",
                    train_balance_target_quantile=POINT_CLASS_BALANCE_TARGET_QUANTILE,
                    train_prefix_len_filter=None,
                    train_prefix_len_min=None,
                    train_prefix_len_max=None):
    """Build train/val DataLoaders with per-strike teacher forcing.

    If fold_idx is not None (0..n_folds-1), split by match using GroupKFold
    (aligning with the Tree Champ 5-fold). Otherwise fall back to stratified
    random split on rally_uid with val_ratio.

    Returns:
        train_loader, val_loader, metadata dict
    """
    artifact_mode = data_mode == "artifacts" or any(
        arg is not None for arg in [artifact_dir, clean_rows_csv, prefix_samples_csv]
    )
    if data_mode not in {"raw", "artifacts"}:
        raise ValueError("data_mode must be 'raw' or 'artifacts'")
    feature_columns = _feature_columns(include_player_id_features)

    if artifact_mode:
        _require_torch()
        clean_path, prefix_path = _resolve_artifact_paths(
            artifact_dir, clean_rows_csv, prefix_samples_csv,
        )
        clean = pd.read_csv(clean_path)
        prefixes = filter_prefix_samples_by_prefix_len(
            pd.read_csv(prefix_path),
            prefix_len_filter,
            prefix_len_min=prefix_len_min,
            prefix_len_max=prefix_len_max,
        )
        player_style_columns = []
        artifact_manifest = _read_artifact_manifest(artifact_dir)
        leakage_guards = artifact_manifest.get("leakage_guards", {}) if isinstance(artifact_manifest, dict) else {}
        if include_player_style_features:
            style_path = _resolve_player_style_features_path(artifact_dir, player_style_features_csv)
            if style_path is None or not style_path.exists():
                raise FileNotFoundError("include_player_style_features requires player_style_features.csv")
            all_prefixes_with_style, player_style_columns = _attach_player_style_features(
                pd.read_csv(prefix_path),
                pd.read_csv(style_path),
            )
            prefixes = filter_prefix_samples_by_prefix_len(
                all_prefixes_with_style,
                prefix_len_filter,
                prefix_len_min=prefix_len_min,
                prefix_len_max=prefix_len_max,
            )
        cats, num_tokens, _, _ = build_category_maps_from_rows(
            clean,
            include_player_id_features=include_player_id_features,
        )
        act_classes, pt_classes, act_to_idx, pt_to_idx = build_target_maps_from_prefix_samples(
            prefixes,
            point_target_policy=point_target_policy,
        )
        train_prefixes, val_prefixes, val_fold = _split_artifact_prefixes(
            prefixes, val_ratio, seed, fold_idx,
        )
        train_prefixes = filter_prefix_samples_by_prefix_len(
            train_prefixes,
            train_prefix_len_filter,
            prefix_len_min=train_prefix_len_min,
            prefix_len_max=train_prefix_len_max,
        )
        train_prefix_count_before_balance = len(train_prefixes)
        train_prefixes = balance_train_prefixes_for_target(
            train_prefixes,
            train_balance_target=train_balance_target,
            target_quantile=train_balance_target_quantile,
            seed=seed,
        )
        train_prefixes = _apply_prefix_bucket_loss_weighting(train_prefixes, prefix_bucket_loss_weighting)
        val_prefixes = _apply_prefix_bucket_loss_weighting(val_prefixes, prefix_bucket_loss_weighting)
        effective_include_loss_weight = include_loss_weight or prefix_bucket_loss_weighting not in (None, "none")
        use_lazy_artifact_dataset = not include_method_a_metadata and not include_player_style_features and not include_prefix_explosion_aux

        if use_lazy_artifact_dataset:
            train_dataset_prefixes = _filter_prefixes_for_point_policy(train_prefixes, point_target_policy)
            val_dataset_prefixes = _filter_prefixes_for_point_policy(val_prefixes, point_target_policy)
            if train_dataset_prefixes.empty or val_dataset_prefixes.empty:
                raise ValueError("artifact mode produced empty train or validation rallies")

            encoded_grouped = _encoded_grouped_contexts(_add_computed_features(clean), cats, feature_columns)
            train_ds = ArtifactPrefixDataset(
                train_dataset_prefixes, encoded_grouped, act_to_idx, pt_to_idx,
                include_loss_weight=effective_include_loss_weight,
            )
            val_ds = ArtifactPrefixDataset(
                val_dataset_prefixes, encoded_grouped, act_to_idx, pt_to_idx,
                include_loss_weight=effective_include_loss_weight,
            )
            all_yA = _target_indices_from_prefixes(train_dataset_prefixes, "label_actionId", act_to_idx)
            all_yP = _target_indices_from_prefixes(train_dataset_prefixes, "label_pointId", pt_to_idx)
            train_strikes = int(train_dataset_prefixes["prefix_len"].astype(int).sum())
            val_strikes = int(val_dataset_prefixes["prefix_len"].astype(int).sum())
        else:
            train_rallies = build_train_rallies_from_artifacts(
                clean, train_prefixes, cats, act_to_idx, pt_to_idx,
                point_target_policy=point_target_policy,
                include_method_a_metadata=include_method_a_metadata,
                feature_columns=feature_columns,
                include_player_style_features=include_player_style_features,
                include_prefix_explosion_aux=include_prefix_explosion_aux,
                include_loss_weight=effective_include_loss_weight,
            )
            val_rallies = build_train_rallies_from_artifacts(
                clean, val_prefixes, cats, act_to_idx, pt_to_idx,
                point_target_policy=point_target_policy,
                include_method_a_metadata=include_method_a_metadata,
                feature_columns=feature_columns,
                include_player_style_features=include_player_style_features,
                include_prefix_explosion_aux=include_prefix_explosion_aux,
                include_loss_weight=effective_include_loss_weight,
            )

            if not train_rallies or not val_rallies:
                raise ValueError("artifact mode produced empty train or validation rallies")
            train_ds = RallyDataset(train_rallies)
            val_ds = RallyDataset(val_rallies)
            all_yA = np.concatenate([r["yA"] for r in train_rallies])
            all_yP = np.concatenate([r["yP"] for r in train_rallies])
            train_strikes = sum(r["L"] for r in train_rallies)
            val_strikes = sum(r["L"] for r in val_rallies)

        n_act = len(act_classes)
        n_pt = len(pt_classes)
        act_counts = compute_class_counts(all_yA, n_act)
        pt_counts = compute_class_counts(all_yP, n_pt)
        act_weights = _compute_class_weights(all_yA, n_act, exponent=class_weight_exponent)
        pt_weights = _compute_class_weights(all_yP, n_pt, exponent=class_weight_exponent)

        torch_loader = _require_data_loader()
        train_loader = torch_loader(
            train_ds, batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=num_workers,
        )
        val_loader = torch_loader(
            val_ds, batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=num_workers,
        )

        meta = {
            "cats": cats,
            "num_tokens": num_tokens,
            "feature_columns": feature_columns,
            "n_act": n_act,
            "n_pt": n_pt,
            "act_classes": act_classes,
            "pt_classes": pt_classes,
            "act_to_idx": act_to_idx,
            "pt_to_idx": pt_to_idx,
            "act_weights": act_weights,
            "pt_weights": pt_weights,
            "act_counts": act_counts,
            "pt_counts": pt_counts,
            "class_weight_exponent": float(class_weight_exponent),
            "data_mode": "artifacts",
            "point_target_policy": "keep",
            "artifact_paths": {
                "clean_rows_csv": str(clean_path),
                "prefix_samples_csv": str(prefix_path),
            },
            "val_fold": val_fold,
            "include_method_a_metadata": include_method_a_metadata,
            "include_player_id_features": include_player_id_features,
            "include_player_style_features": include_player_style_features,
            "include_prefix_explosion_aux": include_prefix_explosion_aux,
            "include_loss_weight": effective_include_loss_weight,
            "prefix_bucket_loss_weighting": prefix_bucket_loss_weighting or "none",
            "player_style_dim": len(player_style_columns),
            "player_style_columns": player_style_columns,
            "player_style_feature_method": leakage_guards.get("player_style_feature_method", "stats" if include_player_style_features else "none"),
            "player_style_n_prototypes": int(leakage_guards.get("player_style_n_prototypes", 0) or 0),
            "player_style_seed": int(artifact_manifest.get("folds", {}).get("seed", seed)) if isinstance(artifact_manifest.get("folds", {}), dict) else int(seed),
            "train_balance_target": train_balance_target or "none",
            "train_balance_target_quantile": float(train_balance_target_quantile),
            "train_prefix_count_before_balance": int(train_prefix_count_before_balance),
            "train_prefix_count_after_balance": int(len(train_prefixes)),
            "validation_balance_policy": "natural_fold_no_resampling",
        }
        if include_method_a_metadata:
            meta["method_a_auxiliary_labels"] = sorted(METHOD_A_PREFIX_VISIBLE_AUXILIARY_LABELS)
            meta["method_a_short_prefix_lens"] = list(METHOD_A_SHORT_PREFIX_LENS)
            meta["method_a_loss_weights"] = {
                "short_loss_weight": METHOD_A_SHORT_LOSS_WEIGHT,
                "general_loss_weight": METHOD_A_GENERAL_LOSS_WEIGHT,
            }
            meta["method_a_weak_point_classes"] = sorted(METHOD_A_WEAK_POINT_CLASSES)
        if prefix_len_filter is not None:
            meta["prefix_len_filter"] = int(prefix_len_filter)
        if prefix_len_min is not None:
            meta["prefix_len_min"] = int(prefix_len_min)
        if prefix_len_max is not None:
            meta["prefix_len_max"] = int(prefix_len_max)
        if train_prefix_len_filter is not None:
            meta["train_prefix_len_filter"] = int(train_prefix_len_filter)
        if train_prefix_len_min is not None:
            meta["train_prefix_len_min"] = int(train_prefix_len_min)
        if train_prefix_len_max is not None:
            meta["train_prefix_len_max"] = int(train_prefix_len_max)

        print(f"Train: {len(train_ds)} artifact prefixes ({train_strikes} strikes)")
        print(f"Val:   {len(val_ds)} artifact prefixes ({val_strikes} strikes)")
        return train_loader, val_loader, meta

    if prefix_len_filter is not None or prefix_len_min is not None or prefix_len_max is not None:
        raise ValueError("prefix length filtering is only supported in artifact mode")
    _require_torch()
    cats, num_tokens, act_classes, pt_classes = build_category_maps(
        train_csv,
        include_player_id_features=include_player_id_features,
    )
    n_act = len(act_classes)
    n_pt = len(pt_classes)
    act_to_idx = {v: i for i, v in enumerate(act_classes)}
    pt_to_idx = {v: i for i, v in enumerate(pt_classes)}

    df = pd.read_csv(train_csv)

    if fold_idx is not None:
        from sklearn.model_selection import GroupKFold
        rally_match = df.groupby("rally_uid")["match"].first().reset_index()
        rally_match = rally_match.sort_values("rally_uid").reset_index(drop=True)
        uids = rally_match["rally_uid"].values
        groups = rally_match["match"].values
        gkf = GroupKFold(n_splits=n_folds)
        splits = list(gkf.split(uids, groups=groups))
        tr_idx, va_idx = splits[fold_idx]
        train_uids = uids[tr_idx]
        val_uids = uids[va_idx]
        print(f"[Fold {fold_idx}/{n_folds}] train matches={len(set(groups[tr_idx]))}, "
              f"val matches={len(set(groups[va_idx]))}")
    else:
        rally_info = df.groupby("rally_uid")["serverGetPoint"].first().reset_index()
        train_uids, val_uids = train_test_split(
            rally_info["rally_uid"], test_size=val_ratio,
            stratify=rally_info["serverGetPoint"], random_state=seed,
        )

    train_rallies = build_train_rallies(
        df[df["rally_uid"].isin(list(train_uids))], cats, act_to_idx, pt_to_idx,
        feature_columns=feature_columns,
    )
    val_rallies = build_train_rallies(
        df[df["rally_uid"].isin(list(val_uids))], cats, act_to_idx, pt_to_idx,
        feature_columns=feature_columns,
    )

    # Class weights from training set targets
    all_yA = np.concatenate([r["yA"] for r in train_rallies])
    all_yP = np.concatenate([r["yP"] for r in train_rallies])
    act_counts = compute_class_counts(all_yA, n_act)
    pt_counts = compute_class_counts(all_yP, n_pt)
    act_weights = compute_class_weights(all_yA, n_act, exponent=class_weight_exponent)
    pt_weights = compute_class_weights(all_yP, n_pt, exponent=class_weight_exponent)

    train_ds = RallyDataset(train_rallies)
    val_ds = RallyDataset(val_rallies)

    torch_loader = _require_data_loader()
    train_loader = torch_loader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers,
    )
    val_loader = torch_loader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers,
    )

    meta = {
        "cats": cats,
        "num_tokens": num_tokens,
        "feature_columns": feature_columns,
        "n_act": n_act,
        "n_pt": n_pt,
        "act_classes": act_classes,
        "pt_classes": pt_classes,
        "act_to_idx": act_to_idx,
        "pt_to_idx": pt_to_idx,
        "act_weights": act_weights,
        "pt_weights": pt_weights,
        "act_counts": act_counts,
        "pt_counts": pt_counts,
        "class_weight_exponent": float(class_weight_exponent),
        "include_player_id_features": include_player_id_features,
    }

    print(f"Train: {len(train_ds)} rallies ({sum(r['L'] for r in train_rallies)} strikes)")
    print(f"Val:   {len(val_ds)} rallies ({sum(r['L'] for r in val_rallies)} strikes)")

    return train_loader, val_loader, meta
