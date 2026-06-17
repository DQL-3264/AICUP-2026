import csv
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np


DEFAULT_CACHE_ROOT = Path("outputs/prediction_cache")
OOF_META_FILE = "oof_meta.csv"
TEST_META_FILE = "test_meta.csv"
CLASSES_FILE = "classes.json"
CACHE_METADATA_FILE = "cache_metadata.json"
NN_CACHE_MEMBERS = (
    "nn_single_head_temporal_gnn",
)
ARRAY_NAMES = (
    "oof_action",
    "oof_point",
    "oof_winner",
    "test_action",
    "test_point",
    "test_winner",
)
OOF_REQUIRED_COLUMNS = ("rally_uid", "fold", "prefix_len")
TEST_REQUIRED_COLUMNS = ("rally_uid", "prefix_len")
STRICT_OOF_REQUIRED_COLUMNS = ("sample_id", "rally_uid", "fold", "prefix_len")
STRICT_TEST_REQUIRED_COLUMNS = ("sample_id", "rally_uid", "prefix_len")
PROBABILITY_ROW_SUM_TOLERANCE = 1e-5

_MEMBER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class PredictionCachePaths:
    root: Path
    member: str

    @property
    def member_dir(self) -> Path:
        return self.root / self.member

    @property
    def oof_meta(self) -> Path:
        return self.member_dir / OOF_META_FILE

    @property
    def test_meta(self) -> Path:
        return self.member_dir / TEST_META_FILE

    @property
    def classes(self) -> Path:
        return self.member_dir / CLASSES_FILE

    @property
    def cache_metadata(self) -> Path:
        return self.member_dir / CACHE_METADATA_FILE

    def array_path(self, name: str) -> Path:
        _ = validate_array_name(name)
        return self.member_dir / f"{name}.npy"


def parse_member_spec(spec: str) -> tuple[str, dict[str, str]]:
    raw_member, separator, raw_config = spec.partition(":")
    member = validate_member_name(raw_member.strip())
    if not separator or not raw_config.strip():
        return member, {}

    config: dict[str, str] = {}
    for item in raw_config.split(","):
        key, item_separator, value = item.partition("=")
        if not item_separator or not key.strip():
            raise ValueError("member config entries must use key=value")
        config[key.strip()] = value.strip()
    return member, config


def validate_member_name(member: str) -> str:
    if not _MEMBER_RE.fullmatch(member):
        raise ValueError("member name must use letters, digits, dot, dash, or underscore")
    if ".." in member:
        raise ValueError("member name must not contain path traversal segments")
    return member


def cache_paths(member: str, root: str | Path = DEFAULT_CACHE_ROOT) -> PredictionCachePaths:
    return PredictionCachePaths(Path(root), validate_member_name(member))


def ensure_cache_dir(paths: PredictionCachePaths) -> Path:
    paths.member_dir.mkdir(parents=True, exist_ok=True)
    return paths.member_dir


def save_metadata(path: str | Path, rows: Sequence[Mapping[str, object]], required_columns: Sequence[str]) -> None:
    validate_metadata_rows(rows, required_columns)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else list(required_columns)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_metadata(path: str | Path, required_columns: Sequence[str]) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    validate_metadata_rows(rows, required_columns)
    return rows


def save_oof_meta(paths: PredictionCachePaths, rows: Sequence[Mapping[str, object]]) -> None:
    save_metadata(paths.oof_meta, rows, OOF_REQUIRED_COLUMNS)


def load_oof_meta(paths: PredictionCachePaths) -> list[dict[str, str]]:
    return load_metadata(paths.oof_meta, OOF_REQUIRED_COLUMNS)


def save_test_meta(paths: PredictionCachePaths, rows: Sequence[Mapping[str, object]]) -> None:
    save_metadata(paths.test_meta, rows, TEST_REQUIRED_COLUMNS)


def load_test_meta(paths: PredictionCachePaths) -> list[dict[str, str]]:
    return load_metadata(paths.test_meta, TEST_REQUIRED_COLUMNS)


def save_classes(paths: PredictionCachePaths, classes: Mapping[str, object]) -> None:
    validated = validate_classes(classes)
    _ = ensure_cache_dir(paths)
    with paths.classes.open("w", encoding="utf-8") as handle:
        json.dump(validated, handle, indent=2, sort_keys=True)
        _ = handle.write("\n")


def load_classes(paths: PredictionCachePaths) -> dict[str, list[object]]:
    with paths.classes.open("r", encoding="utf-8") as handle:
        data = cast(object, json.load(handle))
    if not isinstance(data, dict):
        raise ValueError("classes.json must contain an object")
    return validate_classes(cast(Mapping[str, object], data))


def save_array(paths: PredictionCachePaths, name: str, values: object, row_count: int, class_count: int | None = None) -> None:
    array = np.asarray(values)
    validate_probability_array(name, array, row_count, class_count)
    _ = ensure_cache_dir(paths)
    np.save(paths.array_path(name), array)


def load_array(paths: PredictionCachePaths, name: str, row_count: int, class_count: int | None = None) -> np.ndarray:
    array = cast(np.ndarray, np.load(paths.array_path(name)))
    validate_probability_array(name, array, row_count, class_count)
    return array


def save_prediction_cache(
    paths: PredictionCachePaths,
    oof_meta: Sequence[Mapping[str, object]],
    test_meta: Sequence[Mapping[str, object]],
    classes: Mapping[str, object],
    arrays: Mapping[str, object],
) -> None:
    validated_classes = validate_classes(classes)
    validate_prediction_arrays(len(oof_meta), len(test_meta), validated_classes, arrays)
    save_oof_meta(paths, oof_meta)
    save_test_meta(paths, test_meta)
    save_classes(paths, validated_classes)
    for name in ARRAY_NAMES:
        row_count, class_count = _array_contract(name, len(oof_meta), len(test_meta), validated_classes)
        save_array(paths, name, arrays[name], row_count, class_count)


def load_prediction_cache(paths: PredictionCachePaths) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, list[object]], dict[str, np.ndarray]]:
    oof_meta = load_oof_meta(paths)
    test_meta = load_test_meta(paths)
    classes = load_classes(paths)
    arrays = {
        name: load_array(paths, name, *_array_contract(name, len(oof_meta), len(test_meta), classes))
        for name in ARRAY_NAMES
    }
    return oof_meta, test_meta, classes, arrays


def save_nn_prediction_cache(
    paths: PredictionCachePaths,
    oof_meta: Sequence[Mapping[str, object]],
    test_meta: Sequence[Mapping[str, object]],
    classes: Mapping[str, object],
    arrays: Mapping[str, object],
    metadata: Mapping[str, object],
) -> None:
    validated_classes = validate_classes(classes)
    validate_strict_cache_rows(oof_meta, "OOF")
    validate_strict_cache_rows(test_meta, "test")
    validate_prediction_arrays(len(oof_meta), len(test_meta), validated_classes, arrays)
    validated_metadata = validate_cache_metadata(metadata, paths, validated_classes)
    save_prediction_cache(paths, oof_meta, test_meta, validated_classes, arrays)
    save_cache_metadata(paths, validated_metadata)


def load_nn_prediction_cache(
    paths: PredictionCachePaths,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, list[object]], dict[str, np.ndarray], dict[str, object]]:
    oof_meta, test_meta, classes, arrays = load_prediction_cache(paths)
    validate_strict_cache_rows(oof_meta, "OOF")
    validate_strict_cache_rows(test_meta, "test")
    metadata = load_cache_metadata(paths)
    validated_metadata = validate_cache_metadata(metadata, paths, classes)
    return oof_meta, test_meta, classes, arrays, validated_metadata


def save_cache_metadata(paths: PredictionCachePaths, metadata: Mapping[str, object]) -> None:
    validated = validate_cache_metadata(metadata, paths)
    _ = ensure_cache_dir(paths)
    with paths.cache_metadata.open("w", encoding="utf-8") as handle:
        json.dump(validated, handle, indent=2, sort_keys=True)
        _ = handle.write("\n")


def load_cache_metadata(paths: PredictionCachePaths) -> dict[str, object]:
    with paths.cache_metadata.open("r", encoding="utf-8") as handle:
        data = cast(object, json.load(handle))
    if not isinstance(data, dict):
        raise ValueError("cache_metadata.json must contain an object")
    return validate_cache_metadata(cast(Mapping[str, object], data), paths)


def validate_metadata_rows(rows: Sequence[Mapping[str, object]], required_columns: Sequence[str]) -> None:
    if not rows:
        raise ValueError("metadata must contain at least one row")
    columns = set(rows[0].keys())
    missing = [column for column in required_columns if column not in columns]
    if missing:
        raise ValueError(f"metadata missing required columns: {', '.join(missing)}")
    for index, row in enumerate(rows):
        row_columns = set(row.keys())
        if row_columns != columns:
            raise ValueError(f"metadata row {index} columns do not match header")
        for column in required_columns:
            if row[column] in (None, ""):
                raise ValueError(f"metadata row {index} has empty {column}")


def validate_strict_cache_rows(rows: Sequence[Mapping[str, object]], label: str) -> None:
    required_columns = STRICT_TEST_REQUIRED_COLUMNS if label.lower() == "test" else STRICT_OOF_REQUIRED_COLUMNS
    validate_metadata_rows(rows, required_columns)
    sample_ids: set[str] = set()
    rally_uids: set[str] = set()
    for index, row in enumerate(rows):
        sample_id = str(row["sample_id"])
        if sample_id in sample_ids:
            raise ValueError(f"{label} metadata duplicate sample_id at row {index}: {sample_id}")
        sample_ids.add(sample_id)
        if label.lower() == "test":
            rally_uid = str(row["rally_uid"])
            if rally_uid in rally_uids:
                raise ValueError(f"{label} metadata duplicate rally_uid at row {index}: {rally_uid}")
            rally_uids.add(rally_uid)


def validate_metadata_alignment(
    expected_rows: Sequence[Mapping[str, object]],
    actual_rows: Sequence[Mapping[str, object]],
    label: str,
    keys: Sequence[str] | None = None,
) -> None:
    if len(expected_rows) != len(actual_rows):
        raise ValueError(f"{label} metadata row count mismatch")
    if not expected_rows:
        raise ValueError(f"{label} metadata must contain at least one row")
    comparison_keys = list(keys) if keys is not None else _metadata_alignment_keys(expected_rows, actual_rows)
    for index, (expected, actual) in enumerate(zip(expected_rows, actual_rows, strict=True)):
        for key in comparison_keys:
            if key not in expected or key not in actual:
                raise ValueError(f"{label} metadata missing alignment key: {key}")
            if str(expected[key]) != str(actual[key]):
                raise ValueError(f"{label} metadata mismatch at row {index}: {key}")


def validate_class_order(expected_classes: Mapping[str, object], actual_classes: Mapping[str, object]) -> None:
    expected = validate_classes(expected_classes)
    actual = validate_classes(actual_classes)
    for key in ("action_classes", "point_classes"):
        if actual[key] != expected[key]:
            raise ValueError(f"{key} order does not match reference classes")


def validate_auxiliary_label_visibility(labels: Sequence[str], prefix_visible_labels: set[str] | frozenset[str]) -> None:
    unknown = sorted({str(label) for label in labels} - set(prefix_visible_labels))
    if unknown:
        raise ValueError(f"auxiliary labels are not prefix-visible: {', '.join(unknown)}")


def validate_cache_metadata(
    metadata: Mapping[str, object],
    paths: PredictionCachePaths,
    classes: Mapping[str, object] | None = None,
) -> dict[str, object]:
    required = (
        "cache_root",
        "member_name",
        "artifact_dir",
        "fold_policy",
        "target_policy",
        "calibration_status",
        "class_order",
        "report_paths",
        "command_line",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"cache metadata missing required fields: {', '.join(missing)}")
    validated = dict(metadata)
    if str(validated["cache_root"]) != str(paths.root):
        raise ValueError("cache metadata cache_root does not match cache paths")
    if str(validated["member_name"]) != paths.member:
        raise ValueError("cache metadata member_name does not match cache paths")
    class_order = validated["class_order"]
    if not isinstance(class_order, Mapping):
        raise ValueError("cache metadata class_order must be an object")
    validated_class_order = validate_classes(cast(Mapping[str, object], class_order))
    if classes is not None:
        validate_class_order(classes, validated_class_order)
    validated["class_order"] = validated_class_order
    report_paths = validated["report_paths"]
    if isinstance(report_paths, (str, bytes)) or not isinstance(report_paths, Sequence):
        raise ValueError("cache metadata report_paths must be an array")
    validated["report_paths"] = [str(path) for path in report_paths]
    if "weights_report_path" in validated and validated["weights_report_path"] not in (None, ""):
        validated["weights_report_path"] = str(validated["weights_report_path"])
    for key in ("artifact_dir", "fold_policy", "target_policy", "calibration_status", "command_line"):
        if validated[key] in (None, ""):
            raise ValueError(f"cache metadata {key} must not be empty")
        validated[key] = str(validated[key])
    return validated


def validate_classes(classes: Mapping[str, object]) -> dict[str, list[object]]:
    required = ("action_classes", "point_classes")
    missing = [name for name in required if name not in classes]
    if missing:
        raise ValueError(f"classes missing required arrays: {', '.join(missing)}")

    validated: dict[str, list[object]] = {}
    for name, values in classes.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError(f"{name} must be a class array")
        class_values = list(values)
        if not class_values:
            raise ValueError(f"{name} must not be empty")
        try:
            has_duplicates = len(set(class_values)) != len(class_values)
        except TypeError as exc:
            raise ValueError(f"{name} must contain hashable class values") from exc
        if has_duplicates:
            raise ValueError(f"{name} must not contain duplicates")
        validated[name] = class_values
    return validated


def validate_prediction_arrays(
    oof_row_count: int,
    test_row_count: int,
    classes: Mapping[str, object],
    arrays: Mapping[str, object],
) -> None:
    validated_classes = validate_classes(classes)
    missing = [name for name in ARRAY_NAMES if name not in arrays]
    if missing:
        raise ValueError(f"prediction arrays missing: {', '.join(missing)}")
    for name in ARRAY_NAMES:
        row_count, class_count = _array_contract(name, oof_row_count, test_row_count, validated_classes)
        validate_probability_array(name, np.asarray(arrays[name]), row_count, class_count)


def validate_probability_array(name: str, array: np.ndarray, row_count: int, class_count: int | None = None) -> None:
    _ = validate_array_name(name)
    if array.shape[0] != row_count:
        raise ValueError(f"{name} row count {array.shape[0]} does not match metadata row count {row_count}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite probabilities")
    if name.endswith(("_action", "_point")):
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D probability matrix")
        if class_count is not None and array.shape[1] != class_count:
            raise ValueError(f"{name} class count {array.shape[1]} does not match classes {class_count}")
        if (array < 0).any():
            raise ValueError(f"{name} contains negative probabilities")
        row_sums = np.asarray(array.sum(axis=1), dtype=np.float64)
        if not np.allclose(row_sums, np.ones(row_count), rtol=PROBABILITY_ROW_SUM_TOLERANCE, atol=PROBABILITY_ROW_SUM_TOLERANCE):
            raise ValueError(f"{name} probability row sums must equal 1")
    elif name.endswith("_winner"):
        if array.ndim not in (1, 2):
            raise ValueError(f"{name} must be a 1D vector or 2D single-column matrix")
        if array.ndim == 2 and array.shape[1] != 1:
            raise ValueError(f"{name} must have one winner probability column")
        if ((array < 0.0) | (array > 1.0)).any():
            raise ValueError(f"{name} winner probabilities must be in [0, 1]")


def validate_array_name(name: str) -> str:
    if name not in ARRAY_NAMES:
        raise ValueError(f"unknown prediction array name: {name}")
    return name


def _array_contract(
    name: str,
    oof_row_count: int,
    test_row_count: int,
    classes: Mapping[str, Sequence[object]],
) -> tuple[int, int | None]:
    row_count = oof_row_count if name.startswith("oof_") else test_row_count
    if name.endswith("_action"):
        return row_count, len(classes["action_classes"])
    if name.endswith("_point"):
        return row_count, len(classes["point_classes"])
    return row_count, None


def _metadata_alignment_keys(
    expected_rows: Sequence[Mapping[str, object]],
    actual_rows: Sequence[Mapping[str, object]],
) -> list[str]:
    expected_columns: set[str] = set(expected_rows[0].keys()) if expected_rows else set()
    actual_columns: set[str] = set(actual_rows[0].keys()) if actual_rows else set()
    if "sample_id" in expected_columns and "sample_id" in actual_columns:
        return ["sample_id"]
    fallback = [key for key in ("rally_uid", "fold", "context_start", "prefix_len") if key in expected_columns and key in actual_columns]
    if "rally_uid" not in fallback:
        raise ValueError("metadata alignment requires sample_id or rally_uid")
    return fallback
