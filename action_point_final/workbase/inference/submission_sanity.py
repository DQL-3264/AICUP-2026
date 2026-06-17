from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from workbase.inference.export_weighted_cache_submission import (
    validate_submission_frame,
    validate_submission_matches_test_csv,
)


def validate_output_tag(tag: str) -> str:
    if not tag or not tag.replace("_", "").replace("-", "").isalnum():
        raise ValueError("tag must use letters, digits, underscore, or dash")
    return tag


DEFAULT_EXPECTED_ROWS = 1845
DEFAULT_ARTIFACT_DIR = Path("data/processed/start_prefix_core_max24_test_new")
DEFAULT_WARN_POINT9_SHARE = 0.35
DEFAULT_MAX_POINT9_SHARE = 0.50
DEFAULT_MAX_TOP_POINT_SHARE = 0.55
DEFAULT_WARN_ACTION_TARGET_TV = 0.16
DEFAULT_MAX_ACTION_TARGET_TV = 0.22
DEFAULT_WARN_POINT_TARGET_TV = 0.12
DEFAULT_MAX_POINT_TARGET_TV = 0.20
DEFAULT_WARN_POINT_REFERENCE_TV = 0.12
DEFAULT_WARN_WINNER_STD_MIN = 0.03
DEFAULT_WARN_WINNER_STD_MAX = 0.25
DEFAULT_WARN_WINNER_MEAN_LOW = 0.45
DEFAULT_WARN_WINNER_MEAN_HIGH = 0.65
ACTION_ID_MIN = 0
ACTION_ID_MAX = 18
POINT_ID_MIN = 0
POINT_ID_MAX = 9


@dataclass(frozen=True)
class SanityFinding:
    level: str
    check: str
    message: str


def normalized_distribution(values: pd.Series) -> dict[str, float]:
    counts = values.astype(int).astype(str).value_counts(normalize=True).sort_index()
    return {str(key): float(value) for key, value in counts.to_dict().items()}


def frame_column(frame: pd.DataFrame, column: str) -> pd.Series:
    return cast(pd.Series, frame[column])


def total_variation(first: dict[str, float], second: dict[str, float]) -> float:
    keys = set(first) | set(second)
    return 0.5 * sum(abs(first.get(key, 0.0) - second.get(key, 0.0)) for key in keys)


def load_point_target_distribution(artifact_dir: str | Path) -> dict[str, float]:
    prefix_samples = pd.read_csv(Path(artifact_dir) / "prefix_samples.csv")
    if "label_pointId" not in prefix_samples.columns:
        raise ValueError("prefix_samples.csv missing columns: label_pointId")
    if prefix_samples.empty:
        raise ValueError("prefix_samples.csv has no point targets")
    return normalized_distribution(frame_column(prefix_samples, "label_pointId"))


def load_action_target_distribution(artifact_dir: str | Path) -> dict[str, float]:
    prefix_samples = pd.read_csv(Path(artifact_dir) / "prefix_samples.csv")
    if "label_actionId" not in prefix_samples.columns:
        raise ValueError("prefix_samples.csv missing columns: label_actionId")
    return normalized_distribution(frame_column(prefix_samples, "label_actionId"))


def _ensure_integer_like(frame: pd.DataFrame, column: str) -> None:
    values = np.asarray(pd.to_numeric(frame_column(frame, column), errors="raise"), dtype=float)
    if not np.all(np.isclose(values, np.rint(values))):
        raise ValueError(f"{column} values must be integer-like")


def _distribution_rows(distribution: dict[str, float]) -> list[dict[str, float | str]]:
    return [{"value": key, "share": float(distribution[key])} for key in sorted(distribution, key=lambda item: int(item))]


def build_sanity_report(
    submission_csv: str | Path,
    test_csv: str | Path = "data/test_new.csv",
    expected_rows: int = DEFAULT_EXPECTED_ROWS,
    artifact_dir: str | Path | None = DEFAULT_ARTIFACT_DIR,
    reference_csv: str | Path | None = None,
    warn_point9_share: float = DEFAULT_WARN_POINT9_SHARE,
    max_point9_share: float = DEFAULT_MAX_POINT9_SHARE,
    max_top_point_share: float = DEFAULT_MAX_TOP_POINT_SHARE,
    warn_action_target_tv: float = DEFAULT_WARN_ACTION_TARGET_TV,
    max_action_target_tv: float = DEFAULT_MAX_ACTION_TARGET_TV,
    warn_point_target_tv: float = DEFAULT_WARN_POINT_TARGET_TV,
    max_point_target_tv: float = DEFAULT_MAX_POINT_TARGET_TV,
    warn_point_reference_tv: float = DEFAULT_WARN_POINT_REFERENCE_TV,
    warn_winner_std_min: float = DEFAULT_WARN_WINNER_STD_MIN,
    warn_winner_std_max: float = DEFAULT_WARN_WINNER_STD_MAX,
    warn_winner_mean_low: float = DEFAULT_WARN_WINNER_MEAN_LOW,
    warn_winner_mean_high: float = DEFAULT_WARN_WINNER_MEAN_HIGH,
    allow_neutral_winner_placeholder: bool = False,
) -> dict[str, object]:
    submission = pd.read_csv(submission_csv)
    findings: list[SanityFinding] = []

    try:
        validate_submission_frame(submission)
        validate_submission_matches_test_csv(submission, test_csv)
    except ValueError as exc:
        findings.append(SanityFinding("FAIL", "schema_or_order", str(exc)))

    if len(submission) != expected_rows:
        findings.append(SanityFinding("FAIL", "row_count", f"rows={len(submission)} expected={expected_rows}"))
    unique_rally_uid = len(set(frame_column(submission, "rally_uid").astype(str).tolist()))
    if unique_rally_uid != expected_rows:
        findings.append(SanityFinding("FAIL", "unique_rally_uid", f"unique={unique_rally_uid} expected={expected_rows}"))

    for column, lower, upper in (("actionId", ACTION_ID_MIN, ACTION_ID_MAX), ("pointId", POINT_ID_MIN, POINT_ID_MAX)):
        try:
            _ensure_integer_like(submission, column)
            values = np.asarray(pd.to_numeric(frame_column(submission, column), errors="raise"), dtype=int)
            if ((values < lower) | (values > upper)).any():
                findings.append(SanityFinding("FAIL", column, f"{column} values must be in [{lower}, {upper}]"))
        except (TypeError, ValueError) as exc:
            findings.append(SanityFinding("FAIL", column, str(exc)))

    test_rows = pd.read_csv(test_csv)
    if "serverGetPoint" in test_rows.columns:
        findings.append(SanityFinding("FAIL", "test_csv", "active test CSV must not contain serverGetPoint"))

    action_distribution = normalized_distribution(frame_column(submission, "actionId"))
    point_distribution = normalized_distribution(frame_column(submission, "pointId"))
    point9_share = point_distribution.get("9", 0.0)
    top_point_share = max(point_distribution.values()) if point_distribution else 0.0
    if point9_share >= max_point9_share:
        findings.append(SanityFinding("FAIL", "point9_share", f"pointId=9 share {point9_share:.4f} exceeds {max_point9_share:.4f}"))
    elif point9_share > warn_point9_share:
        findings.append(SanityFinding("WARN", "point9_share", f"pointId=9 share {point9_share:.4f} exceeds {warn_point9_share:.4f}"))
    if top_point_share >= max_top_point_share:
        findings.append(SanityFinding("FAIL", "top_point_share", f"top point share {top_point_share:.4f} exceeds {max_top_point_share:.4f}"))

    action_target_tv: float | None = None
    point_target_tv: float | None = None
    if artifact_dir is not None:
        action_target_distribution = load_action_target_distribution(artifact_dir)
        action_target_tv = total_variation(action_distribution, action_target_distribution)
        if action_target_tv > max_action_target_tv:
            findings.append(SanityFinding("FAIL", "action_target_tv", f"action distribution TV {action_target_tv:.4f} exceeds {max_action_target_tv:.4f}"))
        elif action_target_tv > warn_action_target_tv:
            findings.append(SanityFinding("WARN", "action_target_tv", f"action distribution TV {action_target_tv:.4f} exceeds {warn_action_target_tv:.4f}"))
        target_distribution = load_point_target_distribution(artifact_dir)
        point_target_tv = total_variation(point_distribution, target_distribution)
        if point_target_tv > max_point_target_tv:
            findings.append(SanityFinding("FAIL", "point_target_tv", f"point distribution TV {point_target_tv:.4f} exceeds {max_point_target_tv:.4f}"))
        elif point_target_tv > warn_point_target_tv:
            findings.append(SanityFinding("WARN", "point_target_tv", f"point distribution TV {point_target_tv:.4f} exceeds {warn_point_target_tv:.4f}"))

    point_reference_tv: float | None = None
    if reference_csv is not None:
        reference = pd.read_csv(reference_csv)
        validate_submission_frame(reference)
        reference_distribution = normalized_distribution(frame_column(reference, "pointId"))
        point_reference_tv = total_variation(point_distribution, reference_distribution)
        if point_reference_tv > warn_point_reference_tv:
            findings.append(SanityFinding("WARN", "point_reference_tv", f"point distribution TV vs reference {point_reference_tv:.4f} exceeds {warn_point_reference_tv:.4f}"))

    winner = np.asarray(frame_column(submission, "serverGetPoint"), dtype=float)
    winner_mean = float(np.mean(winner))
    winner_std = float(np.std(winner))
    winner_binary_ratio = float(np.mean(np.isclose(winner, 0.0) | np.isclose(winner, 1.0)))
    winner_policy = "neutral_0p5_placeholder" if bool(allow_neutral_winner_placeholder and np.allclose(winner, 0.5)) else "probability_output"
    if winner_std < warn_winner_std_min and winner_policy != "neutral_0p5_placeholder":
        findings.append(SanityFinding("WARN", "winner_std", f"serverGetPoint std {winner_std:.4f} below {warn_winner_std_min:.4f}"))
    if winner_std > warn_winner_std_max and winner_binary_ratio < 0.95:
        findings.append(SanityFinding("WARN", "winner_std", f"serverGetPoint std {winner_std:.4f} above {warn_winner_std_max:.4f} without binary winner output"))
    if winner_mean < warn_winner_mean_low or winner_mean > warn_winner_mean_high:
        findings.append(SanityFinding("WARN", "winner_mean", f"serverGetPoint mean {winner_mean:.4f} outside [{warn_winner_mean_low:.4f}, {warn_winner_mean_high:.4f}]"))

    fail_count = sum(1 for finding in findings if finding.level == "FAIL")
    warn_count = sum(1 for finding in findings if finding.level == "WARN")
    return {
        "status": "FAIL" if fail_count else "PASS",
        "rows": int(len(submission)),
        "unique_rally_uid": unique_rally_uid,
        "action_distribution": _distribution_rows(action_distribution),
        "point_distribution": _distribution_rows(point_distribution),
        "point9_share": float(point9_share),
        "top_point_share": float(top_point_share),
        "action_target_tv": action_target_tv,
        "point_target_tv": point_target_tv,
        "point_reference_tv": point_reference_tv,
        "winner": {
            "min": float(np.min(winner)),
            "max": float(np.max(winner)),
            "mean": winner_mean,
            "std": winner_std,
            "binary_ratio": winner_binary_ratio,
            "policy": winner_policy,
        },
        "findings": [finding.__dict__ for finding in findings],
        "fail_count": fail_count,
        "warn_count": warn_count,
    }


def print_sanity_report(report: dict[str, object]) -> None:
    print(f"status={report['status']} rows={report['rows']} unique_rally_uid={report['unique_rally_uid']}")
    print(f"point9_share={float(cast(float, report['point9_share'])):.4f}")
    print(f"top_point_share={float(cast(float, report['top_point_share'])):.4f}")
    if report["action_target_tv"] is not None:
        print(f"action_target_tv={float(cast(float, report['action_target_tv'])):.4f}")
    if report["point_target_tv"] is not None:
        print(f"point_target_tv={float(cast(float, report['point_target_tv'])):.4f}")
    if report["point_reference_tv"] is not None:
        print(f"point_reference_tv={float(cast(float, report['point_reference_tv'])):.4f}")
    winner = cast(dict[str, float], report["winner"])
    print(
        "serverGetPoint "
        f"min={winner['min']:.6f} max={winner['max']:.6f} "
        f"mean={winner['mean']:.6f} std={winner['std']:.6f} binary_ratio={winner['binary_ratio']:.4f}"
    )
    print("actionId top5:", _top_distribution(cast(list[dict[str, float | str]], report["action_distribution"])))
    print("pointId dist:", {row["value"]: round(float(row["share"]), 4) for row in cast(list[dict[str, float | str]], report["point_distribution"])})
    for finding in cast(list[dict[str, str]], report["findings"]):
        print(f"{finding['level']} {finding['check']}: {finding['message']}")


def _top_distribution(rows: list[dict[str, float | str]], limit: int = 5) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: float(row["share"]), reverse=True)[:limit]
    return {str(row["value"]): round(float(row["share"]), 4) for row in ordered}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sanity-check an active test_new submission CSV")
    parser.add_argument("submission_csv")
    parser.add_argument("--test-csv", default="data/test_new.csv")
    parser.add_argument("--expected-rows", type=int, default=DEFAULT_EXPECTED_ROWS)
    parser.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--reference-csv", default="")
    parser.add_argument("--warn-point9-share", type=float, default=DEFAULT_WARN_POINT9_SHARE)
    parser.add_argument("--max-point9-share", type=float, default=DEFAULT_MAX_POINT9_SHARE)
    parser.add_argument("--max-top-point-share", type=float, default=DEFAULT_MAX_TOP_POINT_SHARE)
    parser.add_argument("--warn-action-target-tv", type=float, default=DEFAULT_WARN_ACTION_TARGET_TV)
    parser.add_argument("--max-action-target-tv", type=float, default=DEFAULT_MAX_ACTION_TARGET_TV)
    parser.add_argument("--warn-point-target-tv", type=float, default=DEFAULT_WARN_POINT_TARGET_TV)
    parser.add_argument("--max-point-target-tv", type=float, default=DEFAULT_MAX_POINT_TARGET_TV)
    parser.add_argument("--warn-point-reference-tv", type=float, default=DEFAULT_WARN_POINT_REFERENCE_TV)
    parser.add_argument("--warn-winner-std-min", type=float, default=DEFAULT_WARN_WINNER_STD_MIN)
    parser.add_argument("--warn-winner-std-max", type=float, default=DEFAULT_WARN_WINNER_STD_MAX)
    parser.add_argument("--warn-winner-mean-low", type=float, default=DEFAULT_WARN_WINNER_MEAN_LOW)
    parser.add_argument("--warn-winner-mean-high", type=float, default=DEFAULT_WARN_WINNER_MEAN_HIGH)
    parser.add_argument("--allow-neutral-winner-placeholder", action="store_true")
    parser.add_argument("--tag", default="submission_sanity", help="Optional report tag validation only")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    _ = validate_output_tag(args.tag)
    report = build_sanity_report(
        submission_csv=args.submission_csv,
        test_csv=args.test_csv,
        expected_rows=args.expected_rows,
        artifact_dir=args.artifact_dir or None,
        reference_csv=args.reference_csv or None,
        warn_point9_share=args.warn_point9_share,
        max_point9_share=args.max_point9_share,
        max_top_point_share=args.max_top_point_share,
        warn_action_target_tv=args.warn_action_target_tv,
        max_action_target_tv=args.max_action_target_tv,
        warn_point_target_tv=args.warn_point_target_tv,
        max_point_target_tv=args.max_point_target_tv,
        warn_point_reference_tv=args.warn_point_reference_tv,
        warn_winner_std_min=args.warn_winner_std_min,
        warn_winner_std_max=args.warn_winner_std_max,
        warn_winner_mean_low=args.warn_winner_mean_low,
        warn_winner_mean_high=args.warn_winner_mean_high,
        allow_neutral_winner_placeholder=args.allow_neutral_winner_placeholder,
    )
    print_sanity_report(report)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
