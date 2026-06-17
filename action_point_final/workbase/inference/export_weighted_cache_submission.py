from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SUBMISSION_COLUMNS = ["rally_uid", "actionId", "pointId", "serverGetPoint"]


def validate_submission_frame(submission: pd.DataFrame) -> None:
    if submission.columns.tolist() != SUBMISSION_COLUMNS:
        raise ValueError(f"submission columns must be exactly {SUBMISSION_COLUMNS}")
    if submission.isnull().any().any():
        raise ValueError("submission must not contain null values")
    if not submission["rally_uid"].is_unique:
        raise ValueError("submission rally_uid values must be unique")
    winner = submission["serverGetPoint"].to_numpy(dtype=float)
    if not np.isfinite(winner).all():
        raise ValueError("serverGetPoint probabilities must be finite")
    if ((winner < 0.0) | (winner > 1.0)).any():
        raise ValueError("serverGetPoint probabilities must be in [0, 1]")


def validate_submission_matches_test_csv(submission: pd.DataFrame, test_csv: str | Path) -> None:
    validate_submission_frame(submission)
    test_rows = pd.read_csv(test_csv)
    if "rally_uid" not in test_rows.columns:
        raise ValueError("test CSV must contain rally_uid")
    expected_order = [str(value) for value in test_rows.drop_duplicates("rally_uid")["rally_uid"].tolist()]
    actual_order = [str(value) for value in submission["rally_uid"].tolist()]
    if actual_order != expected_order:
        raise ValueError("submission rally_uid order must match test CSV first occurrence order")
