"""Build first-k short-prefix feature tables for the winner LGBM route.

For k=1 and k=2, each sample uses only the first k observed strokes in a rally
and predicts the rally-level `serverGetPoint` target. The output files are:

    data/processed/sliding/firstk_features_k1.pkl
    data/processed/sliding/firstk_features_k2.pkl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data.tree_features import build_feature_row
from paths import DATA_DIR


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def build_bucket_features(
    clean_rows: pd.DataFrame,
    fold_assignments: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    rally_fold = dict(zip(fold_assignments["rally_uid"], fold_assignments["fold"], strict=False))
    rally_match = dict(zip(fold_assignments["rally_uid"], fold_assignments["match"], strict=False))

    rows: list[dict[str, object]] = []
    skipped_invalid = 0
    for rally_uid, group in clean_rows.groupby("rally_uid", sort=False):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        if len(group) < k + 1:
            continue
        fold = int(rally_fold.get(int(rally_uid), -1))
        if fold < 0:
            continue
        target = group.iloc[k]
        if int(target["pointId"]) == 0:
            skipped_invalid += 1
            continue
        context = group.iloc[:k]
        feat = build_feature_row(context, target=None, is_training=False)
        feat["rally_uid"] = int(rally_uid)
        feat["match"] = int(rally_match.get(int(rally_uid), -1))
        feat["fold"] = fold
        feat["prefix_len"] = int(k)
        feat["target_strikeNumber"] = int(target["strikeNumber"])
        feat["target_action"] = int(target["actionId"])
        feat["target_point"] = int(target["pointId"])
        feat["target_winner"] = int(group["serverGetPoint"].iloc[0])
        rows.append(feat)
    print(f"[firstk k={k}] rows={len(rows)} skipped_invalid_targets={skipped_invalid}", flush=True)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-rows-csv", type=Path, default=DATA_DIR / "processed/core/clean_rows.csv")
    parser.add_argument("--fold-assignments-csv", type=Path, default=DATA_DIR / "processed/core/fold_assignments.csv")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "processed/sliding")
    parser.add_argument("--buckets", default="1,2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(args.clean_rows_csv)
    folds = pd.read_csv(args.fold_assignments_csv)
    for k in parse_int_list(args.buckets):
        if k not in {1, 2}:
            raise ValueError(f"short-prefix LGBM/GNN package supports k=1/2, got {k}")
        out = build_bucket_features(clean, folds, k)
        out_path = args.out_dir / f"firstk_features_k{k}.pkl"
        out.to_pickle(out_path)
        print(f"saved {out_path} shape={out.shape}", flush=True)


if __name__ == "__main__":
    main()

