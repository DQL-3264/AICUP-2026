"""Train the feature-split GNN on prefix 1/2 winner prediction."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from models.short_prefix_feature_gnn import (
    ShortPrefixDataset,
    ShortPrefixFeatureTemporalGNN,
    bundle_metadata,
    load_short_prefix_bundle,
)
from paths import ARTIFACTS_DIR, DATA_DIR


BASELINE_AUC = {1: 0.5332304515946537, 2: 0.5407694135044163}


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def device_from_arg(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def auc_or_neutral(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def train_one_fold(
    bundle: Any,
    fold: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[ShortPrefixFeatureTemporalGNN, dict[str, Any], np.ndarray, np.ndarray]:
    fold_values = bundle.fold.astype(int)
    train_idx = np.flatnonzero(fold_values != int(fold))
    val_idx = np.flatnonzero(fold_values == int(fold))
    train_loader = DataLoader(
        ShortPrefixDataset(bundle, train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        ShortPrefixDataset(bundle, val_idx),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = ShortPrefixFeatureTemporalGNN(
        bundle.num_tokens,
        emb_dim=args.emb_dim,
        hidden=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        position_emb_dim=args.position_emb_dim,
    ).to(device)
    y_train = bundle.y[train_idx]
    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    pos_weight = torch.tensor(neg / max(pos, 1.0), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(2, args.patience // 3),
        min_lr=args.min_lr,
    )
    best_auc = -float("inf")
    best_state = None
    best_epoch = -1
    stale_epochs = 0
    epochs_trained = 0
    for epoch in range(args.epochs):
        epochs_trained = epoch + 1
        t0 = time.time()
        model.train()
        total_loss = 0.0
        batches = 0
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            lengths = batch["length"].to(device, non_blocking=True)
            target = batch["y"].to(device, non_blocking=True)
            logits = model(x, lengths)
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        y_true, y_prob, val_loss = evaluate(model, val_loader, device)
        val_auc = auc_or_neutral(y_true, y_prob)
        scheduler.step(val_auc)
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"fold={fold} epoch={epoch:02d} loss={total_loss / max(batches, 1):.4f} "
            f"val_loss={val_loss:.4f} val_auc={val_auc:.4f} lr={lr_now:.2e} time={time.time() - t0:.1f}s",
            flush=True,
        )
        if val_auc > best_auc + args.min_delta:
            best_auc = float(val_auc)
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
            if epoch >= args.min_epochs and stale_epochs >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    y_true, y_prob, _ = evaluate(model, val_loader, device)
    report = fold_report(bundle, val_idx, y_prob, fold=fold)
    report.update({"best_auc": best_auc, "best_epoch": best_epoch, "epochs_trained": epochs_trained})
    return model, report, val_idx, y_prob


@torch.no_grad()
def evaluate(
    model: ShortPrefixFeatureTemporalGNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    loss_sum = 0.0
    count = 0
    for batch in loader:
        x = batch["x"].to(device)
        lengths = batch["length"].to(device)
        target = batch["y"].to(device)
        logits = model(x, lengths)
        loss_sum += float(F.binary_cross_entropy_with_logits(logits, target, reduction="sum").item())
        count += int(target.numel())
        ys.append(batch["y"].numpy())
        ps.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), loss_sum / max(count, 1)


def fold_report(bundle: Any, val_idx: np.ndarray, pred: np.ndarray, *, fold: int) -> dict[str, Any]:
    y = bundle.y[val_idx]
    prefix = bundle.prefix_len[val_idx]
    report: dict[str, Any] = {
        "fold": int(fold),
        "n_val": int(len(val_idx)),
        "winner_auc": auc_or_neutral(y, pred),
    }
    for k in [1, 2]:
        mask = prefix == k
        report[f"k{k}_n"] = int(mask.sum())
        report[f"k{k}_auc"] = auc_or_neutral(y[mask], pred[mask]) if mask.any() else 0.5
    return report


def write_outputs(
    args: argparse.Namespace,
    bundle: Any,
    fold_reports: list[dict[str, Any]],
    oof_pred: np.ndarray,
    covered: np.ndarray,
) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx = np.flatnonzero(covered)
    y = bundle.y[idx]
    pred = oof_pred[idx]
    prefix = bundle.prefix_len[idx]
    result = {
        "experiment": "short_prefix_feature_gnn",
        "note": "Feature-split sample-local GNN for prefix 1/2 winner prediction.",
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "baseline": {
            "k1_winner_auc": BASELINE_AUC[1],
            "k2_winner_auc": BASELINE_AUC[2],
        },
        "metadata": bundle_metadata(bundle),
        "fold_reports": fold_reports,
        "overall_auc": auc_or_neutral(y, pred),
    }
    for k in [1, 2]:
        mask = prefix == k
        auc = auc_or_neutral(y[mask], pred[mask]) if mask.any() else 0.5
        result[f"k{k}_auc"] = auc
        result[f"k{k}_delta_vs_lgbm"] = auc - BASELINE_AUC[k]
    (args.out_dir / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "rally_uid": bundle.rally_uid[idx],
            "fold": bundle.fold[idx],
            "prefix_len": bundle.prefix_len[idx],
            "target_strikeNumber": bundle.target_strike_number[idx],
            "y_winner": y,
            "p_winner": pred,
        }
    ).to_csv(args.out_dir / "oof_predictions.csv", index=False)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-rows-csv", type=Path, default=DATA_DIR / "processed/core/clean_rows.csv")
    parser.add_argument("--feature-dir", type=Path, default=DATA_DIR / "processed/sliding")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR / "models/gnn")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--emb-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--position-emb-dim", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-rows-per-prefix", type=int, default=0)
    parser.add_argument("--no-player-ids", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = device_from_arg(args.device)
    print(f"Device: {device}", flush=True)
    bundle = load_short_prefix_bundle(
        args.clean_rows_csv,
        args.feature_dir,
        include_player_ids=not args.no_player_ids,
        max_rows_per_prefix=args.max_rows_per_prefix,
    )
    print(
        f"Loaded rows={len(bundle.y)} x_shape={bundle.x.shape} "
        f"features={bundle.feature_columns}",
        flush=True,
    )
    selected_folds = parse_int_list(args.folds)
    oof_pred = np.zeros(len(bundle.y), dtype=np.float32)
    covered = np.zeros(len(bundle.y), dtype=bool)
    fold_reports: list[dict[str, Any]] = []
    for fold in selected_folds:
        print(f"\n=== fold {fold} ===", flush=True)
        model, report, val_idx, pred = train_one_fold(bundle, fold, args, device)
        fold_reports.append(report)
        oof_pred[val_idx] = pred.astype(np.float32)
        covered[val_idx] = True
        args.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "metadata": bundle_metadata(bundle),
                "args": vars(args),
                "fold_report": report,
            },
            args.out_dir / f"fold{fold}.pt",
        )
    write_outputs(args, bundle, fold_reports, oof_pred, covered)


if __name__ == "__main__":
    main()
