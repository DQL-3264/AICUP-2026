"""Train the final class-3 hard-negative gate detectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from workbase.data.loader import RallyDataset, collate_fn, get_dataloaders
from workbase.evaluation.metrics import macro_f1_score
from workbase.models.temporal_gnn import SingleHeadTemporalGraphNet
from .config import CLASS3_GATE_BASE_PRED_CLASSES, FinalRecipe, POINT_FAMILY_WEIGHTS
from .stage_utils import PYTHON, add_recipe_args, epoch_value, fold_checkpoint, module_command, recipe_from_args, run_commands

MODULE_NAME = "action_point_final.train_class3_gate"
POSITIVE_CLASS = 3


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def parse_layers(raw: str) -> tuple[int, ...]:
    values = parse_ints(raw)
    if any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("prediction layers are 1-indexed")
    return values


def build_command(recipe: FinalRecipe | None = None) -> list[str]:
    return module_command(MODULE_NAME, recipe or FinalRecipe())


def build_stage_commands(recipe: FinalRecipe) -> list[list[str]]:
    classes = ",".join(str(value) for value in CLASS3_GATE_BASE_PRED_CLASSES)
    commands: list[list[str]] = []
    for fold in range(recipe.n_folds):
        command = [
            PYTHON,
            "-m",
            MODULE_NAME,
            "--train-csv",
            str(recipe.train_csv),
            "--test-csv",
            str(recipe.test_csv),
            "--processed-dir",
            str(recipe.processed_dir),
            "--generated-root",
            str(recipe.generated_root),
            "--run-internal",
            "--fold",
            str(fold),
            "--hard-negative-classes",
            classes,
            "--gate-base-pred-classes",
            classes,
            "--checkpoint",
            str(fold_checkpoint(recipe.class3_gate_checkpoint_dir, fold)),
        ]
        if recipe.trial_epochs is not None:
            command.extend(["--epochs", epoch_value(recipe, 12)])
        commands.append(command)
    return commands


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def require_inputs(recipe: FinalRecipe) -> None:
    for path in (
        recipe.processed_dir / "clean_rows.csv",
        recipe.processed_dir / "prefix_samples.csv",
        recipe.action_hidden_style_csv,
        recipe.point_vote_oof_dir / "oof_metadata.csv",
        recipe.point_vote_oof_dir / "oof_probabilities.npz",
    ):
        if not path.exists():
            raise FileNotFoundError(path)


def raw_point_from_rally(rally: dict[str, Any], point_classes: np.ndarray) -> int:
    target_index = int(np.asarray(rally["yP"])[int(rally["L"]) - 1])
    if target_index < 0:
        raise ValueError(f"invalid point target for sample {rally.get('sample_id', '<unknown>')}")
    return int(point_classes[target_index])


def binary_targets(batch: dict[str, Any], point_classes: np.ndarray, device: torch.device) -> torch.Tensor:
    y_point = batch["yP"].to(device)
    lengths = batch["L"].to(device)
    row_index = torch.arange(int(y_point.size(0)), device=device)
    target_indices = y_point[row_index, lengths - 1].detach().cpu().numpy().astype(np.int64)
    raw_targets = point_classes[target_indices]
    return torch.tensor(raw_targets == POSITIVE_CLASS, dtype=torch.long, device=device)


def filtered_train_loader(
    original_loader: Any,
    point_classes: np.ndarray,
    hard_negative_classes: tuple[int, ...],
    batch_size: int,
    seed: int,
) -> tuple[Any, dict[str, int]]:
    dataset = cast(RallyDataset, cast(object, original_loader.dataset))
    rallies = cast(list[dict[str, Any]], dataset.rallies)
    detector_classes = set(int(value) for value in hard_negative_classes) | {POSITIVE_CLASS}
    selected = [rally for rally in rallies if raw_point_from_rally(rally, point_classes) in detector_classes]
    labels = np.asarray([raw_point_from_rally(rally, point_classes) == POSITIVE_CLASS for rally in selected], dtype=bool)
    pos_count = int(labels.sum())
    neg_count = int(len(labels) - pos_count)
    if pos_count == 0 or neg_count == 0:
        raise ValueError(f"hard-negative training needs both classes, got pos={pos_count} neg={neg_count}")
    sample_weights = np.where(labels, 0.5 / pos_count, 0.5 / neg_count).astype(np.float64)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampler = WeightedRandomSampler(sample_weights.tolist(), num_samples=len(selected), replacement=True, generator=generator)
    loader = DataLoader(cast(Any, RallyDataset(selected)), batch_size=batch_size, sampler=sampler, collate_fn=collate_fn)
    return loader, {"rows": len(selected), "pos": pos_count, "neg": neg_count}


def build_model(args: argparse.Namespace, meta: dict[str, Any]) -> SingleHeadTemporalGraphNet:
    return SingleHeadTemporalGraphNet(
        num_tokens_per_feature=meta["num_tokens"],
        n_act=int(meta["n_act"]),
        n_pt=2,
        emb_dim=int(args.emb_dim),
        hidden=int(args.hidden_dim),
        phase_emb_dim=int(args.phase_emb_dim),
        num_layers=int(args.num_layers),
        prediction_layers=tuple(int(value) for value in args.prediction_layers),
        dropout=float(args.dropout),
        gate_hidden_dim=int(args.gate_hidden_dim),
        graph_mode="feature_split",
        feature_pooling="mean",
        feature_split_relation_mode="fixed",
        feature_token_block="message_passing",
        feature_token_heads=4,
        feature_token_ff_mult=2.0,
        temporal_backbone="none",
        temporal_layers=1,
        position_emb_dim=0,
        long_context_mode="none",
        long_context_window=5,
        player_id_feature_count=2,
        player_id_dropout=float(args.player_id_dropout),
        both_player_id_mask_prob=float(args.both_player_id_mask_prob),
        target_head="point",
        player_style_dim=int(meta.get("player_style_dim", 0)),
        player_style_injection="feature_node",
        tail_interaction_mode="none",
        point_spatial_aux=False,
        point_structured_input=False,
        point_head_mode="flat",
        point_interaction_head="none",
    )


def forward_selected_logits(model: SingleHeadTemporalGraphNet, batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    features = batch["X"].to(device)
    lengths = batch["L"].to(device)
    style = batch["player_style_features"].to(device)
    output = model.forward_with_diagnostics(features, lengths, player_style_features=style)
    row_index = torch.arange(int(features.size(0)), device=device)
    selected = output.point_logits[row_index, lengths - 1]
    aux_logits = [output.layer_point_logits[:, layer_idx][row_index, lengths - 1] for layer_idx in range(int(output.layer_point_logits.size(1)))]
    return selected, torch.stack(aux_logits, dim=1)


def train_epoch(model: SingleHeadTemporalGraphNet, loader: Any, optimizer: torch.optim.Optimizer, point_classes: np.ndarray, device: torch.device, aux_weight: float) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for batch in loader:
        target = binary_targets(batch, point_classes, device)
        logits, aux_logits = forward_selected_logits(model, batch, device)
        loss = F.cross_entropy(logits, target)
        aux_loss = torch.stack([F.cross_entropy(aux_logits[:, layer_idx], target) for layer_idx in range(int(aux_logits.size(1)))]).mean()
        loss = loss + float(aux_weight) * aux_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        rows = int(target.size(0))
        total_loss += float(loss.detach().cpu().item()) * rows
        total_rows += rows
    return total_loss / max(total_rows, 1)


def safe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, score))


def safe_ap(y_true: np.ndarray, score: np.ndarray) -> float:
    if int(y_true.sum()) == 0:
        return 0.0
    return float(average_precision_score(y_true, score))


def binary_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true_mask = y_true.astype(bool)
    pred_mask = y_pred.astype(bool)
    tp = int((true_mask & pred_mask).sum())
    fp = int((~true_mask & pred_mask).sum())
    fn = int((true_mask & ~pred_mask).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def load_base_oof(recipe: FinalRecipe) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    metadata = pd.read_csv(recipe.point_vote_oof_dir / "oof_metadata.csv")
    with np.load(recipe.point_vote_oof_dir / "oof_probabilities.npz", allow_pickle=True) as data:
        labels = data["labels"].astype(np.int64)
        first_family = next(iter(POINT_FAMILY_WEIGHTS))
        probabilities = np.zeros_like(data[f"prob_{first_family}"].astype(np.float64), dtype=np.float64)
        for family, weight in POINT_FAMILY_WEIGHTS.items():
            probabilities += float(weight) * data[f"prob_{family}"].astype(np.float64)
        probabilities = probabilities.astype(np.float32)
    return metadata, labels, probabilities


def gate_summary(args: argparse.Namespace, detector_scores: pd.DataFrame, base_metadata: pd.DataFrame, base_labels: np.ndarray, base_probabilities: np.ndarray) -> dict[str, Any]:
    fold_mask = base_metadata["fold"].to_numpy(dtype=np.int64) == int(args.fold)
    fold_meta = base_metadata.loc[fold_mask].copy().reset_index(drop=True)
    fold_prob = base_probabilities[fold_mask]
    merged = fold_meta.merge(detector_scores[["sample_id", "class3_score"]], on="sample_id", how="left", validate="one_to_one")
    if bool(merged["class3_score"].isna().any()):
        raise ValueError("detector scores are missing OOF rows")
    truth = merged["true_point"].to_numpy(dtype=np.int64)
    base_pred = base_labels[np.argmax(fold_prob, axis=1)].astype(np.int64)
    score = merged["class3_score"].to_numpy(dtype=np.float32)
    base_macro = float(macro_f1_score(truth, base_pred))
    base_class3 = binary_stats(truth == POSITIVE_CLASS, base_pred == POSITIVE_CLASS)
    gate_classes = np.asarray(sorted(int(value) for value in args.gate_base_pred_classes), dtype=np.int64)
    eligible = np.isin(base_pred, gate_classes)
    rows: list[dict[str, Any]] = []
    for threshold in np.linspace(0.0, 1.0, int(args.threshold_steps) + 1):
        pred = base_pred.copy()
        override = eligible & (score >= float(threshold))
        pred[override] = POSITIVE_CLASS
        class3_stats = binary_stats(truth == POSITIVE_CLASS, pred == POSITIVE_CLASS)
        macro = float(macro_f1_score(truth, pred))
        rows.append({
            "threshold": float(threshold),
            "macro_f1": macro,
            "delta_macro_f1": macro - base_macro,
            "class3_f1": class3_stats["f1"],
            "class3_precision": class3_stats["precision"],
            "class3_recall": class3_stats["recall"],
            "pred_count_3": int((pred == POSITIVE_CLASS).sum()),
            "overrides": int(override.sum()),
        })
    sweep = pd.DataFrame(rows).sort_values(["macro_f1", "class3_f1", "threshold"], ascending=[False, False, True]).reset_index(drop=True)
    class3_sweep = sweep.sort_values(["class3_f1", "macro_f1", "threshold"], ascending=[False, False, True]).reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(args.output_dir / f"class3_hard_negative_gnn_fold{args.fold}_gate_sweep.csv", index=False, lineterminator="\n")
    return {
        "base_macro_f1": base_macro,
        "base_class3_f1": base_class3["f1"],
        "base_pred_count_3": int((base_pred == POSITIVE_CLASS).sum()),
        "best_macro_gate": sweep.iloc[0].to_dict(),
        "best_class3_gate": class3_sweep.iloc[0].to_dict(),
    }


@torch.no_grad()
def validate(args: argparse.Namespace, model: SingleHeadTemporalGraphNet, loader: Any, point_classes: np.ndarray, device: torch.device, base_metadata: pd.DataFrame, base_labels: np.ndarray, base_probabilities: np.ndarray) -> dict[str, Any]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in loader:
        target = binary_targets(batch, point_classes, device)
        logits, _aux = forward_selected_logits(model, batch, device)
        score = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy().astype(np.float32)
        sample_ids = [str(value) for value in batch["sample_id"]]
        rally_uids = batch["rally_uid"].detach().cpu().numpy().astype(np.int64)
        prefix_len_tensor = batch.get("prefix_len", batch["L"])
        prefix_lens = prefix_len_tensor.detach().cpu().numpy().astype(np.int64)
        raw_targets = target.detach().cpu().numpy().astype(np.int8)
        for sample_id, rally_uid, prefix_len, binary_target, class3_score in zip(sample_ids, rally_uids, prefix_lens, raw_targets, score, strict=True):
            rows.append({
                "sample_id": sample_id,
                "rally_uid": int(rally_uid),
                "fold": int(args.fold),
                "prefix_len": int(prefix_len),
                "binary_target": int(binary_target),
                "class3_score": float(class3_score),
            })
    scores = pd.DataFrame(rows)
    y_true = scores["binary_target"].to_numpy(dtype=np.int8)
    y_score = scores["class3_score"].to_numpy(dtype=np.float32)
    best_binary = {"threshold": 0.5, **binary_stats(y_true, y_score >= 0.5)}
    for threshold in np.linspace(0.0, 1.0, int(args.threshold_steps) + 1):
        stats = binary_stats(y_true, y_score >= float(threshold))
        if stats["f1"] > best_binary["f1"]:
            best_binary = {"threshold": float(threshold), **stats}
    gate = gate_summary(args, scores, base_metadata, base_labels, base_probabilities)
    scores.to_csv(args.output_dir / f"class3_hard_negative_gnn_fold{args.fold}_scores.csv", index=False, lineterminator="\n")
    return {"detector_roc_auc": safe_auc(y_true, y_score), "detector_average_precision": safe_ap(y_true, y_score), "best_binary_threshold": best_binary, **gate}


def save_checkpoint(path: Path, args: argparse.Namespace, model: SingleHeadTemporalGraphNet, meta: dict[str, Any], summary: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "meta": {key: value for key, value in meta.items() if key not in {"act_weights", "pt_weights"}}, "args": vars(args), "summary": summary}, path)
    return path


def train_class3_gate(recipe: FinalRecipe, args: argparse.Namespace) -> dict[str, Any]:
    require_inputs(recipe)
    set_seed(int(args.seed))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not bool(args.cpu) else "cpu")
    train_loader_raw, val_loader, raw_meta = get_dataloaders(
        str(recipe.fixed_train_csv),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        fold_idx=int(args.fold),
        n_folds=recipe.n_folds,
        data_mode="artifacts",
        artifact_dir=str(recipe.processed_dir),
        point_target_policy="keep",
        include_player_id_features=True,
        include_player_style_features=True,
        player_style_features_csv=str(recipe.action_hidden_style_csv),
    )
    meta = cast(dict[str, Any], raw_meta)
    point_classes = np.asarray(meta["pt_classes"], dtype=np.int64)
    train_loader, train_counts = filtered_train_loader(train_loader_raw, point_classes, tuple(int(value) for value in args.hard_negative_classes), int(args.batch_size), int(args.seed))
    model = build_model(args, meta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    base_metadata, base_labels, base_probabilities = load_base_oof(recipe)
    best_summary: dict[str, Any] | None = None
    best_epoch = 0
    best_macro = -1.0
    checkpoint = Path(args.checkpoint) if args.checkpoint else fold_checkpoint(recipe.class3_gate_checkpoint_dir, int(args.fold))
    for epoch in range(1, int(args.epochs) + 1):
        train_loss = train_epoch(model, train_loader, optimizer, point_classes, device, float(args.aux_weight))
        summary = validate(args, model, val_loader, point_classes, device, base_metadata, base_labels, base_probabilities)
        summary["train_loss"] = train_loss
        macro = float(summary["best_macro_gate"]["macro_f1"])
        if macro > best_macro:
            best_macro = macro
            best_epoch = epoch
            best_summary = summary
            save_checkpoint(checkpoint, args, model, meta, summary)
    if best_summary is None:
        raise RuntimeError("training produced no validation summary")
    final_report = {
        "fold": int(args.fold),
        "positive_class": POSITIVE_CLASS,
        "hard_negative_classes": [int(value) for value in args.hard_negative_classes],
        "gate_base_pred_classes": [int(value) for value in args.gate_base_pred_classes],
        "train_counts": train_counts,
        "best_epoch": best_epoch,
        "best_summary": best_summary,
        "checkpoint": str(checkpoint),
    }
    (args.output_dir / f"class3_hard_negative_gnn_fold{args.fold}_summary.json").write_text(json.dumps(final_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return final_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_recipe_args(parser)
    parser.add_argument("--run-internal", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--hard-negative-classes", type=parse_ints, default=CLASS3_GATE_BASE_PRED_CLASSES)
    parser.add_argument("--gate-base-pred-classes", type=parse_ints, default=CLASS3_GATE_BASE_PRED_CLASSES)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--emb-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--phase-emb-dim", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--prediction-layers", type=parse_layers, default=(1, 2, 3))
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--gate-hidden-dim", type=int, default=64)
    parser.add_argument("--player-id-dropout", type=float, default=0.5)
    parser.add_argument("--both-player-id-mask-prob", type=float, default=0.3)
    parser.add_argument("--aux-weight", type=float, default=0.05)
    parser.add_argument("--threshold-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = recipe_from_args(args)
    if args.output_dir is None:
        args.output_dir = recipe.class3_gate_dir / f"gnn_fold{args.fold}"
    if args.dry_run:
        run_commands(build_stage_commands(recipe), dry_run=True)
        return
    if not args.run_internal:
        run_commands(build_stage_commands(recipe), dry_run=False)
        return
    print(json.dumps(train_class3_gate(recipe, args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
