"""Manifest mapping for the local final checkpoint weights bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import FinalRecipe


@dataclass(frozen=True)
class WeightEntry:
    source_path: Path
    destination_path: Path
    expected_role: str
    family: str
    member: str
    fold: int

    def to_record(self, *, sha256: str | None = None, file_size: int | None = None) -> dict[str, object]:
        return {
            "source_path": str(self.source_path),
            "destination_path": str(self.destination_path),
            "family": self.family,
            "member": self.member,
            "fold": int(self.fold),
            "sha256": sha256,
            "file_size": file_size,
            "expected_role": self.expected_role,
        }


ACTION_BASELINE_TEMPLATE = "action_temporal_gnn_feature_split_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_es12_p20_e30_20260527.pt"
POINT_BASELINE_FOLD0 = "single_head_temporal_gnn_point_action_hidden_node5foldmean_focalg150_spatialaux050_050_050_decode010_020_000_pat12_fold0_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_es12_p20_e30_20260531.pt"
POINT_BASELINE_TEMPLATE = "single_head_temporal_gnn_point_actionhidden5foldmean_baseline_focalg150_spatialaux050_050_050_decode010_020_000_pat12_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_p20_e30_20260601.pt"
POINT_HGTLITE_FOLD0 = "single_head_temporal_gnn_point_actionhidden5foldmean_hgtlite_focalg150_spatialaux050_050_050_decode010_020_000_pat12_fold0_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_p20_e30_20260601.pt"
POINT_HGTLITE_TEMPLATE = "single_head_temporal_gnn_point_actionhidden5foldmean_hgtlite_focalg150_spatialaux050_050_050_decode010_020_000_pat12_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_p20_e30_20260601.pt"
POINT_INTERACTION_FM_FOLD0 = "single_head_temporal_gnn_point_actionhidden5foldmean_interactionfm_focalg150_spatialaux050_050_050_decode010_020_000_pat12_fold0_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_p20_e30_20260601.pt"
POINT_INTERACTION_FM_TEMPLATE = "single_head_temporal_gnn_point_actionhidden5foldmean_interactionfm_focalg150_spatialaux050_050_050_decode010_020_000_pat12_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_transductive_bs256_p20_e30_20260601.pt"
CLASS3_TEMPLATE = "class3_hard_negative_gnn_fold{fold}_20260601.pt"
ACTION_POINT_OOF_TEMPLATE = "action_point_oof_stack_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_bs256_pat15_e60_20260602.pt"
ACTION_HGTLITE_TEMPLATE = "action_hgtlite_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_bs256_pat15_e60_20260602.pt"
ACTION_FTTOKEN_TEMPLATE = "action_fttoken_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_bs256_pat15_e60_20260602.pt"
ACTION_FTTOKEN_FOCAL_TEMPLATE = "action_fttoken_focalg100_fold{fold}_h128_l3_d010_playerid_drop050_both030_testctx_bs256_pat15_e60_20260602.pt"


def _source(source_root: Path, filename: str) -> Path:
    return source_root / filename


def _fold_filename(template: str, fold: int) -> str:
    return template.format(fold=fold)


def _point_source_name(family: str, fold: int) -> str:
    if family == "baseline":
        return POINT_BASELINE_FOLD0 if fold == 0 else _fold_filename(POINT_BASELINE_TEMPLATE, fold)
    if family == "hgt_lite":
        return POINT_HGTLITE_FOLD0 if fold == 0 else _fold_filename(POINT_HGTLITE_TEMPLATE, fold)
    if family == "interaction_fm":
        return POINT_INTERACTION_FM_FOLD0 if fold == 0 else _fold_filename(POINT_INTERACTION_FM_TEMPLATE, fold)
    raise ValueError(f"unsupported POINT family: {family}")


def build_weight_entries(recipe: FinalRecipe | None = None, *, source_root: Path | None = None) -> list[WeightEntry]:
    recipe = recipe or FinalRecipe()
    source_root = source_root or Path("outputs/checkpoints")
    entries: list[WeightEntry] = []
    for fold in range(recipe.n_folds):
        entries.append(WeightEntry(
            source_path=_source(source_root, _fold_filename(ACTION_BASELINE_TEMPLATE, fold)),
            destination_path=recipe.action_checkpoint_dir / f"fold{fold}.pt",
            expected_role="action_baseline_checkpoint",
            family="action_baseline",
            member="baseline25",
            fold=fold,
        ))
    for family in ("baseline", "hgt_lite", "interaction_fm"):
        for fold in range(recipe.n_folds):
            entries.append(WeightEntry(
                source_path=_source(source_root, _point_source_name(family, fold)),
                destination_path=recipe.point_vote_checkpoint_dir / family / f"fold{fold}.pt",
                expected_role="point_vote_checkpoint",
                family="point_vote",
                member=family,
                fold=fold,
            ))
    for fold in range(recipe.n_folds):
        entries.append(WeightEntry(
            source_path=_source(source_root, _fold_filename(CLASS3_TEMPLATE, fold)),
            destination_path=recipe.class3_gate_checkpoint_dir / f"fold{fold}.pt",
            expected_role="class3_gate_checkpoint",
            family="class3_gate",
            member="class3_gate",
            fold=fold,
        ))
    action_members = {
        "point_oof_stack": ACTION_POINT_OOF_TEMPLATE,
        "hgtlite": ACTION_HGTLITE_TEMPLATE,
        "fttoken": ACTION_FTTOKEN_TEMPLATE,
        "fttoken_focal100": ACTION_FTTOKEN_FOCAL_TEMPLATE,
    }
    for member, template in action_members.items():
        for fold in range(recipe.n_folds):
            entries.append(WeightEntry(
                source_path=_source(source_root, _fold_filename(template, fold)),
                destination_path=recipe.action_pointback_checkpoint_dir / member / f"fold{fold}.pt",
                expected_role="action_pointback_checkpoint",
                family="action_pointback",
                member=member,
                fold=fold,
            ))
    return entries
