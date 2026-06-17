"""Fixed configuration for the final action/point-only release."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TrainingDataRule:
    rally_uid: int
    strike_number: int
    old_action_id: int
    new_action_id: int

    @property
    def label(self) -> str:
        return f"{self.rally_uid}:{self.strike_number}:{self.old_action_id}->{self.new_action_id}"


FINAL_TRAINING_DATA_RULES: tuple[TrainingDataRule, ...] = (
    TrainingDataRule(rally_uid=11026, strike_number=2, old_action_id=15, new_action_id=10),
    TrainingDataRule(rally_uid=8961, strike_number=6, old_action_id=16, new_action_id=13),
)

POINT_FAMILY_WEIGHTS: dict[str, float] = {
    "baseline": 0.35,
    "hgt_lite": 0.20,
    "interaction_fm": 0.45,
}

CLASS3_GATE_THRESHOLD = 0.944
CLASS3_GATE_BASE_PRED_CLASSES = (2, 5, 9)

ACTION_POINTBACK_WEIGHTS: dict[str, float] = {
    "baseline25": 0.20,
    "point_oof_stack": 0.25,
    "hgtlite": 0.15,
    "fttoken": 0.20,
    "fttoken_focal100": 0.20,
}


@dataclass(frozen=True)
class FinalRecipe:
    train_csv: Path = Path("data/train.csv")
    test_csv: Path = Path("data/test_new.csv")
    processed_dir: Path = Path("data/processed/action_point_final/action_transductive")
    generated_root: Path = Path("outputs/action_point_final")
    checkpoint_root: Path | None = None
    n_folds: int = 5
    seed: int = 42
    batch_size: int = 256
    trial_epochs: int | None = None
    training_data_rules: tuple[TrainingDataRule, ...] = field(default=FINAL_TRAINING_DATA_RULES)

    @property
    def fixed_train_csv(self) -> Path:
        return self.generated_root / "data" / "train_final_fixed.csv"

    @property
    def checkpoint_dir(self) -> Path:
        return self.checkpoint_root or self.generated_root / "checkpoints"

    @property
    def report_dir(self) -> Path:
        return self.generated_root / "reports"

    @property
    def submission_dir(self) -> Path:
        return self.generated_root / "submissions"

    @property
    def action_hidden_dir(self) -> Path:
        return self.report_dir / "action_hidden"

    @property
    def point_vote_dir(self) -> Path:
        return self.report_dir / "point_vote"

    @property
    def class3_gate_dir(self) -> Path:
        return self.report_dir / "class3_gate"

    @property
    def action_pointback_dir(self) -> Path:
        return self.report_dir / "action_pointback"

    @property
    def action_checkpoint_dir(self) -> Path:
        return self.checkpoint_dir / "action_baseline"

    @property
    def point_vote_checkpoint_dir(self) -> Path:
        return self.checkpoint_dir / "point_actionhidden_vote15"

    @property
    def class3_gate_checkpoint_dir(self) -> Path:
        return self.checkpoint_dir / "class3_gate"

    @property
    def action_pointback_checkpoint_dir(self) -> Path:
        return self.checkpoint_dir / "action_pointback"

    @property
    def action_hidden_style_csv(self) -> Path:
        return self.action_hidden_dir / "player_style_action_hidden_5fold_mean.csv"

    @property
    def point_vote_oof_dir(self) -> Path:
        return self.point_vote_dir / "oof_vote_sweep"

    @property
    def point_vote_style_csv(self) -> Path:
        return self.point_vote_oof_dir / "player_style_point_oof_vote_probs_action_testctx_aligned.csv"

    @property
    def action_base_submission_csv(self) -> Path:
        return self.submission_dir / "neutral_action_point_base.csv"

    @property
    def point_vote_submission_csv(self) -> Path:
        return self.submission_dir / "point_actionhidden_oofvote15_candidate.csv"

    @property
    def class3_gate_submission_csv(self) -> Path:
        return self.submission_dir / "point_actionhidden_oofvote15_class3gate0944_candidate.csv"

    @property
    def action_pointback_probabilities_npz(self) -> Path:
        return self.action_pointback_dir / "submission_action_pointback_fttoken_focalmix_probabilities.npz"

    @property
    def final_submission_csv(self) -> Path:
        return self.submission_dir / "sub_20260602_action_pointback_fttoken_focalmix_point_oofvote15_class3gate_candidate.csv"

    def required_input_paths(self) -> tuple[Path, Path]:
        return (self.train_csv, self.test_csv)

    def generated_paths(self) -> tuple[Path, ...]:
        return (
            self.fixed_train_csv,
            self.processed_dir,
            self.checkpoint_dir,
            self.report_dir,
            self.submission_dir,
            self.action_checkpoint_dir,
            self.point_vote_checkpoint_dir,
            self.class3_gate_checkpoint_dir,
            self.action_pointback_checkpoint_dir,
            self.action_hidden_dir,
            self.action_hidden_style_csv,
            self.point_vote_dir,
            self.point_vote_oof_dir,
            self.point_vote_style_csv,
            self.class3_gate_dir,
            self.action_pointback_dir,
            self.action_base_submission_csv,
            self.point_vote_submission_csv,
            self.class3_gate_submission_csv,
            self.action_pointback_probabilities_npz,
            self.final_submission_csv,
        )


def smoke_recipe(trial_epochs: int = 3) -> FinalRecipe:
    root = Path("outputs/action_point_final/smoke3")
    return FinalRecipe(
        processed_dir=root / "data" / "processed" / "action_transductive",
        generated_root=root,
        trial_epochs=trial_epochs,
    )
