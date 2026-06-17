"""Prepare the local final action/point weights bundle."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
from pathlib import Path
from typing import Protocol, cast

from .config import FinalRecipe


class WeightEntryLike(Protocol):
    source_path: Path
    destination_path: Path

    def to_record(self, *, sha256: str | None = None, file_size: int | None = None) -> dict[str, object]: ...


class WeightManifestModule(Protocol):
    def build_weight_entries(self, recipe: FinalRecipe | None = None, *, source_root: Path | None = None) -> list[WeightEntryLike]: ...


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_weight_entries_for_recipe(recipe: FinalRecipe, source_root: Path) -> list[WeightEntryLike]:
    module = importlib.import_module(f"{__package__}.weights_manifest")
    return cast(WeightManifestModule, cast(object, module)).build_weight_entries(recipe, source_root=source_root)


def materialize_entry(entry: WeightEntryLike, *, mode: str, dry_run: bool) -> dict[str, object]:
    if not entry.source_path.exists():
        raise FileNotFoundError(entry.source_path)
    stat = entry.source_path.stat()
    record = entry.to_record(sha256=sha256_file(entry.source_path), file_size=int(stat.st_size))
    if dry_run:
        return record
    entry.destination_path.parent.mkdir(parents=True, exist_ok=True)
    if entry.destination_path.exists() or entry.destination_path.is_symlink():
        entry.destination_path.unlink()
    if mode == "symlink":
        entry.destination_path.symlink_to(entry.source_path.resolve())
    elif mode == "copy":
        shutil.copy2(entry.source_path, entry.destination_path)
    else:
        raise ValueError(f"unsupported mode: {mode}")
    return record


def prepare_weights_bundle(recipe: FinalRecipe, *, source_root: Path, mode: str = "symlink", dry_run: bool = False) -> dict[str, object]:
    entries = build_weight_entries_for_recipe(recipe, source_root)
    records = [materialize_entry(entry, mode=mode, dry_run=dry_run) for entry in entries]
    manifest: dict[str, object] = {
        "bundle": "final_weights",
        "mode": mode,
        "source_root": str(source_root),
        "generated_root": str(recipe.generated_root),
        "entry_count": len(records),
        "entries": records,
        "notes": [
            "winner weights are intentionally excluded from this action/point-only bundle",
            "serverGetPoint is a neutral 0.5 placeholder seeded from data/test_new.csv rally order",
        ],
    }
    if not dry_run:
        recipe.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (recipe.checkpoint_dir / "final_weights_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--generated-root", type=Path, default=Path("outputs/action_point_final"))
    parser.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    recipe = FinalRecipe(generated_root=cast(Path, args.generated_root))
    print(json.dumps(prepare_weights_bundle(recipe, source_root=cast(Path, args.source_root), mode=cast(str, args.mode), dry_run=cast(bool, args.dry_run)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
