#!/usr/bin/env python3
"""Standardize paired test data for STRC-Fuse inference.

Input layout:
    <source-root>/<sequence>/{infrared,visible}/<frame>

Output layout (accepted by ``test.py``):
    <output-root>/<dataset>/{ir,vi}/<sequence>/<zero-padded-frame>

Frames are matched by stem and naturally sorted. Symlinks are used by default,
so no source images are changed or duplicated. Pass ``--copy`` when links are
not suitable for the target environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
DATASETS = ("M3SVD", "VTMOT", "HDO")
_NATURAL_RE = re.compile(r"(\d+)")


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower()
            for part in _NATURAL_RE.split(value)]


def image_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: natural_key(path.name),
    )


def index_by_stem(paths: list[Path], modality: str, sequence: str) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in paths:
        if path.stem in indexed:
            raise ValueError(
                f"{sequence}: duplicate {modality} frame stem '{path.stem}' "
                f"({indexed[path.stem].name}, {path.name})")
        indexed[path.stem] = path
    return indexed


def sequences(source_root: Path) -> list[Path]:
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root does not exist: {source_root}")
    result = []
    for path in source_root.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        infrared = path / "infrared"
        visible = path / "visible"
        if infrared.is_dir() or visible.is_dir():
            if not (infrared.is_dir() and visible.is_dir()):
                raise ValueError(f"{path}: both infrared/ and visible/ are required")
            result.append(path)
    if not result:
        raise ValueError(
            f"No sequence directories were found under {source_root}; expected "
            "<sequence>/{infrared,visible}/<frame>.")
    return sorted(result, key=lambda path: natural_key(path.name))


def inspect(source_root: Path, minimum_frames: int) -> list[dict]:
    summary = []
    for sequence_dir in sequences(source_root):
        sequence = sequence_dir.name
        infrared = index_by_stem(image_files(sequence_dir / "infrared"), "infrared", sequence)
        visible = index_by_stem(image_files(sequence_dir / "visible"), "visible", sequence)
        only_ir = sorted(set(infrared) - set(visible), key=natural_key)
        only_vi = sorted(set(visible) - set(infrared), key=natural_key)
        if only_ir or only_vi:
            raise ValueError(
                f"{sequence}: IR/visible frame stems differ; "
                f"only IR={only_ir[:8]}, only visible={only_vi[:8]}")
        names = sorted(infrared, key=natural_key)
        if len(names) < minimum_frames:
            raise ValueError(
                f"{sequence}: {len(names)} paired frames; at least "
                f"{minimum_frames} are required")
        summary.append({
            "sequence": sequence,
            "frames": [(stem, infrared[stem], visible[stem]) for stem in names],
        })
    return summary


def stage(source_root: Path, output_root: Path, dataset: str, minimum_frames: int,
          copy_files: bool, force: bool) -> dict:
    records = inspect(source_root, minimum_frames)
    destination = output_root / dataset
    if destination.exists():
        if not force:
            raise FileExistsError(
                f"{destination} already exists; use --force to replace this generated dataset")
        shutil.rmtree(destination)

    temporary = output_root / f".{dataset}.staging"
    if temporary.exists():
        raise FileExistsError(f"Temporary directory already exists: {temporary}")
    temporary.mkdir(parents=True)

    manifest_rows = []
    try:
        for record in records:
            sequence = record["sequence"]
            out_ir = temporary / "ir" / sequence
            out_vi = temporary / "vi" / sequence
            out_ir.mkdir(parents=True)
            out_vi.mkdir(parents=True)
            for index, (stem, ir_source, vi_source) in enumerate(record["frames"]):
                standardized = f"{index:06d}"
                ir_name = standardized + ir_source.suffix.lower()
                vi_name = standardized + vi_source.suffix.lower()
                ir_target = out_ir / ir_name
                vi_target = out_vi / vi_name
                if copy_files:
                    shutil.copy2(ir_source, ir_target)
                    shutil.copy2(vi_source, vi_target)
                else:
                    os.symlink(ir_source.resolve(), ir_target)
                    os.symlink(vi_source.resolve(), vi_target)
                manifest_rows.append({
                    "sequence": sequence,
                    "index": index,
                    "source_stem": stem,
                    "ir_source": str(ir_source),
                    "vi_source": str(vi_source),
                    "ir_staged": str(Path("ir") / sequence / ir_name),
                    "vi_staged": str(Path("vi") / sequence / vi_name),
                })

        with (temporary / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
            writer.writeheader()
            writer.writerows(manifest_rows)
        report = {
            "dataset": dataset,
            "source_root": str(source_root),
            "staging_root": str(destination),
            "mode": "copy" if copy_files else "symlink",
            "num_sequences": len(records),
            "num_frames": sum(len(record["frames"]) for record in records),
            "sequences": [
                {"sequence": record["sequence"], "num_frames": len(record["frames"])}
                for record in records
            ],
        }
        (temporary / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.rename(destination)
        return report
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage one paired video-fusion test dataset.")
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Directory containing sequence/{infrared,visible}/frame.")
    parser.add_argument("--dataset", choices=DATASETS, required=True,
                        help="Dataset label used under the output root.")
    parser.add_argument("--output-root", type=Path, default=Path("data/test"),
                        help="Destination parent; generated data is written to <output-root>/<dataset>.")
    parser.add_argument("--num-frames", type=int, default=8,
                        help="Minimum paired-frame count per sequence (default: 8).")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of making symlinks.")
    parser.add_argument("--force", action="store_true", help="Replace the generated dataset directory.")
    parser.add_argument("--dry-run", action="store_true", help="Validate only; do not create output.")
    args = parser.parse_args()

    if args.num_frames < 2:
        parser.error("--num-frames must be at least 2")
    try:
        if args.dry_run:
            records = inspect(args.source_root, args.num_frames)
            print(f"[ok] {args.dataset}: {len(records)} sequences, "
                  f"{sum(len(record['frames']) for record in records)} paired frames (dry run)")
        else:
            report = stage(args.source_root, args.output_root, args.dataset, args.num_frames,
                           args.copy, args.force)
            print(f"[ok] {report['dataset']}: {report['num_sequences']} sequences, "
                  f"{report['num_frames']} paired frames -> {report['staging_root']}")
    except Exception as error:
        print(f"[error] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
