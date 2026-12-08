#!/usr/bin/env python3
"""Deduplicated evaluation of the bundled 65k STRC-Fuse checkpoint.

The test dataset uses chronological sliding windows. Each real frame may occur
in multiple windows, so this evaluator keeps the first prediction for each
frame before saving images and computing metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Metric_All import compute_sequence_mmci_from_frames, compute_sequence_tcpe_from_frames
from basicsr.data import build_dataloader, build_dataset
from basicsr.metrics.fusion_metrics import avg_gradient, entropy, mutual_information, spatial_frequency
from basicsr.models import build_model


DATASETS = ("M3SVD", "VTMOT", "HDO")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
METRICS = ("EN", "SF", "AG", "MI", "MMCI", "TCPE")


def image_names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir()
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def expected_sequences(ir_root: Path, vi_root: Path, num_frames: int) -> dict[str, list[str]]:
    if not ir_root.is_dir() or not vi_root.is_dir():
        raise FileNotFoundError(f"Missing prepared data roots: ir={ir_root}, vi={vi_root}")
    ir_sequences = {path.name for path in ir_root.iterdir() if path.is_dir()}
    vi_sequences = {path.name for path in vi_root.iterdir() if path.is_dir()}
    if ir_sequences != vi_sequences:
        raise ValueError(
            f"IR/VI sequence names differ: only_ir={sorted(ir_sequences - vi_sequences)}, "
            f"only_vi={sorted(vi_sequences - ir_sequences)}")
    expected = {}
    for sequence in sorted(ir_sequences):
        ir_names = image_names(ir_root / sequence)
        vi_names = image_names(vi_root / sequence)
        if len(ir_names) != len(vi_names):
            raise ValueError(f"{sequence}: IR/VI frame counts differ")
        if [Path(name).stem for name in ir_names] != [Path(name).stem for name in vi_names]:
            raise ValueError(f"{sequence}: IR/VI standardized frame names differ")
        if len(ir_names) < num_frames:
            raise ValueError(f"{sequence}: requires at least {num_frames} frames")
        expected[sequence] = ir_names
    if not expected:
        raise ValueError(f"No prepared sequence directories found under {ir_root}")
    return expected


def unwrap_scalar(value):
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"Expected a scalar, got {tuple(value.shape)}")
        return value.item()
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"Expected one collated value, got {value!r}")
        return unwrap_scalar(value[0])
    return value


def window_frame_names(value, expected_count: int) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Unexpected frame_names type: {type(value)!r}")
    names = [str(unwrap_scalar(item)) for item in value]
    if len(names) != expected_count:
        raise ValueError(f"Received {len(names)} names for {expected_count} predictions")
    return names


def write_image(output_dir: Path, sequence: str, frame_name: str, image: np.ndarray) -> None:
    target = output_dir / "fused" / sequence / f"{Path(frame_name).stem}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), np.clip(image * 255.0, 0, 255).astype(np.uint8)):
        raise RuntimeError(f"Failed to write {target}")


def sequence_metrics(frames: Sequence[Mapping[str, np.ndarray]]) -> dict[str, float]:
    temporal_frames = [(frame["vi"], frame["ir"], frame["fused"]) for frame in frames]
    return {
        "EN": float(np.mean([entropy(frame["fused"]) for frame in frames])),
        "SF": float(np.mean([spatial_frequency(frame["fused"]) for frame in frames])),
        "AG": float(np.mean([avg_gradient(frame["fused"]) for frame in frames])),
        "MI": float(np.mean([
            mutual_information(frame["fused"], frame["ir"])
            + mutual_information(frame["fused"], frame["vi"])
            for frame in frames
        ])),
        "MMCI": float(compute_sequence_mmci_from_frames(temporal_frames)["MMCI"]),
        "TCPE": float(compute_sequence_tcpe_from_frames(temporal_frames)["TCPE"]),
    }


def save_reports(output_dir: Path, rows: Sequence[Mapping[str, object]], summary: Mapping[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics_per_sequence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "sequence", "num_frames", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_options(config_path: Path, dataset_root: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        opt = yaml.safe_load(handle)
    if not isinstance(opt, dict):
        raise ValueError(f"Invalid YAML configuration: {config_path}")
    checkpoint = Path(opt.get("path", {}).get("pretrain_network_g") or "")
    if not checkpoint.is_absolute():
        checkpoint = REPO_ROOT / checkpoint
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    test_opt = opt["datasets"]["test"]
    test_opt["dataroot_ir"] = str(dataset_root / "ir")
    test_opt["dataroot_vi"] = str(dataset_root / "vi")
    test_opt["phase"] = "test"
    test_opt["num_worker_per_gpu"] = 0
    opt["path"]["pretrain_network_g"] = str(checkpoint)
    opt["path"]["strict_load_g"] = True
    opt["is_train"] = False
    return opt


def evaluate(opt: dict, dataset: str, output_dir: Path, save_images: bool) -> tuple[list[dict], dict]:
    test_opt = opt["datasets"]["test"]
    num_frames = int(test_opt["num_frame"])
    expected = expected_sequences(Path(test_opt["dataroot_ir"]), Path(test_opt["dataroot_vi"]), num_frames)
    model = build_model(opt)
    test_dataset = build_dataset(test_opt)
    test_loader = build_dataloader(test_dataset, test_opt)
    print(f"[info] {dataset}: {len(expected)} sequences, {len(test_dataset)} windows, "
          f"{num_frames} frames/window")

    collected: dict[str, OrderedDict[str, dict]] = {
        sequence: OrderedDict() for sequence in expected
    }
    model.net_g.eval()
    with torch.no_grad():
        for data in test_loader:
            model.feed_data(data)
            fused, _ = model.net_g(model.ir, model.vi)
            sequence = str(unwrap_scalar(data["seq_name"]))
            if sequence not in collected:
                raise ValueError(f"Unexpected sequence from data loader: {sequence}")
            names = window_frame_names(data["frame_names"], fused.shape[1])
            fused_np = fused[0, :, 0].detach().cpu().numpy()
            ir_np = model.ir[0, :, 0].detach().cpu().numpy()
            vi_np = model.vi[0, :, 0].detach().cpu().numpy()
            for index, name in enumerate(names):
                if name in collected[sequence]:
                    continue
                record = {"fused": fused_np[index], "ir": ir_np[index], "vi": vi_np[index]}
                collected[sequence][name] = record
                if save_images:
                    write_image(output_dir, sequence, name, record["fused"])

    rows = []
    for sequence, names in expected.items():
        actual = collected[sequence]
        missing = [name for name in names if name not in actual]
        unexpected = [name for name in actual if name not in set(names)]
        if missing or unexpected:
            raise RuntimeError(
                f"{sequence}: unique prediction coverage mismatch; "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}")
        metrics = sequence_metrics([actual[name] for name in names])
        row = {"dataset": dataset, "sequence": sequence, "num_frames": len(names), **metrics}
        rows.append(row)
        print(f"[sequence] {dataset}/{sequence}: frames={row['num_frames']} "
              f"EN={row['EN']:.4f} SF={row['SF']:.4f} AG={row['AG']:.4f} "
              f"MI={row['MI']:.4f} MMCI={row['MMCI']:.6f} TCPE={row['TCPE']:.6f}")

    summary = {
        "dataset": dataset,
        "num_sequences": len(rows),
        "aggregation": "unweighted_macro_average_over_sequences",
        "unique_frame_policy": "first_prediction_from_chronological_sliding_windows",
        "checkpoint": opt["path"]["pretrain_network_g"],
        "metrics": {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS},
    }
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate STRC-Fuse with unique-frame metrics.")
    parser.add_argument("-opt", "--opt", type=Path,
                        default=REPO_ROOT / "options/test/test.yml",
                        help="Test YAML configuration.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Prepared-data parent containing <dataset>/{ir,vi}/<sequence>.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs",
                        help="Output parent; files are written to <output-dir>/<dataset>.")
    parser.add_argument("--no-save-images", action="store_true",
                        help="Compute metrics without writing fused PNG files.")
    args = parser.parse_args()

    dataset_root = args.data_root / args.dataset
    if not dataset_root.is_dir() and (args.data_root / "ir").is_dir():
        dataset_root = args.data_root
    output_dir = args.output_dir / args.dataset
    try:
        opt = load_options(args.opt, dataset_root)
        rows, summary = evaluate(opt, args.dataset, output_dir, not args.no_save_images)
        save_reports(output_dir, rows, summary)
    except Exception as error:
        print(f"[error] {error}", file=sys.stderr)
        return 1
    metrics = summary["metrics"]
    print(f"[summary] {args.dataset}: sequences={summary['num_sequences']} "
          f"EN={metrics['EN']:.4f} SF={metrics['SF']:.4f} AG={metrics['AG']:.4f} "
          f"MI={metrics['MI']:.4f} MMCI={metrics['MMCI']:.6f} TCPE={metrics['TCPE']:.6f}")
    print(f"[saved] {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
