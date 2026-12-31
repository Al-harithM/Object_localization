"""CLI entry point for Phase 1 CUB-200-2011 data audit and versioned manifest export."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from localizer.config import load_config
from localizer.data.audit import run_cub_audit


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit CUB-200-2011 images/annotations and export a leak-free manifest."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Path to base YAML config (used for global random seed).",
    )
    parser.add_argument(
        "--cub-dir",
        type=Path,
        required=True,
        help="Path to extracted CUB_200_2011 root directory containing images.txt.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where dataset_manifest.csv and audit_report.json will be saved.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.17,
        help="Fraction of official training set carved into validation (default: 0.17).",
    )
    parser.add_argument(
        "--hamming-threshold",
        type=int,
        default=4,
        help="Perceptual hash Hamming distance threshold for near-duplicate clustering.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    result = run_cub_audit(
        cub_dir=args.cub_dir,
        output_dir=args.output_dir,
        val_fraction=args.val_fraction,
        seed=cfg.experiment.seed,
        hamming_threshold=args.hamming_threshold,
    )

    rep = result.report
    print("=== CUB-200-2011 Data Audit Complete ===")
    print(f"Valid rows: {rep['valid_manifest_rows']} / {rep['total_metadata_rows']}")
    print(f"Split counts: {rep['split_counts']}")
    print(
        f"Dropped corrupt: {rep['dropped_corrupt_count']} | "
        f"Dropped degenerate boxes: {rep['dropped_degenerate_box_count']}"
    )
    print(
        f"Non-RGB modes: {rep['non_rgb_modes']} | "
        f"EXIF rotated: {rep['exif_rotated_count']} | "
        f"Clamped boxes: {rep['clamped_box_count']}"
    )
    print(
        f"Duplicate clusters: {rep['duplicate_cluster_count']} | "
        f"Train-val leaks: {rep['train_val_cluster_leak_count']} | "
        f"Train-test dup clusters: {len(rep['train_test_duplicate_clusters'])}"
    )
    print(f"Manifest saved: {result.manifest_path}")
    print(f"Report saved:   {result.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
