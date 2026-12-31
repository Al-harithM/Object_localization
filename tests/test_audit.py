"""Automated unit tests for Stage 2 CUB-200-2011 data audit and manifest builder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from localizer.data.audit import run_cub_audit

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_textured_image(
    size: tuple[int, int],
    box: tuple[int, int, int, int],
    seed: int,
    mode: str = "RGB",
) -> Image.Image:
    """Create a distinct, non-uniform synthetic image so perceptual hashes differ cleanly."""
    rng = np.random.default_rng(seed)
    w, h = size
    if mode == "L":
        arr = rng.integers(140, 210, size=(h, w), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
        ImageDraw.Draw(img).rectangle(box, fill=35)
        return img

    arr = rng.integers(130, 220, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle(box, fill=(int(rng.integers(20, 90)), 60, 40))
    draw.ellipse((box[0] + 2, box[1] + 2, box[2] - 2, box[3] - 2), fill=(210, 120, 40))
    if mode == "RGBA":
        return img.convert("RGBA")
    return img


def _build_mock_cub_dataset(root: Path) -> Path:
    """Build a tiny CUB-200-2011-formatted directory covering all Stage 2 edge cases."""
    cub_dir = root / "CUB_200_2011"
    img_dir = cub_dir / "images"
    (img_dir / "001.Alpha_Bird").mkdir(parents=True)
    (img_dir / "002.Beta_Bird").mkdir(parents=True)

    # (id, rel_path, class_id, is_train, bbox_xywh, kind)
    entries = [
        # Class 1 train samples (including an exact duplicate pair: id 1 and id 2)
        (1, "001.Alpha_Bird/a1.jpg", 1, 1, (10.0, 10.0, 30.0, 25.0), "dup_train_a"),
        (2, "001.Alpha_Bird/a2_dup.jpg", 1, 1, (10.0, 10.0, 30.0, 25.0), "dup_train_a"),
        (3, "001.Alpha_Bird/a3_gray.png", 1, 1, (12.0, 8.0, 28.0, 26.0), "grayscale"),
        (4, "001.Alpha_Bird/a4_clamp.jpg", 1, 1, (-2.0, 5.0, 70.0, 30.0), "clamp_rgb"),
        # Class 1 test sample (small bird + EXIF 90-deg rotation)
        (5, "001.Alpha_Bird/a5_exif.jpg", 1, 0, (18.0, 20.0, 10.0, 12.0), "exif_small"),
        # Class 2 train samples (including an extreme wide aspect ratio + RGBA)
        (6, "002.Beta_Bird/b1_wide.jpg", 2, 1, (20.0, 8.0, 110.0, 32.0), "extreme_wide"),
        (7, "002.Beta_Bird/b2_rgba.png", 2, 1, (12.0, 10.0, 34.0, 26.0), "rgba"),
        (8, "002.Beta_Bird/b3.jpg", 2, 1, (8.0, 12.0, 32.0, 28.0), "rgb_seed8"),
        # Train-to-test duplicate pair (id 9 in train, id 10 in test)
        (9, "002.Beta_Bird/b4_tr_dup.jpg", 2, 1, (14.0, 12.0, 26.0, 24.0), "dup_tr_te"),
        (10, "002.Beta_Bird/b5_te_dup.jpg", 2, 0, (14.0, 12.0, 26.0, 24.0), "dup_tr_te"),
        # Corrupt file & degenerate zero-width box (must be dropped gracefully)
        (11, "001.Alpha_Bird/corrupt.jpg", 1, 1, (5.0, 5.0, 20.0, 20.0), "corrupt"),
        (12, "002.Beta_Bird/bad_box.jpg", 2, 1, (10.0, 10.0, 0.0, 20.0), "degenerate_box"),
    ]

    dup_img_train = _make_textured_image((64, 48), (10, 10, 40, 35), seed=101)
    dup_img_tr_te = _make_textured_image((64, 48), (14, 12, 40, 36), seed=202)

    images_lines: list[str] = []
    label_lines: list[str] = []
    split_lines: list[str] = []
    bbox_lines: list[str] = []

    for img_id, rel_path, cls_id, is_train, (bx, by, bw, bh), kind in entries:
        out_file = img_dir / rel_path
        if kind == "dup_train_a":
            dup_img_train.save(out_file)
        elif kind == "dup_tr_te":
            dup_img_tr_te.save(out_file)
        elif kind == "grayscale":
            _make_textured_image((64, 48), (12, 8, 40, 34), seed=3, mode="L").save(out_file)
        elif kind == "rgba":
            _make_textured_image((64, 48), (12, 10, 46, 36), seed=7, mode="RGBA").save(out_file)
        elif kind == "extreme_wide":
            _make_textured_image((150, 50), (20, 8, 130, 40), seed=6).save(out_file)
        elif kind == "exif_small":
            upright = _make_textured_image((48, 64), (18, 20, 28, 32), seed=5)
            rotated = upright.transpose(Image.Transpose.ROTATE_90)
            exif = Image.Exif()
            exif[274] = 6
            rotated.save(out_file, format="JPEG", exif=exif.tobytes())
        elif kind == "corrupt":
            out_file.write_bytes(b"corrupted-binary-stream")
        else:
            _make_textured_image((64, 48), (8, 10, 40, 36), seed=img_id + 50).save(out_file)

        images_lines.append(f"{img_id} {rel_path}\n")
        label_lines.append(f"{img_id} {cls_id}\n")
        split_lines.append(f"{img_id} {is_train}\n")
        bbox_lines.append(f"{img_id} {bx} {by} {bw} {bh}\n")

    (cub_dir / "classes.txt").write_text("1 001.Alpha_Bird\n2 002.Beta_Bird\n", encoding="utf-8")
    (cub_dir / "images.txt").write_text("".join(images_lines), encoding="utf-8")
    (cub_dir / "image_class_labels.txt").write_text("".join(label_lines), encoding="utf-8")
    (cub_dir / "train_test_split.txt").write_text("".join(split_lines), encoding="utf-8")
    (cub_dir / "bounding_boxes.txt").write_text("".join(bbox_lines), encoding="utf-8")
    return cub_dir


def test_run_cub_audit_handles_defects_slices_and_leakage(tmp_path: Path) -> None:
    cub_dir = _build_mock_cub_dataset(tmp_path)
    out_dir = tmp_path / "manifests"

    result = run_cub_audit(cub_dir, out_dir, val_fraction=0.25, seed=42, hamming_threshold=4)
    df = result.manifest
    rep = result.report

    # 12 raw rows minus 1 corrupt and 1 degenerate box = 10 valid rows
    assert rep["total_metadata_rows"] == 12
    assert rep["valid_manifest_rows"] == 10
    assert rep["dropped_corrupt_ids"] == [11]
    assert rep["dropped_degenerate_box_ids"] == [12]

    # Color modes, EXIF orientation, and box clamping verified
    assert rep["non_rgb_modes"] == {"L": 1, "RGBA": 1}
    assert rep["exif_rotated_count"] == 1
    assert rep["clamped_box_count"] == 1

    clamped_row = df.loc[df["image_id"] == 4].iloc[0]
    assert bool(clamped_row["was_clamped"]) is True
    assert clamped_row["x1"] == 0.0
    assert clamped_row["x2"] == 64.0

    # EXIF image restored to upright 48x64 and tagged as small (<10% area) in vaulted test split
    exif_row = df.loc[df["image_id"] == 5].iloc[0]
    assert (exif_row["width"], exif_row["height"]) == (48, 64)
    assert exif_row["size_slice"] == "small"
    assert exif_row["split"] == "test"

    # Extreme aspect-ratio tagging verified
    wide_row = df.loc[df["image_id"] == 6].iloc[0]
    assert wide_row["aspect_slice"] == "extreme"

    # 0-based indexing verified
    assert set(df["class_idx"].unique()) == {0, 1}
    assert set(df["class_name"].unique()) == {"Alpha_Bird", "Beta_Bird"}

    # Duplicate pair (id 1 & 2) shares cluster and NEVER splits across train and val
    c1 = int(df.loc[df["image_id"] == 1, "dup_cluster_id"].iloc[0])
    c2 = int(df.loc[df["image_id"] == 2, "dup_cluster_id"].iloc[0])
    assert c1 == c2
    s1 = str(df.loc[df["image_id"] == 1, "split"].iloc[0])
    s2 = str(df.loc[df["image_id"] == 2, "split"].iloc[0])
    assert s1 == s2
    assert rep["train_val_cluster_leak_count"] == 0

    # Train-to-test duplicate (id 9 & 10) is flagged while keeping id 10 vaulted in test
    assert len(rep["train_test_duplicate_clusters"]) == 1
    assert df.loc[df["image_id"] == 10, "split"].iloc[0] == "test"

    # All surviving boxes strictly positive and within image bounds
    assert (df["bbox_w"] > 0).all()
    assert (df["bbox_h"] > 0).all()
    assert (df["x1"] >= 0).all() and (df["y1"] >= 0).all()
    assert (df["x2"] <= df["width"]).all() and (df["y2"] <= df["height"]).all()

    # Saved artifacts readable from disk
    assert result.manifest_path is not None and result.manifest_path.is_file()
    assert result.report_path is not None and result.report_path.is_file()
    reloaded = pd.read_csv(result.manifest_path)
    assert len(reloaded) == 10


def test_build_manifest_cli_end_to_end(tmp_path: Path) -> None:
    cub_dir = _build_mock_cub_dataset(tmp_path)
    out_dir = tmp_path / "cli_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_manifest.py"),
            "--config",
            str(REPO_ROOT / "configs" / "base.yaml"),
            "--cub-dir",
            str(cub_dir),
            "--output-dir",
            str(out_dir),
            "--val-fraction",
            "0.25",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "CUB-200-2011 Data Audit Complete" in proc.stdout
    report = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert report["valid_manifest_rows"] == 10
    assert report["train_val_cluster_leak_count"] == 0
