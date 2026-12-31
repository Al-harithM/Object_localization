"""Phase 1 CUB-200-2011 data integrity audit, perceptual deduplication, and split builder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
EXIF_ORIENTATION_TAG = 274


@dataclass(frozen=True)
class AuditResult:
    """Outputs produced by a complete CUB-200-2011 manifest audit."""

    manifest: pd.DataFrame
    report: dict[str, Any]
    manifest_path: Path | None = None
    report_path: Path | None = None


def _parse_two_col_table(path: Path) -> dict[int, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CUB metadata file not found: {path}")
    records: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            key_str, value = stripped.split(maxsplit=1)
            records[int(key_str)] = value.strip()
    return records


def _parse_bboxes(path: Path) -> dict[int, tuple[float, float, float, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CUB bounding_boxes.txt not found: {path}")
    boxes: dict[int, tuple[float, float, float, float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            img_id = int(parts[0])
            boxes[img_id] = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
    return boxes


def _clean_class_name(raw_name: str) -> str:
    return raw_name.split(".", 1)[1] if "." in raw_name else raw_name


def _classify_slices(width: int, height: int, box_w: float, box_h: float) -> tuple[float, str, str]:
    area_ratio = float((box_w * box_h) / (width * height))
    aspect = width / height

    if aspect > 1.8 or aspect < (1.0 / 1.8):
        aspect_slice = "extreme"
    elif 0.75 <= aspect <= 1.33:
        aspect_slice = "compact"
    else:
        aspect_slice = "moderate"

    if area_ratio < 0.10:
        size_slice = "small"
    elif area_ratio <= 0.40:
        size_slice = "medium"
    else:
        size_slice = "large"

    return round(area_ratio, 6), aspect_slice, size_slice


def _compute_fg_bg_contrast(
    rgb_image: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Estimate luminance contrast between bird box and immediate surrounding background ring."""
    gray = np.asarray(rgb_image.convert("L"), dtype=np.float32)
    h, w = gray.shape

    ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    ix2, iy2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    fg_patch = gray[iy1:iy2, ix1:ix2]
    fg_mean = float(fg_patch.mean())

    pad_x = max(2, int(round((ix2 - ix1) * 0.25)))
    pad_y = max(2, int(round((iy2 - iy1) * 0.25)))
    ox1, oy1 = max(0, ix1 - pad_x), max(0, iy1 - pad_y)
    ox2, oy2 = min(w, ix2 + pad_x), min(h, iy2 + pad_y)

    ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    ring_mask[(iy1 - oy1) : (iy2 - oy1), (ix1 - ox1) : (ix2 - ox1)] = False
    ring_pixels = gray[oy1:oy2, ox1:ox2][ring_mask]
    if ring_pixels.size == 0:
        return 0.0

    bg_mean = float(ring_pixels.mean())
    return round(abs(fg_mean - bg_mean) / 255.0, 4)


def _cluster_perceptual_hashes(
    hash_bits: list[np.ndarray],
    hamming_threshold: int = 4,
    chunk_size: int = 256,
) -> list[int]:
    """Group exact and near-duplicate images via vectorized byte-XOR Hamming distances."""
    n = len(hash_bits)
    if n == 0:
        return []
    if n == 1:
        return [0]

    packed = np.vstack(hash_bits)  # Shape: (N, 8), dtype uint8
    parent = list(range(n))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        xor = packed[start:end, None, :] ^ packed[None, start:n, :]
        dists = POPCOUNT_LUT[xor].sum(axis=2)
        rows_local, cols_local = np.where(dists <= hamming_threshold)
        for r_loc, c_loc in zip(rows_local.tolist(), cols_local.tolist()):
            g_row = start + r_loc
            g_col = start + c_loc
            if g_col > g_row:
                union(g_row, g_col)

    root_to_cluster: dict[int, int] = {}
    cluster_ids: list[int] = []
    for idx in range(n):
        root = find(idx)
        if root not in root_to_cluster:
            root_to_cluster[root] = len(root_to_cluster)
        cluster_ids.append(root_to_cluster[root])
    return cluster_ids


def _assign_group_stratified_splits(
    df: pd.DataFrame,
    val_fraction: float,
    seed: int,
) -> pd.Series:
    """Keep official test vaulted; carve group-aware stratified val split from official train."""
    if not (0.0 < val_fraction < 0.5):
        raise ValueError(f"val_fraction must be between 0 and 0.5, got {val_fraction}.")

    splits = pd.Series("test", index=df.index, dtype="object")
    train_mask = df["official_is_train"] == 1
    train_df = df.loc[train_mask]

    if train_df.empty:
        return splits

    unique_groups = train_df["dup_cluster_id"].nunique()
    if unique_groups < 2:
        splits.loc[train_df.index] = "train"
        return splits

    desired_folds = max(2, int(round(1.0 / val_fraction)))
    n_splits = min(desired_folds, unique_groups)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_pos, val_pos = next(
        splitter.split(
            X=train_df.index.to_numpy(),
            y=train_df["class_idx"].to_numpy(),
            groups=train_df["dup_cluster_id"].to_numpy(),
        )
    )
    splits.loc[train_df.index[tr_pos]] = "train"
    splits.loc[train_df.index[val_pos]] = "val"

    # Hard anti-leakage assertion between local train and val splits
    train_clusters = set(df.loc[splits == "train", "dup_cluster_id"])
    val_clusters = set(df.loc[splits == "val", "dup_cluster_id"])
    if not train_clusters.isdisjoint(val_clusters):
        raise RuntimeError("Data leakage detected: duplicate clusters overlapped train and val.")

    return splits


def run_cub_audit(
    cub_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    val_fraction: float = 0.17,
    seed: int = 42,
    hamming_threshold: int = 4,
    edge_margin_ratio: float = 0.02,
) -> AuditResult:
    """Reconcile CUB-200-2011 metadata, audit images/boxes, cluster duplicates, and split."""
    root = Path(cub_dir)
    images_root = root / "images"
    if not images_root.is_dir():
        raise FileNotFoundError(f"CUB images directory not found: {images_root}")

    images_map = _parse_two_col_table(root / "images.txt")
    classes_map = {
        k: _clean_class_name(v) for k, v in _parse_two_col_table(root / "classes.txt").items()
    }
    labels_map = {
        k: int(v) for k, v in _parse_two_col_table(root / "image_class_labels.txt").items()
    }
    splits_map = {k: int(v) for k, v in _parse_two_col_table(root / "train_test_split.txt").items()}
    boxes_map = _parse_bboxes(root / "bounding_boxes.txt")

    image_ids = sorted(images_map.keys())
    expected_set = set(image_ids)
    for name, table in (
        ("image_class_labels.txt", labels_map),
        ("train_test_split.txt", splits_map),
        ("bounding_boxes.txt", boxes_map),
    ):
        if set(table.keys()) != expected_set:
            raise ValueError(f"Image ID mismatch between images.txt and {name}.")

    rows: list[dict[str, Any]] = []
    hash_bits: list[np.ndarray] = []
    dropped_corrupt_ids: list[int] = []
    dropped_degenerate_box_ids: list[int] = []
    non_rgb_modes: dict[str, int] = {}
    exif_rotated_ids: list[int] = []
    clamped_box_ids: list[int] = []

    for img_id in image_ids:
        rel_path = images_map[img_id]
        full_path = images_root / rel_path
        cls_id = labels_map[img_id]
        if cls_id not in classes_map:
            raise ValueError(f"Unknown class_id {cls_id} for image_id {img_id}.")

        try:
            with Image.open(full_path) as raw_img:
                raw_img.load()
                color_mode = raw_img.mode
                exif_orientation = int(raw_img.getexif().get(EXIF_ORIENTATION_TAG, 1))
                upright_img = ImageOps.exif_transpose(raw_img)
                rgb_img = upright_img.convert("RGB")
        except (OSError, ValueError):
            dropped_corrupt_ids.append(img_id)
            continue

        if color_mode != "RGB":
            non_rgb_modes[color_mode] = non_rgb_modes.get(color_mode, 0) + 1
        if exif_orientation != 1:
            exif_rotated_ids.append(img_id)

        width, height = rgb_img.size
        raw_x, raw_y, raw_w, raw_h = boxes_map[img_id]
        raw_x1, raw_y1 = raw_x, raw_y
        raw_x2, raw_y2 = raw_x + raw_w, raw_y + raw_h

        x1 = max(0.0, min(raw_x1, float(width)))
        y1 = max(0.0, min(raw_y1, float(height)))
        x2 = max(0.0, min(raw_x2, float(width)))
        y2 = max(0.0, min(raw_y2, float(height)))
        box_w = x2 - x1
        box_h = y2 - y1

        if raw_w <= 0.0 or raw_h <= 0.0 or box_w <= 0.0 or box_h <= 0.0:
            dropped_degenerate_box_ids.append(img_id)
            continue

        was_clamped = (x1 != raw_x1) or (y1 != raw_y1) or (x2 != raw_x2) or (y2 != raw_y2)
        if was_clamped:
            clamped_box_ids.append(img_id)

        area_ratio, aspect_slice, size_slice = _classify_slices(width, height, box_w, box_h)
        cx_norm = round(((x1 + x2) * 0.5) / width, 6)
        cy_norm = round(((y1 + y2) * 0.5) / height, 6)
        touches_edge = (
            (x1 / width) <= edge_margin_ratio
            or (y1 / height) <= edge_margin_ratio
            or ((width - x2) / width) <= edge_margin_ratio
            or ((height - y2) / height) <= edge_margin_ratio
        )
        contrast = _compute_fg_bg_contrast(rgb_img, x1, y1, x2, y2)

        phash_obj = imagehash.phash(rgb_img)
        hash_bits.append(np.packbits(phash_obj.hash.ravel()))

        rows.append(
            {
                "image_id": img_id,
                "rel_path": rel_path,
                "width": width,
                "height": height,
                "class_id": cls_id,
                "class_idx": cls_id - 1,
                "class_name": classes_map[cls_id],
                "bbox_x": round(x1, 4),
                "bbox_y": round(y1, 4),
                "bbox_w": round(box_w, 4),
                "bbox_h": round(box_h, 4),
                "x1": round(x1, 4),
                "y1": round(y1, 4),
                "x2": round(x2, 4),
                "y2": round(y2, 4),
                "area_ratio": area_ratio,
                "aspect_slice": aspect_slice,
                "size_slice": size_slice,
                "color_mode": color_mode,
                "exif_orientation": exif_orientation,
                "was_clamped": was_clamped,
                "box_cx_norm": cx_norm,
                "box_cy_norm": cy_norm,
                "touches_edge": touches_edge,
                "fg_bg_contrast": contrast,
                "phash": str(phash_obj),
                "official_is_train": splits_map[img_id],
            }
        )

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError("No valid images remained after auditing CUB directory.")

    manifest["dup_cluster_id"] = _cluster_perceptual_hashes(
        hash_bits, hamming_threshold=hamming_threshold
    )
    manifest["split"] = _assign_group_stratified_splits(
        manifest, val_fraction=val_fraction, seed=seed
    )

    # Summarize duplicate clusters, cross-class conflicts, and train-test overlaps
    cluster_sizes = manifest.groupby("dup_cluster_id").size()
    dup_clusters = cluster_sizes[cluster_sizes > 1].index.tolist()

    cross_class_clusters: list[int] = []
    train_test_dup_clusters: list[int] = []
    for cid in dup_clusters:
        sub = manifest[manifest["dup_cluster_id"] == cid]
        if sub["class_id"].nunique() > 1:
            cross_class_clusters.append(int(cid))
        split_set = set(sub["split"].unique())
        if "test" in split_set and ({"train", "val"} & split_set):
            train_test_dup_clusters.append(int(cid))

    train_clusters = set(manifest.loc[manifest["split"] == "train", "dup_cluster_id"])
    val_clusters = set(manifest.loc[manifest["split"] == "val", "dup_cluster_id"])
    train_val_leak_count = len(train_clusters & val_clusters)

    manifest = manifest.drop(columns=["official_is_train"])

    class_counts_train = manifest.loc[manifest["split"] == "train", "class_idx"].value_counts()
    report: dict[str, Any] = {
        "total_metadata_rows": len(image_ids),
        "valid_manifest_rows": int(len(manifest)),
        "num_classes": int(manifest["class_id"].nunique()),
        "split_counts": {k: int(v) for k, v in manifest["split"].value_counts().items()},
        "dropped_corrupt_count": len(dropped_corrupt_ids),
        "dropped_corrupt_ids": dropped_corrupt_ids,
        "dropped_degenerate_box_count": len(dropped_degenerate_box_ids),
        "dropped_degenerate_box_ids": dropped_degenerate_box_ids,
        "non_rgb_modes": non_rgb_modes,
        "exif_rotated_count": len(exif_rotated_ids),
        "clamped_box_count": len(clamped_box_ids),
        "hamming_threshold": hamming_threshold,
        "duplicate_cluster_count": len(dup_clusters),
        "cross_class_duplicate_clusters": cross_class_clusters,
        "train_test_duplicate_clusters": train_test_dup_clusters,
        "train_val_cluster_leak_count": train_val_leak_count,
        "size_slice_counts": {k: int(v) for k, v in manifest["size_slice"].value_counts().items()},
        "aspect_slice_counts": {
            k: int(v) for k, v in manifest["aspect_slice"].value_counts().items()
        },
        "touches_edge_rate": round(float(manifest["touches_edge"].mean()), 4),
        "center_bias": {
            "mean_cx": round(float(manifest["box_cx_norm"].mean()), 4),
            "mean_cy": round(float(manifest["box_cy_norm"].mean()), 4),
            "std_cx": round(float(manifest["box_cx_norm"].std(ddof=0)), 4),
            "std_cy": round(float(manifest["box_cy_norm"].std(ddof=0)), 4),
        },
        "train_samples_per_class": {
            "min": int(class_counts_train.min()) if not class_counts_train.empty else 0,
            "max": int(class_counts_train.max()) if not class_counts_train.empty else 0,
            "mean": round(float(class_counts_train.mean()), 2)
            if not class_counts_train.empty
            else 0.0,
        },
    }

    manifest_path: Path | None = None
    report_path: Path | None = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        manifest_path = out_root / "dataset_manifest.csv"
        report_path = out_root / "audit_report.json"
        manifest.to_csv(manifest_path, index=False)
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    return AuditResult(
        manifest=manifest,
        report=report,
        manifest_path=manifest_path,
        report_path=report_path,
    )
