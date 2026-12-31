"""Generate deterministic synthetic test images and mini_manifest.csv inside tests/fixtures/."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw

FIXTURES_DIR = Path(__file__).parent / "fixtures"
IMAGES_DIR = FIXTURES_DIR / "images"


def _draw_bird_box(
    mode: str,
    size: tuple[int, int],
    box_xyxy: tuple[int, int, int, int],
    bg_color: int | tuple[int, ...],
    fg_color: int | tuple[int, ...],
) -> Image.Image:
    img = Image.new(mode, size, bg_color)
    draw = ImageDraw.Draw(img)
    draw.rectangle(box_xyxy, fill=fg_color)
    return img


def _classify_slices(width: int, height: int, box_w: int, box_h: int) -> tuple[float, str, str]:
    area_ratio = round((box_w * box_h) / (width * height), 4)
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
    return area_ratio, aspect_slice, size_slice


def build_all_fixtures() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Each entry: (id, filename, mode, upright_size, box_xyxy, class_id, class_name, split, exif90)
    specs = [
        (
            1,
            "bird_landscape.jpg",
            "RGB",
            (64, 48),
            (12, 10, 44, 38),
            1,
            "Black_footed_Albatross",
            "train",
            False,
        ),
        (
            2,
            "bird_portrait.jpg",
            "RGB",
            (48, 64),
            (10, 12, 38, 52),
            2,
            "Laysan_Albatross",
            "train",
            False,
        ),
        (
            3,
            "bird_grayscale.png",
            "L",
            (64, 48),
            (16, 8, 48, 40),
            1,
            "Black_footed_Albatross",
            "train",
            False,
        ),
        (
            4,
            "bird_rgba.png",
            "RGBA",
            (64, 48),
            (14, 10, 50, 36),
            2,
            "Laysan_Albatross",
            "val",
            False,
        ),
        (
            5,
            "bird_extreme_wide.jpg",
            "RGB",
            (150, 50),
            (20, 10, 130, 40),
            3,
            "Sooty_Albatross",
            "train",
            False,
        ),
        (
            6,
            "bird_extreme_tall.jpg",
            "RGB",
            (50, 150),
            (10, 20, 40, 130),
            3,
            "Sooty_Albatross",
            "val",
            False,
        ),
        # Small bird (<10% frame area) + EXIF Orientation 6 (90-degree CW rotation needed)
        (
            7,
            "bird_exif_rot90.jpg",
            "RGB",
            (48, 64),
            (18, 22, 30, 36),
            1,
            "Black_footed_Albatross",
            "test",
            True,
        ),
    ]

    manifest_rows: list[dict[str, object]] = []

    for img_id, fname, mode, size, box, cls_id, cls_name, split, needs_exif90 in specs:
        if mode == "L":
            bg, fg = 180, 50
        elif mode == "RGBA":
            bg, fg = (190, 210, 220, 255), (160, 70, 50, 255)
        else:
            bg, fg = (180, 205, 220), (150, 75, 45)

        img = _draw_bird_box(mode, size, box, bg, fg)
        out_path = IMAGES_DIR / fname

        if needs_exif90:
            # Rotate 90 CCW before saving and tag EXIF Orientation=6 (90 CW)
            # so exif_transpose() restores exact upright size and box coordinates.
            rotated = img.transpose(Image.Transpose.ROTATE_90)
            exif = Image.Exif()
            exif[274] = 6
            rotated.save(out_path, format="JPEG", exif=exif.tobytes())
        else:
            img.save(out_path)

        x1, y1, x2, y2 = box
        box_w, box_h = x2 - x1, y2 - y1
        area_ratio, aspect_slice, size_slice = _classify_slices(size[0], size[1], box_w, box_h)

        manifest_rows.append(
            {
                "image_id": img_id,
                "rel_path": f"images/{fname}",
                "width": size[0],
                "height": size[1],
                "class_id": cls_id,
                "class_idx": cls_id - 1,
                "class_name": cls_name,
                "bbox_x": float(x1),
                "bbox_y": float(y1),
                "bbox_w": float(box_w),
                "bbox_h": float(box_h),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "area_ratio": area_ratio,
                "aspect_slice": aspect_slice,
                "size_slice": size_slice,
                "split": split,
            }
        )

    # 8th fixture: deliberately corrupted file for malformed-upload & audit tests
    (IMAGES_DIR / "corrupt_image.jpg").write_bytes(b"not-a-valid-jpeg-file")

    manifest_path = FIXTURES_DIR / "mini_manifest.csv"
    fieldnames = list(manifest_rows[0].keys())
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Created 8 fixture images and {manifest_path}")


if __name__ == "__main__":
    build_all_fixtures()
