"""Create deterministic perspective-photo samples for Part A boundary testing.

Run from the repository root:
    python evaluation/generate_preprocessing_samples.py

The outputs are simulated phone-photo scenes derived from the existing
synthetic invoices. Their known document corners are written to
samples/preprocessing_phone/annotations.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "samples" / "synthetic"
OUTPUT_DIR = ROOT / "samples" / "preprocessing_phone"
CANVAS_WIDTH = 1100
CANVAS_HEIGHT = 1450

# Destination corners in top-left, top-right, bottom-right, bottom-left order.
# Varied margins, rotation, and perspective make page detection more meaningful
# than running against a flat, borderless white scan.
DESTINATIONS = [
    [[145, 105], [932, 155], [870, 1320], [90, 1255]],
    [[205, 95], [990, 235], [795, 1355], [115, 1120]],
    [[115, 220], [850, 95], [1010, 1230], [245, 1370]],
    [[255, 135], [970, 115], [900, 1325], [155, 1280]],
    [[125, 120], [900, 245], [980, 1330], [190, 1190]],
]


def make_background(index: int) -> np.ndarray:
    """Create a deterministic dark, slightly textured tabletop background."""
    rng = np.random.default_rng(20261220 + index)
    base_colors = [
        (48, 57, 66),
        (54, 48, 42),
        (43, 55, 49),
        (58, 52, 47),
        (45, 50, 62),
    ]
    base = np.empty((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.float32)
    base[:] = base_colors[index]
    # Mild horizontal illumination gradient and low-amplitude sensor/texture noise.
    gradient = np.linspace(1.14, 0.82, CANVAS_WIDTH, dtype=np.float32)[None, :, None]
    noise = rng.normal(0, 3.0, size=base.shape).astype(np.float32)
    background = np.clip(base * gradient + noise, 0, 255).astype(np.uint8)
    # Subtle table-grain lines prevent the background from being perfectly uniform.
    for y in range(0, CANVAS_HEIGHT, 47):
        offset = int(rng.integers(-12, 13))
        cv2.line(background, (0, y + offset), (CANVAS_WIDTH - 1, y + offset),
                 (35, 40, 45), 1, cv2.LINE_AA)
    return background


def make_phone_sample(index: int) -> tuple[str, list[list[int]]]:
    source_path = SOURCE_DIR / f"invoice_fr_{index + 1:02d}.png"
    source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(f"Could not load source invoice: {source_path}")

    source_height, source_width = source.shape[:2]
    source_corners = np.array(
        [[0, 0], [source_width - 1, 0], [source_width - 1, source_height - 1], [0, source_height - 1]],
        dtype=np.float32,
    )
    destination = np.asarray(DESTINATIONS[index], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source_corners, destination)
    background = make_background(index)

    # Build a soft page shadow, then composite the perspective-warped paper.
    page_mask = np.full((source_height, source_width), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(page_mask, transform, (CANVAS_WIDTH, CANVAS_HEIGHT),
                                      flags=cv2.INTER_LINEAR)
    shadow = cv2.warpPerspective(page_mask, transform, (CANVAS_WIDTH, CANVAS_HEIGHT),
                                 flags=cv2.INTER_LINEAR)
    shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=13)
    shadow_region = shadow.astype(np.float32)[:, :, None] / 255.0 * 0.28
    background = np.clip(background.astype(np.float32) * (1.0 - shadow_region), 0, 255).astype(np.uint8)

    warped_page = cv2.warpPerspective(source, transform, (CANVAS_WIDTH, CANVAS_HEIGHT),
                                       flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=(45, 45, 45))
    mask = (warped_mask > 0)[:, :, None]
    scene = np.where(mask, warped_page, background)
    # Simulate a modest phone-camera softness and compression at output resolution.
    scene = cv2.GaussianBlur(scene, (3, 3), 0.45)
    filename = f"phone_invoice_{index + 1:02d}.jpg"
    output_path = OUTPUT_DIR / filename
    if not cv2.imwrite(str(output_path), scene, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Could not write sample image: {output_path}")
    return filename, destination.astype(int).tolist()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(len(DESTINATIONS)):
        filename, corners = make_phone_sample(index)
        row = {"file": filename}
        for corner_index, (x, y) in enumerate(corners, start=1):
            row[f"{corner_index}_x"] = x
            row[f"{corner_index}_y"] = y
        rows.append(row)

    columns = ["file", *(f"{corner}_{axis}" for corner in range(1, 5) for axis in ("x", "y"))]
    annotations_path = OUTPUT_DIR / "annotations.csv"
    with annotations_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {len(rows)} simulated phone-photo samples in {OUTPUT_DIR}")
    print(f"Known document corners: {annotations_path}")


if __name__ == "__main__":
    main()
