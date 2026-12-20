"""Evaluate document-boundary detection and save preprocessing comparisons.

Run from the repository root after installing OpenCV and NumPy:
    python evaluation/evaluate_preprocessing.py --samples samples/synthetic

The CSV must contain ``file`` and ``corner_1_x,corner_1_y,...,corner_4_x,corner_4_y``.
Coordinates must be in the scanner contract order: top-left, top-right,
bottom-right, bottom-left. The script deliberately reports detection rate
separately from correctness because a detected contour is not necessarily the
page boundary.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing import scan_document  # noqa: E402

ANNOTATION_COLUMNS = [f"{corner}_{axis}" for corner in range(1, 5) for axis in ("x", "y")]


def read_annotations(path: Path | None) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    annotations = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"file", *ANNOTATION_COLUMNS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Annotation CSV is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            annotations[row["file"]] = np.asarray(
                [[float(row[f"{corner}_x"]), float(row[f"{corner}_y"])] for corner in range(1, 5)],
                dtype=np.float32,
            )
    return annotations


def make_comparison(image: np.ndarray, result: dict, cv2_module) -> np.ndarray:
    """Build a labeled 2x2 image grid for the report and quick visual review."""
    debug_edges = result["debug"]["edges"]
    panels = [
        ("Original", image),
        ("Detected edges", cv2_module.cvtColor(debug_edges, cv2_module.COLOR_GRAY2BGR)),
        ("Perspective corrected", result["warped"]),
        ("Enhanced (CLAHE)", result["enhanced"]),
    ]
    target_width = 800
    cell_height = 900
    cells = []
    for title, panel in panels:
        if panel.ndim == 2:
            panel = cv2_module.cvtColor(panel, cv2_module.COLOR_GRAY2BGR)
        height, width = panel.shape[:2]
        scale = min(target_width / width, (cell_height - 36) / height)
        resized = cv2_module.resize(panel, (max(1, int(width * scale)), max(1, int(height * scale))))
        cell = np.full((cell_height, target_width, 3), 255, dtype=np.uint8)
        y = 30 + max(0, (cell_height - 36 - resized.shape[0]) // 2)
        x = max(0, (target_width - resized.shape[1]) // 2)
        cell[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        cv2_module.putText(cell, title, (10, 22), cv2_module.FONT_HERSHEY_SIMPLEX,
                           0.6, (20, 20, 20), 1, cv2_module.LINE_AA)
        cells.append(cell)
    return np.vstack((np.hstack((cells[0], cells[1])), np.hstack((cells[2], cells[3]))))


def evaluate(samples: Path, output: Path, annotations_path: Path | None,
             tolerance: float) -> dict:
    images = sorted(path for path in samples.rglob("*")
                    if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
    if not images:
        raise ValueError(f"No supported images found under {samples}")
    annotations = read_annotations(annotations_path)
    output.mkdir(parents=True, exist_ok=True)

    records = []
    found_count = 0
    annotated_count = 0
    correct_count = 0
    errors = []
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            records.append({"file": str(path.relative_to(samples)), "status": "unreadable",
                            "boundary_found": False, "boundary_correct": "", "mean_corner_error_px": ""})
            continue

        started = time.perf_counter()
        result = scan_document(image)
        elapsed_ms = (time.perf_counter() - started) * 1000
        found = result["corners"] is not None
        found_count += int(found)
        relative_name = str(path.relative_to(samples))
        expected = annotations.get(path.name)
        if expected is None:
            expected = annotations.get(relative_name)
        is_correct = ""
        mean_error = ""
        if expected is not None:
            annotated_count += 1
            if found:
                actual = np.asarray(result["corners"], dtype=np.float32)
                distances = np.linalg.norm(actual - expected, axis=1)
                mean_error = float(distances.mean())
                is_correct = bool(np.all(distances <= tolerance))
            else:
                mean_error = ""
                is_correct = False
            correct_count += int(is_correct)

        relative_output = Path(relative_name).with_suffix(".comparison.png")
        comparison_path = output / relative_output
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        comparison = make_comparison(image, result, cv2)
        if not cv2.imwrite(str(comparison_path), comparison):
            raise OSError(f"Could not write comparison image: {comparison_path}")

        stage_dir = output / Path(relative_name).with_suffix("")
        stage_dir.mkdir(parents=True, exist_ok=True)
        stage_images = {
            "original.png": image,
            "edges.png": result["debug"]["edges"],
            "contour.png": result["debug"]["contour"],
            "warped.png": result["warped"],
            "enhanced_clahe.png": result["enhanced_variants"]["clahe"],
            "enhanced_adaptive_threshold.png": result["enhanced_variants"]["adaptive_threshold"],
        }
        for filename, stage_image in stage_images.items():
            if not cv2.imwrite(str(stage_dir / filename), stage_image):
                raise OSError(f"Could not write stage image: {stage_dir / filename}")

        records.append({
            "file": relative_name,
            "status": "ok",
            "boundary_found": found,
            "boundary_correct": is_correct,
            "mean_corner_error_px": round(mean_error, 2) if isinstance(mean_error, float) else mean_error,
            "processing_ms": round(elapsed_ms, 2),
            "corners": json.dumps(result["corners"]),
            "comparison": str(relative_output),
        })
        errors.append(elapsed_ms)

    results_path = output / "preprocessing_results.csv"
    columns = ["file", "status", "boundary_found", "boundary_correct", "mean_corner_error_px",
               "processing_ms", "corners", "comparison"]
    with results_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    processed_count = sum(record["status"] == "ok" for record in records)
    summary = {
        "samples_dir": str(samples),
        "images_total": len(images),
        "images_processed": processed_count,
        "images_unreadable": len(images) - processed_count,
        "boundary_found_count": found_count,
        "boundary_detection_rate": found_count / processed_count if processed_count else None,
        "annotated_images": annotated_count,
        "boundary_correct_count": correct_count if annotations else None,
        "boundary_correct_rate": correct_count / annotated_count if annotated_count else None,
        "corner_tolerance_px": tolerance if annotations else None,
        "mean_processing_ms": sum(errors) / len(errors) if errors else None,
        "results_csv": str(results_path),
        "comparisons_dir": str(output),
    }
    summary_path = output / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate preprocessing on a shared image sample set.")
    parser.add_argument("--samples", type=Path, default=ROOT / "samples" / "synthetic",
                        help="directory containing document images")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "preprocessing",
                        help="directory for result CSV, summary JSON, and comparison grids")
    parser.add_argument("--annotations", type=Path, default=None,
                        help="optional CSV with manually labeled document corners")
    parser.add_argument("--tolerance", type=float, default=20.0,
                        help="maximum allowed error per corner, in pixels (default: 20)")
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")
    summary = evaluate(args.samples, args.output, args.annotations, args.tolerance)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
