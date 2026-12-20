import cv2
from pathlib import Path
from ocr.engine import run_ocr
from ocr.quality import evaluate_quality

dataset = Path("samples/synthetic")

print("\n========== OCR QUALITY EVALUATION ==========\n")

for image_path in sorted(dataset.glob("*.png")):

    if image_path.name == "test_arabic.png":
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    result = run_ocr(image, language="fr")
    quality = evaluate_quality(result["lines"])

    print(
        f"{image_path.stem:20} | "
        f"{quality['quality_status']:7} | "
        f"Confidence: {quality['mean_confidence']:.2%} | "
        f"À vérifier: {quality['low_confidence_count']}/{quality['total_lines']}"
    )
