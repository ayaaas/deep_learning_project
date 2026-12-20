# ============================================================
# PARTIE 1 — IMPORTS ET CONFIGURATION
# ============================================================

import sys
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import cv2
import pandas as pd
from jiwer import wer, cer

from ocr.engine import run_ocr
from ocr.layout import reorder_lines

DATASET_DIR = BASE_DIR / "samples" / "synthetic"
OUTPUT_DIR = BASE_DIR / "evaluation"


# ============================================================
# PARTIE 2 — NORMALISATION
# ============================================================

def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


# ============================================================
# PARTIE 3 — ÉVALUATION
# ============================================================

results = []

image_files = sorted(DATASET_DIR.glob("*_ar_*.png"))

for image_path in image_files:

    reference_path = image_path.with_suffix(".txt")

    if not reference_path.exists():
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    reference = normalize_text(
        reference_path.read_text(encoding="utf-8")
    )

    for enhance in [False, True]:

        prediction = run_ocr(
            image,
            language="ar",
            enhance=enhance
        )

        ordered_lines = reorder_lines(
            prediction["lines"],
            direction="rtl"
        )

        predicted_text = normalize_text(
            "\n".join(
                line["text"] for line in ordered_lines
            )
        )

        results.append({
            "document": image_path.stem,
            "mode": "enhanced" if enhance else "original",
            "WER": wer(reference, predicted_text),
            "CER": cer(reference, predicted_text),
            "confidence": prediction["mean_confidence"],
            "lines": len(prediction["lines"])
        })

        print(
            f"{image_path.stem} | "
            f"{'Enhanced' if enhance else 'Original'} | "
            f"WER={results[-1]['WER']:.4f} | "
            f"CER={results[-1]['CER']:.4f} | "
            f"Confiance={prediction['mean_confidence']:.2%}"
        )


# ============================================================
# PARTIE 4 — BILAN GLOBAL
# ============================================================

df = pd.DataFrame(results)

print("\n========== COMPARAISON FINALE ==========")

summary = df.groupby("mode")[
    ["WER", "CER", "confidence", "lines"]
].mean()

print(summary.to_string())

output_path = OUTPUT_DIR / "arabic_enhanced_evaluation.csv"

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nRésultats sauvegardés : {output_path}")
