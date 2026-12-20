# ============================================================
# PARTIE 1 — IMPORTS ET CONFIGURATION
# ============================================================

import sys
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DATASET_DIR = BASE_DIR / "samples" / "synthetic"
OUTPUT_DIR = BASE_DIR / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

import cv2
import pandas as pd
from jiwer import wer, cer

from ocr.engine import reader_ar
from ocr.layout import reorder_lines


# ============================================================
# PARTIE 2 — FONCTIONS DE PRÉTRAITEMENT
# ============================================================

def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())

def upscale(image):
    return cv2.resize(
        image, None,
        fx=2, fy=2,
        interpolation=cv2.INTER_CUBIC
    )

def improve_contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe.apply(gray)


# ============================================================
# PARTIE 3 — RECONNAISSANCE OCR
# ============================================================

def recognize(image):
    results = reader_ar.readtext(image)

    lines = []
    for bbox, text, confidence in results:
        lines.append({
            "text": text,
            "bbox": bbox,
            "confidence": float(confidence)
        })

    ordered_lines = reorder_lines(lines, direction="rtl")
    full_text = "\n".join(line["text"] for line in ordered_lines)

    confidence = (
        sum(line["confidence"] for line in lines) / len(lines)
        if lines else 0.0
    )

    return full_text, confidence


# ============================================================
# PARTIE 4 — COMPARAISON DES VERSIONS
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

    gray_clahe = improve_contrast(image)

    variants = {
        "original": image,
        "upscale_x2": upscale(image),
        "clahe": gray_clahe,
        "upscale_x2_clahe": cv2.resize(
            gray_clahe,
            None,
            fx=2, fy=2,
            interpolation=cv2.INTER_CUBIC
        )
    }

    print(f"\n========== {image_path.stem} ==========")

    for variant_name, variant_image in variants.items():

        prediction, confidence = recognize(variant_image)
        prediction = normalize_text(prediction)

        score_wer = wer(reference, prediction)
        score_cer = cer(reference, prediction)

        results.append({
            "document": image_path.stem,
            "variant": variant_name,
            "WER": score_wer,
            "CER": score_cer,
            "confidence": confidence
        })

        print(
            f"{variant_name:20} "
            f"WER={score_wer:.4f} | "
            f"CER={score_cer:.4f} | "
            f"Confiance={confidence:.2%}"
        )


# ============================================================
# PARTIE 5 — BILAN GLOBAL
# ============================================================

if results:
    df = pd.DataFrame(results)

    print("\n========== MOYENNES GLOBALES ==========")

    summary = df.groupby("variant")[
        ["WER", "CER", "confidence"]
    ].mean().sort_values("CER")

    print(summary.to_string())

    output_path = OUTPUT_DIR / "arabic_preprocessing_comparison.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nRésultats sauvegardés : {output_path}")

else:
    print("Aucun document arabe évalué.")
