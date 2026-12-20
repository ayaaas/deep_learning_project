# ============================================================
# PARTIE 1 — IMPORTS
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


# ============================================================
# PARTIE 2 — CONFIGURATION
# ============================================================

DATASET_DIR = BASE_DIR / "samples" / "synthetic"
OUTPUT_DIR = BASE_DIR / "evaluation"

results = []


# ============================================================
# PARTIE 3 — NORMALISATION
# ============================================================

def normalize_text(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


# ============================================================
# PARTIE 4 — ÉVALUATION DES DOCUMENTS ARABES
# ============================================================

image_files = sorted(DATASET_DIR.glob("*_ar_*.png"))

for image_path in image_files:

    document_name = image_path.stem
    reference_path = DATASET_DIR / f"{document_name}.txt"

    if not reference_path.exists():
        print(f"Référence manquante : {document_name}")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Image illisible : {image_path.name}")
        continue

    with open(reference_path, "r", encoding="utf-8") as file:
        reference = normalize_text(file.read())

    # OCR arabe
    prediction = run_ocr(image, language="ar")
    original_text = normalize_text(prediction["full_text"])

    # Réorganisation RTL
    reordered_lines = reorder_lines(
        prediction["lines"],
        direction="rtl"
    )

    improved_text = normalize_text(
        "\n".join(line["text"] for line in reordered_lines)
    )

    # Calcul des métriques
    original_wer = wer(reference, original_text)
    original_cer = cer(reference, original_text)

    improved_wer = wer(reference, improved_text)
    improved_cer = cer(reference, improved_text)

    results.append({
        "document": document_name,
        "WER_original": original_wer,
        "WER_layout": improved_wer,
        "CER_original": original_cer,
        "CER_layout": improved_cer,
        "confidence": prediction["mean_confidence"]
    })

    print(f"\n========== {document_name} ==========")
    print(f"WER original : {original_wer:.4f}")
    print(f"WER layout   : {improved_wer:.4f}")
    print(f"CER original : {original_cer:.4f}")
    print(f"CER layout   : {improved_cer:.4f}")
    print(f"Confiance    : {prediction['mean_confidence']:.2%}")


# ============================================================
# PARTIE 5 — RÉSULTATS GLOBAUX
# ============================================================

if results:

    df = pd.DataFrame(results)

    print("\n========== BILAN GLOBAL ARABE ==========")
    print(f"Documents évalués : {len(df)}")

    print(f"WER original : {df['WER_original'].mean():.4f}")
    print(f"WER layout   : {df['WER_layout'].mean():.4f}")

    print(f"CER original : {df['CER_original'].mean():.4f}")
    print(f"CER layout   : {df['CER_layout'].mean():.4f}")

    print(f"Confiance moyenne : {df['confidence'].mean():.2%}")

    print("\n========== GAINS ==========")

    print(
        f"Gain WER : "
        f"{df['WER_original'].mean() - df['WER_layout'].mean():.4f}"
    )

    print(
        f"Gain CER : "
        f"{df['CER_original'].mean() - df['CER_layout'].mean():.4f}"
    )

    output_path = OUTPUT_DIR / "ocr_comparison_ar.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nRésultats sauvegardés : {output_path}")

else:
    print("Aucun document arabe évalué.")