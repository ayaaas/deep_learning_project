# ============================================================
# PARTIE 1 — IMPORTS
# ============================================================

import json
import sys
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
# PARTIE 3 — ÉVALUATION DES DOCUMENTS
# ============================================================

for image_path in sorted(DATASET_DIR.glob("*.png")):

    if image_path.name == "test_arabic.png":
        continue

    document_name = image_path.stem
    json_path = DATASET_DIR / f"{document_name}_ocr.json"

    if not json_path.exists():
        print(f"Référence manquante : {document_name}")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Impossible de lire : {image_path.name}")
        continue

    language = "ar" if document_name.startswith("arabic") else "fr"

    # OCR original
    prediction = run_ocr(image, language=language)

    original_text = prediction["full_text"]

    # OCR avec reconstruction spatiale
    direction = "rtl" if language == "ar" else "ltr"

    reordered_lines = reorder_lines(
        prediction["lines"],
        direction=direction
    )

    improved_text = "\n".join(
        line["text"] for line in reordered_lines
    )

    # Référence
    with open(json_path, "r", encoding="utf-8") as file:
        reference = json.load(file)["full_text"]

    # Métriques originales
    original_wer = wer(reference, original_text)
    original_cer = cer(reference, original_text)

    # Métriques après reconstruction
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

    print(f"\n{document_name}")
    print(f"WER original : {original_wer:.4f}")
    print(f"WER layout   : {improved_wer:.4f}")
    print(f"CER original : {original_cer:.4f}")
    print(f"CER layout   : {improved_cer:.4f}")


# ============================================================
# PARTIE 4 — COMPARAISON GLOBALE
# ============================================================

if results:

    df = pd.DataFrame(results)

    print("\n========== COMPARAISON GLOBALE ==========")

    print(f"Documents évalués : {len(df)}")

    print(
        f"WER original : {df['WER_original'].mean():.4f}"
    )

    print(
        f"WER layout   : {df['WER_layout'].mean():.4f}"
    )

    print(
        f"CER original : {df['CER_original'].mean():.4f}"
    )

    print(
        f"CER layout   : {df['CER_layout'].mean():.4f}"
    )

    print(
        f"Confiance moyenne : {df['confidence'].mean():.4f}"
    )

    # Différence positive = amélioration
    wer_gain = (
        df["WER_original"].mean() - df["WER_layout"].mean()
    )

    cer_gain = (
        df["CER_original"].mean() - df["CER_layout"].mean()
    )

    print("\n========== GAINS ==========")
    print(f"Gain WER : {wer_gain:.4f}")
    print(f"Gain CER : {cer_gain:.4f}")

    # Sauvegarde
    output_path = OUTPUT_DIR / "ocr_comparison.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nRésultats sauvegardés : {output_path}")

else:
    print("Aucun document évalué.")