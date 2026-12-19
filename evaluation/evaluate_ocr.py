# ============================================================
# PARTIE 1 — IMPORTS
# ============================================================

import json
import sys
from pathlib import Path

# Ajouter la racine du projet au chemin Python
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import cv2
import pandas as pd
from jiwer import wer, cer

from ocr.engine import run_ocr


# ============================================================
# PARTIE 2 — CONFIGURATION
# ============================================================

DATASET_DIR = BASE_DIR / "samples" / "synthetic"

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

    # Choisir le lecteur OCR
    language = "ar" if document_name.startswith("arabic") else "fr"

    # OCR
    prediction = run_ocr(image, language=language)

    # Texte de référence
    with open(json_path, "r", encoding="utf-8") as file:
        reference = json.load(file)["full_text"]

    # Calcul des métriques
    document_wer = wer(reference, prediction["full_text"])
    document_cer = cer(reference, prediction["full_text"])

    results.append({
        "document": document_name,
        "WER": document_wer,
        "CER": document_cer,
        "confidence": prediction["mean_confidence"]
    })

    print(
        f"{document_name} | "
        f"WER: {document_wer:.4f} | "
        f"CER: {document_cer:.4f} | "
        f"Confidence: {prediction['mean_confidence']:.4f}"
    )


# ============================================================
# PARTIE 4 — RÉSULTATS GLOBAUX
# ============================================================

if results:

    df = pd.DataFrame(results)

    print("\n========== RÉSULTATS GLOBAUX ==========")

    print(f"Nombre de documents : {len(df)}")
    print(f"WER moyen : {df['WER'].mean():.4f}")
    print(f"CER moyen : {df['CER'].mean():.4f}")
    print(f"Confiance moyenne : {df['confidence'].mean():.4f}")

    # Sauvegarder les résultats
    output_path = BASE_DIR / "evaluation" / "ocr_results.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nRésultats sauvegardés dans : {output_path}")

else:
    print("Aucun document évalué.")