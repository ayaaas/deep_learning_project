# ==========================================
# PARTIE 1 : IMPORTATION DES BIBLIOTHÈQUES
# ==========================================

import easyocr
import numpy as np


# ==========================================
# PARTIE 2 : INITIALISATION DU MOTEUR OCR
# ==========================================

# Langues supportées : anglais, français et arabe
# Moteur OCR français et anglais
reader_fr = easyocr.Reader(
    ['en', 'fr'],
    gpu=False
)

# Moteur OCR arabe et anglais
reader_ar = easyocr.Reader(
    ['ar', 'en'],
    gpu=False
)


# ==========================================
# PARTIE 3 : FONCTION PRINCIPALE OCR
# ==========================================

# ==========================================
# PARTIE 3 : FONCTION PRINCIPALE OCR
# ==========================================

def run_ocr(image: np.ndarray, language: str = "fr") -> dict:
    """
    Effectue l'OCR sur une image.

    Languages:
        fr : Français et anglais
        ar : Arabe et anglais

    Args:
        image: Image au format NumPy.
        language: Langue principale du document.

    Returns:
        Résultat OCR structuré.
    """

    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("L'image fournie est invalide.")

    # Sélection du moteur OCR
    if language == "fr":
        reader = reader_fr
    elif language == "ar":
        reader = reader_ar
    else:
        raise ValueError("Langue non supportée. Utilisez 'fr' ou 'ar'.")

    # Extraction du texte
    results = reader.readtext(image)

    lines = []

    for bbox, text, confidence in results:
        lines.append({
            "text": text,
            "bbox": bbox,
            "confidence": float(confidence)
        })

    # Trier les lignes de haut en bas
    lines.sort(
        key=lambda line: min(point[1] for point in line["bbox"])
    )

    # Construire le texte complet
    full_text = "\n".join(
        line["text"] for line in lines
    )

    # Calculer la confiance moyenne
    mean_confidence = (
        float(np.mean([line["confidence"] for line in lines]))
        if lines else 0.0
    )

    return {
        "engine": "easyocr",
        "lines": lines,
        "full_text": full_text,
        "mean_confidence": mean_confidence
    }