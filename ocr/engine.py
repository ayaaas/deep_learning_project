# ============================================================
# PARTIE 1 — IMPORTATION DES BIBLIOTHÈQUES
# ============================================================

import easyocr
import numpy as np
import cv2


# ============================================================
# PARTIE 2 — INITIALISATION DES MOTEURS OCR
# ============================================================

# Moteur français et anglais
reader_fr = easyocr.Reader(
    ['en', 'fr'],
    gpu=False
)

# Moteur arabe et anglais
reader_ar = easyocr.Reader(
    ['ar', 'en'],
    gpu=False
)


# ============================================================
# PARTIE 3 — AMÉLIORATION DES IMAGES
# ============================================================

def upscale_image(image: np.ndarray) -> np.ndarray:
    """Agrandit l'image par un facteur de 2."""
    return cv2.resize(
        image,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )


def improve_contrast(image: np.ndarray) -> np.ndarray:
    """Améliore le contraste local avec CLAHE."""

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(gray)


def enhance_image(image: np.ndarray) -> np.ndarray:
    """Combine l'agrandissement et l'amélioration du contraste."""

    image = upscale_image(image)
    image = improve_contrast(image)

    return image


# ============================================================
# PARTIE 4 — FONCTION PRINCIPALE OCR
# ============================================================

def run_ocr(
    image: np.ndarray,
    language: str = "fr",
    enhance: bool = False
) -> dict:
    """
    Effectue l'OCR sur une image.

    Args:
        image: Image au format NumPy.
        language: Langue principale ('fr' ou 'ar').
        enhance: Active le prétraitement expérimental pour l'arabe.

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
        raise ValueError(
            "Langue non supportée. Utilisez 'fr' ou 'ar'."
        )

    # Prétraitement facultatif pour l'arabe
    processed_image = image

    if enhance and language == "ar":
        processed_image = enhance_image(image)

    # Reconnaissance du texte
    results = reader.readtext(processed_image)

    lines = []

    for bbox, text, confidence in results:
        lines.append({
            "text": text,
            "bbox": bbox,
            "confidence": float(confidence)
        })

    # Tri vertical des lignes
    lines.sort(
        key=lambda line: min(
            point[1] for point in line["bbox"]
        )
    )

    # Construction du texte complet
    full_text = "\n".join(
        line["text"] for line in lines
    )

    # Calcul de la confiance moyenne
    mean_confidence = (
        float(np.mean([
            line["confidence"] for line in lines
        ]))
        if lines else 0.0
    )

    return {
        "engine": "easyocr",
        "lines": lines,
        "full_text": full_text,
        "mean_confidence": mean_confidence
    }
