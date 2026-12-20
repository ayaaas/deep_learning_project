import numpy as np

from ocr.engine import run_ocr
from ocr.layout import reorder_lines
from ocr.quality import evaluate_quality
from ocr.visualization import visualize_detections


def process_document(
    image: np.ndarray,
    language: str = "fr"
) -> dict:
    """
    Coordonne les différentes étapes du traitement OCR.

    Étapes :
    1. Reconnaissance du texte.
    2. Réorganisation des lignes.
    3. Évaluation de la qualité.
    4. Visualisation des détections.
    """

    # 1. Reconnaissance OCR
    ocr_result = run_ocr(image, language)

    # 2. Réorganisation des lignes
    direction = "rtl" if language == "ar" else "ltr"

    ordered_lines = reorder_lines(
        ocr_result["lines"],
        direction=direction
    )

    # 3. Évaluation de la qualité
    quality = evaluate_quality(ordered_lines)

    # 4. Visualisation des détections
    visualized_image = visualize_detections(
        image,
        ordered_lines
    )

    # 5. Construction du résultat final
    full_text = "\n".join(
        line["text"] for line in ordered_lines
    )

    return {
        "engine": ocr_result["engine"],
        "lines": ordered_lines,
        "full_text": full_text,
        "mean_confidence": ocr_result["mean_confidence"],
        "quality": quality,
        "visualized_image": visualized_image
    }