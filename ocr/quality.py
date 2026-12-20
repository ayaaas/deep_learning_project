"""
OCR Quality Assessment
Évaluation de la qualité des détections OCR.
"""


def evaluate_quality(lines, confidence_threshold=0.80):
    """
    Analyse les scores de confiance des détections OCR.

    Retourne :
    - mean_confidence
    - low_confidence_count
    - low_confidence_ratio
    - quality_status
    - low_confidence_lines
    """

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("Le seuil doit être compris entre 0 et 1.")

    if not lines:
        return {
            "mean_confidence": 0.0,
            "low_confidence_count": 0,
            "low_confidence_ratio": 0.0,
            "total_lines": 0,
            "quality_status": "POOR",
            "low_confidence_lines": []
        }

    confidences = [
        float(line["confidence"]) for line in lines
    ]

    if any(not 0 <= score <= 1 for score in confidences):
        raise ValueError("Les scores doivent être compris entre 0 et 1.")

    mean_confidence = sum(confidences) / len(confidences)

    low_confidence_lines = [
        line for line in lines
        if float(line["confidence"]) < confidence_threshold
    ]

    low_count = len(low_confidence_lines)
    total = len(lines)
    low_ratio = low_count / total

    # Classification de la qualité
    if mean_confidence >= 0.90 and low_ratio <= 0.10:
        status = "GOOD"
    elif mean_confidence >= 0.75 and low_ratio <= 0.30:
        status = "WARNING"
    else:
        status = "POOR"

    return {
        "mean_confidence": mean_confidence,
        "low_confidence_count": low_count,
        "low_confidence_ratio": low_ratio,
        "total_lines": total,
        "quality_status": status,
        "low_confidence_lines": low_confidence_lines
    }
