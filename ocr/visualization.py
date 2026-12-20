"""
OCR Visualization
Visualisation des zones de texte détectées par EasyOCR.
"""

import cv2
import numpy as np


def visualize_detections(image, lines, confidence_threshold=0.80):
    """
    Dessine les bounding boxes et les textes détectés.

    Vert  : confiance >= seuil
    Rouge : confiance < seuil
    """

    if image is None:
        raise ValueError("Image invalide.")

    if not isinstance(image, np.ndarray):
        raise TypeError("L'image doit être un tableau NumPy.")

    if not lines:
        return image.copy()

    output = image.copy()

    for index, line in enumerate(lines):

        bbox = np.array(line["bbox"], dtype=np.int32)
        text = line["text"]
        confidence = line["confidence"]

        # Couleur selon la confiance
        color = (
            (0, 180, 0)
            if confidence >= confidence_threshold
            else (0, 0, 255)
        )

        # Dessiner le rectangle autour du texte
        cv2.polylines(
            output,
            [bbox],
            isClosed=True,
            color=color,
            thickness=2
        )

        # Position du texte
        x = int(min(point[0] for point in bbox))
        y = int(min(point[1] for point in bbox))

        label = f"{confidence:.2f}"

        cv2.putText(
            output,
            label,
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA
        )

    return output