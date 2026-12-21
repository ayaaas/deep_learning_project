"""Le pipeline de traitement : image → prétraitement → OCR → extraction.

process() est la seule fonction que l'API appelle. Elle enchaîne les trois
modules de l'équipe :
  1. scan_document()  (preprocessing/, Aya)          → image redressée et nettoyée
  2. process_document() (ocr/, Nadya)               → lignes de texte + image annotée
  3. extract_fields() (extraction/, Fatima Zahra)    → les 4 champs
puis prépare les images de chaque étape pour l'interface.
"""

import base64                                # → images PNG → texte base64 (pour le JSON)
import time                                  # → mesurer la durée de chaque étape

import cv2                                   # → lire l'image envoyée et l'encoder en PNG
import numpy as np                           # → les images sont des tableaux numpy

from extraction import extract_fields        # → module de Fatima Zahra
from preprocessing import scan_document      # → module d'Aya

MAX_PREVIEW_WIDTH = 1000                     # → largeur max des images renvoyées à l'interface (en pixels)

_ocr_pipeline = None                         # → le pipeline OCR de Nadya, chargé seulement au premier appel


def _get_ocr_pipeline():
    """Importe le pipeline OCR (ocr/pipeline.py) au premier appel seulement.

    EasyOCR charge ses modèles au moment de l'import (plusieurs secondes) :
    on évite ainsi de ralentir le démarrage de l'API.
    process_document() lit le texte, remet les lignes dans l'ordre de lecture,
    évalue la qualité et dessine les détections sur l'image.
    """
    global _ocr_pipeline
    if _ocr_pipeline is None:
        from ocr.pipeline import process_document   # → module de Nadya
        _ocr_pipeline = process_document
    return _ocr_pipeline


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Fichier envoyé (octets JPG/PNG) → image OpenCV (BGR). Erreur si ce n'est pas une image."""
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Le fichier n'est pas une image lisible (JPG ou PNG attendu).")
    return image


def to_base64_png(image: np.ndarray) -> str:
    """Image OpenCV → PNG en base64, réduite si elle est trop large (sinon la réponse est énorme)."""
    height, width = image.shape[:2]
    if width > MAX_PREVIEW_WIDTH:
        scale = MAX_PREVIEW_WIDTH / width
        image = cv2.resize(image, (MAX_PREVIEW_WIDTH, int(height * scale)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".png", image)
    return base64.b64encode(buffer).decode("ascii")


def to_jsonable(value):
    """Convertit les types numpy (int32, float32, tableaux) en types Python.

    EasyOCR renvoie des coordonnées en numpy.int32, que ni FastAPI ni
    PostgreSQL (JSONB) ne savent écrire en JSON.
    """
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):        # → np.int32, np.float32, ...
        return value.item()
    return value


def process(image_bytes: bytes, filename: str, run_ocr=None) -> dict:
    """Traite un document de bout en bout.

    image_bytes : le contenu du fichier envoyé par l'utilisateur.
    filename : son nom (gardé pour la base de données).
    run_ocr : pour les tests seulement, une fonction OCR factice à utiliser à la place d'EasyOCR.
    Renvoie {"id", "filename", "corners", "images", "ocr", "extraction", "timings"} ;
    "id" vaut None ici : c'est l'API qui le remplit après l'enregistrement.
    """
    ocr_pipeline = run_ocr or _get_ocr_pipeline()                  # → OCR factice pendant les tests
    timings = {}

    start = time.perf_counter()
    image = decode_image(image_bytes)
    scan = scan_document(image)                                    # → 1. prétraitement
    timings["preprocessing"] = round(time.perf_counter() - start, 3)

    start = time.perf_counter()
    ocr_full = ocr_pipeline(scan["enhanced"], language="fr")       # → 2. OCR sur l'image nettoyée
    timings["ocr"] = round(time.perf_counter() - start, 3)

    ocr_visualized = ocr_full.get("visualized_image")              # → image avec les mots encadrés (pour l'interface)
    ocr = to_jsonable({k: v for k, v in ocr_full.items() if k != "visualized_image"})   # → pas d'image dans le JSON

    start = time.perf_counter()
    extraction = extract_fields(ocr)                               # → 3. extraction des champs
    timings["extraction"] = round(time.perf_counter() - start, 3)

    images = {                                                     # → les images de chaque étape, pour l'interface
        "original": to_base64_png(image),
        "edges": to_base64_png(scan["debug"]["edges"]),
        "contour": to_base64_png(scan["debug"]["contour"]),
        "warped": to_base64_png(scan["warped"]),
        "enhanced": to_base64_png(scan["enhanced"]),
    }
    if ocr_visualized is not None:
        images["ocr_visualized"] = to_base64_png(ocr_visualized)
    return {
        "id": None,
        "filename": filename,
        "corners": to_jsonable(scan["corners"]),
        "images": images,
        "ocr": ocr,
        "extraction": to_jsonable(extraction),
        "timings": timings,
    }
