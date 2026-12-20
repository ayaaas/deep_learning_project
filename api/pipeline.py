"""Le pipeline de traitement : image → prétraitement → OCR → extraction.

process() est la seule fonction que l'API appelle. Elle enchaîne les trois
modules de l'équipe :
  1. scan_document()  (preprocessing/, Aya)          → image redressée et nettoyée
  2. run_ocr()        (ocr/, Nadya)                  → lignes de texte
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

_run_ocr = None                              # → la fonction OCR, chargée seulement au premier appel


def _get_run_ocr():
    """Importe le module OCR au premier appel seulement.

    EasyOCR charge ses modèles au moment de l'import (plusieurs secondes) :
    on évite ainsi de ralentir le démarrage de l'API.
    """
    global _run_ocr
    if _run_ocr is None:
        from ocr.engine import run_ocr       # → module de Nadya
        _run_ocr = run_ocr
    return _run_ocr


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
    run_ocr : pour les tests seulement, une autre fonction OCR à utiliser.
    Renvoie {"id", "filename", "corners", "images", "ocr", "extraction", "timings"} ;
    "id" vaut None ici : c'est l'API qui le remplit après l'enregistrement.
    """
    run_ocr = run_ocr or _get_run_ocr()
    timings = {}

    start = time.perf_counter()
    image = decode_image(image_bytes)
    scan = scan_document(image)                                    # → 1. prétraitement
    timings["preprocessing"] = round(time.perf_counter() - start, 3)

    start = time.perf_counter()
    ocr = to_jsonable(run_ocr(scan["enhanced"]))                   # → 2. OCR sur l'image nettoyée
    timings["ocr"] = round(time.perf_counter() - start, 3)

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
    return {
        "id": None,
        "filename": filename,
        "corners": to_jsonable(scan["corners"]),
        "images": images,
        "ocr": ocr,
        "extraction": to_jsonable(extraction),
        "timings": timings,
    }