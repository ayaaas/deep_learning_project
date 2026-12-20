"""Petites fonctions pour parler à l'API depuis l'interface Streamlit.

L'interface n'a pas besoin de connaître les URL ni le format HTTP :
elle appelle seulement ces fonctions.

    from ui.api_client import send_document, list_documents, update_document, export_csv
"""

import base64                                # → décoder les images renvoyées par l'API
import os                                    # → lire API_URL

import requests                              # → les requêtes HTTP vers FastAPI
from dotenv import load_dotenv               # → lit le fichier .env

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 300                                # → secondes : le premier OCR peut être long (chargement d'EasyOCR)


class ApiError(Exception):
    """Erreur renvoyée par l'API, avec un message lisible à afficher dans l'interface."""


def _check(response: requests.Response):
    """Renvoie le JSON de la réponse, ou lève ApiError avec le message de l'API."""
    if response.ok:
        return response.json()
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    raise ApiError(f"Erreur {response.status_code} : {detail}")


def api_ok() -> bool:
    """True si l'API répond (à afficher au démarrage de l'interface)."""
    try:
        return requests.get(f"{API_URL}/health", timeout=5).ok
    except requests.RequestException:
        return False


def send_document(file_bytes: bytes, filename: str) -> dict:
    """Envoie une image et renvoie le résultat complet : id, images, ocr, extraction, timings."""
    files = {"file": (filename, file_bytes)}
    return _check(requests.post(f"{API_URL}/documents", files=files, timeout=TIMEOUT))


def list_documents() -> list[dict]:
    """L'historique : tous les documents enregistrés, du plus récent au plus ancien."""
    return _check(requests.get(f"{API_URL}/documents", timeout=30))


def get_document(doc_id: int) -> dict:
    """Un document avec tous ses détails."""
    return _check(requests.get(f"{API_URL}/documents/{doc_id}", timeout=30))


def update_document(doc_id: int, fields: dict) -> dict:
    """Enregistre les champs corrigés, par exemple {"total": 120.5, "date": "2025-05-24"}."""
    return _check(requests.put(f"{API_URL}/documents/{doc_id}", json=fields, timeout=30))


def export_csv() -> bytes:
    """Le fichier CSV de tous les documents, prêt pour st.download_button."""
    response = requests.get(f"{API_URL}/export/csv", timeout=60)
    if not response.ok:
        _check(response)
    return response.content


def image_bytes(base64_png: str) -> bytes:
    """Image renvoyée par l'API (texte base64) → octets PNG, prêts pour st.image."""
    return base64.b64decode(base64_png)
