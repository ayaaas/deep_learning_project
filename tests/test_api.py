"""Tests automatiques de l'API (partie D).

Lancer depuis la racine du projet :  python -m pytest -v
La base Docker doit tourner (docker compose up -d). EasyOCR n'est pas utilisé :
un OCR factice renvoie l'OCR d'exemple de invoice_fr_01, donc les tests sont rapides.
"""

import json                                  # → lire l'OCR d'exemple

import numpy as np                           # → fabriquer des valeurs numpy pour to_jsonable
import pytest
from fastapi.testclient import TestClient    # → appelle l'API sans lancer uvicorn

from api import db, pipeline
from api.main import app

INVOICE = "samples/synthetic/invoice_fr_01.png"
with open("samples/synthetic/invoice_fr_01_ocr.json", encoding="utf-8") as f:
    SAMPLE_OCR = json.load(f)


@pytest.fixture(scope="module")
def client():
    """Client de test avec un OCR factice ; ignore les tests si la base n'est pas lancée."""
    try:
        db.list_documents()
    except Exception:
        pytest.skip("Base PostgreSQL non disponible : lancer docker compose up -d")
    pipeline._ocr_pipeline = lambda image, language="fr": SAMPLE_OCR     # → remplace EasyOCR pendant les tests
    return TestClient(app)


@pytest.fixture(scope="module")
def document(client):
    """Envoie la facture d'exemple une fois et renvoie la réponse de l'API."""
    with open(INVOICE, "rb") as f:
        response = client.post("/documents", files={"file": ("invoice_fr_01.png", f, "image/png")})
    assert response.status_code == 200
    return response.json()


# ---------- pipeline.py ----------

def test_to_jsonable_converts_numpy_types():
    value = {"bbox": [[np.int32(3), np.int32(4)]], "conf": np.float32(0.5), "arr": np.array([1, 2])}
    assert pipeline.to_jsonable(value) == {"bbox": [[3, 4]], "conf": 0.5, "arr": [1, 2]}
    json.dumps(pipeline.to_jsonable(value))                       # → ne doit pas planter


def test_decode_image_rejects_non_image():
    with pytest.raises(ValueError):
        pipeline.decode_image(b"ceci n'est pas une image")


# ---------- API ----------

def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_extracts_the_four_fields(document):
    fields = document["extraction"]["fields"]
    assert document["id"] is not None
    assert fields["vendor_name"]["value"] == "Bureau Plus Maroc SARL"
    assert fields["date"]["value"] == "2025-05-24"
    assert fields["invoice_number"]["value"] == "FA23434"
    assert fields["total"]["value"] == 5889.82
    assert set(document["images"]) == {"original", "edges", "contour", "warped", "enhanced"}


def test_upload_rejects_non_image(client):
    response = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_document_is_in_history(client, document):
    ids = [d["id"] for d in client.get("/documents").json()]
    assert document["id"] in ids


def test_correction_is_saved(client, document):
    response = client.put(f"/documents/{document['id']}", json={"total": 100.5, "date": "2025-06-01"})
    assert response.status_code == 200
    saved = client.get(f"/documents/{document['id']}").json()
    assert float(saved["total"]) == 100.5
    assert saved["doc_date"] == "2025-06-01"
    assert saved["corrected"] is True


def test_invalid_date_is_refused(client, document):
    response = client.put(f"/documents/{document['id']}", json={"date": "pas une date"})
    assert response.status_code == 422


def test_unknown_document_returns_404(client):
    assert client.get("/documents/999999999").status_code == 404
    assert client.put("/documents/999999999", json={"total": 1}).status_code == 404


def test_csv_export(client, document):
    response = client.get("/export/csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    text = response.content.decode("utf-8-sig")                 # → le BOM est là pour Excel
    assert text.startswith("id,filename")
    assert "invoice_fr_01.png" in text
