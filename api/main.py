"""L'API FastAPI : le seul point d'entrée entre l'interface Streamlit et le reste.

Lancer depuis la racine du projet :
    uvicorn api.main:app --reload --port 8000
Documentation interactive : http://localhost:8000/docs
"""

import datetime                              # → type des dates corrigées

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel               # → décrit le format des corrections envoyées

from api import db                           # → toutes les requêtes SQL
from api.pipeline import process             # → prétraitement → OCR → extraction

app = FastAPI(
    title="Intelligent Document Scanner API",
    description="Envoie une facture ou un reçu, récupère les champs extraits, corrige-les et exporte en CSV.",
)


class FieldsUpdate(BaseModel):
    """Champs que l'utilisateur peut corriger. Tous sont facultatifs : on n'envoie que ceux qui changent."""
    vendor_name: str | None = None
    date: datetime.date | None = None          # → format AAAA-MM-JJ
    invoice_number: str | None = None
    total: float | None = None
    currency: str | None = None
    doc_type: str | None = None


@app.get("/health")
def health():
    """Vérifie que l'API tourne (utile pour l'interface et la démo)."""
    return {"status": "ok"}


@app.post("/documents")
def create_document(file: UploadFile = File(...)):
    """Reçoit une image, lance le pipeline, enregistre le résultat et le renvoie avec son id.

    Fonction normale (pas async) : FastAPI la lance dans un thread à part,
    donc un OCR de quelques secondes ne bloque pas les autres requêtes.
    """
    content = file.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Le fichier est vide.")
    try:
        result = process(content, file.filename or "document")
    except ValueError as error:                                    # → pas une image lisible
        raise HTTPException(status_code=400, detail=str(error))
    result["id"] = db.save_document(result["filename"], result)
    return result


@app.get("/documents")
def list_documents():
    """Liste de tous les documents enregistrés (historique)."""
    return db.list_documents()


@app.get("/documents/{doc_id}")
def get_document(doc_id: int):
    """Un document avec tous ses détails (dont le résultat complet du pipeline)."""
    document = db.get_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} introuvable.")
    return document


@app.put("/documents/{doc_id}")
def update_document(doc_id: int, fields: FieldsUpdate):
    """Enregistre les champs corrigés par l'utilisateur."""
    changes = fields.model_dump(exclude_unset=True)                # → seulement les champs envoyés
    document = db.update_fields(doc_id, changes)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} introuvable.")
    return document


@app.get("/export/csv")
def export_csv():
    """Tous les documents dans un fichier CSV à télécharger.

    Encodé en UTF-8 avec BOM pour qu'Excel affiche bien les accents.
    """
    content = db.export_csv().encode("utf-8-sig")
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="documents.csv"'},
    )
