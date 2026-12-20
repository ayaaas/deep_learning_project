"""Accès à la base PostgreSQL (table documents).

Toutes les requêtes SQL du projet sont ici : l'API (main.py) appelle
seulement ces fonctions et ne contient aucun SQL.
"""

import csv                                   # → pour écrire l'export CSV
import io                                    # → fichier en mémoire pour le CSV
import os                                    # → lire DATABASE_URL
from contextlib import contextmanager        # → pour ouvrir et fermer la connexion proprement

import psycopg2                              # → le pilote PostgreSQL pour Python
from psycopg2.extras import Json, RealDictCursor   # → Json : dict → JSONB ; RealDictCursor : lignes en dict
from dotenv import load_dotenv               # → lit le fichier .env

load_dotenv()                                # → charge DATABASE_URL depuis .env
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://docscanner:docscanner@localhost:55432/docscanner")

# Colonnes affichées dans la liste et dans l'export CSV
LIST_COLUMNS = ["id", "filename", "uploaded_at", "doc_type", "vendor_name", "doc_date",
                "invoice_number", "total", "currency", "ocr_confidence", "corrected"]

# Champs que l'utilisateur a le droit de corriger (nom envoyé par l'interface → colonne SQL)
EDITABLE = {"vendor_name": "vendor_name", "date": "doc_date", "invoice_number": "invoice_number",
            "total": "total", "currency": "currency", "doc_type": "doc_type"}


@contextmanager
def get_cursor():
    """Ouvre une connexion, donne un curseur, valide (commit) à la fin et ferme tout."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:   # → chaque ligne revient sous forme de dict
            yield cur
        conn.commit()                                             # → enregistre les changements
    except Exception:
        conn.rollback()                                           # → en cas d'erreur, on annule tout
        raise
    finally:
        conn.close()


def _value(fields: dict, name: str):
    """Valeur d'un champ d'extraction, ou None s'il manque."""
    return (fields.get(name) or {}).get("value")


def save_document(filename: str, result: dict) -> int:
    """Enregistre le résultat du pipeline et renvoie l'id du nouveau document.

    result : la sortie de pipeline.process(), avec "ocr" et "extraction".
    Les images en base64 ne sont pas stockées (trop lourdes).
    """
    extraction = result.get("extraction") or {}
    fields = extraction.get("fields") or {}
    ocr = result.get("ocr") or {}
    raw = {k: v for k, v in result.items() if k != "images"}      # → tout sauf les images
    with get_cursor() as cur:
        cur.execute(
            """INSERT INTO documents (filename, doc_type, vendor_name, doc_date, invoice_number,
                                      total, currency, ocr_text, ocr_confidence, raw_result)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               RETURNING id""",
            (filename, extraction.get("doc_type"), _value(fields, "vendor_name"), _value(fields, "date"),
             _value(fields, "invoice_number"), _value(fields, "total"),
             (fields.get("total") or {}).get("currency"), ocr.get("full_text"),
             ocr.get("mean_confidence"), Json(raw)),
        )
        return cur.fetchone()["id"]


def list_documents() -> list[dict]:
    """Tous les documents, du plus récent au plus ancien (sans le JSON complet)."""
    with get_cursor() as cur:
        cur.execute(f"SELECT {', '.join(LIST_COLUMNS)} FROM documents ORDER BY id DESC")
        return cur.fetchall()


def get_document(doc_id: int) -> dict | None:
    """Un document avec toutes ses colonnes, ou None s'il n'existe pas."""
    with get_cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE id = %s", (doc_id,))
        return cur.fetchone()


def update_fields(doc_id: int, fields: dict) -> dict | None:
    """Enregistre les champs corrigés par l'utilisateur et marque le document comme corrigé.

    fields : par exemple {"vendor_name": "Marjane", "total": 120.5}
    Les noms inconnus sont ignorés. Renvoie le document à jour, ou None s'il n'existe pas.
    """
    updates = {EDITABLE[k]: v for k, v in fields.items() if k in EDITABLE}
    sets = [f"{column} = %s" for column in updates] + ["corrected = TRUE"]   # → noms de colonnes sûrs (liste EDITABLE)
    with get_cursor() as cur:
        cur.execute(f"UPDATE documents SET {', '.join(sets)} WHERE id = %s RETURNING *",
                    (*updates.values(), doc_id))
        return cur.fetchone()


def export_csv() -> str:
    """Tous les documents au format CSV (texte), avec une ligne d'en-tête."""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=LIST_COLUMNS)
    writer.writeheader()
    for row in reversed(list_documents()):                       # → du plus ancien au plus récent
        writer.writerow(row)
    return output.getvalue()
