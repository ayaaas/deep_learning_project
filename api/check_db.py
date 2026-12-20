"""Test rapide de db.py : enregistre une facture d'exemple, la corrige, puis exporte en CSV.

Lancer depuis la racine du projet :  python -m api.check_db
"""

import json                                  # → lire le fichier OCR d'exemple

from api import db
from extraction import extract_fields

ocr = json.load(open("samples/synthetic/invoice_fr_01_ocr.json", encoding="utf-8"))   # → OCR d'une facture d'exemple
extraction = extract_fields(ocr, use_model=False)                                     # → extraction par regex seulement
doc_id = db.save_document("invoice_fr_01.png", {"ocr": ocr, "extraction": extraction})
print("1. Document enregistré, id =", doc_id)
print("2. Liste :", db.list_documents()[0])
db.update_fields(doc_id, {"total": 100.0})
print("3. Après correction, total =", db.get_document(doc_id)["total"])
print("4. Export CSV :\n" + db.export_csv())