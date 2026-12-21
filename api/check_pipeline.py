"""Test de pipeline.py sans EasyOCR (OCR factice).
Lancer depuis la racine du projet :  python -m api.check_pipeline
"""

import json

from api import db
from api.pipeline import process

with open("samples/synthetic/invoice_fr_01_ocr.json", encoding="utf-8") as f:
    SAMPLE_OCR = json.load(f)


def fake_ocr(image, language="fr"):
    """Remplace EasyOCR pendant le test : renvoie toujours l'OCR de invoice_fr_01."""
    return SAMPLE_OCR


with open("samples/synthetic/invoice_fr_01.png", "rb") as f:
    result = process(f.read(), "invoice_fr_01.png", run_ocr=fake_ocr)

print("1. Coins de la page :", result["corners"])
print("2. Durées (s) :", result["timings"])
print("3. Images renvoyées :", list(result["images"]))
print("4. Champs extraits :")
for name, field in result["extraction"]["fields"].items():
    print(f"   {name:15} {field['value']}  ({field['source']}, {field['confidence']})")
print("5. Enregistré en base, id =", db.save_document(result["filename"], result))
