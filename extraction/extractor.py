"""Field extraction: turns the OCR output into the four fields.

This is the function the pipeline calls (api/pipeline.py). Its input is the
output of run_ocr() and its output follows the format agreed in the README,
so the rest of the application does not depend on how the fields are found.

For now the fields come from the regex rules (rules.py). The trained model
will be added here later, without changing the input or the output.
"""

from .rules import build_rows, detect_doc_type, extract_with_rules   # → the regex baseline (same folder)


def extract_fields(ocr: dict) -> dict:
    """Find vendor_name, date, invoice_number and total in an OCR result.

    ocr: the dict returned by run_ocr(), with "lines" (text, bbox, confidence)
         and "full_text".
    Returns {"doc_type": ..., "fields": {...}}, every field with
    "value", "confidence" and "source".
    """
    rows = build_rows(ocr or {})                                    # → OCR boxes grouped into rows of text, top to bottom
    fields = extract_with_rules(rows)                               # → regex baseline for the four fields
    return {
        "doc_type": detect_doc_type(rows),                          # → "invoice", "receipt" or "unknown"
        "fields": fields,                                           # → vendor_name, date, invoice_number, total
    }
