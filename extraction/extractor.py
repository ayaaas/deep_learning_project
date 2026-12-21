"""Field extraction: turns the OCR output into the four fields.

This is the function the pipeline calls (api/pipeline.py). Its input is the
output of run_ocr() and its output follows the format agreed in the README,
so the rest of the application does not depend on how the fields are found.

Two methods are combined:
  - the regex rules (rules.py), precise when a value sits next to a clear label;
  - the fine-tuned LayoutLM model (model.py), which uses the context and the
    position of the words and also works when the wording is unusual.
"""

from .model import load_model                                       # → the trained model (None if not available)
from .rules import build_rows, detect_doc_type, extract_with_rules, find_currency   # → the regex baseline

STRONG_RULE = 0.9    # → rules confidence from which a value found next to an explicit label is trusted over the model


def merge_fields(rule_fields: dict, model_fields: dict = None, currency: str = None) -> dict:
    """Choose, for each field, between the rules and the model.

    - each field: the rules when they found the value next to an explicit label
      (confidence ≥ 0.9); otherwise the answer with the higher confidence, so an
      unsure model does not replace a decent rule;
    - a field the model does not predict (invoice_number with a model trained on
      SROIE only) comes from the rules;
    - the currency always comes from the rules (the model does not predict it).
    """
    if not model_fields:                                            # → no model: the rules alone
        return rule_fields
    merged = {}
    for name in ("vendor_name", "date", "invoice_number", "total"):
        rule = rule_fields[name]
        model = model_fields.get(name) or {"value": None, "confidence": 0.0, "source": None}
        if rule["value"] is not None and rule["confidence"] >= STRONG_RULE:   # → strong rule: keep it
            merged[name] = rule
        elif model["value"] is not None and (rule["value"] is None or model["confidence"] > rule["confidence"]):
            merged[name] = model                                    # → the model is surer than the rules (or they found nothing)
        else:                                                       # → otherwise whatever the rules found (maybe nothing)
            merged[name] = rule
    if merged["total"]["source"] == "model":                        # → the model's total gets the currency from the rules
        merged["total"] = {**merged["total"], "currency": rule_fields["total"].get("currency") or currency}
    return merged


def extract_fields(ocr: dict, use_model: bool = True) -> dict:
    """Find vendor_name, date, invoice_number and total in an OCR result.

    ocr: the dict returned by run_ocr(), with "lines" (text, bbox, confidence)
         and "full_text".
    use_model: False to use the regex rules only (for comparison).
    Returns {"doc_type": ..., "fields": {...}}, every field with
    "value", "confidence" and "source" ("regex" or "model").
    """
    ocr = ocr or {}
    rows = build_rows(ocr)                                          # → OCR boxes grouped into rows of text, top to bottom
    rule_fields = extract_with_rules(rows)                          # → regex baseline for the four fields
    model = load_model() if use_model else None                     # → the trained model, if available
    model_fields = model.predict_fields(ocr) if model else None     # → the model's vendor_name, date, invoice_number and total
    currency = find_currency("\n".join(rows))                       # → currency written anywhere on the document
    return {
        "doc_type": detect_doc_type(rows),                          # → "invoice", "receipt" or "unknown"
        "fields": merge_fields(rule_fields, model_fields, currency),
    }
