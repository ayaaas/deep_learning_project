"""Choose how to combine the model and the regex rules, on the validation documents.

extract_fields() keeps, for each field, either the rules' value or the model's
value. This script compares several ways of choosing on the VALIDATION
documents: the 10% of the generated documents (and, if the datasets library
is installed, the 10% of the SROIE training receipts) that the notebook keeps
aside to pick the best epoch. The model never trains on them, and the test
sets (SROIE test, held-out documents, our samples) are not used, so choosing
the rule here keeps the final evaluation fair.

Candidate rules:
  - strong rule (now): the rules' value when found next to an explicit label
                  (confidence >= 0.9), otherwise the more confident answer;
  - model first:  the model's value, the rules' value only when the model
                  found nothing;
  - higher confidence: the more confident answer;
  - confident model: the model's value when its confidence is >= 0.9,
                  otherwise the strong rule above.
If several rules get the same score, the current rule is kept if it is one of
them; otherwise the first of them in this list, which is also the simplest.

Run from the project root (needs the trained model in extraction/model/):
    python evaluation/compare_combination_rules.py
"""

import json                                  # → read the generated documents
import sys                                   # → to make the project's modules importable
from pathlib import Path                     # → file paths

ROOT = Path(__file__).resolve().parent.parent  # → the project root
sys.path.insert(0, str(ROOT))                  # → so "import extraction" works

from evaluation.evaluate_extraction import is_correct     # noqa: E402 → same comparison rules as the other evaluations
from extraction.model import fields_from_word_labels, load_model, predict_word_labels   # noqa: E402
from extraction.rules import build_rows, extract_with_rules   # noqa: E402 → the regex baseline

FIELDS = ["vendor_name", "date", "invoice_number", "total"]
EMPTY = {"value": None, "confidence": 0.0, "source": None}
STRONG = 0.9                                 # → the threshold of the "strong rule" (the rule the application used before)


def strong_rule(rule, model):
    if rule["value"] is not None and rule["confidence"] >= STRONG:   # → value next to an explicit label: keep it
        return rule
    return higher_confidence(rule, model)


def model_first(rule, model):
    return model if model["value"] is not None else rule              # → the rules only fill what the model missed


def confident_model(rule, model):
    if model["value"] is not None and model["confidence"] >= STRONG:  # → the model is sure: keep it
        return model
    return strong_rule(rule, model)


def higher_confidence(rule, model):
    if model["value"] is not None and (rule["value"] is None or model["confidence"] > rule["confidence"]):
        return model
    return rule


LABEL_NAMES = {}                             # → label id → name, read from the model in main()

RULES = {"strong rule (now)": strong_rule, "model first": model_first,          # → in the order used to break ties
         "higher confidence": higher_confidence, "confident model": confident_model}


def words_to_ocr(words, boxes):
    """Words with 0-1000 boxes in the run_ocr() format (one box per word), for the rules."""
    lines = [{"text": w, "bbox": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], "confidence": 1.0}
             for w, b in zip(words, boxes)]
    return {"lines": lines, "full_text": " ".join(words)}


def validation_documents():
    """(words, boxes, correct values) of every validation document."""
    with open(ROOT / "extraction" / "training" / "synthetic" / "train.jsonl", encoding="utf-8") as f:
        generated = [json.loads(line) for line in f if line.strip()]
    docs = [(d["words"], d["bboxes"], d["fields"]) for d in generated[int(len(generated) * 0.9):]]   # → same split as the notebook
    print(f"{len(docs)} generated validation documents")
    try:                                                         # → SROIE validation receipts, if the datasets library is installed
        from datasets import load_dataset
        sroie = load_dataset("trng1305/sroie_dataset")["train"].train_test_split(test_size=0.1, seed=42)["test"]
        for ex in sroie:
            boxes = [[min(max(v, 0), 1000) for v in box] for box in ex["bboxes"]]   # → coordinates kept between 0 and 1000
            labels = [LABEL_NAMES[t] for t in ex["ner_tags"]]       # → numbers → "B-DATE", ...
            gold = fields_from_word_labels(ex["words"], labels)  # → correct values rebuilt from the labels, as in the notebook
            docs.append((ex["words"], boxes, {f: gold[f]["value"] for f in FIELDS}))
        print(f"{len(sroie)} SROIE validation receipts")
    except Exception as error:                                   # → no datasets library or no internet: generated documents only
        print(f"SROIE validation receipts skipped ({error.__class__.__name__})")
    return docs


def main():
    model = load_model()                                         # → the trained model
    if model is None:
        sys.exit("No trained model in extraction/model/.")
    global LABEL_NAMES
    LABEL_NAMES = {int(k): v for k, v in model.model.config.id2label.items()}   # → label names saved with the model

    correct = {name: {f: 0 for f in FIELDS} for name in ["regex", "model", *RULES]}   # → correct values per method and field
    counted = {f: 0 for f in FIELDS}                             # → documents with a correct value, per field
    for words, boxes, gold in validation_documents():
        rules = extract_with_rules(build_rows(words_to_ocr(words, boxes)))   # → the regex rules
        labels, scores = predict_word_labels(model.model, model.tokenizer, words, boxes)
        found = fields_from_word_labels(words, labels, scores)                # → the model
        for field in FIELDS:
            expected = gold.get(field)
            if expected in (None, ""):                           # → no correct value (SROIE has no invoice numbers)
                continue
            counted[field] += 1
            rule, mod = rules[field], found.get(field) or EMPTY     # → the two answers for this field
            answers = {"regex": rule, "model": mod, **{name: choose(rule, mod) for name, choose in RULES.items()}}
            for name, answer in answers.items():
                correct[name][field] += is_correct(field, str(expected), answer["value"])

    print(f"\nField accuracy on the validation documents\n")
    print(f"{'method':<20}" + "".join(f"{f:>16}" for f in FIELDS) + f"{'mean':>10}")
    means = {}
    for name, per_field in correct.items():
        scores = [per_field[f] / counted[f] for f in FIELDS]
        means[name] = sum(scores) / len(scores)
        print(f"{name:<20}" + "".join(f"{s:>16.1%}" for s in scores) + f"{means[name]:>10.1%}", flush=True)
    best = max(RULES, key=lambda name: round(means[name], 4))   # → max() keeps the first of equal scores: current rule, then the simplest
    tied = [name for name in RULES if round(means[name], 4) == round(means[best], 4)]
    print(f"\nBest combination on the validation documents: {best}" + (f" (tied with: {', '.join(tied[1:])})" if len(tied) > 1 else ""))


if __name__ == "__main__":
    main()
