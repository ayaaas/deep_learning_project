"""Evaluate the field extraction against the correct answers.

For every document listed in a ground-truth CSV (or in a .jsonl file made by
extraction/training/generate_training_data.py), it reads the document's OCR
output, extracts the fields with three methods and compares each field with
the correct value:
  - regex:          the rules alone (extraction/rules.py);
  - model:          the fine-tuned LayoutLM alone (no currency);
  - model + regex:  the combination used by the application (extract_fields()).
It prints the accuracy of each method per field, lists the mistakes of the
combination, and saves every comparison to a CSV file. Without a trained model
in extraction/model/, only the regex method is evaluated.

Run from the project root:
    python evaluation/evaluate_extraction.py
    python evaluation/evaluate_extraction.py --truth evaluation/ground_truth.csv --samples samples
    python evaluation/evaluate_extraction.py --jsonl extraction/training/synthetic/heldout.jsonl
    python evaluation/evaluate_extraction.py --no-model
"""

import argparse                              # → read the options given on the command line
import csv                                   # → read the ground truth, write the results
import json                                  # → read the OCR files
import re                                    # → to normalise texts before comparing
import sys                                   # → to make the project's modules importable
import unicodedata                           # → to remove accents before comparing names
from pathlib import Path                     # → file paths

ROOT = Path(__file__).resolve().parent.parent  # → the project root (one level above evaluation/)
sys.path.insert(0, str(ROOT))                  # → so "import extraction" works from anywhere
from extraction import extract_fields          # noqa: E402 → the function we evaluate
from extraction.model import load_model         # noqa: E402 → the trained model (None if missing)

FIELDS = ["vendor_name", "date", "invoice_number", "total", "currency"]  # → what we compare


def normalise_text(value) -> str:
    """Lower case, no accents, single spaces, no punctuation: 'Société  Atlas.' → 'societe atlas'."""
    text = unicodedata.normalize("NFKD", str(value or "").lower())  # → split "é" into "e" + accent mark
    text = "".join(c for c in text if not unicodedata.combining(c)) # → drop the accent marks
    text = re.sub(r"[^\w\s]", " ", text)                           # → punctuation becomes a space
    return re.sub(r"\s+", " ", text).strip()                        # → single spaces


def is_correct(field: str, expected: str, predicted) -> bool:
    """Compare one predicted value with the correct one, with each field's own rule."""
    if field == "total":                                            # → amounts: equal to the cent
        try:
            return abs(float(predicted) - float(expected)) < 0.01
        except (TypeError, ValueError):
            return False
    if field == "invoice_number":                                   # → numbers: same characters, case and spaces ignored
        return str(predicted or "").replace(" ", "").upper() == expected.replace(" ", "").upper()
    if field == "currency":                                         # → currencies: an empty cell means "no currency"
        return (predicted or "") == (expected or "")
    if field == "date":                                             # → dates: same YYYY-MM-DD
        return (predicted or "") == expected
    return normalise_text(predicted) == normalise_text(expected)    # → names: same words


def predicted_values(fields: dict) -> dict:
    """Flatten the extracted fields into one value per field."""
    return {
        "vendor_name": fields["vendor_name"]["value"],
        "date": fields["date"]["value"],
        "invoice_number": fields["invoice_number"]["value"],
        "total": fields["total"]["value"],
        "currency": fields["total"].get("currency"),                # → the currency is stored with the total
    }


def run_method(method: str, ocr: dict, model) -> dict:
    """The fields found by one method in one OCR result."""
    if method == "regex":
        return extract_fields(ocr, use_model=False)["fields"]       # → the rules alone
    if method == "model":
        return model.predict_fields(ocr)                            # → the model alone
    return extract_fields(ocr)["fields"]                            # → "model + regex": what the application uses


def predicts(method: str, field: str, model=None) -> bool:
    """Does this method predict this field? (the model alone has no currency)"""
    return method != "model" or field in (model.fields if model else [])


def load_documents(args) -> list[tuple[dict, dict]]:
    """(correct values, OCR output) of every document, from a CSV + OCR files or from a .jsonl file."""
    if args.jsonl:                                                  # → one JSON document per line, OCR and fields inside
        with open(args.jsonl, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        return [({"file": r["id"], **r["fields"]}, r["ocr"]) for r in records]
    truth_path = Path(args.truth)
    samples_dir = Path(args.samples) if args.samples else truth_path.parent   # → OCR files sit next to the CSV by default
    with open(truth_path, encoding="utf-8") as f:
        truth_rows = list(csv.DictReader(f))                        # → one dict per document
    docs = []
    for row in truth_rows:
        with open(samples_dir / f"{row['file']}_ocr.json", encoding="utf-8") as f:
            docs.append((row, json.load(f)))                        # → the OCR output of this document
    return docs


def main():
    parser = argparse.ArgumentParser(description="Evaluate the field extraction against a ground-truth CSV.")
    parser.add_argument("--truth", default="samples/synthetic/ground_truth.csv", help="CSV of correct values")
    parser.add_argument("--samples", default=None, help="folder of the <file>_ocr.json files (default: the CSV's folder)")
    parser.add_argument("--jsonl", default=None, help="read the documents from a .jsonl file instead of a CSV")
    parser.add_argument("--output", default="evaluation/results/extraction_synthetic.csv", help="where to save every comparison")
    parser.add_argument("--no-model", action="store_true", help="evaluate the regex rules only")
    args = parser.parse_args()

    docs = load_documents(args)
    source = args.jsonl or args.truth

    model = None if args.no_model else load_model()                 # → the trained model, if available
    methods = ["regex", "model", "model + regex"] if model else ["regex"]
    if not model and not args.no_model:
        print("No trained model in extraction/model/: evaluating the regex rules only.")

    results = []                                                    # → every comparison
    correct = {m: {f: 0 for f in FIELDS} for m in methods}          # → correct values per method and field
    all_correct = {m: 0 for m in methods}                           # → documents with every field right
    for row, ocr in docs:
        for method in methods:
            predicted = predicted_values(run_method(method, ocr, model))
            document_ok = True
            for field in FIELDS:
                if not predicts(method, field, model):              # → nothing to compare
                    continue
                ok = is_correct(field, row[field], predicted[field])
                correct[method][field] += ok                        # → True counts as 1
                document_ok &= ok
                results.append({"method": method, "file": row["file"], "field": field, "expected": row[field],
                                "predicted": predicted[field], "correct": ok})
            all_correct[method] += document_ok

    total_docs = len(docs)
    print(f"\nExtraction accuracy on {total_docs} documents ({source})\n")
    print(f"{'Field':<16}" + "".join(f"{m:>16}" for m in methods))
    for field in FIELDS:
        cells = [f"{correct[m][field] / total_docs:.0%}" if predicts(m, field, model) else "-" for m in methods]
        print(f"{field:<16}" + "".join(f"{c:>16}" for c in cells))
    cells = [f"{all_correct[m] / total_docs:.0%}" if m != "model" else "-" for m in methods]
    print(f"{'all fields':<16}" + "".join(f"{c:>16}" for c in cells))

    shown = methods[-1]                                             # → the mistakes of the method the application uses
    mistakes = [r for r in results if r["method"] == shown and not r["correct"]]
    if mistakes:
        print(f"\nMistakes ({shown}):" + (f" first 40 of {len(mistakes)}" if len(mistakes) > 40 else ""))
        for r in mistakes[:40]:
            print(f"  {r['file']:<16} {r['field']:<15} expected {r['expected']!r:<28} got {r['predicted']!r}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "file", "field", "expected", "predicted", "correct"])
        writer.writeheader()
        writer.writerows(results)                                   # → every comparison, for the README or a chart
    print(f"\nDetails saved to {output}")


if __name__ == "__main__":
    main()
