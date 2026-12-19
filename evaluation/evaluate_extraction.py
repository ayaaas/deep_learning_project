"""Evaluate the field extraction against the correct answers.

For every document listed in a ground-truth CSV, it runs extract_fields() on
the document's OCR file, compares each field with the correct value, and
prints the accuracy per field. Every comparison is saved to a CSV file.

Run from the project root:
    python evaluation/evaluate_extraction.py
    python evaluation/evaluate_extraction.py --truth evaluation/ground_truth.csv --samples samples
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


def predicted_values(result: dict) -> dict:
    """Flatten the extract_fields() output into one value per field."""
    fields = result["fields"]
    return {
        "vendor_name": fields["vendor_name"]["value"],
        "date": fields["date"]["value"],
        "invoice_number": fields["invoice_number"]["value"],
        "total": fields["total"]["value"],
        "currency": fields["total"].get("currency"),                # → the currency is stored with the total
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate extract_fields() against a ground-truth CSV.")
    parser.add_argument("--truth", default="samples/synthetic/ground_truth.csv", help="CSV of correct values")
    parser.add_argument("--samples", default=None, help="folder of the <file>_ocr.json files (default: the CSV's folder)")
    parser.add_argument("--output", default="evaluation/extraction_results.csv", help="where to save every comparison")
    args = parser.parse_args()

    truth_path = Path(args.truth)
    samples_dir = Path(args.samples) if args.samples else truth_path.parent   # → OCR files sit next to the CSV by default
    with open(truth_path, encoding="utf-8") as f:
        truth_rows = list(csv.DictReader(f))                        # → one dict per document

    results, correct = [], {field: 0 for field in FIELDS}           # → every comparison, and the count of correct ones
    all_correct = 0                                                 # → documents with every field right
    for row in truth_rows:
        with open(samples_dir / f"{row['file']}_ocr.json", encoding="utf-8") as f:
            ocr = json.load(f)                                      # → the OCR output of this document
        predicted = predicted_values(extract_fields(ocr))           # → what our extraction found
        document_ok = True
        for field in FIELDS:
            ok = is_correct(field, row[field], predicted[field])
            correct[field] += ok                                    # → True counts as 1
            document_ok &= ok
            results.append({"file": row["file"], "field": field, "expected": row[field],
                            "predicted": predicted[field], "correct": ok})
        all_correct += document_ok

    total_docs = len(truth_rows)
    print(f"\nExtraction accuracy on {total_docs} documents ({truth_path})\n")
    print(f"{'Field':<16}{'Correct':>9}{'Accuracy':>11}")
    for field in FIELDS:
        print(f"{field:<16}{correct[field]:>5}/{total_docs:<3}{correct[field] / total_docs:>10.0%}")
    print(f"{'all fields':<16}{all_correct:>5}/{total_docs:<3}{all_correct / total_docs:>10.0%}")

    mistakes = [r for r in results if not r["correct"]]
    if mistakes:
        print("\nMistakes:")
        for r in mistakes:
            print(f"  {r['file']:<16} {r['field']:<15} expected {r['expected']!r:<28} got {r['predicted']!r}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "field", "expected", "predicted", "correct"])
        writer.writeheader()
        writer.writerows(results)                                   # → every comparison, for the README or a chart
    print(f"\nDetails saved to {output}")


if __name__ == "__main__":
    main()
