"""End-to-end evaluation of the field extraction on real OCR output.

Unlike evaluate_extraction.py, which reads perfect OCR text, this script runs
the whole application pipeline on document images:
    image → scan_document() → run_ocr() (real EasyOCR) → field extraction
and compares the fields with the correct values, for the three methods
(regex, model, model + regex).

Two sets of documents:
  - synthetic (default):
      scans:  samples/synthetic/*.png (correct values in ground_truth.csv);
      photos: samples/preprocessing_phone/phone_invoice_0N.jpg, tilted photos
              of invoice_fr_0N.png, so their correct values are the same.
  - heldout (--set heldout): samples/heldout/, scans and tilted photos made by
      extraction/training/generate_training_data.py with wordings, layouts and
      vendor names that the model never trained on and the rules were never
      written for.

EasyOCR is slow on a CPU (several seconds per image), so each OCR result is
saved in outputs/pipeline_ocr/ (ignored by git) and reused on the next run.

Run from the project root:
    python evaluation/evaluate_pipeline.py
    python evaluation/evaluate_pipeline.py --limit 3     # quick try on 3 documents per group
    python evaluation/evaluate_pipeline.py --refresh     # run the OCR again
    python evaluation/evaluate_pipeline.py --set heldout
"""

import argparse                              # → command-line options
import csv                                   # → read the correct values, write the results
import json                                  # → save and reload the OCR results
import sys                                   # → to make the project's modules importable
import time                                  # → to measure the total time
from pathlib import Path                     # → file paths

ROOT = Path(__file__).resolve().parent.parent  # → the project root
sys.path.insert(0, str(ROOT))                  # → so "import api", "import extraction" work

from evaluation.evaluate_extraction import FIELDS, is_correct, predicted_values, predicts, run_method  # noqa: E402 → same comparison rules
from extraction.model import load_model        # noqa: E402 → the trained model (None if missing)

TRUTH = ROOT / "samples" / "synthetic" / "ground_truth.csv"     # → correct values of the synthetic documents
HELDOUT = ROOT / "samples" / "heldout"                          # → held-out images and their ground_truth.csv
CACHE = ROOT / "outputs" / "pipeline_ocr"                       # → saved OCR results


def heldout_documents(limit: int = None) -> list[dict]:
    """The held-out images; their ground_truth.csv gives each image's file and group."""
    with open(HELDOUT / "ground_truth.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    docs = []
    for group in ("scans", "photos"):
        found = [{"group": group, "name": r["file"], "image": HELDOUT / r["image"], "truth": r}
                 for r in rows if r["group"] == group]
        docs += found[:limit] if limit else found                # → --limit keeps the first N of each group
    return docs


def documents(limit: int = None) -> list[dict]:
    """Every synthetic image to test, with its group and its correct values."""
    with open(TRUTH, encoding="utf-8") as f:
        truth = {row["file"]: row for row in csv.DictReader(f)}  # → "invoice_fr_01" → its correct values
    docs = []
    scans = [{"group": "scans", "name": name, "image": ROOT / "samples" / "synthetic" / f"{name}.png", "truth": row}
             for name, row in truth.items()]                     # → the clean synthetic documents
    photos = []
    for image in sorted((ROOT / "samples" / "preprocessing_phone").glob("phone_invoice_*.jpg")):
        source = "invoice_fr_" + image.stem.split("_")[-1]       # → phone_invoice_03 is a photo of invoice_fr_03
        if source in truth:
            photos.append({"group": "photos", "name": image.stem, "image": image, "truth": truth[source]})
    for group in (scans, photos):
        docs += group[:limit] if limit else group                # → --limit keeps the first N of each group
    return docs


def ocr_of(doc: dict, refresh: bool) -> tuple[dict, dict]:
    """The OCR result of a document, from the cache or by running the pipeline."""
    cached = CACHE / f"{doc['name']}.json"
    if cached.exists() and not refresh:                          # → already done: reuse it
        saved = json.loads(cached.read_text(encoding="utf-8"))
        return saved["ocr"], saved["timings"]
    from api.pipeline import process                             # → imported here: loads OpenCV and the modules
    result = process(doc["image"].read_bytes(), doc["image"].name)   # → scan_document → run_ocr → extract_fields
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps({"ocr": result["ocr"], "timings": result["timings"]}, ensure_ascii=False),
                      encoding="utf-8")                          # → saved for the next run
    return result["ocr"], result["timings"]


def print_table(title: str, rows: list[dict], methods: list[str]):
    """Accuracy of each method per field, for one group of documents."""
    names = sorted({r["name"] for r in rows})
    print(f"\n{title} ({len(names)} documents)")
    print(f"{'Field':<16}" + "".join(f"{m:>16}" for m in methods))
    for field in FIELDS:
        cells = []
        for m in methods:
            hits = [r["correct"] for r in rows if r["method"] == m and r["field"] == field]
            cells.append(f"{sum(hits) / len(hits):.0%}" if hits else "-")   # → "-" when the method has no such field
        print(f"{field:<16}" + "".join(f"{c:>16}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description="Evaluate the extraction on real OCR output (full pipeline).")
    parser.add_argument("--set", choices=["synthetic", "heldout"], default="synthetic", help="which documents to test")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents of each group")
    parser.add_argument("--refresh", action="store_true", help="run the OCR again instead of reusing saved results")
    parser.add_argument("--no-model", action="store_true", help="evaluate the regex rules only")
    parser.add_argument("--output", default=None, help="where to save every comparison")
    args = parser.parse_args()
    output = args.output or f"evaluation/results/extraction_pipeline_{args.set}.csv"   # → one file per set

    model = None if args.no_model else load_model()             # → the trained model, if available
    methods = ["regex", "model", "model + regex"] if model else ["regex"]
    docs = heldout_documents(args.limit) if args.set == "heldout" else documents(args.limit)
    start = time.perf_counter()

    rows, timings = [], []
    for i, doc in enumerate(docs, start=1):
        print(f"[{i}/{len(docs)}] {doc['image'].name}", flush=True)
        ocr, timing = ocr_of(doc, args.refresh)                  # → real OCR output of the image
        timings.append(timing)
        for method in methods:
            predicted = predicted_values(run_method(method, ocr, model))   # → the fields found by this method
            for field in FIELDS:
                if predicts(method, field, model):
                    rows.append({"method": method, "group": doc["group"], "name": doc["name"], "field": field,
                                 "expected": doc["truth"][field], "predicted": predicted[field],
                                 "correct": is_correct(field, doc["truth"][field], predicted[field])})

    print_table("Scans", [r for r in rows if r["group"] == "scans"], methods)
    print_table("Tilted photos", [r for r in rows if r["group"] == "photos"], methods)
    print_table("All documents", rows, methods)

    shown = methods[-1]                                          # → mistakes of the method the application uses
    mistakes = [r for r in rows if r["method"] == shown and not r["correct"]]
    if mistakes:
        print(f"\nMistakes ({shown}):")
        for r in mistakes:
            print(f"  {r['name']:<18} {r['field']:<15} expected {r['expected']!r:<28} got {r['predicted']!r}")

    fresh = [t for t in timings if t]
    if fresh:
        for step in ("preprocessing", "ocr", "extraction"):     # → average time of each pipeline step
            values = [t[step] for t in fresh if step in t]
            if values:
                print(f"Average {step} time: {sum(values) / len(values):.2f} s")
    print(f"Total run time: {time.perf_counter() - start:.0f} s")

    path = ROOT / output
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "group", "name", "field", "expected", "predicted", "correct"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Details saved to {output}")


if __name__ == "__main__":
    main()
