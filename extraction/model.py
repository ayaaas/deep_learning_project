"""Field extraction with a fine-tuned LayoutLM model (named entity recognition).

LayoutLM is a transformer that reads each word together with its position on
the page. It was fine-tuned (extraction/training/train_model.ipynb) to label every
word of a receipt or invoice as COMPANY, DATE, ADDRESS, TOTAL, INVOICE_NUMBER
or O (other). This
module loads the trained model, labels the words of an OCR result, and turns
those labels into field values in the agreed format.

If the model folder is missing, or torch/transformers are not installed,
load_model() returns None and extract_fields() simply uses the rules.
"""

import logging                               # → to warn once when the model cannot be loaded
import os                                    # → to read the EXTRACTION_MODEL_DIR environment variable
from pathlib import Path                     # → file paths

from .rules import AMOUNT, TITLE_WORDS, clean_name, dates_in, fix_ocr_digits, parse_amount   # → reuse the rules to read dates, amounts and names

logger = logging.getLogger(__name__)         # → this module's logger

LABELS = ["O", "B-COMPANY", "I-COMPANY", "B-DATE", "I-DATE", "B-ADDRESS", "I-ADDRESS", "B-TOTAL", "I-TOTAL",  # → SROIE's labels, same ids
          "B-INVOICE_NUMBER", "I-INVOICE_NUMBER"]                                                            # → added for our invoices
LABEL2ID = {label: i for i, label in enumerate(LABELS)}   # → "B-DATE" → 3
ID2LABEL = {i: label for i, label in enumerate(LABELS)}   # → 3 → "B-DATE"

MAX_LENGTH = 512                             # → the most tokens LayoutLM reads at once
STRIDE = 128                                 # → overlap between two chunks of a long document
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "model"   # → extraction/model/


# =============================================================================
# 1. From OCR boxes to words and boxes on a 0-1000 scale
# =============================================================================

def normalise_box(box, width: float, height: float) -> list[int]:
    """Scale a box [x0, y0, x1, y1] in pixels to the 0-1000 scale LayoutLM expects."""
    x0, y0, x1, y1 = box
    scaled = [x0 / width * 1000, y0 / height * 1000, x1 / width * 1000, y1 / height * 1000]   # → position as thousandths of the page
    return [int(min(max(v, 0), 1000)) for v in scaled]   # → whole numbers, kept between 0 and 1000


def ocr_to_words(ocr: dict) -> tuple[list[str], list[list[int]]]:
    """Split the OCR boxes into words; each word gets the 0-1000 box of its OCR box."""
    boxes = [l for l in (ocr.get("lines") or []) if l.get("text", "").strip() and l.get("bbox")]   # → boxes with text and position
    if not boxes:
        return [], []
    corners = [p for l in boxes for p in l["bbox"]]                 # → every corner of every box
    width = ocr.get("width") or max(p[0] for p in corners)          # → page width: given, or the right-most point
    height = ocr.get("height") or max(p[1] for p in corners)        # → page height: given, or the lowest point
    width, height = max(width, 1), max(height, 1)                   # → never divide by zero

    words, word_boxes = [], []
    for line in boxes:
        xs = [p[0] for p in line["bbox"]]
        ys = [p[1] for p in line["bbox"]]
        line_words = line["text"].split()                           # → "Total TTC" → "Total", "TTC"
        for word, box in zip(line_words, split_box([min(xs), min(ys), max(xs), max(ys)], line_words)):
            words.append(word)
            word_boxes.append(normalise_box(box, width, height))    # → each word's own box, on the 0-1000 scale
    return words, word_boxes


def split_box(box, words: list[str]) -> list[list[float]]:
    """Share an OCR box between its words, in proportion to their length.

    EasyOCR returns one box per phrase, but the model learned from one box per
    word (SROIE): giving each word its own slice of the phrase box makes the
    model's input closer to what it was trained on.
    """
    x0, y0, x1, y1 = box
    sizes = [len(w) for w in words]                                 # → a word's share grows with its length
    total = sum(sizes) + (len(words) - 1)                           # → plus one character per space between words
    boxes, left = [], x0
    for size in sizes:
        right = left + (x1 - x0) * size / total                     # → this word's width
        boxes.append([left, y0, right, y1])
        left = right + (x1 - x0) / total                            # → skip the space after it
    return boxes


# =============================================================================
# 2. Words → model inputs (used for training and for prediction)
# =============================================================================

def encode(tokenizer, words: list[str], boxes: list[list[int]], word_labels: list[int] = None) -> list[dict]:
    """Turn one document into model inputs, cut into chunks of at most 512 tokens.

    Each word is split into tokens ("TOTAL:" → "total", ":"). Every token gets
    its word's box; only the first token of a word gets the word's label, the
    others get -100 so the loss ignores them. A long receipt is cut into
    overlapping chunks so that nothing at the bottom (often the total) is lost.
    """
    encoding = tokenizer(
        words,
        is_split_into_words=True,                                   # → the input is already a list of words
        truncation=True,
        max_length=MAX_LENGTH,
        stride=STRIDE,                                              # → chunks overlap by 128 tokens
        return_overflowing_tokens=True,                             # → return every chunk, not only the first
        padding="max_length",                                       # → every chunk has exactly 512 tokens
    )
    chunks = []
    for i in range(len(encoding["input_ids"])):                     # → one chunk at a time
        word_ids = encoding.word_ids(batch_index=i)                 # → for each token, the index of its word (None for special tokens)
        token_boxes, token_labels = [], []
        previous = None
        for token_index, word_id in enumerate(word_ids):
            if word_id is None:                                     # → [CLS], [SEP] or padding
                is_sep = encoding["input_ids"][i][token_index] == tokenizer.sep_token_id
                token_boxes.append([1000] * 4 if is_sep else [0] * 4)   # → LayoutLM convention for special tokens
                token_labels.append(-100)                           # → ignored by the loss
            else:
                token_boxes.append(boxes[word_id])                  # → the token takes its word's box
                if word_labels is not None and word_id != previous: # → first token of the word: the word's label
                    token_labels.append(word_labels[word_id])
                else:                                               # → following tokens of the same word: ignored
                    token_labels.append(-100)
            previous = word_id
        chunk = {
            "input_ids": encoding["input_ids"][i],
            "attention_mask": encoding["attention_mask"][i],        # → 1 for real tokens, 0 for padding
            "bbox": token_boxes,
            "word_ids": word_ids,                                   # → kept to map predictions back to words
        }
        if "token_type_ids" in encoding:
            chunk["token_type_ids"] = encoding["token_type_ids"][i]
        if word_labels is not None:
            chunk["labels"] = token_labels
        chunks.append(chunk)
    return chunks


def predict_word_labels(model, tokenizer, words: list[str], boxes: list[list[int]]) -> tuple[list[str], list[float]]:
    """Label every word with the model; return the labels and the model's confidence."""
    import torch                                                    # → imported here so the app runs without torch

    if not words:
        return [], []
    chunks = encode(tokenizer, words, boxes)
    device = next(model.parameters()).device                        # → CPU or GPU, wherever the model is
    keys = [k for k in ("input_ids", "attention_mask", "bbox", "token_type_ids") if k in chunks[0]]
    batch = {k: torch.tensor([c[k] for c in chunks], device=device) for k in keys}   # → all chunks in one batch
    id2label = {int(k): v for k, v in model.config.id2label.items()}   # → label names saved with the model
    model.eval()                                                    # → prediction mode (no dropout)
    with torch.no_grad():                                           # → no gradients needed to predict
        probabilities = model(**batch).logits.softmax(dim=-1).cpu() # → for each token, a probability per label

    labels, scores = ["O"] * len(words), [0.0] * len(words)         # → default: "other", no confidence
    for chunk_index, chunk in enumerate(chunks):
        previous = None
        for token_index, word_id in enumerate(chunk["word_ids"]):
            if word_id is not None and word_id != previous:         # → first token of a word carries its prediction
                score, label_id = probabilities[chunk_index, token_index].max(dim=-1)
                if score.item() > scores[word_id]:                  # → a word seen in two chunks keeps the surer prediction
                    labels[word_id], scores[word_id] = id2label[label_id.item()], score.item()
            previous = word_id
    return labels, scores


# =============================================================================
# 3. Word labels → field values
# =============================================================================

def entity_spans(words: list[str], labels: list[str], scores: list[float] = None) -> list[dict]:
    """Group consecutive words with the same entity: B-TOTAL I-TOTAL → one TOTAL span."""
    scores = scores or [1.0] * len(words)                           # → the correct labels have full confidence
    spans, current = [], None
    for index, (word, label, score) in enumerate(zip(words, labels, scores)):
        if label == "O":                                            # → "other": close the current span
            current = None
            continue
        prefix, kind = label.split("-", 1)                          # → "B-TOTAL" → "B", "TOTAL"
        if prefix == "B" or current is None or current["type"] != kind:   # → start of a new span
            current = {"type": kind, "words": [], "scores": [], "start": index}
            spans.append(current)
        current["words"].append(word)
        current["scores"].append(score)
        current["end"] = index
    for span in spans:
        span["text"] = " ".join(span["words"])
        span["score"] = sum(span["scores"]) / len(span["scores"])   # → average confidence of its words
    return spans


def empty_field() -> dict:
    return {"value": None, "confidence": 0.0, "source": None}


def fields_from_word_labels(words: list[str], labels: list[str], scores: list[float] = None) -> dict:
    """Turn word labels into vendor_name, date, invoice_number and total, in the agreed format."""
    spans = entity_spans(words, labels, scores)
    fields = {"vendor_name": empty_field(), "date": empty_field(), "invoice_number": empty_field(),
              "total": {**empty_field(), "currency": None}}

    companies = [s for s in spans if s["type"] == "COMPANY"]
    if companies:                                                   # → the name can be split over two lines: join the first group
        group = [companies[0]]
        for span in companies[1:]:
            if span["start"] - group[-1]["end"] <= 4:               # → close to the previous piece: same name
                group.append(span)
        score = sum(s["score"] for s in group) / len(group)
        name = clean_name(TITLE_WORDS.sub(" ", " ".join(s["text"] for s in group)))   # → remove a title on the same line ("FACTURE")
        if name:
            fields["vendor_name"] = {"value": name, "confidence": round(score, 2), "source": "model"}

    for span in sorted([s for s in spans if s["type"] == "DATE"], key=lambda s: -s["score"]):   # → surest date first
        found = dates_in(fix_ocr_digits(span["text"]))              # → the rules check it is a real date
        if found:
            fields["date"] = {"value": found[0], "confidence": round(span["score"], 2), "source": "model"}
            break

    for span in sorted([s for s in spans if s["type"] == "TOTAL"], key=lambda s: -s["score"]):  # → surest total first
        amounts = [parse_amount(a) for a in AMOUNT.findall(fix_ocr_digits(span["text"]))]   # → the rules read the amount
        amounts = [a for a in amounts if a is not None]
        if amounts:
            fields["total"] = {"value": round(amounts[-1], 2), "currency": None,
                               "confidence": round(span["score"], 2), "source": "model"}
            break

    for span in sorted([s for s in spans if s["type"] == "INVOICE_NUMBER"], key=lambda s: -s["score"]):   # → surest number first
        value = fix_ocr_digits(span["text"].replace(" ", "")).strip(".:-/_,;")   # → "FA8O697" → "FA80697", no stray punctuation
        if any(c.isdigit() for c in value) and not dates_in(value):   # → a number has digits and is not a date
            fields["invoice_number"] = {"value": value, "confidence": round(span["score"], 2), "source": "model"}
            break
    return fields


# =============================================================================
# 4. Loading the trained model
# =============================================================================

class FieldModel:
    """The trained model and its tokenizer, ready to label OCR results."""

    def __init__(self, model_dir):
        from transformers import AutoModelForTokenClassification, AutoTokenizer   # → imported here: optional dependency
        import torch

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)   # → the tokenizer saved with the model
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir)   # → the fine-tuned weights
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")   # → GPU if there is one
        self.model.eval()

    @property
    def fields(self) -> list[str]:
        """The fields this model predicts (a model trained on SROIE only has no invoice number)."""
        labels = set(self.model.config.id2label.values())
        return ["vendor_name", "date", "total"] + (["invoice_number"] if "B-INVOICE_NUMBER" in labels else [])

    def predict_fields(self, ocr: dict) -> dict:
        """vendor_name, date, invoice_number and total found by the model in an OCR result."""
        words, boxes = ocr_to_words(ocr)
        labels, scores = predict_word_labels(self.model, self.tokenizer, words, boxes)
        return fields_from_word_labels(words, labels, scores)


_LOADED = {}                                 # → models already loaded, so it happens only once


def load_model(model_dir=None):
    """The trained model, or None if it is not available (the rules are then used alone)."""
    model_dir = Path(model_dir or os.environ.get("EXTRACTION_MODEL_DIR") or DEFAULT_MODEL_DIR)
    key = str(model_dir)
    if key not in _LOADED:
        if not (model_dir / "config.json").exists():               # → no trained model in the folder
            logger.warning("No extraction model in %s: using the regex rules only.", model_dir)
            _LOADED[key] = None
        else:
            try:
                _LOADED[key] = FieldModel(model_dir)
            except ImportError:                                     # → torch or transformers not installed
                logger.warning("torch/transformers not installed: using the regex rules only.")
                _LOADED[key] = None
    return _LOADED[key]
