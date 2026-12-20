# OCR Module – Optical Character Recognition

## 1. Overview

This module is responsible for detecting and recognizing text in scanned invoices and receipts using **EasyOCR**.

It converts document images into structured text containing:
- Recognized text.
- Bounding box coordinates.
- Confidence scores.
- Reconstructed full text.

The main implementation supports **English and French**, with an experimental extension for Arabic documents.

## 2. Project Structure

```text
ocr/
├── engine.py          # EasyOCR engine and image enhancement
├── layout.py          # Text line grouping and reordering (LTR/RTL)
├── quality.py         # OCR quality evaluation
├── visualization.py   # Bounding box visualization
└── pipeline.py        # OCR processing coordination
```
## OCR Workflow

![OCR Workflow](workflow_ocr.png)

## 3. Main Features

### Text Recognition – `engine.py`

Uses EasyOCR for:
- Text detection and recognition.
- English and French recognition with `['en', 'fr']`.
- Experimental Arabic recognition with `['ar', 'en']`.
- Extraction of text, bounding boxes and confidence scores.

Main function:

```python
run_ocr(image, language="fr", enhance=False)
```

### Image Enhancement

Experimental Arabic image enhancement using:
- **Upscaling ×2:** increases image resolution.
- **CLAHE:** improves local contrast.

Enhancement remains optional because its effectiveness depends on document quality.

### Text Layout – `layout.py`

Provides:
- Bounding box geometry analysis.
- Grouping text regions into lines.
- Line reordering according to reading direction:
  - LTR: Left-to-Right.
  - RTL: Right-to-Left.

### Quality Evaluation – `quality.py`

Evaluates OCR confidence and classifies results into:
- GOOD
- WARNING
- POOR

### Visualization – `visualization.py`

Displays detected text regions using bounding boxes:
- Green: confidence ≥ 0.80.
- Red: confidence < 0.80.

### OCR Pipeline – `pipeline.py`

Coordinates OCR recognition, line reordering, quality evaluation and visualization through `process_document()`.

## 4. Performance Evaluation

Two metrics are used:

- **WER (Word Error Rate):** measures word-level recognition errors.
- **CER (Character Error Rate):** measures character-level recognition errors.

### English/French Experiments

Evaluation on 15 documents:

| Metric | Raw OCR | After Layout Processing |
|---|---:|---:|
| WER | 39.76% | 36.49% |
| CER | 16.09% | 10.17% |

### Arabic Experiments

Evaluation on 5 synthetic documents:

| Metric | Raw OCR | After Layout Processing |
|---|---:|---:|
| WER | 58.67% | 49.74% |
| CER | 23.80% | 14.80% |

### Arabic Image Enhancement

| Metric | Original | Enhanced |
|---|---:|---:|
| WER | 49.74% | 48.52% |
| CER | 14.80% | 10.82% |

The results show improvements in character recognition after layout processing and image enhancement. However, experiments were conducted on limited datasets, so results remain preliminary.

## 5. Installation

```bash
pip install easyocr opencv-python numpy pandas matplotlib
```

PyTorch is also required by EasyOCR.

## 6. Usage Example

```python
import cv2
from ocr.engine import run_ocr

image = cv2.imread("document.png")

result = run_ocr(image)

print(result["full_text"])
print(result["mean_confidence"])

for line in result["lines"]:
    print(line["text"], line["confidence"])
```

## 7. Limitations

- OCR accuracy depends on image quality.
- Complex layouts and multiple columns may affect reading order.
- Confidence scores do not guarantee recognition accuracy.
- Arabic experiments use a limited synthetic dataset.
- Image enhancement does not improve every document.

## 8. Conclusion

The OCR module combines EasyOCR recognition, spatial text organization, confidence-based evaluation and result visualization. It supports the project's main English/French requirements and includes an experimental Arabic extension.