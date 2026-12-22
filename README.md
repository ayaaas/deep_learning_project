<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ui/assets/logo_full_light.png">
  <img src="ui/assets/logo_full.png" alt="DocuMind AI" width="200">
</picture>

# Intelligent Document Scanner and Information Extraction System

**DocuMind AI turns a photo or scan of an invoice or receipt into structured data: it finds and straightens the page, reads the text with OCR, and extracts the vendor, date, invoice number and total with a fine-tuned LayoutLM model, for review in a web interface and export to CSV.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)
![EasyOCR](https://img.shields.io/badge/EasyOCR-1.7-2E7D32)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-LayoutLM-FFD21E?logo=huggingface&logoColor=black)
![Google Colab](https://img.shields.io/badge/Google%20Colab-training-F9AB00?logo=googlecolab&logoColor=white)
<br/>
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white)

[Demo video](#project-demo-video) · [Features](#features) · [Architecture](#architecture) · [Technologies](#technologies-and-frameworks-used) · [Field extraction](#field-extraction) · [Results](#results) · [Getting started](#getting-started) · [Roles](#distribution-of-roles-and-responsibilities)

</div>

---

Businesses process large volumes of scanned invoices, receipts and administrative documents, often by typing the data in by hand. This application automates that work: it takes a photo or scan of a document, finds the page and straightens it, improves the image, reads the text with OCR, and extracts the important fields with an NLP / deep learning model. The results can be reviewed and corrected in a web interface, are stored in PostgreSQL, and can be exported to CSV.

## Project demo video

**[Watch the demo video on Google Drive](https://drive.google.com/file/d/1f8kX7YA_WOjEL_OxIk5iN_mNphVuEaYU/view)**

The video shows the application processing a document from upload to export, and each member presenting the part of the project they built.

## Features

- **Document detection:** finds the page boundaries in a phone photo and corrects the perspective, so a tilted photo becomes a flat, top-down page.
- **Image enhancement:** deskewing, denoising and contrast correction to make the text easier to read.
- **OCR:** reads the text in English and French with EasyOCR (Arabic is also supported by the OCR module), with a position and a confidence score for each line.
- **Field extraction:** finds the vendor name, date, invoice number and total, using regular expressions together with a fine-tuned transformer model.
- **Review and correction:** a Streamlit interface shows every processing step and lets the user correct the extracted fields before saving.
- **Storage and export:** every document is saved in PostgreSQL and can be exported to CSV.

## Architecture

```mermaid
flowchart TD
    U([User]) -->|uploads a photo or scan| UI["Streamlit interface<br/>ui/app.py"]
    UI <-->|HTTP: JSON and CSV export| API["FastAPI<br/>api/main.py"]
    API <-->|image in, result out| PIPE
    API <-->|SQL| DB[("PostgreSQL<br/>table documents")]
    subgraph PIPE["Processing pipeline · api/pipeline.py"]
        direction LR
        subgraph S1["1. Preprocessing · scan_document()"]
            direction TB
            A1["Page detection<br/>edges, largest 4-corner outline"] --> A2["Perspective correction<br/>flat, top-down page"] --> A3["Enhancement<br/>deskew, denoise, contrast"]
        end
        subgraph S2["2. OCR · process_document()"]
            direction TB
            B1["Text recognition<br/>EasyOCR: text, box, confidence"] --> B2["Reading order<br/>lines grouped, left to right"] --> B3["Quality check and<br/>annotated image"]
        end
        subgraph S3["3. Field extraction · extract_fields()"]
            direction TB
            C1["Regex rules"] --> C3["Combination<br/>model first, rules fill the gaps"]
            C2["LayoutLM model"] --> C3
        end
        S1 -->|clean image| S2
        S2 -->|text lines with positions| S3
    end
```

The interface only talks to the API, and only the API calls the processing pipeline and the database. The pipeline chains three independent modules:

1. **Preprocessing** (`preprocessing/`) converts the image to grayscale, detects edges, finds the largest four-corner contour and warps it into a flat page, then cleans the result. If no page outline is found (for example on a flat scan), the whole image is used.
2. **OCR** (`ocr/`) runs EasyOCR on the cleaned image and returns each piece of text with its bounding box and confidence. The OCR pipeline then puts the pieces in reading order (grouped into lines, left to right), evaluates the reading quality, and draws the detected text on the image for the interface.
3. **Field extraction** (`extraction/`) combines two approaches. Regular expressions recognise values next to known labels, such as dates, invoice numbers and amounts. A LayoutLM model fine-tuned for named entity recognition recognises the fields from the words and their position on the page. The model gives each field and the rules fill in what it did not find; the currency always comes from the rules. Each value is checked (the date must parse, the total must be a number) and records which method produced it.

The API then saves the result in PostgreSQL and returns it to the interface: the images of each step, the OCR text and the extracted fields. The user can correct the fields, and every document can be exported to CSV.

### Processing a document

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant A as scan_document
    participant B as process_document
    participant C as extract_fields
    participant DB as PostgreSQL
    User->>UI: Upload a photo
    UI->>API: POST /documents
    API->>A: original image
    A-->>API: corners, warped, enhanced
    API->>B: enhanced image
    B-->>API: lines, full_text, quality, annotated image
    API->>C: OCR result
    C-->>API: fields
    API->>DB: save the document
    API-->>UI: id, images, ocr, extraction
    User->>UI: Correct a field and save
    UI->>API: PUT /documents/id
    User->>UI: Export
    UI->>API: GET /export/csv
```

## Technologies and frameworks used

| Area | Technologies |
| --- | --- |
| Language | Python 3.11 |
| Image preprocessing | OpenCV, NumPy |
| OCR | EasyOCR (English and French, Arabic in the OCR module), python-bidi for right-to-left Arabic text, jiwer for OCR error rates (WER, CER) |
| Field extraction | Regular expressions; [LayoutLM](https://huggingface.co/microsoft/layoutlm-base-uncased) fine-tuned for named entity recognition with Hugging Face Transformers and PyTorch |
| Model training | Google Colab (T4 GPU), Jupyter notebook, Hugging Face Datasets (SROIE), seqeval (entity-level metrics), Pillow (generated training documents) |
| Backend | FastAPI, Uvicorn, Pydantic |
| Database | PostgreSQL 16 in Docker (Docker Compose), psycopg2 |
| Interface | Streamlit, pandas, requests |
| Testing and evaluation | pytest, pandas, matplotlib |
| Collaboration | Git and GitHub: one branch per feature, merged into `main` through pull requests |

## Project structure

```
deep_learning_project/
├── preprocessing/        # scanner.py → scan_document(): page detection, perspective correction, enhancement
├── ocr/                  # engine.py → run_ocr(): EasyOCR wrapper
├── ui/                   # app.py: Streamlit interface, api_client.py: functions to call the API
├── extraction/           # extractor.py → extract_fields(), rules.py (regular expressions)
│   ├── training/         # train_model.ipynb: model training on Google Colab; generate_training_data.py and synthetic/: generated training and test documents
│   └── model/            # trained model (not versioned, see "Extraction model" below)
├── api/                  # main.py (FastAPI), db.py (PostgreSQL), pipeline.py → process()
├── samples/              # test documents and the expected output of each step
├── evaluation/           # evaluation scripts; results/ holds the result tables and charts
├── tests/                # test_api.py: automated API tests (pytest)
├── docker-compose.yml    # PostgreSQL service (host port 55432)
├── pytest.ini            # pytest settings (only look in tests/)
├── requirements.txt      # Python dependencies
├── .env.example          # environment variables template
└── README.md
```

## Module interfaces

Each module exposes one function with a fixed input and output, so the modules can be developed and tested independently.

```python
# preprocessing/scanner.py
def scan_document(image: np.ndarray) -> dict:
    # image: OpenCV image (numpy array, BGR)
    # returns {"corners": [[x, y], ...] or None, "warped": ndarray, "enhanced": ndarray,
    #          "debug": {"edges": ndarray, "contour": ndarray}}

# ocr/engine.py
def run_ocr(image: np.ndarray) -> dict:
    # returns the OCR output below

# extraction/extractor.py
def extract_fields(ocr: dict) -> dict:
    # takes the OCR output, returns the extraction output below

# api/pipeline.py
def process(image_bytes: bytes, filename: str) -> dict:
    # scan_document → run_ocr → extract_fields
    # returns {"id", "images", "ocr", "extraction", "timings"}
```

### OCR output

```json
{
  "engine": "easyocr",
  "lines": [
    {"text": "FACTURE N° F-2026-0451", "bbox": [[34, 50], [410, 50], [410, 82], [34, 82]], "confidence": 0.93}
  ],
  "full_text": "FACTURE N° F-2026-0451\nDate : 03/12/2026\n...",
  "mean_confidence": 0.88
}
```

### Extraction output

```json
{
  "doc_type": "invoice",
  "fields": {
    "vendor_name":    {"value": "Atlas Fournitures SARL", "confidence": 0.81, "source": "model"},
    "date":           {"value": "2026-12-03", "confidence": 0.97, "source": "regex"},
    "invoice_number": {"value": "F-2026-0451", "confidence": 0.95, "source": "regex"},
    "total":          {"value": 1450.00, "currency": "MAD", "confidence": 0.90, "source": "model"}
  }
}
```

Dates use the `YYYY-MM-DD` format, the total is always a number, `confidence` is between 0 and 1, `source` is `"regex"` or `"model"`, and a field that was not found has the value `null`.

### API endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/documents` | Upload a file, run the pipeline, save and return the result |
| GET | `/documents` | List the saved documents |
| GET | `/documents/{id}` | Get one document with its fields |
| PUT | `/documents/{id}` | Save corrected fields |
| GET | `/export/csv` | Download all documents as a CSV file (UTF-8 with BOM, opens correctly in Excel) |
| GET | `/health` | Check that the API is running |

The `POST /documents` response includes the images of each step (`original`, `edges`, `contour`, `warped`, `enhanced`) as base64 PNG, so the interface can display them. The interface calls the API through the functions in `ui/api_client.py` (`send_document`, `list_documents`, `update_document`, `export_csv`, `image_bytes`). Interactive API documentation is available at `http://localhost:8000/docs` while the API is running.

For simulated perspective phone-photo samples with known corners, run `python evaluation/generate_preprocessing_samples.py`, then evaluate them with `python evaluation/evaluate_preprocessing.py --samples samples/preprocessing_phone --annotations samples/preprocessing_phone/annotations.csv --output outputs/preprocessing_phone`. These generated files are synthetic test fixtures, not real phone photographs.

### Database

```sql
CREATE TABLE documents (
  id              SERIAL PRIMARY KEY,
  filename        TEXT NOT NULL,
  uploaded_at     TIMESTAMP DEFAULT NOW(),
  doc_type        TEXT,
  vendor_name     TEXT,
  doc_date        DATE,
  invoice_number  TEXT,
  total           NUMERIC(12, 2),
  currency        TEXT,
  ocr_text        TEXT,
  ocr_confidence  REAL,
  raw_result      JSONB,                  -- full pipeline output
  corrected       BOOLEAN DEFAULT FALSE   -- true once a user edited the fields
);
```

## Field extraction

`extract_fields()` combines two methods, because each one is strong where the other is weak.

**Regex rules** (`extraction/rules.py`). EasyOCR returns separate text boxes, so the boxes are first grouped into visual lines (two boxes belong to the same line when their vertical spans overlap by at least half). The rules then read each field: the date, preferring the one labelled "date" and skipping the due dates it recognises; the invoice number written after its label ("Facture N°", "Invoice No", "#"); the total, from the line with the strongest total label ("Net à payer", "Total TTC", "Grand total", "Total"), skipping subtotal, VAT, cash and change lines; the currency; and the vendor name at the top of the page. The rules are precise when a value sits next to a clear label, but they only know the wordings they were written for.

**LayoutLM model** (`extraction/model.py`). [LayoutLM](https://huggingface.co/microsoft/layoutlm-base-uncased) is a transformer that reads each word together with its position on the page. It was fine-tuned for named entity recognition, labelling every word as COMPANY, DATE, ADDRESS, TOTAL, INVOICE_NUMBER or other, on two sources:

- [SROIE](https://huggingface.co/datasets/trng1305/sroie_dataset), 626 scanned receipts in English with a label for every word;
- 900 generated French invoices and receipts (`extraction/training/generate_training_data.py`), because SROIE alone does not prepare the model for French invoices: other language, other layout, no invoice number. The documents vary the vendors, the label wordings, the layouts, the fonts and the number formats, and include OCR-like errors (lost accents, `O` for `0`, misread `°`). Each word's label is known from how the document was built.

Long documents are split into overlapping chunks of 512 tokens so that the bottom of a long receipt is never cut off. Training details are in `extraction/training/train_model.ipynb`: 10% of each source kept for validation, 6 epochs, learning rate 5e-5, and the epoch with the best validation F1 kept (0.981).

**Combination** (`extraction/extractor.py`). For each field, the model gives the answer, and the rules fill in what the model did not find. The currency always comes from the rules, since the model does not predict it. This rule was chosen on the validation documents (`evaluation/compare_combination_rules.py`), not on the test sets: among four ways of combining the two, the earlier rule, which trusted the rules whenever a value sat next to an explicit label, scored 97.3% on average, against 98.5% for this one, because the rules took due dates for invoice dates.

### From the first model to the current one

The first model was fine-tuned on SROIE alone. It clearly beat the rules on the SROIE test receipts (vendor name 60.2% → 91.4%), but on our French invoices it did worse than the rules, and on its own it was not usable there. SROIE only contains English receipts from Malaysia, with another layout and no invoice numbers, so the model had never seen a document like ours: a change of domain between the training data and the documents it is used on.

To fix this without fitting anything to our test documents, we wrote a generator of labelled French invoices and receipts (`extraction/training/generate_training_data.py`), added the INVOICE_NUMBER label, and fine-tuned LayoutLM again from its pre-trained weights, on SROIE and 900 generated documents together. To check that the model learned the task and not our wordings, we also generated a held-out test set whose label wordings, layout and vendor names appear neither in the training data nor in the rules. The rules were frozen before this test set was run and not changed afterwards.

The model alone, before and after:

| | First model (SROIE only) | Current model (SROIE + generated documents) |
| --- | --- | --- |
| Our documents, perfect text: vendor / date / total | 73.3% / 73.3% / 60.0% | 100% / 93.3% / 93.3% |
| Our documents, real OCR (20 images): vendor / date / total | 80% / 65% / 40% | 100% / 100% / 100% |
| Our documents: invoice number (text / real OCR) | not predicted | 86.7% / 90% |
| SROIE test: vendor / date / total | 91.4% / 97.3% / 90.5% | 93.4% / 99.7% / 93.9% |

The new model is better than the first one everywhere, SROIE included, and better than the rules on every test set the rules were not written for (see [Results](#results)). Retraining also changed which method should be trusted. The first combination kept the rules' value whenever it sat next to an explicit label, which suited the first model; with the new model it let the rules' mistakes override better answers, so the combination rule was chosen again on the validation documents (see **Combination** above).

### Results

The extraction is tested on three sets of documents. None of them was used for training or to choose the combination rule:

- the **SROIE test set**: 347 real receipts;
- the **held-out documents**: 200 generated French invoices and receipts that use label wordings ("Total à régler", "Référence", "Date d'émission", "Somme due"...), a layout and vendor names found neither in the training data nor in the rules. 36 of them also exist as images (26 scans and 10 tilted photos, in `samples/heldout/`) and go through the whole pipeline with EasyOCR;
- **our sample documents** (`samples/synthetic/`): the 10 French invoices and 5 English receipts used to write the rules.

Field accuracy on the **SROIE test set** (the date is evaluated on the 339 receipts whose correct date can be read; SROIE has no invoice numbers):

| Field | Regex | Model | Model + regex |
| --- | --- | --- | --- |
| vendor_name | 60.2% | 93.4% | **93.7%** |
| date | 99.1% | 99.7% | **100%** |
| total | 84.4% | 93.9% | **95.4%** |

Field accuracy on the **held-out documents**, from perfect text and from real OCR:

| Field | Regex (text) | Model (text) | Model + regex (text) | Regex (OCR) | Model (OCR) | Model + regex (OCR) |
| --- | --- | --- | --- | --- | --- | --- |
| vendor_name | 93.0% | 100% | **100%** | 86.1% | 94.4% | **94.4%** |
| date | 85.5% | 100% | **100%** | 75.0% | 94.4% | **94.4%** |
| invoice_number | 0% | 98.5% | **98.5%** | 0% | 83.3% | **83.3%** |
| total | 86.0% | 100% | **100%** | 77.8% | 91.7% | **91.7%** |

On **our sample documents**, the combination is right on every field, from perfect text and from the real OCR of the 15 scans and 5 tilted photos. The rules alone are too, since they were written for these documents; the model alone gets 87% to 100% depending on the field.

At the entity level, the model reaches an F1 score of 0.934 on the SROIE test set (COMPANY 0.932, DATE 0.986, ADDRESS 0.911, TOTAL 0.906) and 0.979 on the held-out documents (COMPANY 1.000, DATE 0.993, ADDRESS 0.947, TOTAL 1.000, INVOICE_NUMBER 0.992).

The rules are precise on the wordings they were written for, but they do not generalise: on the held-out documents they miss every invoice number written after a label they do not know, and they often take the due date for the invoice date. The model learned from examples: it beats the rules on every field of the SROIE test set and the held-out documents, and keeps most of its accuracy on real OCR from scans and photos. The combination is the best or equal best on every field of every test set. Its remaining mistakes on real OCR are mostly invoice numbers without their prefix ("FAC-69536" read as "69536") and two receipts where the change was taken for the total.

![Field accuracy of the regex rules, the model and their combination](evaluation/results/extraction_comparison.png)

![Training loss and validation F1 per epoch](evaluation/results/training_curves.png)

The full results are in `evaluation/results/`: the comparisons of every document and field (`extraction_*.csv`), the per-entity report (`classification_report.txt`) and the tables saved by the training notebook (`results_*.csv`). The notebook's own "model + regex" numbers were computed with the earlier combination rule; the numbers above come from the evaluation scripts below, with the current rule.

### Evaluating and retraining

```bash
python evaluation/evaluate_extraction.py              # regex vs model vs combination on samples/synthetic/
python evaluation/evaluate_extraction.py --jsonl extraction/training/synthetic/heldout.jsonl --output evaluation/results/extraction_heldout.csv
python evaluation/evaluate_extraction.py --sroie --output evaluation/results/extraction_sroie.csv   # needs: pip install datasets
python evaluation/evaluate_pipeline.py --set heldout  # full pipeline with EasyOCR on samples/heldout/
python evaluation/evaluate_pipeline.py                # full pipeline on samples/synthetic/ and the phone photos
python evaluation/compare_combination_rules.py        # the comparison used to choose the combination rule
python evaluation/evaluate_extraction.py --no-model   # the rules only
```

The generated documents are already in the repository. To generate them again: `python -m extraction.training.generate_training_data --images` (the fonts installed on the computer change the boxes slightly).

To get the trained model or retrain it, see [Extraction model](#extraction-model) under Getting started.

## Getting started

### Prerequisites

- Python 3.11
- Docker Desktop (for PostgreSQL)
- Git

### Installation

```bash
git clone https://github.com/ayaaas/deep_learning_project.git
cd deep_learning_project

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

Copy `.env.example` to `.env`. The default values work for a local setup:

```
DATABASE_URL=postgresql://docscanner:docscanner@127.0.0.1:55432/docscanner
API_URL=http://localhost:8000
```

### Extraction model

The trained model (`extraction/model/`, about 430 MB) is too large for GitHub, so it is not part of the repository. Without it, field extraction still works with the regular expressions only. To get it, train it on Google Colab (about 15 minutes):

1. In [Google Colab](https://colab.research.google.com), open File → Open notebook → GitHub, enter `https://github.com/ayaaas/deep_learning_project` and open `extraction/training/train_model.ipynb`.
2. Select Runtime → Change runtime type → **T4 GPU**.
3. Select Runtime → **Run all**. If Colab asks to restart after the installation cell, restart and run all again. At the end, two files are downloaded: `model.zip` and `results.zip`. Wait for `model.zip` to finish before closing the tab.
4. Unzip `model.zip` inside the `extraction/` folder. Check that the files end up directly in `extraction/model/` (for example `extraction/model/config.json` and `extraction/model/model.safetensors`), not in `extraction/model/model/`. If there is an extra level, move the files up one folder.
5. `results.zip` contains the result tables and charts of your run. Unzipping it into `evaluation/results/` replaces the results committed in the repository, so only do it if you want to update them.

Each training run gives a very slightly different model, so the scores can differ by a point or two from the ones in [Results](#results). To check that the model is loaded:

```bash
python evaluation/evaluate_extraction.py
```

When the model is loaded, the evaluation shows three columns: regex, model, and model + regex. Do not commit `extraction/model/`: it is already listed in `.gitignore`.

### Running the application

```bash
docker compose up -d                          # start PostgreSQL (port 55432)
uvicorn api.main:app --reload --port 8000     # start the API
python -m streamlit run ui/app.py             # start the interface (port 8501)
```

Start the interface with `python -m streamlit run` from the project root, so that Python finds the `ui` package. Then open `http://localhost:8501`, upload a photo or scan of a receipt or invoice, check the extracted fields, correct them if needed, and export the results to CSV. Six ready-to-use documents, from a flat scan to a tilted photo, are in [`samples/demo/`](samples/demo/) with their correct values.

### Testing the API

Without the interface, open `http://localhost:8000/docs` to try every endpoint, or run:

```bash
python -m api.check_db          # save, correct and export a sample document
python -m api.check_pipeline    # run the pipeline on a sample invoice (fake OCR)
python -m pytest -v             # 10 automated API tests (needs the database running)
```

The automated tests replace EasyOCR with a fake OCR that returns the OCR of `samples/synthetic/invoice_fr_01.png`, so they run in about two seconds.

### Troubleshooting

- **The first upload is slow (one to two minutes).** EasyOCR downloads and loads its models on the first document. The next documents take a few seconds.
- **Database connection fails** (for example `password authentication failed`, or a `UnicodeDecodeError` on Windows). Another PostgreSQL installed on the computer is probably using the same port. Check with `netstat -ano | findstr :55432`. If the port is taken, change it in `docker-compose.yml` and `.env`, then run `docker compose down` and `docker compose up -d`.
- **`pip install` fails on torch.** Use Python 3.11, as listed in the prerequisites.

## How we built it

We designed the interfaces between the modules first: the function names, the input and output formats, the field names, the API endpoints and the database table. Each module was then developed independently on its own branch (`feat/preprocessing`, `feat/ocr-ui`, `feat/extraction`, `feat/api`) against those agreed formats, and merged into `main` through pull requests. The processing pipeline in `api/pipeline.py` connects the modules into a single flow.

For field extraction, a regular-expression baseline was built first, so the full pipeline worked end to end early. A transformer model was then fine-tuned for named entity recognition on the SROIE receipts. On our French invoices it did worse than the rules, so we generated labelled French invoices and receipts to train it on, and a separate held-out set, with other wordings and layouts, to test it fairly. The two approaches and their combination were compared field by field on every test set (see [From the first model to the current one](#from-the-first-model-to-the-current-one)).

## Distribution of roles and responsibilities

The project was split into four modules with fixed inputs and outputs (see [Module interfaces](#module-interfaces)), one per member, so that everyone could work in parallel and the modules were connected at the end by the processing pipeline.

### [Aya Anam](https://github.com/ayaaas): image preprocessing (`preprocessing/`)

- Page detection in phone photos and perspective correction, so that a tilted photo becomes a flat, top-down page (`preprocessing/scanner.py`, `scan_document()`).
- Image enhancement: deskewing, denoising and contrast correction before OCR.
- Evaluation of the scanner on simulated tilted phone photos with known page corners (`evaluation/generate_preprocessing_samples.py`, `evaluation/evaluate_preprocessing.py`, `samples/preprocessing_phone/`).

### [Nadya El Abbassi](https://github.com/Nadya-El-abbassi): OCR and user interface (`ocr/`, `ui/`)

- Multilingual OCR engine with EasyOCR, returning each line with its position and confidence (`ocr/engine.py`, `run_ocr()`), with an Arabic extension and Arabic image preprocessing.
- OCR pipeline: text line grouping and reading order, OCR quality checks, and the annotated image of the detected text (`ocr/pipeline.py`, `ocr/layout.py`, `ocr/quality.py`, `ocr/visualization.py`).
- OCR evaluation with word and character error rates (WER, CER) (`evaluation/evaluate_ocr.py`, `evaluation/evaluate_arabic.py`, `evaluation/compare_arabic_preprocessing.py`).
- Streamlit interface DocuMind AI: dashboard, upload and analysis of a document, every processing step, correction of the extracted fields, document history and CSV export (`ui/app.py`, see `ui/README.md`).

### [Fatima Zahra Ait Lamine](https://github.com/fzlmn): field extraction (`extraction/`)

- Regular-expression baseline: grouping of OCR boxes into lines, rules for the date, invoice number, total, currency and vendor name, and correction of common OCR confusions (`extraction/rules.py`).
- LayoutLM model fine-tuned for named entity recognition on SROIE and on generated French invoices and receipts, trained on Google Colab (`extraction/model.py`, `extraction/training/train_model.ipynb`), with the generator of labelled training and held-out documents (`extraction/training/generate_training_data.py`).
- Combination of the model and the rules, chosen on validation documents (`extraction/extractor.py`, `extract_fields()`).
- Evaluation of the rules, the model and their combination on SROIE, the held-out documents and our samples, from perfect text and from real OCR (`evaluation/evaluate_extraction.py`, `evaluation/evaluate_pipeline.py`, `evaluation/compare_combination_rules.py`).
- Initial repository structure and project README.

### [Doha Khiar](https://github.com/dohakhiar): backend and integration (`api/`)

- FastAPI service: process a document, list and read documents, save corrections, export to CSV (`api/main.py`).
- PostgreSQL database in Docker: table schema, data access layer and CSV export (`api/schema.sql`, `api/db.py`, `docker-compose.yml`).
- Processing pipeline connecting preprocessing, OCR and extraction into a single flow, and returning the annotated OCR image (`api/pipeline.py`, `process()`).
- API client used by the interface (`ui/api_client.py`), automated API tests with pytest (`tests/test_api.py`), and the dependency and configuration files (`requirements.txt`, `.env.example`).
