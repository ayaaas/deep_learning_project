# Intelligent Document Scanner

<<<<<<< Updated upstream
Businesses process large volumes of scanned invoices, receipts and administrative documents, often by typing the data in by hand. This application automates that work: it takes a photo or scan of a document, finds the page and straightens it, improves the image, reads the text with OCR, and extracts the important fields with an NLP / deep learning model. The results can be reviewed and corrected in a web interface, are stored in PostgreSQL, and can be exported to CSV.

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
        A["1. Preprocessing<br/>scan_document()"] -->|clean image| B["2. OCR<br/>run_ocr()"]
        B -->|text lines| C["3. Field extraction<br/>extract_fields()"]
    end
```

The interface only talks to the API, and only the API calls the processing pipeline and the database. The pipeline chains three independent modules:

1. **Preprocessing** (`preprocessing/`) converts the image to grayscale, detects edges, finds the largest four-corner contour and warps it into a flat page, then cleans the result. If no page outline is found (for example on a flat scan), the whole image is used.
2. **OCR** (`ocr/`) runs EasyOCR on the cleaned image and returns each text line with its bounding box and confidence, sorted top to bottom.
3. **Field extraction** (`extraction/`) combines two approaches. Regular expressions recognise well-formatted values such as dates, invoice numbers and amounts. A transformer model fine-tuned for token classification (named entity recognition) recognises fields from their context. Each result is checked (the date must parse, the total must be a number) and records which method produced it.

### Processing a document

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant A as scan_document
    participant B as run_ocr
    participant C as extract_fields
    participant DB as PostgreSQL
    User->>UI: Upload a photo
    UI->>API: POST /documents
    API->>A: original image
    A-->>API: corners, warped, enhanced
    API->>B: enhanced image
    B-->>API: lines, full_text
    API->>C: OCR result
    C-->>API: fields
    API->>DB: save the document
    API-->>UI: id, images, ocr, extraction
    User->>UI: Correct a field and save
    UI->>API: PUT /documents/id
    User->>UI: Export
    UI->>API: GET /export/csv
```

## Tech stack

| Layer | Tools |
| --- | --- |
| Language | Python 3.11 |
| Image preprocessing | OpenCV |
| OCR | EasyOCR (English + French, Arabic in the OCR module) |
| Field extraction | Regular expressions, Hugging Face Transformers (PyTorch), trained on Google Colab |
| Backend | FastAPI |
| Database | PostgreSQL (Docker) |
| Interface | Streamlit |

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
=======
OCR de factures / reçus (PNG, JPG, PDF) → date, n° de facture, montant total.
>>>>>>> Stashed changes

## Installation
```bash
pip install -r requirements.txt
# + Tesseract (avec le français) :
#   Ubuntu/Debian : sudo apt install tesseract-ocr tesseract-ocr-fra
#   macOS         : brew install tesseract tesseract-lang
#   Windows       : https://github.com/UB-Mannheim/tesseract/wiki  (cochez "French", ajoutez au PATH)
```

<<<<<<< Updated upstream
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
streamlit run ui/app.py                       # start the interface (port 8501)
```

Then open `http://localhost:8501`, upload a photo or scan of a receipt or invoice, check the extracted fields, correct them if needed, and export the results to CSV.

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

## Contributors

| Contributor | Part | Work |
| --- | --- | --- |
| [Aya](https://github.com/ayaaas) | Image preprocessing | Page detection, perspective correction and image enhancement with OpenCV (`preprocessing/`) |
| [Nadya](https://github.com/Nadya-El-abbassi) | OCR and interface | EasyOCR module, OCR evaluation, Streamlit interface (`ocr/`, `ui/`) |
| [Fatima Zahra](https://github.com/fzlmn) | Field extraction | Regular-expression rules, fine-tuned transformer model, extraction evaluation (`extraction/`) |
| [Doha](https://github.com/dohakhiar) | Backend and integration | FastAPI service, PostgreSQL database, processing pipeline, Docker setup (`api/`) |
=======
## Lancer
```bash
streamlit run app.py
```
(Streamlit Cloud : `packages.txt` installe Tesseract automatiquement.)
>>>>>>> Stashed changes
