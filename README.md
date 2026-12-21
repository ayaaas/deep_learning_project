# Intelligent Document Scanner and Information Extraction System

Businesses process large volumes of scanned invoices, receipts and administrative documents, often by typing the data in by hand. This application automates that work: it takes a photo or scan of a document, finds the page and straightens it, improves the image, reads the text with OCR, and extracts the important fields with an NLP / deep learning model. The results can be reviewed and corrected in a web interface, are stored in PostgreSQL, and can be exported to CSV.

## Features

- **Document detection:** finds the page boundaries in a phone photo and corrects the perspective, so a tilted photo becomes a flat, top-down page.
- **Image enhancement:** deskewing, denoising and contrast correction to make the text easier to read.
- **OCR:** reads the text in English and French with EasyOCR, with a position and a confidence score for each line.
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
| OCR | EasyOCR (English + French) |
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
│   ├── training/         # train_model.ipynb: model training on Google Colab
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

**Regex rules** (`extraction/rules.py`). EasyOCR returns separate text boxes, so the boxes are first grouped into visual lines (two boxes belong to the same line when their vertical spans overlap by at least half). The rules then read each field: the date, preferring the one labelled "date" and ignoring due dates; the invoice number written after its label ("Facture N°", "Invoice No", "#"); the total, from the line with the strongest total label ("Net à payer", "Total TTC", "Grand total", "Total"), skipping subtotal, VAT, cash and change lines; the currency; and the vendor name at the top of the page. The rules are precise when a value sits next to a clear label, but they only know the wordings they were written for.

**LayoutLM model** (`extraction/model.py`). [LayoutLM](https://huggingface.co/microsoft/layoutlm-base-uncased) is a transformer that reads each word together with its position on the page. It was fine-tuned for named entity recognition on [SROIE](https://huggingface.co/datasets/trng1305/sroie_dataset), a dataset of scanned receipts in which every word is labelled COMPANY, DATE, ADDRESS, TOTAL or other. Long documents are split into overlapping chunks of 512 tokens so that the bottom of a long receipt is never cut off. Training details are in `extraction/training/train_model.ipynb`: 626 training receipts (10% kept for validation), 10 epochs, learning rate 5e-5, and the epoch with the best validation F1 kept.

**Combination** (`extraction/extractor.py`). A value the rules found next to an explicit label (confidence ≥ 0.9) is kept; otherwise the answer with the higher confidence wins. The invoice number and the currency always come from the rules, since SROIE does not label them.

### Results

On the **SROIE test set**, 347 real receipts never seen during training (field accuracy, from the run saved in the training notebook; the date is evaluated on the 339 receipts whose correct date could be read):

| Field | Regex | Model | Model + regex |
| --- | --- | --- | --- |
| vendor_name | 60.2% | 91.4% | **92.2%** |
| date | 99.1% | 97.3% | **100%** |
| total | 84.4% | 90.5% | **92.5%** |

At the entity level, on the same test set, the model reaches an F1 score of 0.923 (COMPANY 0.933, DATE 0.975, ADDRESS 0.908, TOTAL 0.878).

On our **synthetic documents** (`samples/synthetic/`): 10 French invoices and 5 English receipts, a layout and a language the model was not trained on:

| Field | Regex | Model | Model + regex |
| --- | --- | --- | --- |
| vendor_name | 100% | 73.3% | **100%** |
| date | 100% | 73.3% | **100%** |
| invoice_number | 100% | – | **100%** |
| total | 100% | 60.0% | **100%** |

On real receipts, the model clearly beats the rules, above all on the vendor name (60% → 91%), which the rules can only guess from its position. On French invoices it does not generalise well on its own, and the rules make up for it. The combination is the best or equal best on every field of both test sets. The 100% of the rules on the synthetic documents is optimistic: the rules and these documents were written together and their OCR text is perfect.

![Training loss and validation F1 per epoch](evaluation/results/training_curves.png)

![Field accuracy on the SROIE test set](evaluation/results/sroie_comparison.png)

The full results are in `evaluation/results/`: the comparison tables (`results_sroie.csv`, `results_synthetic.csv`, `extraction_synthetic.csv`) and the per-entity report (`classification_report.txt`).

### Evaluating and retraining

```bash
python evaluation/evaluate_extraction.py              # regex vs model vs combination on samples/synthetic/
python evaluation/evaluate_extraction.py --no-model   # the rules only
```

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

Each training run gives a very slightly different model, so the scores can differ by a point or two from the ones above. To check that the model is loaded:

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

For field extraction, a regular-expression baseline was built first, so the full pipeline worked end to end early. A transformer model, fine-tuned for named entity recognition on the SROIE dataset of scanned receipts, was then added on top. Both approaches were compared field by field on our test documents.

## Contributors

| Contributor | Part | Work |
| --- | --- | --- |
| [Aya](https://github.com/ayaaas) | Image preprocessing | Page detection, perspective correction and image enhancement with OpenCV (`preprocessing/`) |
| [Nadia](https://github.com/Nadya-El-abbassi) | OCR and interface | EasyOCR module, OCR evaluation, Streamlit interface (`ocr/`, `ui/`) |
| [Fatima Zahra](https://github.com/fzlmn) | Field extraction | Regular-expression rules, fine-tuned transformer model, extraction evaluation (`extraction/`) |
| [Doha](https://github.com/dohakhiar) | Backend and integration | FastAPI service, PostgreSQL database, processing pipeline, Docker setup (`api/`) |
