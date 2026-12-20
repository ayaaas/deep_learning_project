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
├── ui/                   # app.py: Streamlit interface
├── extraction/           # extractor.py → extract_fields(), rules.py (regular expressions)
│   ├── training/         # train_model.ipynb: model training on Google Colab
│   └── model/            # trained model (not versioned, see "Extraction model" below)
├── api/                  # main.py (FastAPI), db.py (PostgreSQL), pipeline.py → process()
├── samples/              # test documents and the expected output of each step
├── evaluation/           # ground_truth.csv and evaluation scripts
├── docker-compose.yml    # PostgreSQL service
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
| GET | `/export/csv` | Download all documents as a CSV file |

The `POST /documents` response includes the images of each step (`original`, `edges`, `warped`, `enhanced`) as base64 PNG, so the interface can display them. Interactive API documentation is available at `http://localhost:8000/docs` while the API is running.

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
DATABASE_URL=postgresql://docscanner:docscanner@localhost:5432/docscanner
API_URL=http://localhost:8000
```

### Extraction model

The trained model is too large for GitHub, so it is not part of the repository. To use it, either unzip the shared `model.zip` into `extraction/model/`, or train it yourself by running `extraction/training/train_model.ipynb` on Google Colab with a GPU and downloading the result. Without the model, field extraction falls back to regular expressions only.

### Running the application

```bash
docker compose up -d                          # start PostgreSQL (port 5432)
uvicorn api.main:app --reload --port 8000     # start the API
streamlit run ui/app.py                       # start the interface (port 8501)
```

Then open `http://localhost:8501`, upload a photo or scan of a receipt or invoice, check the extracted fields, correct them if needed, and export the results to CSV.

## How we built it

We designed the interfaces between the modules first: the function names, the input and output formats, the field names, the API endpoints and the database table. Each module was then developed independently on its own branch (`feat/preprocessing`, `feat/ocr-ui`, `feat/extraction`, `feat/api`) against those agreed formats, and merged into `main` through pull requests. The processing pipeline in `api/pipeline.py` connects the modules into a single flow.

For field extraction, a regular-expression baseline was built first, so the full pipeline worked end to end early. A transformer model, fine-tuned for named entity recognition on the SROIE dataset of scanned receipts, was then added on top. Both approaches were compared field by field on our test documents.

## Contributors

| Contributor | Part | Work |
| --- | --- | --- |
| [Aya](https://github.com/ayaaas) | Image preprocessing | Page detection, perspective correction and image enhancement with OpenCV (`preprocessing/`) |
| Nadia | OCR and interface | EasyOCR module, OCR evaluation, Streamlit interface (`ocr/`, `ui/`) |
| [Fatima Zahra](https://github.com/fzlmn) | Field extraction | Regular-expression rules, fine-tuned transformer model, extraction evaluation (`extraction/`) |
| Doha | Backend and integration | FastAPI service, PostgreSQL database, processing pipeline, Docker setup (`api/`) |
