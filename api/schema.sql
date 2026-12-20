CREATE TABLE IF NOT EXISTS documents (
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
  raw_result      JSONB,
  corrected       BOOLEAN DEFAULT FALSE
);
