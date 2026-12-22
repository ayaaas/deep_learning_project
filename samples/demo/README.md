# Demo documents

Six documents to try the application, from the easiest to the hardest. Upload any of them in **New Scan** and compare the extracted fields with the correct values below.

| File | What it shows | Vendor | Date | Invoice / receipt number | Total |
| --- | --- | --- | --- | --- | --- |
| `01_invoice_flat_scan.png` | Flat scan of a French invoice | Bureau Plus Maroc SARL | 2025-05-24 | FA23434 | 5889.82 MAD |
| `02_receipt_english.png` | English receipt | Metro Office Supplies Inc | 2025-01-20 | R-099974 | 142.76 MYR |
| `03_invoice_tilted_photo.jpg` | Tilted phone photo of an invoice on a table | Librairie Les Oliviers | 2026-03-07 | FA80697 | 17056.91 MAD |
| `04_invoice_unseen_wordings.png` | Flat scan with label wordings the rules were not written for ("Réf.", "Total à régler") and a due date | Studio Nour SARL | 2025-01-06 | FAC-77850 | 12690.19 |
| `05_invoice_tilted_unseen_wordings.jpg` | Tilted photo with unseen wordings ("Pièce n°", "Date d'émission") and a due date | Comptoir Ifrane | 2025-06-12 | 416/25 | 49007.86 MAD |
| `06_receipt_french_unseen_wordings.png` | French receipt with unseen wordings ("Somme due", "Opération") | Studio Saadi et Cie | 2024-12-13 | 95850 | 593.92 |

Documents 4 to 6 come from the held-out test set (`samples/heldout/`): the regex rules alone miss their invoice numbers and can take the due date for the invoice date, while the LayoutLM model finds them. In **Processing Steps → Information extraction**, the Source column shows which method gave each field.

The first two documents are copies of `samples/synthetic/invoice_fr_01.png` and `receipt_en_02.png`, the third of `samples/preprocessing_phone/phone_invoice_03.jpg`, and the last three of `heldout_invoice_03.png`, `heldout_photo_01.jpg` and `heldout_receipt_23.png` in `samples/heldout/`.
