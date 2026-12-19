"""Generate synthetic test documents for the extraction module.

Creates French invoices and English receipts with known values, in
samples/synthetic/:
  - <name>.png          the document image (for the OCR and the demo)
  - <name>_ocr.json     what a perfect OCR would return, in the run_ocr() format
  - ground_truth.csv    the correct value of every field, for the evaluation

Run from the project root:  python -m extraction.generate_samples
"""

import csv                                   # → to write ground_truth.csv
import json                                  # → to write the OCR files
import random                                # → to vary names, formats and amounts
from pathlib import Path                     # → to build file paths
from PIL import Image, ImageDraw, ImageFont  # → to draw the documents

OUT_DIR = Path("samples/synthetic")          # → where the files are written
SEED = 42                                    # → same seed = same documents every time

FR_VENDORS = ["Atlas Fournitures SARL", "Bureau Plus Maroc SARL", "TechnoServ SARLAU", "Imprimerie Al Amal",
              "Société Nadir Distribution", "Global Electro SA", "Pharmacie Ennour", "Restaurant Le Jardin",
              "Librairie Les Oliviers", "Café des Arts"]                          # → fictional vendors
FR_CLIENTS = ["Ste Ouarzazate Services", "Cabinet Benali", "École Les Palmiers", "Hôtel Riad Salam"]
FR_CITIES = ["Casablanca", "Rabat", "Marrakech", "Tanger", "Fès", "Agadir"]
FR_ITEMS = ["Ramette papier A4", "Cartouche d'encre", "Classeur", "Stylos (boîte)", "Clé USB 32 Go",
            "Câble HDMI", "Agenda 2027", "Calculatrice", "Chaise de bureau", "Lampe LED"]

EN_VENDORS = ["Green Leaf Market Ltd", "Sunrise Bakery Co.", "City Hardware Store", "Blue Ocean Cafe",
              "Metro Office Supplies Inc"]                                        # → fictional vendors
EN_ITEMS = ["Whole milk 1L", "Brown bread", "Coffee beans", "AA batteries", "Notebook", "Hammer", "Paint brush",
            "Orange juice", "Croissant", "Green tea"]

FR_MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
             "octobre", "novembre", "décembre"]
EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_font(size: int, bold: bool = False):
    """A TrueType font available on Windows, Linux or macOS, else Pillow's own."""
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for name in names:                                              # → try each font file
        try:
            return ImageFont.truetype(name, size)
        except OSError:                                             # → not installed: try the next one
            continue
    return ImageFont.load_default(size=size)                        # → Pillow's built-in font


class Page:
    """A blank document that remembers every text box drawn on it."""

    def __init__(self, width: int, height: int):
        self.image = Image.new("RGB", (width, height), "white")     # → white page
        self.draw = ImageDraw.Draw(self.image)                      # → pencil to draw on it
        self.boxes = []                                             # → the OCR boxes, in run_ocr() format

    def text(self, x: int, y: int, text: str, size: int = 22, bold: bool = False, align: str = "left"):
        """Draw a text and record its box, like EasyOCR would return it."""
        font = load_font(size, bold)
        left, top, right, bottom = self.draw.textbbox((0, 0), text, font=font)  # → size of the text
        if align == "right":                                        # → right-aligned: x is the right edge
            x = x - (right - left)
        self.draw.text((x, y), text, fill="black", font=font)       # → draw it
        x1, y1, x2, y2 = x + left, y + top, x + right, y + bottom   # → its box on the page
        self.boxes.append({
            "text": text,
            "bbox": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],       # → 4 corners, like EasyOCR
            "confidence": round(random.uniform(0.85, 0.99), 2),     # → a realistic OCR score
        })

    def line(self, y: int, x1: int, x2: int):
        """Draw a horizontal separator."""
        self.draw.line([(x1, y), (x2, y)], fill="black", width=2)

    def ocr(self) -> dict:
        """The boxes in the run_ocr() format, sorted top to bottom then left to right."""
        lines = sorted(self.boxes, key=lambda b: (b["bbox"][0][1], b["bbox"][0][0]))
        return {
            "engine": "synthetic",
            "lines": lines,
            "full_text": "\n".join(b["text"] for b in lines),
            "mean_confidence": round(sum(b["confidence"] for b in lines) / len(lines), 2),
        }


def money_fr(value: float, style: str) -> str:
    """French amount in the given style: "space" 1 450,00 / "none" 1450,00 / "dot" 1.450,00."""
    plain = f"{value:,.2f}"                                         # → 1,450.00
    if style == "space":
        return plain.replace(",", " ").replace(".", ",")            # → 1 450,00
    if style == "dot":
        return plain.replace(",", "X").replace(".", ",").replace("X", ".")  # → 1.450,00
    return plain.replace(",", "").replace(".", ",")                 # → 1450,00


def money_en(value: float) -> str:
    """English amount: 1,450.00 or 1450.00."""
    return f"{value:,.2f}" if random.random() < 0.5 else f"{value:.2f}"


def make_french_invoice(index: int) -> tuple:
    """A French invoice (A4 at 100 dpi) and its correct field values."""
    page = Page(827, 1169)
    vendor = random.choice(FR_VENDORS)
    city = random.choice(FR_CITIES)
    day, month = random.randint(1, 28), random.randint(1, 12)
    year = random.choice([2025, 2026])
    number = random.choice([f"F-{year}-{random.randint(1, 999):04d}", f"{year}/{random.randint(1, 400)}",
                            f"FA{random.randint(10000, 99999)}"])
    currency_text, currency_code = random.choice([("DH", "MAD"), ("MAD", "MAD"), ("Dhs", "MAD"), ("€", "EUR")])
    style = random.choice(["space", "none", "dot"])                 # → one amount style for the whole invoice

    page.text(50, 50, vendor, size=30, bold=True)                   # → vendor name at the top
    page.text(50, 95, f"{random.randint(1, 120)}, Rue Ibn Sina, {city}", size=18)
    page.text(50, 122, f"Tél : 05 2{random.randint(0, 9)} {random.randint(10, 99)} {random.randint(10, 99)} {random.randint(10, 99)}", size=18)
    page.text(50, 149, f"ICE : 00{random.randint(1000000, 9999999)}000{random.randint(10, 99)}", size=18)
    page.text(777, 60, "FACTURE", size=34, bold=True, align="right")

    if random.random() < 0.5:                                       # → number: label and value in two boxes
        page.text(50, 230, "Facture N° :", size=20, bold=True)
        page.text(200, 230, number, size=20)
    else:                                                           # → or in one box
        page.text(50, 230, f"N° de facture : {number}", size=20)

    style = random.choice(["slash", "text", "iso"])                 # → how the date is written
    if style == "slash":
        page.text(50, 265, "Date :", size=20, bold=True)
        page.text(130, 265, f"{day:02d}/{month:02d}/{year}", size=20)
    elif style == "text":
        page.text(50, 265, f"{city}, le {day} {FR_MONTHS[month - 1]} {year}", size=20)
    else:
        page.text(50, 265, f"Date de facture : {year}-{month:02d}-{day:02d}", size=20)
    due_day = min(day + 15, 28)                                     # → a due date too, which must NOT be picked
    page.text(50, 298, f"Échéance : {due_day:02d}/{month:02d}/{year}", size=18)

    page.text(470, 230, "Client :", size=20, bold=True)
    page.text(470, 262, random.choice(FR_CLIENTS), size=20)

    page.line(350, 50, 777)                                         # → items table
    page.text(50, 362, "Désignation", size=18, bold=True)
    page.text(420, 362, "Qté", size=18, bold=True)
    page.text(600, 362, "P.U.", size=18, bold=True, align="right")
    page.text(777, 362, "Montant", size=18, bold=True, align="right")
    page.line(395, 50, 777)

    total_ht, y = 0.0, 410
    for item in random.sample(FR_ITEMS, random.randint(2, 5)):      # → 2 to 5 items
        qty = random.randint(1, 10)
        price = round(random.uniform(15, 900), 2)
        amount = round(qty * price, 2)
        total_ht += amount
        page.text(50, y, item, size=18)
        page.text(430, y, str(qty), size=18)
        page.text(600, y, money_fr(price, style), size=18, align="right")
        page.text(777, y, money_fr(amount, style), size=18, align="right")
        y += 35

    total_ht = round(total_ht, 2)
    tva = round(total_ht * 0.20, 2)
    ttc = round(total_ht + tva, 2)
    y += 30
    page.line(y - 10, 380, 777)
    page.text(390, y, "Total HT", size=20)
    page.text(777, y, money_fr(total_ht, style), size=20, align="right")
    page.text(390, y + 35, "TVA 20 %", size=20)
    page.text(777, y + 35, money_fr(tva, style), size=20, align="right")
    label = random.choice(["Total TTC", "Net à payer", "Montant TTC"])
    page.text(390, y + 70, label, size=22, bold=True)
    page.text(777, y + 70, f"{money_fr(ttc, style)} {currency_text}", size=22, bold=True, align="right")
    page.text(50, 1080, "Merci de votre confiance.", size=16)

    truth = {"vendor_name": vendor, "date": f"{year}-{month:02d}-{day:02d}", "invoice_number": number,
             "total": f"{ttc:.2f}", "currency": currency_code, "doc_type": "invoice"}
    return page, truth


def make_english_receipt(index: int) -> tuple:
    """An English shop receipt and its correct field values."""
    page = Page(480, 900)
    vendor = random.choice(EN_VENDORS)
    day, month = random.randint(1, 28), random.randint(1, 12)
    year = random.choice([2025, 2026])
    number = random.choice([f"R-{random.randint(1, 99999):06d}", f"INV-{random.randint(100, 99999):05d}"])
    label = "Receipt No:" if number.startswith("R-") else "Invoice No:"

    page.text(30, 30, vendor, size=24, bold=True)                  # → shop name at the top
    page.text(30, 70, f"{random.randint(1, 300)} High Street", size=16)
    page.text(30, 94, f"Tel: 03-{random.randint(1000, 9999)} {random.randint(1000, 9999)}", size=16)
    page.text(30, 140, label, size=18)
    page.text(170, 140, number, size=18)
    if random.random() < 0.5:                                       # → two date styles
        page.text(30, 170, f"Date: {day:02d}/{month:02d}/{year}", size=18)
    else:
        page.text(30, 170, f"Date: {EN_MONTHS[month - 1]} {day}, {year}", size=18)
    page.text(30, 196, f"Time: {random.randint(8, 21)}:{random.randint(10, 59)}", size=18)
    page.line(230, 30, 450)

    subtotal, y = 0.0, 245
    for item in random.sample(EN_ITEMS, random.randint(2, 6)):      # → 2 to 6 items
        price = round(random.uniform(1, 60), 2)
        subtotal += price
        page.text(30, y, item, size=17)
        page.text(450, y, money_en(price), size=17, align="right")
        y += 28

    subtotal = round(subtotal, 2)
    tax = round(subtotal * 0.06, 2)
    total = round(subtotal + tax, 2)
    paid = float(int(total) + random.choice([1, 5, 10, 20]))
    symbol, code = random.choice([("$", "USD"), ("RM", "MYR"), ("", None)])
    y += 15
    page.line(y - 8, 30, 450)
    page.text(30, y, "Subtotal", size=18)
    page.text(450, y, money_en(subtotal), size=18, align="right")
    page.text(30, y + 28, "Tax 6%", size=18)
    page.text(450, y + 28, money_en(tax), size=18, align="right")
    page.text(30, y + 60, random.choice(["TOTAL", "Grand Total", "Total"]), size=21, bold=True)
    page.text(450, y + 60, f"{symbol}{money_en(total)}".strip(), size=21, bold=True, align="right")
    page.text(30, y + 95, "Cash", size=18)
    page.text(450, y + 95, money_en(paid), size=18, align="right")
    page.text(30, y + 123, "Change", size=18)
    page.text(450, y + 123, money_en(round(paid - total, 2)), size=18, align="right")
    page.text(30, y + 175, "Thank you, please come again!", size=16)

    truth = {"vendor_name": vendor, "date": f"{year}-{month:02d}-{day:02d}", "invoice_number": number,
             "total": f"{total:.2f}", "currency": code or "", "doc_type": "receipt"}
    return page, truth


def main():
    random.seed(SEED)                                               # → reproducible documents
    OUT_DIR.mkdir(parents=True, exist_ok=True)                      # → create samples/synthetic/ if needed
    rows = []
    documents = [(f"invoice_fr_{i:02d}", make_french_invoice) for i in range(1, 11)] + \
                [(f"receipt_en_{i:02d}", make_english_receipt) for i in range(1, 6)]   # → 10 invoices + 5 receipts
    for i, (name, maker) in enumerate(documents, start=1):
        page, truth = maker(i)
        page.image.save(OUT_DIR / f"{name}.png")                    # → the image
        with open(OUT_DIR / f"{name}_ocr.json", "w", encoding="utf-8") as f:
            json.dump(page.ocr(), f, ensure_ascii=False, indent=2)  # → the OCR result
        rows.append({"file": name, **truth})
    with open(OUT_DIR / "ground_truth.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "doc_type", "vendor_name", "date", "invoice_number",
                                               "total", "currency"])
        writer.writeheader()
        writer.writerows(rows)                                      # → the correct answers
    print(f"{len(rows)} documents written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
