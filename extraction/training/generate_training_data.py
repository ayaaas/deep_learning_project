"""Generate labelled French invoices and receipts to train and test the extraction model.

SROIE, the dataset the model was first fine-tuned on, only contains Malaysian
receipts in English, so the model did poorly on French invoices (domain
shift). This script creates varied French invoices and receipts in which the
position of every field is known, so each word gets its label automatically:
COMPANY, ADDRESS, DATE, TOTAL, INVOICE_NUMBER or O (other).

Two separate sets keep the evaluation fair:
  - train:    label wordings, layouts and vendor names used for training;
  - held-out: other wordings ("Total à régler", "Référence", "Date d'émission"...),
              another layout for the reference block, and other vendor names.
              The model never trains on them and the regex rules were never
              written for them.

Outputs, from the project root (python -m extraction.training.generate_training_data):
  extraction/training/synthetic/train.jsonl    training documents (words, boxes, labels)
  extraction/training/synthetic/heldout.jsonl  held-out documents (words, boxes, labels, correct fields)
  samples/heldout/                             held-out images, scans and tilted photos, with
                                               ground_truth.csv, to test the full pipeline with real OCR
"""

import argparse                              # → command-line options
import csv                                   # → ground_truth.csv
import json                                  # → the .jsonl files
import random                                # → all the variation comes from a seeded random generator
import unicodedata                           # → to remove accents (OCR-like noise)
from pathlib import Path                     # → file paths

from PIL import Image, ImageDraw, ImageFont  # → to measure and draw text

from extraction.model import LABEL2ID, ocr_to_words   # → the same labels and the same word boxes as the application

ROOT = Path(__file__).resolve().parents[2]                     # → the project root
DATA_DIR = ROOT / "extraction" / "training" / "synthetic"      # → .jsonl files
IMAGES_DIR = ROOT / "samples" / "heldout"                      # → held-out images

# Vendors already used in samples/synthetic/: kept out of training so those documents stay a test.
EXISTING_VENDORS = {"Atlas Fournitures SARL", "Bureau Plus Maroc SARL", "TechnoServ SARLAU", "Imprimerie Al Amal",
                    "Société Nadir Distribution", "Global Electro SA", "Pharmacie Ennour", "Restaurant Le Jardin",
                    "Librairie Les Oliviers", "Café des Arts"}

# Everything that differs between the two sets.
VOCAB = {
    "train": {
        "vendor_first": ["Atlas", "Bureau", "Techno", "Imprimerie", "Société", "Global", "Pharmacie", "Restaurant",
                         "Librairie", "Café", "Garage", "Boulangerie", "Agence", "Cabinet", "Clinique", "Optique",
                         "Électro", "Quincaillerie", "Papeterie", "Hôtel"],
        "vendor_second": ["Al Amal", "Ennour", "Les Oliviers", "du Centre", "Moderne", "Tazi", "Bennani", "El Fath",
                          "Assalam", "Marrakech", "Riad", "Zahra", "Anfa", "Agdal", "Majorelle", "Hassan", "Oasis"],
        "vendor_suffix": ["SARL", "SA", "SARLAU", "& Fils", "Distribution", "Services", "Maroc", "", "", ""],
        "number_label": ["Facture N° :", "N° de facture :", "Facture n°", "N° facture :", "Facture No.", "N° :",
                         "Num. facture :", "Facture :", "No :"],
        "date_label": ["Date :", "Date de facture :", "Date facture :", "Le", "Fait le", "Date de la facture :"],
        "total_label": ["Total TTC", "Net à payer", "Montant TTC", "Total à payer", "Montant total TTC", "TOTAL TTC"],
        "ht_label": ["Total HT", "Montant HT", "Sous-total HT"],
        "tax_label": ["TVA {r} %", "TVA ({r}%)", "T.V.A {r}%"],
        "client_label": ["Client :", "Facturé à :", "Destinataire :"],
        "receipt_title": ["TICKET DE CAISSE", "REÇU", "Ticket"],
        "receipt_number": ["Ticket N°", "N° ticket :", "Reçu n°"],
        "receipt_total": ["TOTAL", "Total", "TOTAL TTC", "A PAYER"],
        "info_styles": ["inline", "inline", "stacked"],         # → label beside its value, or label above it
    },
    "heldout": {
        "vendor_first": ["Atelier", "Maison", "Comptoir", "Dar", "Les Délices", "Studio", "Entreprise", "Menuiserie",
                         "Droguerie", "Bazar", "Salon", "Épicerie"],
        "vendor_second": ["Nour", "Saadi", "du Sud", "d'Anfa", "El Kitab", "Yasmine", "Chraibi", "Andalous",
                          "Ouarzazate", "Lamrani", "Kenza", "Ifrane"],
        "vendor_suffix": ["", "", "", "SARL", "et Cie", "Import Export"],
        "number_label": ["Référence :", "Réf. :", "Numéro :", "Pièce n°"],
        "date_label": ["Date d'émission :", "Établie le", "Émise le", "Date d'édition :"],
        "total_label": ["Total à régler", "Somme à payer", "Montant dû", "Reste à payer"],
        "ht_label": ["Base HT", "Total hors taxes"],
        "tax_label": ["TVA", "Taxe {r} %"],
        "client_label": ["Adressé à :", "Doit :"],
        "receipt_title": ["NOTE", "Bon"],
        "receipt_number": ["Transaction n°", "Opération :"],
        "receipt_total": ["Somme due", "Montant à régler"],
        "info_styles": ["table"],                               # → a reference block on the right, labels above values
    },
}
CITIES = ["Casablanca", "Rabat", "Marrakech", "Tanger", "Fès", "Agadir", "Meknès", "Oujda", "Kénitra", "Tétouan"]
STREETS = ["Rue Ibn Sina", "Bd Mohammed V", "Avenue Hassan II", "Rue de Fès", "Bd Zerktouni", "Rue Allal Ben Abdellah",
           "Avenue des FAR", "Rue Abou Bakr", "Quartier Maârif"]
CLIENTS = ["Ste Ouarzazate Services", "Cabinet Benali", "École Les Palmiers", "Hôtel Riad Salam", "M. Karim Alaoui",
           "Mme Salma Idrissi", "Groupe Scolaire Al Ikhlass", "Clinique Atlas"]
ITEMS = ["Ramette papier A4", "Cartouche d'encre", "Classeur", "Stylos (boîte)", "Clé USB 32 Go", "Câble HDMI",
         "Agenda 2027", "Calculatrice", "Chaise de bureau", "Lampe LED", "Main d'oeuvre", "Déplacement", "Pneu 205/55",
         "Vidange", "Consultation", "Pain complet", "Thé vert", "Café moulu", "Huile d'olive 1L", "Savon", "Peinture 5L",
         "Câble électrique", "Ampoule", "Cahier", "Toner laser"]
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
          "novembre", "décembre"]
FONTS = {                                                       # → font families, with fallbacks for Windows
    "sans": (["DejaVuSans.ttf", "arial.ttf"], ["DejaVuSans-Bold.ttf", "arialbd.ttf"]),
    "condensed": (["DejaVuSansCondensed.ttf", "arialn.ttf"], ["DejaVuSansCondensed-Bold.ttf", "arialnb.ttf"]),
    "serif": (["DejaVuSerif.ttf", "times.ttf"], ["DejaVuSerif-Bold.ttf", "timesbd.ttf"]),
    "free": (["FreeSans.ttf", "verdana.ttf"], ["FreeSansBold.ttf", "verdanab.ttf"]),
    "mono": (["DejaVuSansMono.ttf", "cour.ttf"], ["DejaVuSansMono-Bold.ttf", "courbd.ttf"]),
}
_FONT_CACHE = {}


def font(family: str, size: int, bold: bool = False):
    """A TrueType font of this family (cached), or Pillow's own if none is installed."""
    key = (family, size, bold)
    if key not in _FONT_CACHE:
        loaded = None
        for name in FONTS[family][1 if bold else 0]:            # → try each file name of the family
            try:
                loaded = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        _FONT_CACHE[key] = loaded or ImageFont.load_default(size=size)
    return _FONT_CACHE[key]


# =============================================================================
# 1. A document that remembers every phrase drawn on it, and the label of each word
# =============================================================================

class Document:
    """A page with text phrases. Each phrase is one OCR box; each of its words has a label."""

    def __init__(self, width: int, height: int, family: str, draw: bool):
        self.width, self.height, self.family = width, height, family
        self.image = Image.new("RGB", (width, height), "white") if draw else None   # → only drawn for test images
        self.pen = ImageDraw.Draw(self.image if draw else Image.new("RGB", (1, 1)))  # → also used to measure text
        self.phrases = []                                       # → [(text, bbox, word_labels)]

    def text(self, x, y, parts, size=18, bold=False, align="left", label=None):
        """Write a phrase. parts: a string, or a list of (text, label) pieces of one phrase."""
        if isinstance(parts, str):
            parts = [(parts, label)]
        full = " ".join(p.strip() for p, _ in parts if p.strip())   # → the phrase as the OCR would read it
        if not full:
            return 0
        tags = []
        for piece, kind in parts:                               # → one label per word, B- on the first word of an entity
            for i, _ in enumerate(piece.split()):
                tags.append("O" if not kind else ("B-" if i == 0 else "I-") + kind)
        f = font(self.family, size, bold)
        left, top, right, bottom = self.pen.textbbox((0, 0), full, font=f)   # → size of the phrase
        width = right - left
        if align == "right":
            x -= width
        elif align == "center":
            x -= width // 2
        if self.image is not None:
            self.pen.text((x, y), full, fill="black", font=f)
        self.phrases.append((full, [x + left, y + top, x + right, y + bottom], tags))
        return width

    def measure(self, text, size=18, bold=False) -> int:
        """Width of a text, without writing it."""
        left, _, right, _ = self.pen.textbbox((0, 0), text, font=font(self.family, size, bold))
        return right - left

    def line(self, y, x1, x2):
        if self.image is not None:
            self.pen.line([(x1, y), (x2, y)], fill="black", width=2)

    def ocr_and_tags(self, rng=None, jitter=0) -> tuple[dict, list[str]]:
        """The phrases in the run_ocr() format, and the label of each word in the same order.

        jitter moves each box a little, like a real OCR. Like run_ocr(), the
        lines are sorted from top to bottom, so the model sees the words in the
        same order as in the application.
        """
        lines = []
        for text, (x0, y0, x1, y1), phrase_tags in self.phrases:
            if rng and jitter:
                dx, dy = rng.randint(-jitter, jitter), rng.randint(-jitter, jitter)
                x0, x1, y0, y1 = x0 + dx, x1 + dx + rng.randint(-jitter, jitter), y0 + dy, y1 + dy
            lines.append(({"text": text, "bbox": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "confidence": 1.0}, phrase_tags))
        lines.sort(key=lambda pair: min(p[1] for p in pair[0]["bbox"]))   # → same sort as run_ocr()
        ocr = {"lines": [l for l, _ in lines], "full_text": "\n".join(l["text"] for l, _ in lines)}
        return ocr, [t for _, phrase_tags in lines for t in phrase_tags]


# =============================================================================
# 2. Random content
# =============================================================================

def vendor_name(rng, vocab) -> str:
    while True:
        name = " ".join(p for p in (rng.choice(vocab["vendor_first"]), rng.choice(vocab["vendor_second"]),
                                    rng.choice(vocab["vendor_suffix"])) if p)
        if name not in EXISTING_VENDORS:                        # → keep samples/synthetic/ out of training
            return name


def money(value: float, style: str) -> str:
    """1 450,00 / 1450,00 / 1.450,00."""
    plain = f"{value:,.2f}"
    if style == "space":
        return plain.replace(",", " ").replace(".", ",")
    if style == "dot":
        return plain.replace(",", "X").replace(".", ",").replace("X", ".")
    return plain.replace(",", "").replace(".", ",")


def date_text(rng, day, month, year) -> str:
    """The date in one of the usual French formats."""
    return rng.choice([f"{day:02d}/{month:02d}/{year}", f"{day:02d}-{month:02d}-{year}", f"{day:02d}.{month:02d}.{year}",
                       f"{year}-{month:02d}-{day:02d}", f"{day} {MONTHS[month - 1]} {year}", f"{day:02d}/{month:02d}/{year % 100:02d}"])


def invoice_number(rng, year) -> str:
    return rng.choice([f"F-{year}-{rng.randint(1, 9999):04d}", f"{year}/{rng.randint(1, 900)}", f"FA{rng.randint(10000, 99999)}",
                       f"FAC-{rng.randint(1000, 99999)}", f"{rng.randint(100, 999)}/{year % 100:02d}", f"INV{rng.randint(1000, 9999)}"])


# =============================================================================
# 3. Invoices
# =============================================================================

def make_invoice(rng, split: str, draw: bool = False):
    """A French invoice and its correct fields."""
    vocab = VOCAB[split]
    doc = Document(827, 1169, rng.choice(list(FONTS)), draw)
    vendor = vendor_name(rng, vocab)
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.choice([2024, 2025, 2026])
    number = invoice_number(rng, year)
    currency_text, currency = rng.choice([("DH", "MAD"), ("MAD", "MAD"), ("Dhs", "MAD"), ("€", "EUR"), ("EUR", "EUR"), ("", "")])
    style = rng.choice(["space", "none", "dot"])
    size = rng.randint(16, 21)                                  # → body text size
    ox, oy = rng.randint(30, 70), rng.randint(30, 70)           # → page margins
    city = rng.choice(CITIES)

    # Header: vendor name and address, on the left, centred or on the right
    header = rng.choice(["left", "left", "center"]) if split == "train" else rng.choice(["left", "right"])
    hx = {"left": ox, "center": 413, "right": 827 - ox}[header]
    vendor_width = doc.text(hx, oy, vendor, size=size + rng.randint(6, 12), bold=True, align=header, label="COMPANY")
    y = oy + size + 22
    doc.text(hx, y, f"{rng.randint(1, 250)}, {rng.choice(STREETS)}", size=size - 2, align=header, label="ADDRESS")
    y += size + 6
    doc.text(hx, y, f"{rng.randint(10, 90)}000 {city}", size=size - 2, align=header, label="ADDRESS")
    y += size + 6
    doc.text(hx, y, f"Tél : 05 {rng.randint(22, 39)} {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}", size=size - 3, align=header)
    if rng.random() < 0.6:
        y += size + 4
        doc.text(hx, y, f"ICE : {rng.randint(10 ** 14, 10 ** 15 - 1)}", size=size - 3, align=header)
    title = rng.choice(["FACTURE", "Facture", "FACTURE"])
    vendor_right = hx + (vendor_width // 2 if header == "center" else vendor_width)
    if header != "right" and vendor_right < 827 - ox - doc.measure(title, size + 12, True) - 25:   # → room at the top right
        doc.text(827 - ox, oy + 10, title, size=size + 12, bold=True, align="right")
    elif header != "right":                                     # → long vendor name: title on its own line, on the right
        y += size + 20
        doc.text(827 - ox, y, title, size=size + 12, bold=True, align="right")
    else:                                                       # → vendor on the right: title on the left, under the header
        y += size + 20
        doc.text(ox, y, title, size=size + 12, bold=True)

    # Reference block: invoice number and date
    date_shown = date_text(rng, day, month, year)
    number_label, date_label = rng.choice(vocab["number_label"]), rng.choice(vocab["date_label"])
    info = rng.choice(vocab["info_styles"])
    y = max(y, oy + 90) + rng.randint(40, 70)
    if info == "table":                                         # → held-out: two columns, labels above values, on the right
        date_col = max(doc.measure(date_shown, size), doc.measure(date_label.rstrip(" :"), size - 1, True))
        x2 = 827 - ox - date_col                                # → date column ends at the right margin
        x1 = x2 - 40 - max(doc.measure(number, size), doc.measure(number_label.rstrip(" :"), size - 1, True))
        doc.text(x1, y, number_label.rstrip(" :"), size=size - 1, bold=True)
        doc.text(x2, y, date_label.rstrip(" :"), size=size - 1, bold=True)
        doc.text(x1, y + size + 10, number, size=size, label="INVOICE_NUMBER")
        doc.text(x2, y + size + 10, date_shown, size=size, label="DATE")
        y_client, client_x = y, ox                              # → client block on the left, beside the table
    elif info == "stacked":                                     # → labels above their values, on the left
        doc.text(ox, y, number_label.rstrip(" :"), size=size - 1, bold=True)
        doc.text(ox, y + size + 8, number, size=size, label="INVOICE_NUMBER")
        doc.text(ox + 200, y, date_label.rstrip(" :"), size=size - 1, bold=True)
        doc.text(ox + 200, y + size + 8, date_shown, size=size, label="DATE")
        y_client, client_x = y, None
    else:                                                       # → label and value on the same line
        if rng.random() < 0.5:
            width = doc.text(ox, y, number_label, size=size, bold=True)
            doc.text(ox + width + rng.randint(10, 40), y, number, size=size, label="INVOICE_NUMBER")
        else:
            doc.text(ox, y, [(number_label, None), (number, "INVOICE_NUMBER")], size=size)
        if date_label == "Le":                                  # → "Casablanca, le 3 mars 2026"
            doc.text(ox, y + size + 14, [(f"{city}, le", None), (date_shown, "DATE")], size=size)
        elif rng.random() < 0.5:
            width = doc.text(ox, y + size + 14, date_label, size=size, bold=True)
            doc.text(ox + width + rng.randint(10, 40), y + size + 14, date_shown, size=size, label="DATE")
        else:
            doc.text(ox, y + size + 14, [(date_label, None), (date_shown, "DATE")], size=size)
        y_client, client_x = y, None
    reference_right = max(box[2] for _, box, _ in doc.phrases[-4:])   # → right edge of the reference lines
    if rng.random() < 0.5:                                      # → a due date, which must NOT be taken for the date
        due = f"{min(day + 15, 28):02d}/{month:02d}/{year}"
        doc.text(ox, y + 2 * size + 30, f"{rng.choice(['Échéance :', 'Date d’échéance :', 'À payer avant le'])} {due}", size=size - 2)
    client_label, client = rng.choice(vocab["client_label"]), rng.choice(CLIENTS)
    if client_x is None:                                        # → client block on the right, or under the reference lines if no room
        client_width = max(doc.measure(client_label, size - 1, True), doc.measure(client, size))
        client_x = 827 - ox - client_width - rng.randint(0, 60)
        if client_x < reference_right + 30:
            client_x, y_client = max(ox, 827 - ox - client_width), max(box[3] for _, box, _ in doc.phrases) + 20
    doc.text(client_x, y_client, client_label, size=size - 1, bold=True)
    doc.text(client_x, y_client + size + 8, client, size=size)

    # Items table
    y = max(y + 3 * size + 70, max(box[3] for _, box, _ in doc.phrases) + 40)   # → below everything written so far
    doc.line(y, ox, 827 - ox)
    doc.text(ox, y + 10, rng.choice(["Désignation", "Description", "Article"]), size=size - 1, bold=True)
    doc.text(430, y + 10, "Qté", size=size - 1, bold=True)
    doc.text(640, y + 10, rng.choice(["P.U.", "Prix unit."]), size=size - 1, bold=True, align="right")
    doc.text(827 - ox, y + 10, rng.choice(["Montant", "Total"]), size=size - 1, bold=True, align="right")
    y += size + 30
    total_ht = 0.0
    for item in rng.sample(ITEMS, rng.randint(1, 7)):
        qty, price = rng.randint(1, 12), round(rng.uniform(5, 2500), 2)
        amount = round(qty * price, 2)
        total_ht += amount
        doc.text(ox, y, item, size=size - 1)
        doc.text(450, y, str(qty), size=size - 1)
        doc.text(640, y, money(price, style), size=size - 1, align="right")
        doc.text(827 - ox, y, money(amount, style), size=size - 1, align="right")
        y += size + rng.randint(10, 18)

    # Totals
    total_ht = round(total_ht, 2)
    discount = round(total_ht * rng.choice([0.05, 0.1]), 2) if rng.random() < 0.2 else 0.0
    rate = rng.choice([20, 20, 20, 10, 14, 7])
    tax = round((total_ht - discount) * rate / 100, 2)
    ttc = round(total_ht - discount + tax, 2)
    y += 25
    lx = 827 - ox - rng.randint(400, 440)                       # → room for a long label and a long amount
    doc.line(y - 8, lx, 827 - ox)
    doc.text(lx, y, rng.choice(vocab["ht_label"]), size=size)
    doc.text(827 - ox, y, money(total_ht, style), size=size, align="right")
    if discount:
        y += size + 14
        doc.text(lx, y, rng.choice(["Remise", "Remise 10 %"]), size=size)
        doc.text(827 - ox, y, f"-{money(discount, style)}", size=size, align="right")
    y += size + 14
    doc.text(lx, y, rng.choice(vocab["tax_label"]).format(r=rate), size=size)
    doc.text(827 - ox, y, money(tax, style), size=size, align="right")
    y += size + 16
    total_label = rng.choice(vocab["total_label"])
    needed = doc.measure(total_label, size + 2, True) + doc.measure(f"{money(ttc, style)} {currency_text}", size + 2, True) + 30
    doc.text(min(lx, 827 - ox - needed), y, total_label, size=size + 2, bold=True)   # → move left if the label and amount would touch
    amount_parts = [(money(ttc, style), "TOTAL")] + ([(currency_text, None)] if currency_text else [])
    if rng.random() < 0.5:                                      # → amount and currency in one box, or the currency in its own box
        doc.text(827 - ox, y, amount_parts, size=size + 2, bold=True, align="right")
    else:
        width = doc.text(827 - ox, y, currency_text, size=size + 2, bold=True, align="right") if currency_text else 0
        doc.text(827 - ox - width - (10 if width else 0), y, money(ttc, style), size=size + 2, bold=True, align="right", label="TOTAL")

    # Footer
    footer_y = rng.randint(1030, 1110)
    for text in rng.sample(["Merci de votre confiance.", f"RIB : {rng.randint(10 ** 11, 10 ** 12 - 1)} {rng.randint(1000, 9999)}",
                            "Conditions de paiement : 30 jours", "Arrêtée la présente facture à la somme indiquée ci-dessus."],
                           rng.randint(1, 2)):
        doc.text(ox, footer_y, text, size=size - 4)
        footer_y += size + 2

    truth = {"doc_type": "invoice", "vendor_name": vendor, "date": f"{year}-{month:02d}-{day:02d}",
             "invoice_number": number, "total": f"{ttc:.2f}", "currency": currency}
    return doc, truth


# =============================================================================
# 4. Receipts
# =============================================================================

def make_receipt(rng, split: str, draw: bool = False):
    """A French shop receipt and its correct fields."""
    vocab = VOCAB[split]
    doc = Document(480, 1000, rng.choice(["mono", "mono", "sans", "condensed"]), draw)
    vendor = vendor_name(rng, vocab)
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.choice([2024, 2025, 2026])
    number = f"{rng.randint(1, 99999):05d}"
    size = rng.randint(15, 19)
    vendor_size = size + 5
    while vendor_size > 12 and doc.measure(vendor, vendor_size, True) > 440:   # → long names get a smaller font
        vendor_size -= 1
    doc.text(240, 30, vendor, size=vendor_size, bold=True, align="center", label="COMPANY")
    doc.text(240, 30 + size + 16, f"{rng.randint(1, 250)}, {rng.choice(STREETS)}", size=size - 2, align="center", label="ADDRESS")
    doc.text(240, 30 + 2 * size + 24, rng.choice(CITIES), size=size - 2, align="center", label="ADDRESS")
    doc.text(240, 30 + 3 * size + 40, rng.choice(vocab["receipt_title"]), size=size + 2, bold=True, align="center")
    y = 30 + 4 * size + 70
    doc.text(30, y, [(rng.choice(vocab["receipt_number"]), None), (number, "INVOICE_NUMBER")], size=size)
    y += size + 10
    date_shown = rng.choice([f"{day:02d}/{month:02d}/{year}", f"{day:02d}-{month:02d}-{year % 100:02d}", f"{day:02d}.{month:02d}.{year}"])
    doc.text(30, y, [(rng.choice(["Date :", "Le", ""]), None), (date_shown, "DATE"), (f"{rng.randint(8, 21)}:{rng.randint(10, 59)}", None)], size=size)
    y += size + 30
    doc.line(y - 10, 30, 450)
    total = 0.0
    for item in rng.sample(ITEMS, rng.randint(1, 8)):
        price = round(rng.uniform(2, 180), 2)
        total += price
        doc.text(30, y, item, size=size - 1)
        doc.text(450, y, money(price, "none"), size=size - 1, align="right")
        y += size + 10
    total = round(total, 2)
    paid = float(int(total) + rng.choice([1, 5, 10, 20, 50]))
    y += 10
    doc.line(y - 6, 30, 450)
    doc.text(30, y, rng.choice(vocab["receipt_total"]), size=size + 3, bold=True)
    doc.text(450, y, money(total, "none"), size=size + 3, bold=True, align="right", label="TOTAL")
    doc.text(30, y + size + 18, rng.choice(["Espèces", "Carte bancaire", "CB"]), size=size)
    doc.text(450, y + size + 18, money(paid, "none"), size=size, align="right")
    doc.text(30, y + 2 * size + 30, rng.choice(["Rendu", "Monnaie rendue"]), size=size)
    doc.text(450, y + 2 * size + 30, money(round(paid - total, 2), "none"), size=size, align="right")
    doc.text(240, y + 3 * size + 70, rng.choice(["Merci de votre visite", "A bientôt !"]), size=size - 2, align="center")
    truth = {"doc_type": "receipt", "vendor_name": vendor, "date": f"{year}-{month:02d}-{day:02d}",
             "invoice_number": number, "total": f"{total:.2f}", "currency": ""}
    return doc, truth


# =============================================================================
# 5. OCR-like noise and the training records
# =============================================================================

def strip_accents(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))


def ocr_noise(words: list[str], rng) -> list[str]:
    """Typical OCR mistakes, applied to some words: accents lost, ° misread, O for 0, I for 1."""
    no_accents = rng.random() < 0.3                             # → some documents lose all their accents
    noisy = []
    for word in words:
        if no_accents:
            word = strip_accents(word)
        if "°" in word and rng.random() < 0.5:
            word = word.replace("°", rng.choice(["'", "?", "*", "o", "\"", ""]) or "")
        if any(c.isdigit() for c in word) and rng.random() < 0.04:
            word = word.replace("0", "O", 1)
        if any(c.isdigit() for c in word) and rng.random() < 0.03:
            word = word.replace("1", "I", 1)
        noisy.append(word or "-")
    return noisy


def record(doc: Document, truth: dict, rng, name: str, noise: bool) -> dict:
    """One document as the model sees it: words, 0-1000 boxes from the OCR boxes, and labels."""
    ocr, tags = doc.ocr_and_tags(rng, jitter=3 if noise else 0)
    words, boxes = ocr_to_words(ocr)                            # → exactly what the application computes
    assert len(words) == len(tags), name                        # → one label per word
    if noise:
        words = ocr_noise(words, rng)
    item = {"id": name, "words": words, "bboxes": boxes, "ner_tags": [LABEL2ID[t] for t in tags], "fields": truth}
    if not noise:                                               # → held-out: also the OCR lines, to run every method on it
        item["ocr"] = ocr
    return item


# =============================================================================
# 6. Held-out images (scans and tilted photos) for the real pipeline
# =============================================================================

def tilted_photo(image: Image.Image, rng) -> Image.Image:
    """A photo-like version of a scan: perspective, rotation, background, uneven light, blur."""
    import cv2                                                  # → imported here: only needed for images
    import numpy as np

    page = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = page.shape[:2]
    canvas_w, canvas_h = int(w * 1.35), int(h * 1.3)
    margin_x, margin_y = (canvas_w - w) // 2, (canvas_h - h) // 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[margin_x + rng.uniform(-0.08, 0.08) * w, margin_y + rng.uniform(-0.06, 0.06) * h],
                      [margin_x + w + rng.uniform(-0.08, 0.08) * w, margin_y + rng.uniform(-0.06, 0.06) * h],
                      [margin_x + w + rng.uniform(-0.08, 0.08) * w, margin_y + h + rng.uniform(-0.06, 0.06) * h],
                      [margin_x + rng.uniform(-0.08, 0.08) * w, margin_y + h + rng.uniform(-0.06, 0.06) * h]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    shade = rng.randint(60, 140)
    background = np.full((canvas_h, canvas_w, 3), (shade - 10, shade, shade + 15), dtype=np.uint8)   # → a dark table
    warped = cv2.warpPerspective(page, matrix, (canvas_w, canvas_h), borderMode=cv2.BORDER_TRANSPARENT, dst=background)
    gradient = np.linspace(rng.uniform(0.75, 0.95), 1.0, canvas_w, dtype=np.float32)[None, :, None]   # → uneven light
    warped = np.clip(warped.astype(np.float32) * gradient, 0, 255).astype(np.uint8)
    warped = cv2.GaussianBlur(warped, (3, 3), 0)
    return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))


def write_heldout_images(rng, invoices: int, receipts: int, photos: int):
    """Held-out scans and photos with ground_truth.csv, for evaluate_pipeline.py --set heldout."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, invoices + receipts + 1):
        maker, prefix = (make_invoice, "invoice") if i <= invoices else (make_receipt, "receipt")
        doc, truth = maker(rng, "heldout", draw=True)
        name = f"heldout_{prefix}_{i:02d}"
        doc.image.save(IMAGES_DIR / f"{name}.png")
        rows.append({"file": name, "image": f"{name}.png", "group": "scans", **truth})
        if prefix == "invoice" and i <= photos:                 # → a tilted photo of the first invoices
            photo = f"heldout_photo_{i:02d}"
            tilted_photo(doc.image, rng).save(IMAGES_DIR / f"{photo}.jpg", quality=88)
            rows.append({"file": photo, "image": f"{photo}.jpg", "group": "photos", **truth})
    with open(IMAGES_DIR / "ground_truth.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "image", "group", "doc_type", "vendor_name", "date",
                                               "invoice_number", "total", "currency"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate labelled French invoices and receipts.")
    parser.add_argument("--train", type=int, default=900, help="training documents")
    parser.add_argument("--heldout", type=int, default=200, help="held-out documents (text only, for the notebook)")
    parser.add_argument("--images", action="store_true", help="also write the held-out images to samples/heldout/")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, count, seed, noise in (("train", args.train, args.seed, True), ("heldout", args.heldout, args.seed + 1, False)):
        rng = random.Random(seed)                               # → each set has its own seed: same documents every run
        with open(DATA_DIR / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for i in range(count):
                maker = make_invoice if rng.random() < 0.78 else make_receipt   # → about 4 invoices for 1 receipt
                doc, truth = maker(rng, split)
                f.write(json.dumps(record(doc, truth, rng, f"{split}_{i:04d}", noise), ensure_ascii=False) + "\n")
        print(f"{count} {split} documents written to {DATA_DIR / (split + '.jsonl')}")
    if args.images:
        n = write_heldout_images(random.Random(args.seed + 2), invoices=20, receipts=6, photos=10)
        print(f"{n} held-out images written to {IMAGES_DIR}")


if __name__ == "__main__":
    main()
