"""Regex baseline for field extraction.

Finds the vendor name, date, invoice number, total and currency in the OCR
output with regular expressions and simple layout rules (keywords, position
on the page). It works on its own as the baseline, and later it checks and
completes the predictions of the trained model.
"""

import re                                    # → regular expressions
import statistics                            # → median, used to group OCR boxes into rows
from datetime import date                    # → to check that a found date really exists


# =============================================================================
# 1. From OCR boxes to rows of text
# =============================================================================

def build_rows(ocr: dict) -> list[str]:
    """Group the OCR boxes into visual rows, from top to bottom.

    EasyOCR returns separate boxes: "Total TTC" and "1 450,00 DH" can be two
    boxes at the same height. Joining boxes that sit on the same line gives
    rows like "Total TTC 1 450,00 DH", which the rules below can read.
    """
    lines = ocr.get("lines") or []                                  # → the OCR boxes (empty list if missing)
    boxes = [l for l in lines if l.get("text", "").strip()]         # → keep only boxes that contain text
    if not boxes:                                                   # → no boxes: fall back on the plain text
        return [r for r in ocr.get("full_text", "").splitlines() if r.strip()]
    if not all(l.get("bbox") for l in boxes):                       # → no positions: one box = one row
        return [l["text"].strip() for l in boxes]

    def top_of(box):                                                # → top edge of a box
        return min(p[1] for p in box["bbox"])

    def bottom_of(box):                                             # → bottom edge of a box
        return max(p[1] for p in box["bbox"])

    def x_left(box):                                                # → left edge of a box
        return min(p[0] for p in box["bbox"])

    def same_row(box, row):                                         # → do the box and the row overlap by at least half?
        row_top = statistics.mean(top_of(b) for b in row)           # → average top of the boxes already in the row
        row_bottom = statistics.mean(bottom_of(b) for b in row)     # → average bottom
        overlap = min(bottom_of(box), row_bottom) - max(top_of(box), row_top)  # → height they share
        smaller = min(bottom_of(box) - top_of(box), row_bottom - row_top)      # → height of the smaller of the two
        return overlap >= 0.5 * smaller                             # → half of the smaller one is shared: same line

    rows, current = [], []                                          # → finished rows, row being built
    for box in sorted(boxes, key=lambda b: (top_of(b) + bottom_of(b)) / 2):  # → go through the boxes from top to bottom
        if current and not same_row(box, current):                  # → not on the current line: start a new row
            rows.append(current)                                    # → close the current row
            current = []
        current.append(box)                                         # → add the box to the current row
    if current:                                                     # → close the last row
        rows.append(current)

    return [" ".join(b["text"].strip() for b in sorted(row, key=x_left)) for row in rows]  # → each row: its boxes left to right


OCR_DIGIT_FIXES = [                                                # → letters OCR often reads instead of digits
    (re.compile(r"(?<=\d)[Oo](?![A-Za-z])|(?<![A-Za-z])[Oo](?=\d)"), "0"),   # → "FA8O697", "2O26", "1O,5O": O touching a digit (not inside a word) is 0
    (re.compile(r"(?<=\d)[I|](?![A-Za-z])|(?<![A-Za-z])[Il|](?=\d)"), "1"),   # → "4I2,00", "I5/01": I touching a digit is 1
    (re.compile(r"(?<![A-Za-z])(RM)[Il|](?=\d)", re.IGNORECASE), r"\g<1>1"),  # → "RMI42.76": I between RM and a digit is 1
]


def fix_ocr_digits(text: str) -> str:
    """Correct the usual OCR confusions inside numbers: 'FA8O697' → 'FA80697', 'RMI42.76' → 'RM142.76'."""
    for pattern, replacement in OCR_DIGIT_FIXES:
        text = pattern.sub(replacement, text)
    return text


# =============================================================================
# 2. Dates
# =============================================================================

MONTHS = {                                   # → month names (French, French abbreviations, English) → number
    "janvier": 1, "janv": 1, "février": 2, "fevrier": 2, "févr": 2, "fevr": 2, "fév": 2, "fev": 2,
    "mars": 3, "avril": 4, "avr": 4, "mai": 5, "juin": 6, "juillet": 7, "juil": 7,
    "août": 8, "aout": 8, "septembre": 9, "sept": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12, "déc": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

NUMERIC_DATE = re.compile(r"(?<![\d./-])(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(?![\d]|[./-]\d)")  # → 03/12/2026, 3-12-26, 03.12.2026
ISO_DATE = re.compile(r"(?<![\d./-])(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})(?![\d]|[./-]\d)")            # → 2026-12-03
DAY_MONTH_YEAR = re.compile(r"\b(\d{1,2})(?:er)?[\s./-]*([A-Za-zÀ-ÿ]{3,9})\.?[\s./-]*(\d{4})\b")      # → 3 décembre 2026, 1er mars 2026, 03 Dec 2026, 15-JAN-2019
MONTH_DAY_YEAR = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})\b")                       # → December 3, 2026 / Dec 12 2026

DATE_KEYWORDS = ("date", " le ", "émise", "emise", "issued")                                 # → words that announce the document's date
OTHER_DATE_KEYWORDS = ("échéance", "echeance", "due", "expir", "valid", "livraison", "delivery")  # → other dates we do not want


def month_number(word: str):
    """Turn a month name into its number, or None if it is not a month."""
    w = word.lower().strip(".")                                     # → lower case, no dot ("Déc." → "déc")
    if w in MONTHS:                                                 # → exact name or abbreviation
        return MONTHS[w]
    if w[:3] in MONTHS and w[:3].isascii():                         # → English full name: "December" → "dec"
        return MONTHS[w[:3]]
    return None                                                     # → not a month


def make_date(year: int, month: int, day: int):
    """Return the date as 'YYYY-MM-DD', or None if it does not exist."""
    if year < 100:                                                  # → two-digit year: 26 → 2026
        year += 2000
    if not 1990 <= year <= 2100:                                    # → a year this far off is not a document date
        return None
    try:
        return date(year, month, day).isoformat()                   # → date() fails on 31/02 or month 13
    except ValueError:
        return None


def dates_in(row: str) -> list[str]:
    """All valid dates written in one row, as 'YYYY-MM-DD'."""
    found = []
    for d, m, y in NUMERIC_DATE.findall(row):                       # → day first, as in French and Malaysian receipts
        d, m, y = int(d), int(m), int(y)
        if m > 12 and d <= 12:                                      # → 12/25/2026 can only be month/day: swap
            d, m = m, d
        found.append(make_date(y, m, d))
    for y, m, d in ISO_DATE.findall(row):                           # → year first
        found.append(make_date(int(y), int(m), int(d)))
    for d, name, y in DAY_MONTH_YEAR.findall(row):                  # → "3 décembre 2026"
        m = month_number(name)
        if m:
            found.append(make_date(int(y), m, int(d)))
    for name, d, y in MONTH_DAY_YEAR.findall(row):                  # → "December 3, 2026"
        m = month_number(name)
        if m:
            found.append(make_date(int(y), m, int(d)))
    return [f for f in found if f]                                  # → drop the impossible ones (None)


def find_date(rows: list[str]) -> dict:
    """The document's date: preferably the one next to the word "date"."""
    candidates = []                                                 # → (score, row number, date)
    for i, row in enumerate(rows):
        low = f" {row.lower()} "                                    # → lower case, with spaces so " le " also matches at the edges
        for found in dates_in(row):
            if any(k in low for k in OTHER_DATE_KEYWORDS):          # → due date, delivery date...: least likely
                score = 1
            elif any(k in low for k in DATE_KEYWORDS):              # → "Date : 03/12/2026", "Casablanca, le 3 décembre 2026"
                score = 3
            else:                                                   # → a date with no label
                score = 2
            candidates.append((score, i, found))
    if not candidates:
        return {"value": None, "confidence": 0.0, "source": None}
    best = max(candidates, key=lambda c: (c[0], -c[1]))             # → highest score, then the highest on the page
    confidence = {3: 0.95, 2: 0.8, 1: 0.5}[best[0]]                 # → how sure we are, from the score
    return {"value": best[2], "confidence": confidence, "source": "regex"}


# =============================================================================
# 3. Invoice number
# =============================================================================

NUMBER_VALUE = r"([A-Z0-9][A-Z0-9/_.-]*\d[A-Z0-9/_.-]*)"             # → letters, digits, - / _ . with at least one digit

INVOICE_NUMBER = re.compile(
    r"\b(?:facture|invoice|bill|receipt|re[çc]u|ticket|document|doc)\s*"  # → the kind of document
    r"(?:(?:n\s?[°ºo*'\"?]?\.?|num(?:[ée]ro)?\.?|number|#)\s*[:-]?|[:#])\s*"  # → "N°", "No.", "N*" or "N?" (OCR), "numéro", "#", or just ":"
    + NUMBER_VALUE,
    re.IGNORECASE,
)
INVOICE_NUMBER_REVERSED = re.compile(
    r"\b(?:n\s?[°ºo*'\"?]?\.?|num(?:[ée]ro)?\.?)\s*(?:de\s+)?(?:la\s+)?(?:facture|invoice)\s*[:-]?\s*"  # → "N° de facture :", "Numéro facture"
    + NUMBER_VALUE,
    re.IGNORECASE,
)


LABEL_AT_END = re.compile(                                          # → a row that ends with a number label and no value
    r"\b(?:facture|invoice|bill|receipt|re[çc]u|ticket|document)\s*(?:n\s?[°ºo*'\"?]?\.?|num(?:[ée]ro)?\.?|number|#|:)\s*[:#-]?\s*$",
    re.IGNORECASE,
)


def number_in(text: str):
    """The invoice number written in a text after its label, or None."""
    for pattern in (INVOICE_NUMBER_REVERSED, INVOICE_NUMBER):       # → try "N° de facture" first, it is more specific
        match = pattern.search(text)
        if not match:
            continue
        value = match.group(1).rstrip("./-_")                       # → remove punctuation stuck at the end
        if not dates_in(value):                                     # → "Invoice: 03/12/2026" is a date, not a number
            return value
    return None


def find_invoice_number(rows: list[str]) -> dict:
    """The invoice or receipt number, found after its label."""
    for i, row in enumerate(rows):                                  # → from top to bottom
        value = number_in(row)                                      # → label and value on the same row
        if value:
            return {"value": value, "confidence": 0.9, "source": "regex"}
        if LABEL_AT_END.search(row) and i + 1 < len(rows):          # → label alone (tilted scan): the value is on the next row
            value = number_in(f"{row} {rows[i + 1]}")
            if value:
                return {"value": value, "confidence": 0.8, "source": "regex"}
    return {"value": None, "confidence": 0.0, "source": None}


# =============================================================================
# 4. Total and currency
# =============================================================================

AMOUNT = re.compile(
    r"(?<![\d.,])"                                                  # → not in the middle of another number
    r"(\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+(?:[.,]\d{1,2})?"          # → with thousands: 1 450,00 / 1.450,00 / 1,450.00
    r"|\d+(?:[.,]\d{1,2})?)"                                        # → without: 1450.00 / 87,90 / 9.00
    r"(?![\d])"                                                     # → and the number really ends here
)

TOTAL_KEYWORDS = [                                                  # → label → how likely it is the final amount to pay
    ("net à payer", 100), ("net a payer", 100), ("total à payer", 95), ("total a payer", 95),
    ("total ttc", 95), ("montant ttc", 95), ("grand total", 90), ("amount due", 90),
    ("total due", 90), ("rounded total", 90), ("total including", 90), ("total incl", 90),
    ("total", 50), ("montant", 30), ("amount", 30),
]
NOT_TOTAL_KEYWORDS = (                                              # → labels of amounts that are NOT the total
    "sous-total", "sous total", "subtotal", "sub total", "sub-total", "total ht", "montant ht",
    "remise", "discount", "change", "rendu", "cash", "espèces", "especes", "excl", "rounding",
    "qté", "qty", "quantité", "quantity", "articles", "items",
)
TAX_WORDS = ("tva", "tax", "vat", "gst")                            # → a tax line, unless it says the tax is included

CURRENCIES = [                                                      # → how each currency is written → its code
    (re.compile(r"(?<![a-z])(?:dhs?|mad|dirhams?)(?![a-z])", re.IGNORECASE), "MAD"),  # → no letter just before or after,
    (re.compile(r"€|(?<![a-z])euros?(?![a-z])|(?<![a-z])eur(?![a-z])", re.IGNORECASE), "EUR"),  # → so "1450DH" and "RM9.00"
    (re.compile(r"\$|(?<![a-z])usd(?![a-z])", re.IGNORECASE), "USD"),                  # → match, but not "MADE" or
    (re.compile(r"£|(?<![a-z])gbp(?![a-z])", re.IGNORECASE), "GBP"),                   # → "fournisseur"
    (re.compile(r"(?<![a-z])(?:rm|myr)(?![a-z])", re.IGNORECASE), "MYR"),
]


def parse_amount(text: str):
    """Turn a written amount into a number: '1 450,00' → 1450.0, '1,450.00' → 1450.0."""
    s = re.sub(r"[ \u00a0\u202f]", "", text)                        # → remove spaces used as thousands separators
    if "," in s and "." in s:                                       # → both: the last one is the decimal separator
        if s.rfind(",") > s.rfind("."):                             # → 1.450,00 (French)
            s = s.replace(".", "").replace(",", ".")
        else:                                                       # → 1,450.00 (English)
            s = s.replace(",", "")
    elif "," in s:                                                  # → only commas
        if re.search(r",\d{1,2}$", s):                              # → 87,90: decimal comma
            s = s.replace(",", ".")
        else:                                                       # → 1,450: thousands comma
            s = s.replace(",", "")
    elif "." in s:                                                  # → only dots
        if not (s.count(".") == 1 and re.search(r"\.\d{1,2}$", s)): # → 1.450 or 1.450.000: thousands dots
            s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def total_score(row: str) -> int:
    """How likely this row holds the total to pay (0 = not at all)."""
    low = row.lower()
    if any(k in low for k in NOT_TOTAL_KEYWORDS):                   # → subtotal, discount, change...: never the total
        return 0
    if any(t in low for t in TAX_WORDS) and not any(k in low for k in ("ttc", "incl")):  # → "TVA 20 %": a tax line
        return 0
    for keyword, score in TOTAL_KEYWORDS:                           # → ordered from most to least specific
        if keyword in low:
            return score
    return 0


def find_currency(text: str):
    """The currency code written in a text, or None."""
    for pattern, code in CURRENCIES:
        if pattern.search(text):
            return code
    return None


def find_total(rows: list[str]) -> dict:
    """The total to pay: the amount on the best "total" row."""
    candidates = []                                                 # → (score, amount, row it was read from)
    for i, row in enumerate(rows):
        score = total_score(row)
        if not score:
            continue
        amounts = [parse_amount(a) for a in AMOUNT.findall(row)]    # → every amount on this row
        source_row = row
        if not any(amounts) and i + 1 < len(rows):                  # → label alone on its row: the amount is often just below
            amounts = [parse_amount(a) for a in AMOUNT.findall(rows[i + 1])]
            source_row = rows[i + 1]
        amounts = [a for a in amounts if a]                         # → drop what could not be read
        if amounts:
            candidates.append((score, amounts[-1], source_row))     # → the last amount on the row (the value column)

    if candidates:
        score, value, source_row = max(candidates, key=lambda c: (c[0], c[1]))  # → best label, then the biggest amount
        confidence = 0.9 if score >= 90 else 0.75 if score >= 50 else 0.5
    else:                                                           # → no "total" label at all
        decimals = [parse_amount(a) for row in rows for a in AMOUNT.findall(row) if re.search(r"[.,]\d{2}$", a)]  # → amounts with cents
        decimals = [d for d in decimals if d]
        if not decimals:
            return {"value": None, "currency": None, "confidence": 0.0, "source": None}
        value, source_row, confidence = max(decimals), "", 0.4      # → guess: the biggest amount on the document

    currency = find_currency(source_row) or find_currency("\n".join(rows))  # → currency on the total row, else anywhere
    return {"value": round(value, 2), "currency": currency, "confidence": confidence, "source": "regex"}


# =============================================================================
# 5. Vendor name
# =============================================================================

VENDOR_LABEL = re.compile(
    r"(?:fournisseur|vendeur|émetteur|emetteur|vendor|seller|raison sociale)\s*[:-]\s*(.+)",  # → "Fournisseur : Atlas SARL"
    re.IGNORECASE,
)
COMPANY_WORDS = re.compile(                                         # → words that show a row is a company name
    r"\b(?:sarl|sarlau|sas|sasu|eurl|s\.a\.?|sa|ltd|limited|inc|llc|gmbh|sdn\s*bhd|bhd|plc|co\.?|company|corp"
    r"|soci[ée]t[ée]|ste|store|market|supermarch[ée]|restaurant|caf[ée]|cafe|pharmacie|h[ôo]tel|imprimerie"
    r"|librairie|bakery|boulangerie|shop|boutique|distribution|services?)\b",
    re.IGNORECASE,
)
NOT_VENDOR = re.compile(                                            # → rows that cannot be the vendor's name
    r"facture|invoice|receipt|re[çc]u|ticket|date|t[ée]l|phone|fax|e-?mail|@|www|http|adresse|address"
    r"|\bice\b|\brc\b|\bif\b|patente|\bcnss\b|client|customer|bill to|factur[ée] [àa]|destinataire|n[°º]"
    r"|\brue\b|\bavenue\b|\bav\.|\bbd\b|boulevard|street|\broad\b|quartier|r[ée]sidence|\bimm\b|\b[ée]tage\b|\bbp\b",  # → address words
    re.IGNORECASE,
)
TITLE_WORDS = re.compile(r"\b(?:facture|invoice|receipt|re[çc]u|ticket de caisse|tax invoice)\b", re.IGNORECASE)  # → document titles


def clean_name(text: str) -> str:
    """Tidy a name: single spaces, no punctuation at the ends."""
    return re.sub(r"\s+", " ", text).strip(" :-,.|")


def find_vendor_name(rows: list[str]) -> dict:
    """The company that issued the document, usually written at the top."""
    for row in rows:                                                # → 1. an explicit label: "Fournisseur : ..."
        match = VENDOR_LABEL.search(row)
        if match:
            return {"value": clean_name(match.group(1)), "confidence": 0.9, "source": "regex"}

    top = [clean_name(TITLE_WORDS.sub(" ", row)) for row in rows[:6]]  # → first rows, without a title like "FACTURE" on the same line
    for row in top:                                                 # → 2. a row with a company word (SARL, Ltd, Store...)
        if row and COMPANY_WORDS.search(row) and not NOT_VENDOR.search(row):
            return {"value": row, "confidence": 0.8, "source": "regex"}

    for row in top[:4]:                                             # → 3. the first row that is mostly letters
        letters = sum(c.isalpha() for c in row)
        if len(row) >= 3 and letters / len(row) >= 0.6 and not NOT_VENDOR.search(row):
            return {"value": row, "confidence": 0.5, "source": "regex"}

    return {"value": None, "confidence": 0.0, "source": None}


# =============================================================================
# 6. Document type and everything together
# =============================================================================

def detect_doc_type(rows: list[str]) -> str:
    """'invoice', 'receipt' or 'unknown', from the words on the document."""
    text = " ".join(rows).lower()
    if re.search(r"facture|invoice", text):
        return "invoice"
    if re.search(r"re[çc]u|receipt|ticket|cash bill|caisse", text):
        return "receipt"
    return "unknown"


def extract_with_rules(rows: list[str]) -> dict:
    """Run every rule and return the four fields in the agreed format."""
    rows = [fix_ocr_digits(row) for row in rows]                    # → correct OCR confusions inside numbers first
    return {
        "vendor_name": find_vendor_name(rows),
        "date": find_date(rows),
        "invoice_number": find_invoice_number(rows),
        "total": find_total(rows),
    }
