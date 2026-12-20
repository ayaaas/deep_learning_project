import cv2
from ocr.engine import run_ocr
from ocr.layout import reorder_lines

img = cv2.imread("samples/synthetic/invoice_fr_01.png")
result = run_ocr(img, language="fr")

original = result["lines"]
reordered = reorder_lines(original)

print("\n========== ORDRE ORIGINAL ==========\n")
for line in original:
    print(line["text"])

print("\n========== NOUVEL ORDRE SPATIAL ==========\n")
for line in reordered:
    print(line["text"])

print("\n========== TEXTE RECONSTRUIT ==========\n")
print(" ".join(line["text"] for line in reordered))
