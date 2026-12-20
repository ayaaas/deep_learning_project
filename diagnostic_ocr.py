import cv2
from ocr.engine import run_ocr

img = cv2.imread("samples/synthetic/invoice_fr_01.png")
result = run_ocr(img, language="fr")

print("TEXTE | X | Y | LARGEUR | HAUTEUR | CONFIANCE")
print("-" * 85)

for line in result["lines"]:
    bbox = line["bbox"]

    x = int(min(p[0] for p in bbox))
    y = int(min(p[1] for p in bbox))
    width = int(max(p[0] for p in bbox) - x)
    height = int(max(p[1] for p in bbox) - y)

    print(f"{line['text'][:25]:25} | {x:4} | {y:4} | {width:4} | {height:4} | {line['confidence']:.2f}")
