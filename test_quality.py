import cv2
from ocr.engine import run_ocr
from ocr.quality import evaluate_quality

image = cv2.imread("samples/synthetic/invoice_fr_01.png")
result = run_ocr(image, language="fr")

quality = evaluate_quality(result["lines"])

print("\n========== OCR QUALITY REPORT ==========")
print(f"Statut : {quality['quality_status']}")
print(f"Confiance moyenne : {quality['mean_confidence']:.2%}")
print(f"Nombre de détections : {quality['total_lines']}")
print(f"Détections à vérifier : {quality['low_confidence_count']}")
print(f"Proportion à vérifier : {quality['low_confidence_ratio']:.2%}")

print("\n========== LIGNES À VÉRIFIER ==========")

for line in quality["low_confidence_lines"]:
    print(f"{line['confidence']:.2f} | {line['text']}")
