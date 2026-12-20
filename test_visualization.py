import cv2
from ocr.engine import run_ocr
from ocr.visualization import visualize_detections

image = cv2.imread("samples/synthetic/invoice_fr_01.png")

result = run_ocr(image, language="fr")

visualized = visualize_detections(
    image,
    result["lines"],
    confidence_threshold=0.80
)

cv2.imwrite("evaluation/invoice_visualized.png", visualized)

print("Visualisation enregistrée dans evaluation/invoice_visualized.png")
