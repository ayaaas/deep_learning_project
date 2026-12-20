from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

# Création d'une image blanche
image = Image.new("RGB", (1000, 600), "white")
draw = ImageDraw.Draw(image)

# Police compatible avec les caractères arabes
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 35)

texts = [
    "فاتورة",
    "شركة النور",
    "الدار البيضاء",
    "رقم الفاتورة: 12345",
    "التاريخ: 19/12/2026",
    "المجموع: 1500 درهم",
    "شكرا لثقتكم"
]

y = 50

for text in texts:
    # Adapter les caractères arabes
    reshaped_text = arabic_reshaper.reshape(text)

    # Réorganiser le texte pour l'affichage RTL
    display_text = get_display(reshaped_text)

    draw.text(
        (950, y),
        display_text,
        fill="black",
        font=font,
        anchor="ra"
    )

    y += 70

# Enregistrement
image.save("samples/synthetic/test_arabic.png")

print("Image arabe créée avec succès !")