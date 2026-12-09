
import pymupdf
import pytesseract
from PIL import Image
from io import BytesIO

pdf = pymupdf.open("data/pdf/Law-arabic-no.67-2016.pdf")
page = pdf[0]

pix = page.get_pixmap(dpi=300)
image = Image.open(BytesIO(pix.tobytes("png")))

text = pytesseract.image_to_string(
    image,
    lang="ara+eng",
    config="--psm 3"
)

with open("data/txt/test_page.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("OCR test completed.")
print(text[:2000])
 