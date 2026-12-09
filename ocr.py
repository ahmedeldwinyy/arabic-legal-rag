
import pymupdf
import pytesseract
from pathlib import Path
from PIL import Image
from io import BytesIO

pdf_folder = Path("data/pdf")
txt_folder = Path("data/txt")
txt_folder.mkdir(parents=True, exist_ok=True)

for pdf in pdf_folder.glob("*.pdf"):
    doc = pymupdf.open(pdf)
    pages_text = []

    for page_number, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=250)
        image = Image.open(BytesIO(pix.tobytes("png")))

        text = pytesseract.image_to_string(
            image,
            lang="ara+eng",
            config="--psm 6"
        )

        pages_text.append(text)
        print(f"Processed page {page_number}/{len(doc)}")

    output = txt_folder / f"{pdf.stem}_ocr.txt"
    output.write_text("\n".join(pages_text), encoding="utf-8")

    print(f"\nSaved: {output}")
