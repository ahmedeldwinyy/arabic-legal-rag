
import fitz
from pathlib import Path

pdf_folder = Path("data/pdf")
txt_folder = Path("data/txt")

for pdf in pdf_folder.glob("*.pdf"):
    doc = fitz.open(pdf)
    text = "\n".join(page.get_text() for page in doc)

    output = txt_folder / f"{pdf.stem}.txt"
    output.write_text(text, encoding="utf-8")

    print(f"File: {pdf.name}")
    print(f"Pages: {len(doc)}")
    print(f"Characters: {len(text)}")
