from pathlib import Path
import re
import json

INPUT_FILE = Path("data/processed/vat_law_67_2016_clean.txt")
OUTPUT_DIR = Path("data/processed/segmented")

text = INPUT_FILE.read_text(encoding="utf-8")

# تحديد بداية الملحق الأول والثاني
schedule_pattern = re.compile(
    r"^سلع وخدمات الجدول المرافق لمشروع قانون",
    re.MULTILINE
)

exemptions_pattern = re.compile(
    r"^قائمة السلع\s*$",
    re.MULTILINE
)

schedule_match = schedule_pattern.search(text)
exemptions_match = exemptions_pattern.search(text)

if not schedule_match or not exemptions_match:
    raise ValueError("لم يتم العثور على بدايات الملحقات.")

# استخراج النص الخام لكل ملحق
schedule_text = text[schedule_match.start():exemptions_match.start()]
exemptions_text = text[exemptions_match.start():]

# استخراج أرقام الصفحات
page_pattern = re.compile(r"^# صفحة (\d+)\s*$", re.MULTILINE)
pages = list(page_pattern.finditer(text))

def get_page(position):
    current_page = None
    for page in pages:
        if page.start() > position:
            break
        current_page = int(page.group(1))
    return current_page

def clean_text(value):
    value = re.sub(r"(?m)^# صفحة \d+\s*$", "", value)
    return value.strip()

# تجهيز بيانات الملحقين
appendices = [
    {
        "document_type": "appendix",
        "appendix_type": "schedule_tax",
        "title": "جدول السلع والخدمات الخاضعة لضريبة الجدول",
        "text": clean_text(schedule_text),
        "source_page_start": get_page(schedule_match.start()),
        "source_page_end": get_page(exemptions_match.start() - 1),
        "source_file": INPUT_FILE.name
    },
    {
        "document_type": "appendix",
        "appendix_type": "exemptions",
        "title": "قائمة السلع والخدمات المعفاة من الضريبة",
        "text": clean_text(exemptions_text),
        "source_page_start": get_page(exemptions_match.start()),
        "source_page_end": get_page(len(text) - 1),
        "source_file": INPUT_FILE.name
    }
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = [
    "schedule_tax.jsonl",
    "exemptions.jsonl"
]

for appendix, filename in zip(appendices, files):
    output_path = OUTPUT_DIR / filename

    with output_path.open("w", encoding="utf-8") as file:
        file.write(json.dumps(appendix, ensure_ascii=False) + "\n")

    print(f"Saved: {output_path}")
    print(f"Characters: {len(appendix['text'])}")
    print(
        f"Pages: {appendix['source_page_start']}"
        f" - {appendix['source_page_end']}"
    )

print("Appendix extraction completed.")
