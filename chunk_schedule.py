import json
import re
from pathlib import Path

BASE = Path("data/processed/segmented")
SOURCE = BASE / "schedule_tax.jsonl"
OUTPUT = BASE / "schedule_tax_chunks.jsonl"

data = json.loads(SOURCE.read_text(encoding="utf-8"))
lines = data["text"].splitlines()

arabic_num = r"[٠-٩]+"
items = []

section = None
current = None
sub_items = []

def save_item():
    global current
    if current:
        current["text"] = "\n".join(current.pop("_lines")).strip()
        items.append(current)
        current = None

for line in lines:
    line = line.strip()
    if not line:
        continue

    if line.startswith("أولاً"):
        save_item()
        section = "جدول فقط"
        continue

    if line.startswith("ثانياً"):
        save_item()
        section = "جدول بالإضافة إلى القيمة المضافة"
        continue

    # تجاهل رؤوس الصفحات المتكررة
    if line.startswith("(تابع)") or line in {
        "المعاملة الضريبية طبقاً لقانون القيمة المضافة",
        "م الصنف",
        "وحدة التحصيل فئة الضريبة",
    }:
        continue

    # صنف رئيسي: رقم عربي في بداية السطر، وليس رقمًا فرعيًا مثل ١ -
    match = re.match(r"^([٠-٩]{1,2})\s+(?![-–])(.+)$", line)
    if match:
        save_item()
        number, content = match.groups()
        current = {
            "document_type": "schedule_tax_item",
            "appendix_type": "schedule_tax",
            "section": section,
            "item_number": number,
            "_lines": [line],
            "source_page_start": data["source_page_start"],
            "source_page_end": data["source_page_end"],
            "source_file": data["source_file"],
        }
        continue

    if current:
        current["_lines"].append(line)

save_item()

# إضافة معرفات ثابتة
for index, item in enumerate(items, 1):
    item["chunk_id"] = f"schedule_{index:03}"
    item["title"] = f"الصنف {item['item_number']}"

OUTPUT.write_text(
    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items),
    encoding="utf-8",
)

print("Schedule chunking completed.")
print("Items:", len(items))
print("Output:", OUTPUT)
