import json
import re
from pathlib import Path

BASE = Path("data/processed/segmented")
SOURCE = BASE / "exemptions.jsonl"
OUTPUT = BASE / "exemptions_chunks.jsonl"

data = json.loads(SOURCE.read_text(encoding="utf-8"))
lines = data["text"].splitlines()

items = []
current = None
intro = []

def save_item():
    global current
    if current:
        current["text"] = "\n".join(current.pop("_lines")).strip()
        items.append(current)
        current = None

for raw_line in lines:
    line = raw_line.strip()
    if not line:
        continue

    # بداية بند رئيسي: ٢٦ - ...
    match = re.match(r"^([٠-٩]+)\s*[-–]\s*(.+)$", line)

    if match:
        save_item()
        number, content = match.groups()
        current = {
            "document_type": "exemption_item",
            "appendix_type": "exemptions",
            "item_number": number,
            "title": f"الإعفاء رقم {number}",
            "_lines": [line],
            "source_page_start": data.get("source_page_start"),
            "source_page_end": data.get("source_page_end"),
            "source_file": data.get("source_file"),
        }
    elif current:
        current["_lines"].append(line)
    else:
        intro.append(line)

save_item()

for index, item in enumerate(items, 1):
    item["chunk_id"] = f"exemption_{index:03}"

OUTPUT.write_text(
    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items),
    encoding="utf-8",
)

print("Exemptions chunking completed.")
print("Items:", len(items))
print("First item:", items[0]["item_number"] if items else "None")
print("Last item:", items[-1]["item_number"] if items else "None")
print("Output:", OUTPUT)
