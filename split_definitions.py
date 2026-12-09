from pathlib import Path
import json
import shutil

ARTICLES = Path("data/processed/segmented/law_articles.jsonl")
CHUNKS = Path("data/processed/segmented/law_chunks.jsonl")
BACKUP = Path("data/processed/segmented/law_chunks_before_definitions.jsonl")

terms = [
    "الوزير", "رئيس المصلحة", "المصلحة", "المكلف", "المسجل",
    "الشخص المرتبط", "مورد الخدمة", "المستورد", "المقيم",
    "المنشأة الدائمة", "الضريبة", "الضريبة الإضافية",
    "الضريبة على المدخلات", "ضريبة الجدول", "السلعة", "الخدمة",
    "السلع والخدمات المعفاة", "البيع", "الفاتورة الضريبية",
    "الشهر", "الفترة الضريبية", "السنة المالية",
    "الاستهلاك الشخصى", "الاستخدام الخاص"
]

articles = [
    json.loads(line)
    for line in ARTICLES.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
article = next(x for x in articles if x["article_heading"] == "مادة ( ١ )")
lines = article["text"].splitlines()

starts = []
next_term = 0

for i, line in enumerate(lines):
    if next_term < len(terms):
        term = terms[next_term]
        if line.startswith(term + " "):
            starts.append((i, term))
            next_term += 1

if next_term != len(terms):
    raise ValueError(
        f"Expected {len(terms)} definitions, found {next_term}. "
        f"Last matched: {starts[-1] if starts else None}"
    )

new_chunks = []
intro = "\n".join(lines[:starts[0][0]]).strip()

new_chunks.append({
    "chunk_id": "law_001_001",
    "document_type": "law_article",
    "chunk_type": "definition_intro",
    "article_heading": article["article_heading"],
    "clause_number": None,
    "definition_term": None,
    "text": intro,
    "source_page": article["source_page"],
    "source_file": article["source_file"]
})

for i, (start, term) in enumerate(starts):
    end = starts[i + 1][0] if i + 1 < len(starts) else len(lines)
    body = "\n".join(lines[start:end]).strip()

    new_chunks.append({
        "chunk_id": f"law_001_{i + 2:03d}",
        "document_type": "law_article",
        "chunk_type": "definition",
        "article_heading": article["article_heading"],
        "clause_number": None,
        "definition_term": term,
        "text": f"{article['article_heading']}\n{body}",
        "source_page": article["source_page"],
        "source_file": article["source_file"]
    })

old_chunks = [
    json.loads(line)
    for line in CHUNKS.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

result = []
inserted = False

for chunk in old_chunks:
    if chunk["article_heading"] == "مادة ( ١ )":
        if not inserted:
            result.extend(new_chunks)
            inserted = True
    else:
        result.append(chunk)

if not inserted:
    raise ValueError("Article 1 not found in chunks.")

ids = [x["chunk_id"] for x in result]
if len(ids) != len(set(ids)):
    raise ValueError("Duplicate chunk IDs.")

if not BACKUP.exists():
    shutil.copy2(CHUNKS, BACKUP)

temp = CHUNKS.with_suffix(".tmp")
with temp.open("w", encoding="utf-8") as f:
    for chunk in result:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

temp.replace(CHUNKS)

print("Definitions split successfully.")
print("Definitions:", len(starts))
print("Total chunks:", len(result))
print("Backup:", BACKUP)