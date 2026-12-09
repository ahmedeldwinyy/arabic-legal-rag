from pathlib import Path
import re
import json

INPUT_FILE = Path("data/processed/vat_law_67_2016_clean.txt")
OUTPUT_DIR = Path("data/processed/segmented")

text = INPUT_FILE.read_text(encoding="utf-8")

# تحديد بداية الملحقات
appendix_pattern = re.compile(
    r"^سلع وخدمات الجدول المرافق لمشروع قانون",
    re.MULTILINE
)
appendix_match = appendix_pattern.search(text)

if not appendix_match:
    raise ValueError("لم يتم العثور على بداية الملحق الأول.")

main_text = text[:appendix_match.start()]

# تحديد أرقام الصفحات
page_pattern = re.compile(r"^# صفحة (\d+)\s*$", re.MULTILINE)
pages = list(page_pattern.finditer(text))

def get_page(position):
    current_page = None
    for page in pages:
        if page.start() > position:
            break
        current_page = int(page.group(1))
    return current_page

# مواد الإصدار
release_pattern = re.compile(
    r"^\s*\(\s*المادة\s+(الأولى|الثانية|الثالثة|الرابعة|الخامسة|"
    r"السادسة|السابعة|الثامنة|التاسعة|العاشرة)\s*\)\s*$",
    re.MULTILINE
)

# مواد القانون
law_pattern = re.compile(
    r"^\s*مادة\s*\(\s*([٠-٩0-9]+)\s*\)\s*$",
    re.MULTILINE
)

def extract_articles(pattern, source, document_type):
    matches = list(pattern.finditer(source))
    results = []

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(source)
        )

        article_text = source[start:end].strip()

        # إزالة علامات الصفحات من النص
        article_text = re.sub(
            r"(?m)^# صفحة \d+\s*$",
            "",
            article_text
        ).strip()

        # إزالة عنوان الباب الذي يأتي بعد نهاية المادة
        chapter_match = re.search(
            r"(?m)^\s*الباب\s+.+$",
            article_text
        )

        if chapter_match:
            article_text = article_text[:chapter_match.start()].strip()

        results.append({
            "document_type": document_type,
            "article_heading": match.group().strip(),
            "text": article_text,
            "source_page": get_page(start),
            "source_file": INPUT_FILE.name
        })

    return results

release_articles = extract_articles(
    release_pattern, main_text, "release_article"
)

law_articles = extract_articles(
    law_pattern, main_text, "law_article"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def save_jsonl(filename, records):
    path = OUTPUT_DIR / filename
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path

release_path = save_jsonl("release_articles.jsonl", release_articles)
law_path = save_jsonl("law_articles.jsonl", law_articles)

print(f"Release articles: {len(release_articles)}")
print(f"Law articles: {len(law_articles)}")
print(f"Total articles: {len(release_articles) + len(law_articles)}")
print("Segmentation completed.")
