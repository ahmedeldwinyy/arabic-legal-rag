from pathlib import Path
import json
import re

INPUT_FILE = Path("data/processed/segmented/law_articles.jsonl")
OUTPUT_FILE = Path("data/processed/segmented/law_chunks.jsonl")

articles = [
    json.loads(line)
    for line in INPUT_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

chunks = []

for article_index, article in enumerate(articles, start=1):
    heading = article["article_heading"]
    original_text = article["text"].strip()
    article_chunks = []

    def add_chunk(chunk_type, clause_number, text):
        article_chunks.append({
            "document_type": "law_article",
            "chunk_type": chunk_type,
            "article_heading": heading,
            "clause_number": clause_number,
            "text": text.strip(),
            "source_page": article["source_page"],
            "source_file": article["source_file"]
        })

    if re.search(r"مادة\s*\(\s*١\s*\)", heading):
        add_chunk("definitions", None, original_text)

    else:
        pattern = re.compile(r"(?m)^[ \t]*([٠-٩]+)[ \t]*[-–][ \t]*")
        matches = list(pattern.finditer(original_text))

        if not matches:
            add_chunk("article", None, original_text)
        else:
            intro = original_text[:matches[0].start()].strip()
            if intro:
                add_chunk("introduction", None, intro)

            for i, match in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(original_text)
                clause_text = original_text[match.start():end].strip()
                number = match.group(1)

                if heading == "مادة ( ١٠ )" and number == "١٠":
                    parts = list(re.finditer(
                        r"(?m)^[ \t]*(أولاً|ثانياً)\s*[-–]",
                        clause_text
                    ))

                    if len(parts) == 2:
                        for j, part in enumerate(parts):
                            part_end = parts[j + 1].start() if j + 1 < len(parts) else len(clause_text)
                            part_text = clause_text[part.start():part_end].strip()

                            add_chunk(
                                "subclause",
                                f"10-{part.group(1)}",
                                f"{heading}\nالبند ١٠\n{part_text}"
                            )
                        continue

                add_chunk(
                    "clause",
                    number,
                    f"{heading}\n{clause_text}"
                )

    for chunk_index, chunk in enumerate(article_chunks, start=1):
        chunk["chunk_id"] = f"law_{article_index:03d}_{chunk_index:03d}"
        chunks.append(chunk)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    for chunk in chunks:
        file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Chunking completed.")
print(f"Original articles: {len(articles)}")
print(f"Generated chunks: {len(chunks)}")
print(f"Saved to: {OUTPUT_FILE}")