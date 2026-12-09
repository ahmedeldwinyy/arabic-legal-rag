"""Turn the promulgation articles into chunks.

segment.py writes release_articles.jsonl and embed.py reads
release_chunks.jsonl, but no script in the original repository produced the
second file from the first. This is that step: one chunk per promulgation
article, numbered release_001 ... release_010.
"""

import json
from pathlib import Path

INPUT_FILE = Path("data/processed/segmented/release_articles.jsonl")
OUTPUT_FILE = Path("data/processed/segmented/release_chunks.jsonl")

articles = [
    json.loads(line)
    for line in INPUT_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

chunks = []
for index, article in enumerate(articles, start=1):
    chunk = dict(article)
    chunk["chunk_id"] = f"release_{index:03d}"
    chunks.append(chunk)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    for chunk in chunks:
        file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Release chunking completed.")
print(f"Release articles: {len(articles)}")
print(f"Generated chunks: {len(chunks)}")
print(f"Saved to: {OUTPUT_FILE}")
