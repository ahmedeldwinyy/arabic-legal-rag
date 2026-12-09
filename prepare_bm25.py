import json
from pathlib import Path

SOURCE = Path("data/processed/embeddings/chunks_with_embeddings.jsonl")
OUTPUT_DIR = Path("data/processed/bm25")
OUTPUT = OUTPUT_DIR / "bm25_corpus.jsonl"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

count = 0

with SOURCE.open(encoding="utf-8") as source:
    with OUTPUT.open("w", encoding="utf-8") as output:
        for line in source:
            if not line.strip():
                continue

            record = json.loads(line)
            record.pop("embedding", None)

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            count += 1

print("BM25 corpus prepared.")
print("Records:", count)
print("Saved:", OUTPUT)
