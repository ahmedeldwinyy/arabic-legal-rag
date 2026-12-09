import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE = Path("data/processed/segmented")
OUTPUT = Path("data/processed/embeddings")
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = [
    "law_chunks.jsonl",
    "schedule_tax_chunks.jsonl",
    "exemptions_chunks.jsonl",
    "release_chunks.jsonl",
]

MODEL_NAME = "intfloat/multilingual-e5-base"

records = []
for filename in FILES:
    path = BASE / filename
    with path.open(encoding="utf-8") as f:
        records.extend(json.loads(line) for line in f if line.strip())

if not records:
    raise RuntimeError("No chunks found.")

texts = ["passage: " + item["text"] for item in records]

print(f"Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

print(f"Generating embeddings for {len(texts)} chunks...")
vectors = model.encode(
    texts,
    batch_size=8,
    show_progress_bar=True,
    normalize_embeddings=True,
)

output_path = OUTPUT / "chunks_with_embeddings.jsonl"
with output_path.open("w", encoding="utf-8") as f:
    for item, vector in zip(records, vectors):
        result = {
            **item,
            "embedding": vector.tolist(),
        }
        f.write(json.dumps(result, ensure_ascii=False) + "\n")

print("Embedding generation completed.")
print("Chunks:", len(records))
print("Vector dimensions:", len(vectors[0]))
print("Saved to:", output_path)
