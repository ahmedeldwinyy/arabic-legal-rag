import json
import pickle
import re
from pathlib import Path
from rank_bm25 import BM25Okapi

DATA_PATH = Path("data/processed/bm25/bm25_corpus.jsonl")
OUTPUT_DIR = Path("data/processed/bm25")

def tokenize(text):
    text = re.sub(r"[\u064B-\u065F\u0670ـ]", "", text)
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()

records = [
    json.loads(line)
    for line in DATA_PATH.open(encoding="utf-8")
    if line.strip()
]

corpus = [tokenize(item["text"]) for item in records]
bm25 = BM25Okapi(corpus)

with (OUTPUT_DIR / "bm25_index.pkl").open("wb") as f:
    pickle.dump(bm25, f)

print("BM25 index saved.")
print("Chunks:", len(records))
print("Vocabulary:", len(bm25.idf))
print("Saved:", OUTPUT_DIR / "bm25_index.pkl")
