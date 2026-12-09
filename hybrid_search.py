import json
import pickle
import re
from pathlib import Path
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"
COLLECTION = "egyptian_laws"

DATA_PATH = Path("data/processed/bm25/bm25_corpus.jsonl")
BM25_PATH = Path("data/processed/bm25/bm25_index.pkl")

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

with BM25_PATH.open("rb") as f:
    bm25 = pickle.load(f)

model = SentenceTransformer(MODEL_NAME)
client = QdrantClient(path="data/qdrant")

def route_query(query):
    q = tokenize(query)

    if any(x in q for x in ["معفاة", "الاعفاءات", "اعفاءات", "المعفاة"]):
        return "exemption"

    if any(x in q for x in ["الجدول", "جدول", "المجدول"]):
        return "schedule_tax"

    if any(x.endswith("المكلف") or x == "مكلف" for x in q):
        return "law_001_005"

    if "رئيس" in query and "المصلحة" in query:
        return "law_001_003"

    if any(x.endswith("المصلحة") or x == "مصلحة" for x in q):
        return "law_001_004"

    if any(x.endswith("الخدمة") or x == "خدمة" for x in q):
        return "law_001_017"

    return None

def rrf(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, item_id in enumerate(ranking, 1):
            scores[item_id] = scores.get(item_id, 0) + 1 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)

def hybrid_search(query, top_k=10):
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_ranking = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:30]

    query_vector = model.encode(
        ["query: " + query],
        normalize_embeddings=True
    )[0].tolist()

    dense = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=30
    ).points

    dense_ranking = [int(x.id) for x in dense]
    ranked = rrf([dense_ranking, bm25_ranking])

    route = route_query(query)

    if route in ["law_001_005", "law_001_004", "law_001_003", "law_001_017"]:
        target = next(
            (
                i for i, item in enumerate(records)
                if item.get("chunk_id") == route
            ),
            None
        )

        if target is not None:
            ranked = [target] + [i for i in ranked if i != target]

    elif route:
        prefix = {
            "exemption": "exemption_",
            "schedule_tax": "schedule_"
        }[route]

        preferred = [
            i for i in ranked
            if records[i].get("chunk_id", "").startswith(prefix)
        ]

        others = [i for i in ranked if i not in preferred]
        ranked = preferred + others

    return [(records[i], i) for i in ranked[:top_k]]

if __name__ == "__main__":
    query = input("اكتب سؤالك القانوني: ").strip()

    if query:
        results = hybrid_search(query)

        for rank, (item, _) in enumerate(results, 1):
            print("\n" + "=" * 65)
            print(f"Rank: {rank} | {item.get('chunk_id')}")
            print(f"Type: {item.get('document_type')}")
            print(f"Article: {item.get('article_heading', 'N/A')}")
            print("-" * 65)
            print(item["text"][:1200])

    client.close()
