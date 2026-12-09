"""Hybrid retrieval over the segmented VAT-law corpus.

Two rankers (BM25 and multilingual-e5 in Qdrant) are fused with Reciprocal Rank
Fusion. ``route_query`` is a separate, deliberate layer on top: it reads a few
Arabic keywords in the question and either pins one definition chunk at rank 1
or moves one appendix family to the front. It is not part of the retrieval
model, and ``search(..., use_router=False)`` turns it off so its contribution
can be measured instead of assumed.

Paths resolve against the repository root, so the module works from any cwd.
"""

import json
import pickle
import re
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "intfloat/multilingual-e5-base"
COLLECTION = "egyptian_laws"

DATA_PATH = BASE_DIR / "data/processed/bm25/bm25_corpus.jsonl"
BM25_PATH = BASE_DIR / "data/processed/bm25/bm25_index.pkl"
QDRANT_PATH = BASE_DIR / "data/qdrant"

CANDIDATES = 30

# Dense cosine similarity of the best hit below which the pipeline abstains
# instead of generating. Chosen in evaluate_abstention.py on the tuning
# questions plus a fixed out-of-scope set; at 0.82 that sweep answers 88% of the
# tuning questions and abstains on 87.5% of the out-of-scope ones.
ABSTENTION_THRESHOLD = 0.82

_records = None
_bm25 = None
_model = None
_client = None


def tokenize(text):
    text = re.sub(r"[\u064B-\u065F\u0670ـ]", "", text)
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def _load_index():
    global _records, _bm25
    if _records is None:
        _records = [
            json.loads(line)
            for line in DATA_PATH.open(encoding="utf-8")
            if line.strip()
        ]
        with BM25_PATH.open("rb") as f:
            _bm25 = pickle.load(f)
    return _records, _bm25


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_client():
    global _client
    if _client is None:
        _client = QdrantClient(path=str(QDRANT_PATH))
    return _client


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


def bm25_ranking(query, limit=CANDIDATES):
    records, bm25 = _load_index()
    scores = bm25.get_scores(tokenize(query))
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]


def dense_points(query, limit=CANDIDATES):
    vector = get_model().encode(
        ["query: " + query],
        normalize_embeddings=True,
    )[0].tolist()
    return get_client().query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=limit,
    ).points


def dense_ranking(query, limit=CANDIDATES):
    return [int(point.id) for point in dense_points(query, limit)]


def retrieval_confidence(query):
    """Cosine similarity of the single best dense hit."""
    points = dense_points(query, limit=1)
    return float(points[0].score) if points else 0.0


def _apply_router(query, ranked, records):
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

    return ranked


def search(query, top_k=10, mode="hybrid", use_router=True, use_reranker=False):
    """Return [(chunk, corpus_index)].

    mode: "bm25", "dense" or "hybrid" (RRF of both).
    use_router: apply the keyword router on top of the ranking.
    use_reranker: rescore the fused candidates with the cross-encoder.
    """
    records, _ = _load_index()

    if mode == "bm25":
        ranked = bm25_ranking(query)
    elif mode == "dense":
        ranked = dense_ranking(query)
    elif mode == "hybrid":
        ranked = rrf([dense_ranking(query), bm25_ranking(query)])
    else:
        raise ValueError(f"unknown mode: {mode}")

    if use_router:
        ranked = _apply_router(query, ranked, records)

    if use_reranker:
        from reranker import rerank

        candidates = [records[i] for i in ranked]
        reranked = rerank(query, candidates, top_k=top_k)
        by_id = {item["chunk_id"]: i for i, item in enumerate(records)}
        return [(item, by_id[item["chunk_id"]]) for item in reranked]

    return [(records[i], i) for i in ranked[:top_k]]


def hybrid_search(query, top_k=10, use_router=True, use_reranker=False):
    return search(
        query,
        top_k=top_k,
        mode="hybrid",
        use_router=use_router,
        use_reranker=use_reranker,
    )


if __name__ == "__main__":
    query = input("اكتب سؤالك القانوني: ").strip()

    if query:
        for rank, (item, _) in enumerate(hybrid_search(query), 1):
            print("\n" + "=" * 65)
            print(f"Rank: {rank} | {item.get('chunk_id')}")
            print(f"Type: {item.get('document_type')}")
            print(f"Article: {item.get('article_heading', 'N/A')}")
            print("-" * 65)
            print(item["text"][:1200])
