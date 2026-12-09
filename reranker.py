"""Cross-encoder reranker for the fused candidate list.

Wired into hybrid_search.search(..., use_reranker=True). The model is loaded on
first use, not at import, so a run that does not rerank never pays for it.
"""

from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

_model = None


def get_model():
    global _model
    if _model is None:
        print(f"Loading reranker model: {MODEL_NAME}")
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(query, documents, top_k=5):
    pairs = [(query, doc["text"]) for doc in documents]
    scores = get_model().predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )

    return [
        {**doc, "reranker_score": float(score)}
        for doc, score in ranked[:top_k]
    ]
