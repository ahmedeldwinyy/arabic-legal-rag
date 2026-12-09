from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

print("Loading reranker model...")
model = CrossEncoder(MODEL_NAME)

def rerank(query, documents, top_k=5):
    pairs = [
        (query, doc["text"])
        for doc in documents
    ]

    scores = model.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    return [
        {**doc, "reranker_score": float(score)}
        for doc, score in ranked[:top_k]
    ]
