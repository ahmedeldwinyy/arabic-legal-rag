import json
from pathlib import Path
from hybrid_search import hybrid_search

files = ["evaluation.json", "evaluation_extra.json"]
test_cases = []

for filename in files:
    with open(filename, encoding="utf-8") as f:
        test_cases.extend(json.load(f))

results_data = []
recalls = []
reciprocal_ranks = []

for case in test_cases:
    results = hybrid_search(case["query"], top_k=5)

    retrieved = [item["chunk_id"] for item, _ in results]
    relevant = set(case["expected"])
    hits = [chunk_id for chunk_id in retrieved if chunk_id in relevant]

    recall = len(hits) / len(relevant)

    reciprocal_rank = 0
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            reciprocal_rank = 1 / rank
            break

    recalls.append(recall)
    reciprocal_ranks.append(reciprocal_rank)

    result = {
        "question": case["query"],
        "expected": list(relevant),
        "retrieved": retrieved,
        "hits": hits,
        "recall_at_5": recall,
        "reciprocal_rank": reciprocal_rank,
    }

    results_data.append(result)

    print("\n" + "=" * 60)
    print("Question:", case["query"])
    print("Expected:", case["expected"])
    print("Retrieved:", retrieved)
    print("Hits:", hits)
    print(f"Recall@5: {recall:.2f}")
    print(f"Reciprocal Rank: {reciprocal_rank:.2f}")

summary = {
    "total_questions": len(test_cases),
    "mean_recall_at_5": sum(recalls) / len(recalls),
    "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
}

output_dir = Path("evaluation_results")
output_dir.mkdir(exist_ok=True)

output = {
    "summary": summary,
    "results": results_data,
}

with open(output_dir / "retrieval.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 60)
print("FINAL EVALUATION")
print("Total questions:", summary["total_questions"])
print(f"Mean Recall@5: {summary['mean_recall_at_5']:.3f}")
print(f"MRR: {summary['mrr']:.3f}")
print("\nSaved: evaluation_results/retrieval.json")
