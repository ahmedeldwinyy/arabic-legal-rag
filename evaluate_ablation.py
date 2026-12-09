"""Retrieval ablation: what each component of the pipeline actually earns.

The repository used to quote one number, produced by the full stack including
the keyword router. This script measures the same corpus and the same questions
with one component removed at a time, on two question sets:

  tuning   the 25 questions the router was built against (evaluation.json,
           evaluation_extra.json)
  heldout  25 questions written after the router was frozen and never used to
           change it (evaluation_heldout.json)

Writes evaluation_results/ablation.json.
"""

import json
from pathlib import Path

from hybrid_search import search

SETS = {
    "tuning": ["evaluation.json", "evaluation_extra.json"],
    "heldout": ["evaluation_heldout.json"],
}

CONFIGS = [
    ("bm25", {"mode": "bm25", "use_router": False}),
    ("dense", {"mode": "dense", "use_router": False}),
    ("hybrid", {"mode": "hybrid", "use_router": False}),
    ("hybrid+router", {"mode": "hybrid", "use_router": True}),
    ("bm25+router", {"mode": "bm25", "use_router": True}),
]


def load_cases(filenames):
    cases = []
    for filename in filenames:
        with open(filename, encoding="utf-8") as f:
            cases.extend(json.load(f))
    return cases


def run(cases, **kwargs):
    results = []
    for case in cases:
        retrieved = [
            item["chunk_id"] for item, _ in search(case["query"], top_k=5, **kwargs)
        ]
        relevant = set(case["expected"])
        hits = [chunk_id for chunk_id in retrieved if chunk_id in relevant]

        reciprocal_rank = 0.0
        rank_of_expected = None
        for rank, chunk_id in enumerate(retrieved, start=1):
            if chunk_id in relevant:
                reciprocal_rank = 1 / rank
                rank_of_expected = rank
                break

        results.append(
            {
                "query": case["query"],
                "expected": sorted(relevant),
                "retrieved": retrieved,
                "recall_at_5": len(hits) / len(relevant),
                "reciprocal_rank": reciprocal_rank,
                "rank_of_expected": rank_of_expected,
            }
        )
    return results


def summarise(results):
    count = len(results)
    return {
        "n": count,
        "recall_at_5": sum(r["recall_at_5"] for r in results) / count,
        "mrr": sum(r["reciprocal_rank"] for r in results) / count,
        "missed": sum(1 for r in results if r["rank_of_expected"] is None),
    }


def main():
    report = {}
    for set_name, filenames in SETS.items():
        cases = load_cases(filenames)
        report[set_name] = {"questions": len(cases), "configs": {}}
        for config_name, kwargs in CONFIGS:
            results = run(cases, **kwargs)
            summary = summarise(results)
            report[set_name]["configs"][config_name] = summary
            print(
                f"{set_name:8s} {config_name:14s} "
                f"n={summary['n']:2d}  recall@5={summary['recall_at_5']:.3f}  "
                f"mrr={summary['mrr']:.3f}  missed={summary['missed']}"
            )
            report[set_name].setdefault("results", {})[config_name] = results

    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nSaved: evaluation_results/ablation.json")


if __name__ == "__main__":
    main()
