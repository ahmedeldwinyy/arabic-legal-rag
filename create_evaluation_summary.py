import json
from pathlib import Path

results_dir = Path("evaluation_results")

files = {
    "retrieval": "retrieval.json",
    "faithfulness": "faithfulness.json",
    "generation": "generation.json",
}

reports = {}

for name, filename in files.items():
    path = results_dir / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation report: {path}")

    with open(path, encoding="utf-8") as f:
        reports[name] = json.load(f)


retrieval = reports["retrieval"]["summary"]
faithfulness = reports["faithfulness"]
generation = reports["generation"]["summary"]

summary = {
    "project": "Arabic Legal RAG - Egyptian VAT Law",
    "evaluation": {
        "retrieval": {
            "total_questions": retrieval["total_questions"],
            "mean_recall_at_5": retrieval["mean_recall_at_5"],
            "mrr": retrieval["mrr"],
        },
        "faithfulness": {
            "total_tests": faithfulness["total_tests"],
            "passed": faithfulness["passed"],
            "failed": faithfulness["failed"],
            "rate": faithfulness["faithfulness_rate"],
            "method": "LLM-as-a-Judge",
        },
        "generation": generation,
    },
    "limitations": [
        "Evaluation results are based on a limited test set.",
        "Faithfulness is evaluated using an LLM judge and requires human review.",
        "Abstention detection uses keyword matching.",
        "Retrieval metrics depend on the expected relevant chunks in the evaluation dataset.",
    ],
}

output_path = results_dir / "summary.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"\nSaved: {output_path}")
