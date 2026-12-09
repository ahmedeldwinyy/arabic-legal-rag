"""Collect every evaluation report into evaluation_results/summary.json."""

import json
from pathlib import Path

RESULTS_DIR = Path("evaluation_results")

FILES = {
    "retrieval": "retrieval.json",
    "ablation": "ablation.json",
    "abstention": "abstention.json",
    "faithfulness": "faithfulness.json",
    "generation": "generation.json",
}


def load(name):
    path = RESULTS_DIR / FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"Missing evaluation report: {path}. Run run_all.py first."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def faithfulness_block(report):
    """Report faithfulness with its provenance, not just its rate."""
    block = {
        "total_tests": report["total_tests"],
        "passed": report["passed"],
        "failed": report["failed"],
        "rate": report["faithfulness_rate"],
    }
    if "judge_model" in report:
        block["generator_model"] = report["generator_model"]
        block["judge_model"] = report["judge_model"]
        block["method"] = "LLM-as-a-judge, judge different from generator"
    else:
        # The committed faithfulness.json predates the harness change.
        block["generator_model"] = "openai/gpt-oss-20b"
        block["judge_model"] = "openai/gpt-oss-20b"
        block["method"] = (
            "self-judged: the generator graded its own answers, n=3. Kept as "
            "the original artifact; evaluate_faithfulness.py now requires a "
            "separate judge model and 50 items, and was not run here because "
            "no Groq API key is available."
        )
    return block


def main():
    retrieval = load("retrieval")["summary"]
    ablation = load("ablation")
    abstention = load("abstention")
    faithfulness = load("faithfulness")
    generation = load("generation")["summary"]

    ablation_table = {
        set_name: {
            config: {
                "recall_at_5": round(values["recall_at_5"], 4),
                "mrr": round(values["mrr"], 4),
                "missed": values["missed"],
            }
            for config, values in data["configs"].items()
        }
        for set_name, data in ablation.items()
    }

    summary = {
        "project": "Arabic Legal RAG - Egyptian VAT Law",
        "corpus": {
            "law": "Law No. 67 of 2016 on Value Added Tax (Egypt)",
            "published": "Official Gazette, issue 35 bis (c), 7 September 2016",
            "chunks": 252,
            "law_version_note": (
                "The corpus is the 2016 text only. Amendments after 2016 are "
                "not in the index and the chunks carry no effective dates."
            ),
        },
        "evaluation": {
            "retrieval_tuning": {
                "total_questions": retrieval["total_questions"],
                "mean_recall_at_5": retrieval["mean_recall_at_5"],
                "mrr": retrieval["mrr"],
                "note": "full pipeline, including the keyword router",
            },
            "ablation": ablation_table,
            "abstention": {
                "threshold": abstention["chosen_threshold"],
                "method": abstention["method"],
                "at_chosen_threshold": abstention["at_chosen_threshold"],
            },
            "faithfulness": faithfulness_block(faithfulness),
            "generation": generation,
        },
        "limitations": [
            "Retrieval questions are written by the author, not by lawyers.",
            "The held-out set saturates recall@5 at 1.0 for every configuration, "
            "so it separates configurations only by MRR.",
            "Faithfulness has not been re-measured with a separate judge model.",
            "Abstention is a single dense-score threshold; the in-scope and "
            "out-of-scope confidence ranges overlap, so it is not a clean split.",
            "No human relevance judgements, no latency or cost measurement.",
            "The corpus is the 2016 text only: no amendments, no effective dates.",
        ],
    }

    output_path = RESULTS_DIR / "summary.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
