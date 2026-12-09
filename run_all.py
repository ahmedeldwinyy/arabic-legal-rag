"""Run the pipeline in the one correct order.

The repository is a set of small scripts that each read the previous script's
output. This is the single entry point: it runs them in dependency order and
stops at the first failure.

    python run_all.py                  # corpus, index, evaluation
    python run_all.py --stage corpus   # only rebuild text, segments and chunks
    python run_all.py --skip-index     # corpus and evaluation on an existing index
    python run_all.py --with-llm       # also generation and faithfulness (needs GROQ_API_KEY)

Stages
------
corpus   PDF -> text -> segments -> chunks
index    chunks -> embeddings -> Qdrant collection -> BM25 index
eval     retrieval, ablation, abstention, summary (no API key needed)
llm      answer generation and faithfulness (needs GROQ_API_KEY)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CORPUS = [
    ("rebuild_corpus.py", "PDF -> text with page markers (check only, see --write there)"),
    ("preprocess.py", "normalise whitespace and line endings"),
    ("segment.py", "split promulgation and law articles"),
    ("extract_appendices.py", "split the two appendices"),
    ("chunk.py", "clause-level chunks of the law articles"),
    ("split_definitions.py", "24 named definitions from Article 1"),
    ("chunk_release.py", "one chunk per promulgation article"),
    ("chunk_exemptions.py", "57 exemption items"),
    ("chunk_schedule.py", "25 schedule items"),
]

INDEX = [
    ("embed.py", "multilingual-e5 embeddings for every chunk"),
    ("index_vectors.py", "load them into the Qdrant collection"),
    ("prepare_bm25.py", "strip embeddings out of the corpus copy"),
    ("build_bm25.py", "build and pickle the BM25 index"),
]

EVAL = [
    ("evaluate_retrieval.py", "recall@5 and MRR on the tuning questions"),
    ("evaluate_ablation.py", "four-row ablation on tuning and held-out questions"),
    ("evaluate_abstention.py", "relevance threshold sweep"),
    ("create_evaluation_summary.py", "collect the reports into summary.json"),
]

LLM = [
    ("evaluate_generation.py", "answer quality and refusal on five questions"),
    ("evaluate_faithfulness.py", "LLM-as-judge faithfulness, different judge model"),
]


def run(stage, steps):
    print(f"\n=== {stage} ===")
    for script, description in steps:
        print(f"\n--- {script}: {description}")
        result = subprocess.run([sys.executable, script], cwd=ROOT)
        if result.returncode != 0:
            print(f"\n{script} failed with exit code {result.returncode}")
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["corpus", "index", "eval", "llm", "all"],
        default="all",
    )
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--with-llm", action="store_true")
    args = parser.parse_args()

    stages = []
    if args.stage in ("all", "corpus"):
        stages.append(("corpus", CORPUS))
    if args.stage in ("all", "index") and not args.skip_index:
        stages.append(("index", INDEX))
    if args.stage in ("all", "eval"):
        stages.append(("eval", EVAL))
    if args.stage == "llm" or (args.stage == "all" and args.with_llm):
        if not os.getenv("GROQ_API_KEY"):
            print("GROQ_API_KEY is not set: skipping the generation and faithfulness stage.")
        else:
            stages.append(("llm", LLM))

    for name, steps in stages:
        if not run(name, steps):
            return 1

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
