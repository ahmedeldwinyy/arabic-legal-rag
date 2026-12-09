"""Measure abstention as a retrieval score threshold.

Abstention used to be one sentence in the generation prompt plus a keyword list,
so every question returned five chunks no matter how far off-topic it was. The
threshold now lives in hybrid_search.ABSTENTION_THRESHOLD and is applied to the
cosine similarity of the best dense hit before generation is called.

This script measures it. The threshold is chosen on the tuning questions plus a
fixed set of out-of-scope questions; the held-out set is then reported at that
threshold without being used to pick it.

Writes evaluation_results/abstention.json.
"""

import json
from pathlib import Path

from hybrid_search import retrieval_confidence

TUNING_FILES = ["evaluation.json", "evaluation_extra.json"]
HELDOUT_FILE = "evaluation_heldout.json"

OUT_OF_SCOPE = [
    "ما شروط الحصول على رخصة قيادة في مصر؟",
    "ما هي عقوبة السرقة في قانون العقوبات المصري؟",
    "كيف أحصل على تأشيرة شنغن للسفر إلى أوروبا؟",
    "ما نسبة الفائدة على شهادات الادخار في البنوك المصرية؟",
    "ما مواعيد عمل السجل المدني في رمضان؟",
    "من هو مؤلف كتاب الأيام؟",
    "ما إجراءات تأسيس شركة ذات مسؤولية محدودة؟",
    "ما أحكام قانون الإيجار القديم في مصر؟",
]

STEPS = [round(0.55 + 0.01 * i, 2) for i in range(41)]


def questions(filenames):
    found = []
    for filename in filenames:
        with open(filename, encoding="utf-8") as f:
            found.extend(case["query"] for case in json.load(f))
    return found


def score(group, queries):
    return [
        {"query": query, "confidence": retrieval_confidence(query)} for query in queries
    ]


def summarise(rows):
    values = sorted(row["confidence"] for row in rows)
    return {
        "n": len(values),
        "min": values[0],
        "median": values[len(values) // 2],
        "max": values[-1],
    }


def main():
    tuning = score("tuning", questions(TUNING_FILES))
    heldout = score("heldout", questions([HELDOUT_FILE]))
    offscope = score("out_of_scope", OUT_OF_SCOPE)

    sweep = []
    best = None
    for threshold in STEPS:
        kept_tuning = sum(1 for r in tuning if r["confidence"] >= threshold)
        abstained_off = sum(1 for r in offscope if r["confidence"] < threshold)
        kept_rate = kept_tuning / len(tuning)
        abstain_rate = abstained_off / len(offscope)
        balanced = (kept_rate + abstain_rate) / 2
        sweep.append(
            {
                "threshold": threshold,
                "tuning_answered_rate": kept_rate,
                "out_of_scope_abstained_rate": abstain_rate,
                "balanced_accuracy": balanced,
            }
        )
        if best is None or balanced > best["balanced_accuracy"]:
            best = sweep[-1]

    chosen = best["threshold"]
    heldout_kept = sum(1 for r in heldout if r["confidence"] >= chosen) / len(heldout)

    report = {
        "method": "cosine similarity of the best dense (multilingual-e5) hit",
        "chosen_threshold": chosen,
        "chosen_on": "tuning questions + out-of-scope questions",
        "at_chosen_threshold": {
            "tuning_answered_rate": best["tuning_answered_rate"],
            "out_of_scope_abstained_rate": best["out_of_scope_abstained_rate"],
            "heldout_answered_rate": heldout_kept,
        },
        "confidence_spread": {
            "tuning": summarise(tuning),
            "heldout": summarise(heldout),
            "out_of_scope": summarise(offscope),
        },
        "sweep": sweep,
        "questions": {
            "tuning": tuning,
            "heldout": heldout,
            "out_of_scope": offscope,
        },
    }

    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / "abstention.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Chosen threshold: {chosen}")
    print(f"Tuning answered: {best['tuning_answered_rate']:.1%}")
    print(f"Out-of-scope abstained: {best['out_of_scope_abstained_rate']:.1%}")
    print(f"Heldout answered: {heldout_kept:.1%}")
    for group, stats in report["confidence_spread"].items():
        print(
            f"{group:12s} n={stats['n']:2d} min={stats['min']:.3f} "
            f"median={stats['median']:.3f} max={stats['max']:.3f}"
        )
    print("Saved: evaluation_results/abstention.json")


if __name__ == "__main__":
    main()
