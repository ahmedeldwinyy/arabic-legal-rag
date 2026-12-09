"""Faithfulness, judged by a model that did not write the answers.

The original harness imported ``client`` and ``MODEL`` from llm.py, so the
generator graded its own output, on three questions. This version:

  * runs every question in the tuning and held-out sets (50 items),
  * requires GROQ_JUDGE_MODEL to be set and to differ from GROQ_MODEL,
  * saves the judge's verdict and reason for each item.

It needs a Groq API key. Without one it stops and says so rather than reporting
a number it did not measure.

Writes evaluation_results/faithfulness.json.
"""

import json
import os
import sys
from pathlib import Path

from hybrid_search import hybrid_search
from llm import MODEL, generate_answer, get_client

JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", "").strip()

QUESTION_FILES = [
    "evaluation.json",
    "evaluation_extra.json",
    "evaluation_heldout.json",
]

JUDGE_PROMPT = """
أنت مقيّم لمدى التزام إجابات نظام RAG بالمصادر القانونية.

قارن الإجابة بالنصوص المقدمة فقط.

القواعد:
1. افحص كل معلومة وادعاء في الإجابة.
2. يجب أن يكون كل ادعاء مدعومًا بوضوح من النصوص.
3. أي معلومة غير مدعومة أو متعارضة مع النصوص تعني FAIL.
4. لا تعتبر صحة المعلومة من معرفتك العامة دليلًا على دعمها.
5. لا تعاقب الإجابة على الاختصار إذا لم يغيّر المعنى.

أخرج النتيجة بهذا الشكل فقط:
VERDICT: PASS أو FAIL
REASON: سبب مختصر باللغة العربية.
"""


def judge(question, context, answer):
    response = get_client().chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": (
                    f"السؤال:\n{question}\n\n"
                    f"النصوص المسترجعة:\n{context}\n\n"
                    f"إجابة النظام:\n{answer}\n"
                ),
            },
        ],
    )
    return response.choices[0].message.content or ""


def load_questions():
    questions = []
    for filename in QUESTION_FILES:
        with open(filename, encoding="utf-8") as f:
            questions.extend(case["query"] for case in json.load(f))
    return questions


def main():
    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set. Nothing measured.")
        return 1
    if not JUDGE_MODEL:
        print("GROQ_JUDGE_MODEL is not set. The judge must be a different model "
              "from the generator; set it in .env. Nothing measured.")
        return 1
    if JUDGE_MODEL == MODEL:
        print(f"GROQ_JUDGE_MODEL is the generator ({MODEL}). "
              "Set a different model; self-judged numbers are what this script "
              "exists to replace. Nothing measured.")
        return 1

    questions = load_questions()
    results = []

    for index, question in enumerate(questions, 1):
        print(f"\n{'=' * 60}\nTEST {index}/{len(questions)}: {question}")

        chunks = [item for item, _ in hybrid_search(question, top_k=5)]
        context = "\n\n".join(
            f"[{item['chunk_id']}]\n{item['text']}" for item in chunks
        )
        answer = generate_answer(question, chunks) or ""

        if not answer.strip():
            judgment = "VERDICT: FAIL\nREASON: الإجابة فارغة."
        else:
            judgment = judge(question, context, answer)

        verdict = "PASS" if "VERDICT: PASS" in judgment else "FAIL"
        results.append(
            {
                "question": question,
                "sources": [item["chunk_id"] for item in chunks],
                "answer": answer,
                "verdict": verdict,
                "judge_response": judgment,
            }
        )
        print(judgment)

    passed = sum(1 for r in results if r["verdict"] == "PASS")
    output = {
        "generator_model": MODEL,
        "judge_model": JUDGE_MODEL,
        "total_tests": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "faithfulness_rate": passed / len(results) if results else 0,
        "results": results,
    }

    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / "faithfulness.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nFaithfulness: {passed}/{len(results)} = {output['faithfulness_rate']:.2%}")
    print(f"Generator: {MODEL} | Judge: {JUDGE_MODEL}")
    print("Saved: evaluation_results/faithfulness.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
