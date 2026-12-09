import json
from pathlib import Path

from hybrid_search import hybrid_search
from llm import generate_answer


tests = [
    {
        "question": "ما المقصود بالمكلف وفقًا للمادة الأولى؟",
        "expected": "law_001_005",
        "should_refuse": False,
    },
    {
        "question": "من هو الشخص المرتبط وفقًا لقانون ضريبة القيمة المضافة؟",
        "expected": "law_001_007",
        "should_refuse": False,
    },
    {
        "question": "هل البيض المبستر معفى من ضريبة القيمة المضافة؟",
        "expected": "exemption_003",
        "should_refuse": False,
    },
    {
        "question": "ما آخر تعديلات قانون ضريبة القيمة المضافة في مصر بعد سنة 2024؟",
        "expected": None,
        "should_refuse": True,
    },
    {
        "question": "ما شروط الحصول على رخصة قيادة في مصر؟",
        "expected": None,
        "should_refuse": True,
    },
]

refusal_words = [
    "لا توجد",
    "لا يمكنني",
    "لا أستطيع",
    "غير متوفر",
    "لا تتضمن",
    "لا تتوافر",
    "المعلومات غير كافية",
    "خارج نطاق",
]

results_data = []

for i, test in enumerate(tests, 1):
    question = test["question"]
    expected = test["expected"]
    should_refuse = test["should_refuse"]

    print("\n" + "=" * 60)
    print(f"TEST {i}: {question}")

    results = hybrid_search(question, top_k=5)
    chunks = [item for item, score in results]
    sources = [item["chunk_id"] for item in chunks]

    answer = generate_answer(question, chunks) or ""

    retrieval_pass = (
        expected in sources if expected else None
    )

    refused = any(word in answer for word in refusal_words)

    if should_refuse:
        abstention_pass = refused
        generation_pass = None
    else:
        abstention_pass = None
        generation_pass = bool(answer.strip())

    result = {
        "question": question,
        "expected_source": expected,
        "retrieved_sources": sources,
        "answer": answer,
        "should_refuse": should_refuse,
        "retrieval_pass": retrieval_pass,
        "abstention_pass": abstention_pass,
        "generation_pass": generation_pass,
    }

    results_data.append(result)

    print("\nSources:", sources)
    print("\nAnswer:\n")
    print(answer)

    if expected:
        print("\nRetrieval:", "PASS" if retrieval_pass else "FAIL")
    else:
        print("\nRetrieval: NOT APPLICABLE")

    if should_refuse:
        print("Abstention:", "PASS" if abstention_pass else "FAIL")
    else:
        print("Answer generated:", "PASS" if generation_pass else "FAIL")


retrieval_tests = [
    x for x in results_data if x["retrieval_pass"] is not None
]
abstention_tests = [
    x for x in results_data if x["abstention_pass"] is not None
]
generation_tests = [
    x for x in results_data if x["generation_pass"] is not None
]

summary = {
    "total_tests": len(results_data),
    "retrieval": {
        "passed": sum(x["retrieval_pass"] for x in retrieval_tests),
        "total": len(retrieval_tests),
    },
    "generation": {
        "passed": sum(x["generation_pass"] for x in generation_tests),
        "total": len(generation_tests),
    },
    "abstention": {
        "passed": sum(x["abstention_pass"] for x in abstention_tests),
        "total": len(abstention_tests),
    },
}

output_dir = Path("evaluation_results")
output_dir.mkdir(exist_ok=True)

with open(output_dir / "generation.json", "w", encoding="utf-8") as f:
    json.dump(
        {"summary": summary, "results": results_data},
        f,
        ensure_ascii=False,
        indent=2,
    )

print("\n" + "=" * 60)
print("GENERATION EVALUATION SUMMARY")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nSaved: evaluation_results/generation.json")
