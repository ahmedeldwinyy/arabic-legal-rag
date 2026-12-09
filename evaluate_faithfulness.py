import json
from pathlib import Path

from hybrid_search import hybrid_search
from llm import generate_answer, client, MODEL


tests = [
    "ما المقصود بالمكلف وفقًا للمادة الأولى؟",
    "من هو الشخص المرتبط وفقًا لقانون ضريبة القيمة المضافة؟",
    "هل البيض المبستر معفى من ضريبة القيمة المضافة؟",
]


def evaluate(question, context, answer):
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """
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
            },
            {
                "role": "user",
                "content": f"""
السؤال:
{question}

النصوص المسترجعة:
{context}

إجابة النظام:
{answer}
"""
            }
        ]
    )

    return response.choices[0].message.content or ""


results_data = []

for i, question in enumerate(tests, 1):
    print("\n" + "=" * 60)
    print(f"TEST {i}: {question}")

    results = hybrid_search(question, top_k=5)
    chunks = [item for item, score in results]

    sources = [item["chunk_id"] for item in chunks]

    context = "\n\n".join(
        f"[{item['chunk_id']}]\n{item['text']}"
        for item in chunks
    )

    answer = generate_answer(question, chunks) or ""

    print("\nAnswer:\n")
    print(answer)

    if not answer.strip():
        judgment = "VERDICT: FAIL\nREASON: الإجابة فارغة."
    else:
        judgment = evaluate(question, context, answer)

    verdict = "PASS" if "VERDICT: PASS" in judgment else "FAIL"

    result = {
        "question": question,
        "sources": sources,
        "answer": answer,
        "verdict": verdict,
        "judge_response": judgment,
    }

    results_data.append(result)

    print("\nFaithfulness Evaluation:\n")
    print(judgment)


passed = sum(x["verdict"] == "PASS" for x in results_data)
failed = len(results_data) - passed

output_dir = Path("evaluation_results")
output_dir.mkdir(exist_ok=True)

output = {
    "total_tests": len(results_data),
    "passed": passed,
    "failed": failed,
    "faithfulness_rate": passed / len(results_data) if results_data else 0,
    "results": results_data,
}

with open(output_dir / "faithfulness.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 60)
print("FAITHFULNESS SUMMARY")
print("Total:", len(results_data))
print("Passed:", passed)
print("Failed:", failed)
print(f"Faithfulness rate: {output['faithfulness_rate']:.2%}")
print("\nSaved: evaluation_results/faithfulness.json")
