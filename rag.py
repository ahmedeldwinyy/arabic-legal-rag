"""Question answering over the segmented corpus.

Retrieval is gated by a relevance threshold before the model is called: if the
best dense hit is below hybrid_search.ABSTENTION_THRESHOLD the system says so
and returns no answer, instead of generating from five chunks that may have
nothing to do with the question.
"""

import json

from hybrid_search import (
    ABSTENTION_THRESHOLD,
    hybrid_search,
    retrieval_confidence,
)
from llm import generate_answer

EXEMPTIONS_FILE = "data/processed/segmented/exemptions_chunks.jsonl"

EXHAUSTIVE_PHRASES = [
    "السلع والخدمات المعفاة",
    "قائمة الإعفاءات",
    "كل الإعفاءات",
]


def ask(question):
    # A question that names the exemption list wants the list itself, not a
    # generated summary of it. This is a keyword shortcut, not retrieval.
    if any(phrase in question for phrase in EXHAUSTIVE_PHRASES):
        with open(EXEMPTIONS_FILE, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]

        print("\nالنصوص القانونية للإعفاءات كما وردت في المصدر:\n")

        for chunk in chunks:
            print(f"[{chunk['chunk_id']}]")
            print(chunk["text"])
            print("-" * 60)

        print("\nالمصادر:")
        for chunk in chunks:
            print("-", chunk["chunk_id"])
        return

    confidence = retrieval_confidence(question)

    if confidence < ABSTENTION_THRESHOLD:
        print(
            "\nلا توجد نصوص قانونية ذات صلة كافية في هذه المدونة للإجابة "
            "على هذا السؤال."
        )
        print(
            f"أعلى درجة تشابه: {confidence:.3f} "
            f"(الحد المطلوب {ABSTENTION_THRESHOLD:.2f})"
        )
        return

    results = hybrid_search(question, top_k=5)
    chunks = [item for item, _ in results]

    if not chunks:
        print("لم يتم العثور على نصوص قانونية ذات صلة.")
        return

    answer = generate_answer(question, chunks)

    print("\nالإجابة:\n")
    print(answer)

    print("\nالمصادر المسترجعة:")
    for chunk in chunks:
        print("-", chunk["chunk_id"])


if __name__ == "__main__":
    question = input("اكتب سؤالك القانوني: ").strip()

    if question:
        ask(question)
