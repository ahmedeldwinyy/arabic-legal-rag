from hybrid_search import hybrid_search
from llm import generate_answer
import json


def ask(question):
    exhaustive_phrases = [
        "السلع والخدمات المعفاة",
        "قائمة الإعفاءات",
        "كل الإعفاءات"
    ]

    if any(phrase in question for phrase in exhaustive_phrases):
        path = "data/processed/segmented/exemptions_chunks.jsonl"

        with open(path, encoding="utf-8") as f:
            chunks = [
                json.loads(line)
                for line in f
                if line.strip()
            ]

        print("\nالنصوص القانونية للإعفاءات كما وردت في المصدر:\n")

        for chunk in chunks:
            print(f"[{chunk['chunk_id']}]")
            print(chunk["text"])
            print("-" * 60)

        print("\nالمصادر:")
        for chunk in chunks:
            print("-", chunk["chunk_id"])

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
