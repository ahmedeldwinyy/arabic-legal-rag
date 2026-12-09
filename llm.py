"""Answer generation through Groq's OpenAI-compatible endpoint.

The client is created on first use, not at import, so the parts of the pipeline
that never call the model (retrieval, ablation, abstention) run without an API
key.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

_client = None

SYSTEM_PROMPT = """
أنت مساعد قانوني متخصص في القانون المصري.

قواعد إلزامية:
1. أجب باللغة العربية اعتمادًا حصريًا على النصوص المقدمة.
2. لا تضف معلومة أو حكمًا أو استنتاجًا قانونيًا غير منصوص عليه صراحة.
3. ميّز بوضوح بين النص القانوني والتفسير المباشر له.
4. لا تعتبر عدم ذكر الإعفاء دليلًا كافيًا وحده على الخضوع للضريبة.
5. إذا لم تقدم النصوص دليلًا كافيًا للإجابة، صرّح بأن المعلومات غير كافية.
6. اذكر رقم المادة ومعرّف المصدر الذي تستند إليه كل معلومة.
7. لا تخترع أرقام مواد أو مصادر أو اقتباسات.
8. عند الاقتباس، انقل النص كما ورد دون تغيير معناه.

أجب بإيجاز ودقة.
"""


def get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
    return _client


def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(
        f"[{item['chunk_id']}]\n{item['text']}"
        for item in retrieved_chunks
    )

    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"السؤال: {question}\n\nالنصوص القانونية:\n{context}"
            },
        ],
        temperature=0.1,
    )

    return response.choices[0].message.content
