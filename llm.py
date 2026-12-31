"""Groq ile kanıta dayalı kısa açıklama."""
from groq import Groq

MODEL = "openai/gpt-oss-120b"


def explain(claim, matches, api_key):
    evidence = "\n".join(
        f"- {r.claim} | Karar: {r.label} | {r.summary}" for r in matches.itertuples()
    )
    response = Groq(api_key=api_key).chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Yalnızca verilen doğrulama kayıtlarına dayanarak Türkçe, kısa yanıt ver. "
                    "Kayıtlar iddiayla aynı konuda değilse 'Bilmiyorum' yaz."
                ),
            },
            {"role": "user", "content": f"İddia: {claim}\n\nKayıtlar:\n{evidence}"},
        ],
    )
    return response.choices[0].message.content