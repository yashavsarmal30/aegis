"""01 - Chat completions (OpenAI-compatible)."""
from aegis_ai import AegisAI

aegis = AegisAI.from_env()

resp = aegis.openai().chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": "Name three primary colors."}],
)
print(resp.choices[0].message.content)
