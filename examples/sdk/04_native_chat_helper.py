"""04 - Native chat helper + raw requests."""
from aegis_ai import AegisAI

aegis = AegisAI.from_env()

# One-shot chat that returns a plain dict (no OpenAI client needed).
data = aegis.chat(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": "Reply with the single word: pong"}],
)
print(data["choices"][0]["message"]["content"])

# Raw call to any gateway endpoint.
models = aegis.request("GET", "/v1/models")
print([m["id"] for m in models["data"][:5]])
