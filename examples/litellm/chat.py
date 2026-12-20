"""LiteLLM chat completion through Aegis AI."""
from aegis_ai import AegisAI

shield = AegisAI.from_env()

resp = shield.litellm().completion(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "hello"}],
)
print(resp.choices[0].message.content)
