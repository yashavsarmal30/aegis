"""LlamaIndex chat: a guarded LLM via the aegis SDK."""
from aegis_ai import AegisAI

shield = AegisAI.from_env()

llm = shield.llamaindex().llm("gpt-4o-mini")
resp = llm.complete("hello")

print(resp)
