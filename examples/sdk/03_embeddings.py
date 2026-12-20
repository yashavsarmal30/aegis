"""03 - Embeddings (OpenAI-compatible)."""
from aegis_ai import AegisAI

aegis = AegisAI.from_env()

resp = aegis.openai().embeddings.create(
    model="openai/text-embedding-3-small",
    input=["the quick brown fox", "lazy dogs sleep"],
)
for i, item in enumerate(resp.data):
    print(f"vector[{i}]: dim={len(item.embedding)} first3={item.embedding[:3]}")
