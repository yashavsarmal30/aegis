"""11 - Virtual keys & governance headers."""
from aegis_ai import AegisAI

aegis = AegisAI.from_env()

# The virtual key + identity headers the SDK attaches to every request.
headers = aegis.create_headers(provider="openai")
print(headers)
