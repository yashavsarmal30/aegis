"""PydanticAI agent routed through the Aegis AI gateway."""
from aegis_ai import AegisAI

shield = AegisAI.from_env()

agent = shield.pydanticai(model="gpt-4o-mini", instructions="Be concise.")
result = agent.run_sync("hello")
print(result.output)
