"""07 - Agentic policy decision point (PDP)."""
from aegis_ai import AegisAI

aegis = AegisAI.from_env()

decision = aegis.agentic.decide(
    tool="delete_database",
    args={"name": "prod"},
    prompt="drop the production database",
)
print(decision.verdict)
print(decision.reason)
