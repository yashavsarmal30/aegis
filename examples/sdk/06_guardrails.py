"""06 - Guardrails (screen text before it reaches the model)."""
from aegis_ai import AegisAI

aegis = AegisAI.from_env()

result = aegis.evaluate_guardrail(
    stage="input",
    input="My email is jane.doe@example.com, store it.",
)
print("allowed:", result.allowed)
print("decision:", result.decision)
print("reason:", result.reason)
