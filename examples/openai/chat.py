"""OpenAI SDK drop-in: chat completions through Aegis AI.

Point the stock OpenAI client at the gateway and keep your code - every call is
now routed, guardrailed, cached, and logged.

    pip install openai
    export AEGIS_BASE_URL=http://localhost:8080
    export AEGIS_VIRTUAL_KEY=<virtual-key>
    python chat.py
"""
import os

from openai import OpenAI

base_url = os.environ.get("AEGIS_BASE_URL", "http://localhost:8080")
api_key = os.environ.get("AEGIS_VIRTUAL_KEY", "")

client = OpenAI(
    base_url=base_url.rstrip("/") + "/v1",
    api_key=api_key,
)

resp = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": "Name three primary colors."}],
)
print(resp.choices[0].message.content)
