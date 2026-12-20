"""AutoGen model client routed through the Aegis AI gateway."""
import asyncio

from autogen_core.models import UserMessage

from aegis_ai import AegisAI

shield = AegisAI.from_env()
client = shield.autogen().model_client("gpt-4o-mini")  # OpenAIChatCompletionClient


async def chat() -> str:
    result = await client.create(
        [UserMessage(content="Name three primary colors.", source="user")]
    )
    return result.content


print(asyncio.run(chat()))
