"""One-question CLI; JSON output is available for evaluation scripts."""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import httpx
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from agents import PlanningRagAgent, TurnResult
from config import Config, api_key, load_config
from vector_store import ChromaStore, Embedder


async def run(config: Config, question: str) -> TurnResult:
    model = config.model
    async with httpx.AsyncClient(timeout=model.timeout_seconds) as chat_http, httpx.AsyncClient() as embedding_http:
        provider = OpenAIProvider(base_url=model.base_url,
                                  api_key=api_key(model.api_key_env) or "local-no-key",
                                  http_client=chat_http)

        def chat(name: str) -> OpenAIChatModel:
            return OpenAIChatModel(name, provider=provider, settings={"timeout": model.timeout_seconds})

        vector = config.knowledge.vector
        store = ChromaStore(vector, Embedder(vector, embedding_http))
        agent = PlanningRagAgent(
            chat(model.name), store, config.agent,
            planning_model=chat(model.planning_model or model.name),
            knowledge_model=chat(model.knowledge_model or model.name),
        )
        return await agent.run_turn(question)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question for the agent")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--json", action="store_true", help="Return answer, plan and knowledge trace as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    # Keep stdout usable for scripts and avoid HTTP-level logging of model URLs.
    for name in ("httpx", "httpcore", "openai", "chromadb"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        result = asyncio.run(run(load_config(args.config), args.question))
    except Exception as exc:
        # The model/HTTP exceptions may contain credentials, URLs or document text.
        if isinstance(exc, (ValueError, FileNotFoundError)):
            parser.exit(1, f"Error: {exc}\n")
        parser.exit(1, f"Agent failed: {type(exc).__name__}\n")
    print(result.model_dump_json(indent=2) if args.json else result.answer)


if __name__ == "__main__":
    main()
