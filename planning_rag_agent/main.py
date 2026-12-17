"""One-question CLI; JSON output is available for evaluation scripts."""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import httpx
import httpx2
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider

from agents import PlanningRagAgent, TurnResult
from config import Config, ModelConfig, api_key, load_config
from vector_store import ChromaStore, Embedder


def build_chat_model(config: ModelConfig, name: str, http: httpx2.AsyncClient):
    """Use Pydantic AI's provider for the corresponding cli-agent model section."""
    provider_type = OllamaProvider if config.provider == "ollama" else OpenAIProvider
    model_type = OllamaModel if config.provider == "ollama" else OpenAIChatModel
    provider = provider_type(base_url=config.chat_base_url,
                             api_key=api_key(config.api_key_env) or "local-no-key",
                             http_client=http)
    return model_type(name, provider=provider,
                      settings={"timeout": config.timeout, "extra_headers": config.headers})


async def run(config: Config, question: str) -> TurnResult:
    model = config.model
    async with httpx2.AsyncClient(timeout=model.timeout) as chat_http, httpx.AsyncClient() as embedding_http:
        vector = config.knowledge.vector
        try:
            store = ChromaStore(vector, Embedder(vector, embedding_http))
        except Exception as exc:
            if vector.required:
                raise
            logging.getLogger(__name__).warning("Optional Chroma unavailable (%s)", type(exc).__name__)
            store = None
        agent = PlanningRagAgent(
            build_chat_model(model, model.model, chat_http), store, config.agent,
            planning_model=build_chat_model(model, model.planning_model or model.model, chat_http),
            knowledge_model=build_chat_model(model, model.knowledge_model or model.model, chat_http),
            knowledge_required=vector.required,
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
