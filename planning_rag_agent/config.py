"""Operator-owned configuration; no cli-agent dependency."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    name: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=120, gt=0)
    planning_model: str | None = None
    knowledge_model: str | None = None


class VectorConfig(BaseModel):
    database: Path
    collection: str = Field(default="knowledge", min_length=1)
    provider: Literal["ollama", "openai"]
    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_key_env: str | None = None
    search_limit: int = Field(default=5, ge=1, le=20)
    timeout_seconds: float = Field(default=60, gt=0)


class KnowledgeConfig(BaseModel):
    vector: VectorConfig


class AgentConfig(BaseModel):
    max_additional_knowledge_calls: int = Field(default=5, ge=1, le=20)
    max_knowledge_searches: int = Field(default=4, ge=0, le=20)


class Config(BaseModel):
    model: ModelConfig
    knowledge: KnowledgeConfig
    agent: AgentConfig = Field(default_factory=AgentConfig)


def load_config(path: Path) -> Config:
    path = path.resolve()
    with path.open("rb") as file:
        raw = tomllib.load(file)
    # Convenience overrides for the chat endpoint (not the embedding endpoint).
    for variable, field in (("LLM_MODEL", "name"), ("LLM_BASE_URL", "base_url")):
        if variable in os.environ:
            raw.setdefault("model", {})[field] = os.environ[variable]
    config = Config.model_validate(raw)
    vector = config.knowledge.vector
    vector.database = (path.parent / vector.database.expanduser()).resolve()
    return config


def api_key(env_name: str | None) -> str | None:
    if env_name is None:
        return None
    value = os.getenv(env_name)
    if not value:
        raise ValueError(f"Set the environment variable {env_name}, or omit api_key_env for a local service.")
    return value
