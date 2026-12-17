"""Operator-owned configuration using cli-agent's shared TOML keys."""
from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

log = logging.getLogger(__name__)


class ModelConfig(BaseModel):
    provider: Literal["ollama", "openai"] = "ollama"
    model: str = Field(default="qwen3.5:9b", min_length=1, validation_alias=AliasChoices("model", "name"))
    base_url: str = Field(default="http://localhost:11434", min_length=1)
    api_key_env: str | None = None
    timeout: float = Field(default=120, gt=0, validation_alias=AliasChoices("timeout", "timeout_seconds"))
    headers: dict[str, str] = Field(default_factory=dict)
    context_length: int | None = Field(default=None, gt=0)
    # Experiment-only settings; load_config also accepts these in [experiment].
    planning_model: str | None = None
    knowledge_model: str | None = None

    @model_validator(mode="before")
    @classmethod
    def legacy_provider(cls, value):
        # The first experiment used name + an OpenAI-compatible URL, without provider.
        if isinstance(value, dict) and "name" in value and "provider" not in value:
            return {**value, "provider": "openai"}
        return value

    @field_validator("headers")
    @classmethod
    def no_static_authorization(cls, headers):
        if any(name.strip().casefold() == "authorization" for name in headers):
            raise ValueError("Static Authorization headers are not supported; use api_key_env")
        return headers

    @property
    def chat_base_url(self) -> str:
        root = self.base_url.rstrip("/")
        # Pydantic AI talks to Ollama via its OpenAI-compatible chat API.
        if self.provider == "ollama" and not root.endswith("/v1"):
            return root + "/v1"
        return root


class VectorConfig(BaseModel):
    backend: Literal["chroma"] = "chroma"
    database: Path
    collection: str = Field(default="knowledge", min_length=1)
    provider: Literal["ollama", "openai"] = "ollama"
    model: str = Field(default="embeddinggemma", min_length=1)
    base_url: str = Field(default="http://localhost:11434", min_length=1)
    api_key_env: str | None = None
    search_limit: int = Field(default=5, ge=1, le=20)
    required: bool = True
    # Experiment-only setting; load_config accepts [experiment].embedding_timeout.
    timeout_seconds: float = Field(default=90, gt=0)

    @model_validator(mode="before")
    @classmethod
    def chroma_only(cls, value):
        if isinstance(value, dict) and any(k in value for k in ("mode", "source", "max_files")):
            raise ValueError("Only Chroma is supported: use backend='chroma' without mode, source or max_files")
        return value


class KnowledgeConfig(BaseModel):
    vector: VectorConfig


class AgentConfig(BaseModel):
    # Unlike cli-agent, planning is on by default for this specific experiment.
    planning_enabled: bool = True
    max_planning_tool_calls: int = Field(default=10, ge=0)
    max_additional_knowledge_calls: int = Field(default=5, ge=0)
    # Experiment-only setting; load_config also accepts it in [experiment].
    max_knowledge_searches: int = Field(default=4, ge=0, le=20)


class Config(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    knowledge: KnowledgeConfig
    agent: AgentConfig = Field(default_factory=AgentConfig)


def load_config(path: Path) -> Config:
    path = path.resolve()
    with path.open("rb") as file:
        raw = tomllib.load(file)
    model = raw.setdefault("model", {})
    # Normalize the legacy spelling before applying the existing ENV overrides.
    if "name" in model and "provider" not in model:
        model["provider"] = "openai"
    for variable, field in (("LLM_MODEL", "model"), ("LLM_BASE_URL", "base_url")):
        if variable in os.environ:
            model[field] = os.environ[variable]
    experiment = raw.pop("experiment", {})
    experiment_keys = {"planning_model", "knowledge_model", "max_knowledge_searches", "embedding_timeout"}
    if not isinstance(experiment, dict) or set(experiment) - experiment_keys:
        raise ValueError("Unsupported [experiment] option")
    for field in ("planning_model", "knowledge_model"):
        if field in experiment:
            model[field] = experiment[field]
    if "max_knowledge_searches" in experiment:
        raw.setdefault("agent", {})["max_knowledge_searches"] = experiment["max_knowledge_searches"]
    if "embedding_timeout" in experiment:
        raw.setdefault("knowledge", {}).setdefault("vector", {})["timeout_seconds"] = experiment["embedding_timeout"]

    config = Config.model_validate(raw)
    vector = config.knowledge.vector
    vector.database = (path.parent / vector.database.expanduser()).resolve()
    # Do not silently give users the impression that unsupported settings are applied.
    if config.model.context_length is not None:
        log.warning("model.context_length is accepted for compatibility but not enforced; configure the model server")
    for key in ("timezone", "system_prompt", "evidence_enabled", "evidence_validation_enabled",
                "sub_runs_enabled", "mcp_tool_timeout"):
        if key in raw.get("agent", {}):
            log.warning("agent.%s is not implemented in this experiment", key)
    return config


def api_key(env_name: str | None) -> str | None:
    if env_name is None:
        return None
    value = os.getenv(env_name)
    if not value:
        raise ValueError(f"Set the environment variable {env_name}, or omit api_key_env for a local service.")
    return value
