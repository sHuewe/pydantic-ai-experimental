import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic_ai import Agent
from pydantic_ai.models.ollama import OllamaModel

from config import ModelConfig, load_config
from main import build_chat_model


SHARED_CONFIG = '''
[model]
provider = "openai"
model = "glm-model"
base_url = "https://litellm.example.org/v1"
timeout = 80
api_key_env = "LLM_API_KEY"
context_length = 262144
[model.headers]
X-Project = "example"

[knowledge.vector]
backend = "chroma"
database = "knowledge/chroma"
collection = "docs"
provider = "ollama"
model = "embeddinggemma"
base_url = "http://localhost:11434"
search_limit = 7
required = false

[agent]
planning_enabled = false
max_planning_tool_calls = 2
max_additional_knowledge_calls = 0
evidence_enabled = false
'''


def test_copied_cli_agent_sections(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    path = tmp_path / "config.toml"
    path.write_text(SHARED_CONFIG)
    cfg = load_config(path)
    assert cfg.model.model == "glm-model"
    assert cfg.model.timeout == 80
    assert cfg.model.provider == "openai"
    assert cfg.model.chat_base_url == "https://litellm.example.org/v1"
    assert cfg.model.api_key_env == "LLM_API_KEY"
    assert cfg.model.headers == {"X-Project": "example"}
    assert cfg.knowledge.vector.database == tmp_path / "knowledge/chroma"
    assert cfg.knowledge.vector.backend == "chroma"
    assert cfg.knowledge.vector.search_limit == 7
    assert not cfg.knowledge.vector.required
    assert not cfg.agent.planning_enabled
    assert cfg.agent.max_planning_tool_calls == 2
    assert cfg.agent.max_additional_knowledge_calls == 0
    assert "model.context_length" in caplog.text
    assert "agent.evidence_enabled" in caplog.text


def test_experiment_config_and_env_overrides(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text(SHARED_CONFIG + '''
[experiment]
planning_model = "planner"
knowledge_model = "knowledge"
max_knowledge_searches = 3
embedding_timeout = 55
''')
    monkeypatch.setenv("LLM_MODEL", "override")
    monkeypatch.setenv("LLM_BASE_URL", "https://other.example.org/v1")
    cfg = load_config(path)
    assert cfg.model.model == "override"
    assert cfg.model.base_url == "https://other.example.org/v1"
    assert cfg.model.planning_model == "planner"
    assert cfg.model.knowledge_model == "knowledge"
    assert cfg.agent.max_knowledge_searches == 3
    assert cfg.knowledge.vector.timeout_seconds == 55


def test_old_config_spelling(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    path = tmp_path / "config.toml"
    path.write_text('''
[model]
name = "old-model"
base_url = "https://llm.example.org/v1"
timeout_seconds = 42
[knowledge.vector]
database = "chroma"
provider = "ollama"
model = "embeddinggemma"
base_url = "http://localhost:11434"
timeout_seconds = 60
[agent]
max_knowledge_searches = 3
''')
    cfg = load_config(path)
    assert cfg.model.model == "old-model"
    assert cfg.model.provider == "openai"
    assert cfg.model.timeout == 42
    assert cfg.agent.max_knowledge_searches == 3
    assert cfg.knowledge.vector.timeout_seconds == 60


def test_reject_sqlite_and_static_authorization(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(SHARED_CONFIG.replace('backend = "chroma"', 'backend = "sqlite"'))
    with pytest.raises(ValueError, match="backend"):
        load_config(path)
    with pytest.raises(ValueError, match="Authorization"):
        ModelConfig(headers={"authorization": "Bearer static"})


@pytest.mark.parametrize("provider,base_url,expected_path", [
    ("ollama", "http://localhost:11434", "/v1/chat/completions"),
    ("ollama", "http://localhost:11434/v1/", "/v1/chat/completions"),
    ("openai", "https://llm.example.org/api/v1", "/api/v1/chat/completions"),
])
def test_model_config_real_pydantic_ai_http_request(provider, base_url, expected_path, monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "dummy-key")
    cfg = ModelConfig(provider=provider, model="test-model", base_url=base_url,
                      timeout=51, headers={"X-Project": "project"}, api_key_env="TEST_MODEL_KEY")

    def mock(request):
        assert request.url.path == expected_path
        assert request.headers["X-Project"] == "project"
        assert request.headers["Authorization"] == "Bearer dummy-key"
        assert json.loads(request.content)["model"] == "test-model"
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Answer"}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        })

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as http:
            model = build_chat_model(cfg, cfg.model, http)
            assert isinstance(model, OllamaModel) == (provider == "ollama")
            assert (await Agent(model).run("Question")).output == "Answer"

    asyncio.run(scenario())
