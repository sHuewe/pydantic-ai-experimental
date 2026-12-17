import asyncio
import json

import chromadb
import httpx
import pytest

from config import VectorConfig
from vector_store import ChromaStore, Embedder


def test_real_chroma_retrieval(tmp_path):
    path = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(path))
    collection = client.create_collection("knowledge", embedding_function=None, metadata={
        "cli_agent_embedding_provider": "ollama",
        "cli_agent_embedding_model": "demo",
        "cli_agent_embedding_endpoint": "http://localhost:11434",
    })
    collection.add(ids=["auth", "backup"], documents=["Authentication full text", "Backup full text"],
                   metadatas=[{"source": "auth.md"}, {"source": "backup.md"}],
                   embeddings=[[1.0, 0.0], [0.0, 1.0]])
    config = VectorConfig(database=path, provider="ollama", model="demo",
                          base_url="http://localhost:11434", search_limit=1)

    def mock(request):
        assert request.url.path == "/api/embed"
        assert json.loads(request.content) == {"model": "demo", "input": ["authentication"]}
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as http:
            store = ChromaStore(config, Embedder(config, http))
            hits = await store.search("authentication")
            assert len(hits) == 1
            assert hits[0].id == "auth"
            assert hits[0].source == "auth.md"
            assert hits[0].content == "Authentication full text"
            assert collection.count() == 2
            mismatch = config.model_copy(update={"model": "other"})
            with pytest.raises(ValueError, match="embedding identity"):
                ChromaStore(mismatch, Embedder(mismatch, http))

    asyncio.run(scenario())


def test_openai_embedding_preserves_indices(tmp_path):
    config = VectorConfig(database=tmp_path, provider="openai", model="embed", base_url="http://localhost:9000/v1")

    def mock(request):
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]},
        ]})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as http:
            assert await Embedder(config, http).embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]

    asyncio.run(scenario())
