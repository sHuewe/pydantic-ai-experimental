"""Explicit query embeddings and retrieval from an externally managed Chroma DB."""
from __future__ import annotations

import asyncio
import json
import math
from typing import Any, Protocol

import chromadb
import httpx
from pydantic import BaseModel

from config import VectorConfig, api_key

MAX_CHUNK_CHARS = 16_000
MAX_CANDIDATE_CHARS = 90_000
MAX_QUERY_CHARS = 2_000

IDENTITY_FIELDS = {
    "cli_agent_embedding_provider": "provider",
    "cli_agent_embedding_model": "model",
    "cli_agent_embedding_endpoint": "base_url",
}


class Chunk(BaseModel):
    id: str
    source: str | None = None
    content: str
    metadata: dict[str, Any]
    distance: float


class SearchStore(Protocol):
    async def search(self, query: str) -> list[Chunk]: ...


class Embedder:
    def __init__(self, config: VectorConfig, client: httpx.AsyncClient):
        self.config = config
        self.client = client
        key = api_key(config.api_key_env)
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        cfg = self.config
        endpoint = cfg.base_url.rstrip("/")
        if cfg.provider == "ollama":
            endpoint += "/api/embed"
            payload = {"model": cfg.model, "input": texts}
        else:
            endpoint += "/embeddings"
            payload = {"model": cfg.model, "input": texts}
        response = await self.client.post(endpoint, json=payload, headers=self.headers,
                                          timeout=cfg.timeout_seconds)
        response.raise_for_status()
        data = response.json()
        if cfg.provider == "ollama":
            vectors = data["embeddings"]
        else:
            rows = sorted(data["data"], key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(texts))):
                raise ValueError("Invalid embedding result indices")
            vectors = [row["embedding"] for row in rows]
        if len(vectors) != len(texts) or any(
            not isinstance(v, list) or not v or not all(
                type(x) in (float, int) and math.isfinite(x) for x in v
            ) for v in vectors
        ):
            raise ValueError("Invalid embedding response")
        if len({len(v) for v in vectors}) != 1:
            raise ValueError("Inconsistent embedding dimensions")
        return vectors


class ChromaStore:
    """The runtime only opens existing collections and queries stored chunks."""

    def __init__(self, config: VectorConfig, embedder: Embedder):
        if not (config.database / "chroma.sqlite3").is_file():
            raise FileNotFoundError(f"No existing Chroma database: {config.database}")
        self.client = chromadb.PersistentClient(path=str(config.database))
        self.collection = self.client.get_collection(config.collection, embedding_function=None)
        for key, field in IDENTITY_FIELDS.items():
            value = (self.collection.metadata or {}).get(key)
            if value is None:
                continue
            expected = getattr(config, field)
            if field == "base_url" and isinstance(value, str):
                value, expected = value.rstrip("/"), expected.rstrip("/")
            if value != expected:
                raise ValueError(f"Incompatible Chroma collection embedding identity: {key}")
        self.config = config
        self.embedder = embedder

    async def search(self, query: str) -> list[Chunk]:
        if not query.strip() or len(query) > MAX_QUERY_CHARS:
            raise ValueError("Search query must contain 1-2000 characters")
        if not await asyncio.to_thread(self.collection.count):
            return []
        vector, = await self.embedder.embed([query])
        result = await asyncio.to_thread(
            self.collection.query,
            query_embeddings=[vector],
            n_results=self.config.search_limit,
            include=["documents", "metadatas", "distances"],
        )
        ids, docs, metadata, distances = (result[k][0] for k in ("ids", "documents", "metadatas", "distances"))
        if len({len(ids), len(docs), len(metadata), len(distances)}) != 1:
            raise ValueError("Misaligned Chroma search results")
        hits = []
        for id_, doc, meta, distance in zip(ids, docs, metadata, distances):
            if not isinstance(doc, str) or not doc.strip():
                continue
            meta = meta or {}
            source = meta.get("source")
            if len(doc) > MAX_CHUNK_CHARS or len(json.dumps(meta, ensure_ascii=False)) > 4096:
                raise ValueError("Oversized Chroma chunk or metadata; split it in the indexing pipeline")
            if not id_ or len(id_) > 256 or not math.isfinite(distance):
                raise ValueError("Invalid Chroma result identifier or distance")
            hits.append(Chunk(id=id_, source=source if isinstance(source, str) else None,
                              content=doc, metadata=meta, distance=distance))
        return hits
