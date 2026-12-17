"""Create a tiny fictional knowledge collection. Never called by an agent."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import chromadb
import httpx

from config import VectorConfig, load_config
from vector_store import Embedder, IDENTITY_FIELDS

DOCUMENTS = [
    ("northstar-auth", "Northstar/auth.md",
     "The fictional Northstar application supports OIDC. Configure the issuer URL, "
     "client ID and client secret. The service validates the issuer, audience and signature of access tokens."),
    ("northstar-setup", "Northstar/setup.md",
     "Northstar runs behind a reverse proxy. Set PUBLIC_BASE_URL to the external HTTPS URL. "
     "The OIDC callback must be registered as <PUBLIC_BASE_URL>/oauth/callback."),
    ("northstar-rotation", "Northstar/operations.md",
     "Rotate the OIDC client secret by creating a second secret at the identity provider, updating the application "
     "configuration, restarting Northstar, checking a test login, then retiring the old secret."),
    ("northstar-backup", "Northstar/backup.md",
     "Every night Northstar exports its configuration to an encrypted backup. "
     "Use the backup to restore a clean instance, then supply the client secret from the secret store separately."),
]


async def seed(config: VectorConfig) -> None:
    # Never overwrite/reuse an existing database; the configured path must be fresh.
    if config.database.exists():
        raise FileExistsError(f"Choose a fresh path for the demo database: {config.database}")
    async with httpx.AsyncClient() as http:
        embeddings = await Embedder(config, http).embed([item[2] for item in DOCUMENTS])
    config.database.mkdir(parents=True, exist_ok=False)
    client = chromadb.PersistentClient(path=str(config.database))
    identity = {key: getattr(config, field) for key, field in IDENTITY_FIELDS.items()}
    collection = client.create_collection(config.collection, embedding_function=None, metadata=identity)
    collection.add(
        ids=[item[0] for item in DOCUMENTS],
        documents=[item[2] for item in DOCUMENTS],
        embeddings=embeddings,
        metadatas=[{"source": item[1]} for item in DOCUMENTS],
    )
    print(f"Seeded {collection.count()} fictional chunks in {config.database}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    args = parser.parse_args()
    asyncio.run(seed(load_config(args.config).knowledge.vector))
