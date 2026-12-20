"""Retrieve relevant report chunks from the configured Qdrant database."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
import yaml

from common.ollama import OllamaEmbeddingProvider


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"


class NTRSRetriever:
    """Embed queries and retrieve semantically similar report chunks."""

    def __init__(
        self,
        *,
        persist_directory: Path,
        collection_name: str,
        embedding_provider: OllamaEmbeddingProvider,
    ) -> None:
        self._client = QdrantClient(path=str(persist_directory))
        self._collection_name = collection_name
        self._embedding_provider = embedding_provider

    def retrieve(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if limit <= 0:
            raise ValueError("limit must be a positive integer")

        query_embedding = self._embedding_provider.embed(
            [query],
            prefix="search_query:",
        )[0]
        query_response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "score": result.score,
                "payload": result.payload or {},
            }
            for result in query_response.points
        ]

    def close(self) -> None:
        self._client.close()


def create_retriever() -> NTRSRetriever:
    """Create a retriever from the shared project configuration."""
    with _CONFIG_FILE.open(encoding="utf-8") as settings_file:
        settings = yaml.safe_load(settings_file)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a mapping in {_CONFIG_FILE}")

    embedding = settings.get("embedding")
    vector_db = settings.get("vector_db")
    if not isinstance(embedding, dict) or not isinstance(vector_db, dict):
        raise ValueError("Missing embedding or vector_db configuration")

    persist_value = vector_db.get("persist_directory")
    if not isinstance(persist_value, str) or not persist_value:
        raise ValueError("Missing vector_db.persist_directory")
    persist_directory = Path(persist_value)
    if not persist_directory.is_absolute():
        persist_directory = _PROJECT_ROOT / persist_directory

    collection_name = vector_db.get("collection_name")
    if not isinstance(collection_name, str) or not collection_name:
        raise ValueError("Missing vector_db.collection_name")

    provider = OllamaEmbeddingProvider(
        host=embedding.get("ollama_host"),
        model=embedding.get("model_name"),
        batch_size=embedding.get("batch_size"),
    )
    return NTRSRetriever(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=provider,
    )
