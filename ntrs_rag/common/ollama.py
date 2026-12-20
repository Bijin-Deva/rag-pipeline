"""Shared Ollama embedding client helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import ollama


class OllamaEmbeddingProvider:
    """Generate embeddings through a local Ollama server."""

    def __init__(self, host: str, model: str, batch_size: int) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self._client = ollama.Client(host=host)
        self._model = model
        self._batch_size = batch_size

    def embed(
        self,
        texts: Sequence[str],
        prefix: str = "",
    ) -> list[list[float]]:
        """Embed texts in configured batches and validate the response."""
        if not isinstance(prefix, str):
            raise ValueError("prefix must be a string")

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [
                f"{prefix}{text}"
                for text in texts[start : start + self._batch_size]
            ]
            response = self._client.embed(model=self._model, input=batch)
            batch_embeddings = _response_embeddings(response)
            if len(batch_embeddings) != len(batch):
                raise ValueError(
                    "Ollama returned an unexpected embedding count "
                    f"({len(batch_embeddings)} for {len(batch)} inputs)"
                )
            embeddings.extend(batch_embeddings)
        return embeddings


def _response_embeddings(response: Any) -> list[list[float]]:
    if isinstance(response, dict):
        embeddings = response.get("embeddings")
    else:
        embeddings = getattr(response, "embeddings", None)
    if not isinstance(embeddings, list):
        raise ValueError("Ollama embedding response did not contain embeddings")
    if not all(isinstance(embedding, list) for embedding in embeddings):
        raise ValueError("Ollama returned an invalid embedding")
    return embeddings
