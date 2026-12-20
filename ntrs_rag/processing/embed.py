"""Generate embeddings and upsert NTRS report chunks into Qdrant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any
import uuid

from qdrant_client import QdrantClient, models
import yaml

from common.logging_config import setup_logging
from common.ollama import OllamaEmbeddingProvider


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"
_LOGGER = setup_logging(__name__)


def _read_settings() -> dict[str, Any]:
    with _CONFIG_FILE.open(encoding="utf-8") as settings_file:
        settings = yaml.safe_load(settings_file)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a mapping in {_CONFIG_FILE}")
    return settings


def _resolve_project_path(path_value: Any, setting_name: str) -> Path:
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError(f"Missing or invalid paths.{setting_name} in {_CONFIG_FILE}")
    path = Path(path_value)
    return path if path.is_absolute() else _PROJECT_ROOT / path


def _close_local_collection(
    client: QdrantClient,
    collection_name: str,
) -> None:
    """Close a local collection before Qdrant removes its storage files."""
    local_client = getattr(client, "_client", None)
    collections = getattr(local_client, "collections", None)
    if isinstance(collections, dict):
        collection = collections.get(collection_name)
        if collection is not None:
            collection.close()


def _create_qdrant_client(
    persist_directory: Path,
    collection_name: str,
    dimension: int,
    model_name: str,
    recreate: bool = False,
) -> QdrantClient:
    client = QdrantClient(path=str(persist_directory))
    if recreate and client.collection_exists(collection_name):
        _close_local_collection(client, collection_name)
        client.delete_collection(collection_name)
        client.close()

        collection_path = (
            persist_directory / "collection" / collection_name
        )
        if collection_path.exists():
            shutil.rmtree(collection_path)
        client = QdrantClient(path=str(persist_directory))

    if client.collection_exists(collection_name):
        collection = client.get_collection(collection_name)
        vectors = collection.config.params.vectors
        if getattr(vectors, "size", None) != dimension:
            client.close()
            raise ValueError(
                f"Qdrant collection {collection_name} has a different vector dimension"
            )
    else:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE,
            ),
            metadata={
                "embedding_model": model_name,
                "embedding_dimension": dimension,
            },
        )
    return client


def _point_id(report_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{report_id}:{chunk_index}"))


def upsert_chunk_file(
    client: QdrantClient,
    collection_name: str,
    provider: OllamaEmbeddingProvider,
    chunk_file: Path,
) -> int:
    """Embed and upsert all chunks from one report file."""
    try:
        chunk_record = json.loads(chunk_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read chunk file {chunk_file}: {error}") from error
    if not isinstance(chunk_record, dict):
        raise ValueError(f"Expected an object in {chunk_file}")

    report_id = chunk_record.get("report_id")
    chunks = chunk_record.get("chunks")
    if not isinstance(report_id, str) or not report_id:
        raise ValueError(f"Chunk file {chunk_file} has an invalid report_id")
    if not isinstance(chunks, list):
        raise ValueError(f"Chunk file {chunk_file} has invalid chunks")

    texts = []
    for chunk in chunks:
        if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
            raise ValueError(f"Chunk file {chunk_file} has an invalid chunk")
        texts.append(chunk["text"])

    embeddings = provider.embed(
        texts,
        prefix="search_document:",
    )
    points = []
    for chunk, embedding in zip(chunks, embeddings):
        chunk_index = chunk.get("chunk_index")
        if not isinstance(chunk_index, int):
            raise ValueError(f"Chunk file {chunk_file} has an invalid chunk_index")
        points.append(
            models.PointStruct(
                id=_point_id(report_id, chunk_index),
                vector=embedding,
                payload={
                    "report_id": report_id,
                    "title": chunk_record.get("title"),
                    "source_filename": chunk_record.get("source_filename"),
                    "source_type": chunk_record.get("source_type"),
                    "page_start": chunk.get("page_start"),
                    "page_end": chunk.get("page_end"),
                    "chunk_index": chunk_index,
                    "token_count": chunk.get("token_count"),
                    "char_count": chunk.get("char_count"),
                    "text": chunk["text"],
                    "report_metadata": chunk_record.get("report_metadata"),
                },
            )
        )

    if points:
        client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )
    return len(points)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Embed chunk files with Ollama and index them in Qdrant."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Qdrant collection before indexing.",
    )
    return parser


def main() -> None:
    """Embed and index every generated chunk file."""
    settings = _read_settings()
    paths = settings.get("paths")
    embedding = settings.get("embedding")
    vector_db = settings.get("vector_db")
    if not isinstance(paths, dict) or not isinstance(embedding, dict):
        raise ValueError("Missing paths or embedding configuration")
    if not isinstance(vector_db, dict):
        raise ValueError("Missing vector_db configuration")

    chunk_dir = _resolve_project_path(paths.get("chunk_dir"), "chunk_dir")
    persist_directory = _resolve_project_path(
        vector_db.get("persist_directory"),
        "vector_db.persist_directory",
    )
    persist_directory.mkdir(parents=True, exist_ok=True)

    collection_name = vector_db.get("collection_name")
    dimension = embedding.get("dimension")
    if not isinstance(collection_name, str) or not collection_name:
        raise ValueError("vector_db.collection_name must be a non-empty string")
    if not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("embedding.dimension must be a positive integer")

    model_name = embedding.get("model_name")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("embedding.model_name must be a non-empty string")

    provider = OllamaEmbeddingProvider(
        host=embedding.get("ollama_host"),
        model=model_name,
        batch_size=embedding.get("batch_size"),
    )
    client = _create_qdrant_client(
        persist_directory,
        collection_name,
        dimension,
        model_name,
        recreate=_build_parser().parse_args().recreate,
    )
    try:
        indexed = 0
        for chunk_file in sorted(chunk_dir.glob("*.json")):
            indexed += upsert_chunk_file(
                client,
                collection_name,
                provider,
                chunk_file,
            )
        print(f"Indexed chunks: {indexed}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
