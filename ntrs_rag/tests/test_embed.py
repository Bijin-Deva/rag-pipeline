"""Focused tests for Ollama embedding and Qdrant indexing."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from common.ollama import OllamaEmbeddingProvider
from processing.embed import _create_qdrant_client, upsert_chunk_file


class EmbedTests(unittest.TestCase):
    def test_recreate_removes_collection_directory_before_reopening(self) -> None:
        old_client = Mock()
        old_client.collection_exists.return_value = True
        local_collection = Mock()
        old_client._client.collections = {
            "ntrs_reports": local_collection,
        }
        new_client = Mock()
        new_client.collection_exists.return_value = False

        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            patch(
                "processing.embed.QdrantClient",
                side_effect=[old_client, new_client],
            ),
            patch("processing.embed.shutil.rmtree") as remove_tree,
        ):
            persist_directory = Path(temporary_directory)
            collection_path = (
                persist_directory / "collection" / "ntrs_reports"
            )
            collection_path.mkdir(parents=True)
            client = _create_qdrant_client(
                persist_directory,
                "ntrs_reports",
                768,
                "nomic-embed-text",
                recreate=True,
            )

        self.assertIs(client, new_client)
        old_client.delete_collection.assert_called_once_with("ntrs_reports")
        local_collection.close.assert_called_once_with()
        old_client.close.assert_called_once_with()
        remove_tree.assert_called_once_with(
            collection_path
        )
        new_client.create_collection.assert_called_once()

    def test_document_prefix_is_applied_to_embedding_inputs(self) -> None:
        client = Mock()
        client.embed.return_value = Mock(embeddings=[[0.1, 0.2]])
        provider = OllamaEmbeddingProvider(
            "http://127.0.0.1:11434",
            "nomic-embed-text",
            32,
        )
        provider._client = client

        embeddings = provider.embed(
            ["Report text"],
            prefix="search_document:",
        )

        self.assertEqual(embeddings, [[0.1, 0.2]])
        client.embed.assert_called_once_with(
            model="nomic-embed-text",
            input=["search_document:Report text"],
        )

    def test_chunk_payload_uses_page_ranges_and_report_metadata(self) -> None:
        chunk_record = {
            "report_id": "report-1",
            "title": "Report title",
            "source_filename": "report-1.pdf",
            "source_type": "pdf_ocr",
            "report_metadata": {
                "title": "Report title",
                "source_url": "https://ntrs.nasa.gov/report-1",
                "sha256": "a" * 64,
            },
            "chunks": [
                {
                    "chunk_index": 0,
                    "page_start": 1,
                    "page_end": 2,
                    "token_count": 10,
                    "char_count": 50,
                    "text": "Report text",
                }
            ],
        }
        provider = Mock()
        provider.embed.return_value = [[0.1, 0.2]]
        client = Mock()

        with tempfile.TemporaryDirectory() as temporary_directory:
            chunk_file = Path(temporary_directory) / "report-1.json"
            chunk_file.write_text(
                json.dumps(chunk_record),
                encoding="utf-8",
            )
            indexed = upsert_chunk_file(
                client,
                "ntrs_reports",
                provider,
                chunk_file,
            )

        self.assertEqual(indexed, 1)
        provider.embed.assert_called_once_with(
            ["Report text"],
            prefix="search_document:",
        )
        point = client.upsert.call_args.kwargs["points"][0]
        self.assertEqual(point.payload["page_start"], 1)
        self.assertEqual(point.payload["page_end"], 2)
        self.assertEqual(point.payload["title"], "Report title")
        self.assertEqual(
            point.payload["report_metadata"]["source_url"],
            "https://ntrs.nasa.gov/report-1",
        )


if __name__ == "__main__":
    unittest.main()
