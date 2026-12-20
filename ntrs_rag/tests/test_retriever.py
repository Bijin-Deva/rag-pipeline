"""Focused tests for Qdrant retrieval calls."""

from pathlib import Path
from unittest.mock import Mock, patch
import unittest

from rag.retriever import NTRSRetriever


class NTRSRetrieverTests(unittest.TestCase):
    def test_queries_qdrant_with_the_embedded_query(self) -> None:
        provider = Mock()
        provider.embed.return_value = [[0.1, 0.2]]
        result = Mock(score=0.9, payload={"report_id": "report-1"})

        with patch("rag.retriever.QdrantClient") as client_class:
            client_class.return_value.query_points.return_value.points = [result]
            retriever = NTRSRetriever(
                persist_directory=Path("unused"),
                collection_name="ntrs_reports",
                embedding_provider=provider,
            )
            retrieved = retriever.retrieve("What happened?", limit=3)

        client_class.return_value.query_points.assert_called_once_with(
            collection_name="ntrs_reports",
            query=[0.1, 0.2],
            limit=3,
            with_payload=True,
        )
        provider.embed.assert_called_once_with(
            ["What happened?"],
            prefix="search_query:",
        )
        self.assertEqual(retrieved[0]["payload"]["report_id"], "report-1")


if __name__ == "__main__":
    unittest.main()
