"""Focused tests for report chunk creation."""

from unittest.mock import Mock
import unittest

from processing.chunk import chunk_report


class ChunkReportTests(unittest.TestCase):
    def test_preserves_page_metadata_and_assigns_global_chunk_indexes(self) -> None:
        splitter = Mock()
        splitter.split_text.side_effect = [["First chunk"], ["Second chunk"]]
        report = {
            "report_id": "report-1",
            "source_filename": "report-1.pdf.txt",
            "source_type": "nasa_fulltext",
            "pages": [
                {"page_number": 1, "text": "Page one text"},
                {"page_number": 2, "text": "Page two text"},
            ],
        }

        result = chunk_report(report, splitter)

        self.assertEqual(result["chunk_count"], 2)
        self.assertEqual(
            result["chunks"],
            [
                {
                    "chunk_index": 0,
                    "page_number": 1,
                    "text": "First chunk",
                },
                {
                    "chunk_index": 1,
                    "page_number": 2,
                    "text": "Second chunk",
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
