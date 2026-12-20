"""Focused tests for report chunk creation."""

from langchain_core.documents import Document
from unittest.mock import Mock
import unittest

from processing.chunk import chunk_report, validate_chunk_record


class ChunkReportTests(unittest.TestCase):
    def test_creates_report_level_chunks_with_page_ranges(self) -> None:
        page_one_text = "Page one report text has enough words."
        page_two_text = "Page two report text has enough words."
        splitter = Mock()
        splitter.create_documents.return_value = [
            Document(
                page_content=page_one_text,
                metadata={"start_index": 0},
            ),
            Document(
                page_content=page_two_text,
                metadata={"start_index": len(page_one_text) + 2},
            ),
        ]
        report = {
            "report_id": "report-1",
            "title": "Report title",
            "source_filename": "report-1.pdf",
            "source_type": "pdf_ocr",
            "ntrs_metadata": {
                "authors": [{"name": "Author"}],
                "publication_date": "2020-01-01",
                "report_numbers": ["NASA-1"],
                "subject_categories": ["Aeronautics"],
                "distribution": "PUBLIC",
            },
            "source": {
                "source_url": "https://ntrs.nasa.gov/citations/report-1",
                "sha256": "a" * 64,
            },
            "extraction": {
                "method": "pymupdf_tesseract_ocr",
                "ocr_language": "eng",
                "ocr_dpi": 300,
            },
            "pages": [
                {"page_number": 1, "text": page_one_text},
                {"page_number": 2, "text": page_two_text},
            ],
        }

        result = chunk_report(report, splitter)

        self.assertEqual(result["chunk_count"], 2)
        self.assertEqual(result["chunks"][0]["chunk_index"], 0)
        self.assertEqual(result["chunks"][0]["page_start"], 1)
        self.assertEqual(result["chunks"][0]["page_end"], 1)
        self.assertEqual(result["chunks"][0]["char_count"], len(page_one_text))
        self.assertEqual(result["chunks"][0]["text"], page_one_text)
        self.assertEqual(result["chunks"][1]["chunk_index"], 1)
        self.assertEqual(result["chunks"][1]["page_start"], 2)
        self.assertEqual(result["chunks"][1]["page_end"], 2)
        self.assertEqual(result["chunks"][1]["char_count"], len(page_two_text))
        self.assertEqual(result["chunks"][1]["text"], page_two_text)
        self.assertEqual(result["report_metadata"]["title"], "Report title")
        self.assertEqual(result["report_metadata"]["sha256"], "a" * 64)
        validate_chunk_record(result)

    def test_filters_empty_and_disclaimer_pages(self) -> None:
        splitter = Mock()
        splitter.create_documents.return_value = [
            Document(
                page_content="Substantive report text with enough words.",
                metadata={"start_index": 0},
            )
        ]
        report = {
            "report_id": "report-2",
            "source_filename": "report-2.pdf",
            "source_type": "pdf_ocr",
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "General Disclaimer\n"
                        "NASA Scientific and Technical Information Program"
                    ),
                },
                {
                    "page_number": 2,
                    "text": "Substantive report text with enough words.",
                },
                {"page_number": 3, "text": ""},
            ],
        }

        result = chunk_report(report, splitter)

        self.assertEqual(result["cleaned_page_count"], 1)
        self.assertEqual(result["discarded_page_numbers"], [1, 3])
        self.assertEqual(result["chunks"][0]["page_start"], 2)
        self.assertEqual(result["chunks"][0]["page_end"], 2)

    def test_locates_chunks_when_splitter_returns_negative_start_index(self) -> None:
        splitter = Mock()
        splitter.create_documents.return_value = [
            Document(
                page_content="First substantial report text with enough words.",
                metadata={"start_index": 0},
            ),
            Document(
                page_content="Second substantial report text with enough words.",
                metadata={"start_index": -1},
            ),
        ]
        first_page = "First substantial report text with enough words."
        second_page = "Second substantial report text with enough words."
        report = {
            "report_id": "report-3",
            "source_filename": "report-3.pdf",
            "source_type": "pdf_ocr",
            "pages": [
                {"page_number": 1, "text": first_page},
                {"page_number": 2, "text": second_page},
            ],
        }

        result = chunk_report(report, splitter)

        self.assertEqual(result["chunks"][1]["page_start"], 2)
        self.assertEqual(result["chunks"][1]["page_end"], 2)


if __name__ == "__main__":
    unittest.main()
