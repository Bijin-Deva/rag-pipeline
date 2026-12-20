"""Focused tests for NTRS text extraction and page handling."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from processing.extract import (
    _normalize_whitespace,
    _output_record,
    _parse_text_pages,
    extract_text,
)
from processing.metadata import iter_metadata_records


class ExtractTextTests(unittest.TestCase):
    def test_normalizes_trailing_spaces_and_long_blank_runs(self) -> None:
        text = "First line   \n\n\n\nSecond line\t\n"

        self.assertEqual(_normalize_whitespace(text), "First line\n\nSecond line")

    def test_plain_text_does_not_invent_page_numbers(self) -> None:
        pages = _parse_text_pages("A sufficiently long report body with no page markers.")

        self.assertEqual(pages, [{"page_number": None, "text": "A sufficiently long report body with no page markers."}])

    def test_html_pages_preserve_boundaries_and_remove_repeated_server_header(self) -> None:
        html = (
            "<html><body>"
            '<div class="page"><p>NASA Technical Reports Server</p>'
            "<p>Page one has enough meaningful report text for this HTML extraction test.</p></div>"
            '<div class="page"><p>NASA Technical Reports Server</p>'
            "<p>Page two has enough meaningful report text for this HTML extraction test.</p></div>"
            "</body></html>"
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_folder = Path(temporary_directory) / "report-1"
            report_folder.mkdir()
            (report_folder / "report-1.pdf.txt").write_text(html, encoding="utf-8")

            result = extract_text(report_folder)

        self.assertEqual(result["source_type"], "nasa_fulltext")
        self.assertEqual(result["page_count"], None)
        self.assertEqual(
            result["pages"],
            [
                {
                    "page_number": 1,
                    "text": "Page one has enough meaningful report text for this HTML extraction test.",
                },
                {
                    "page_number": 2,
                    "text": "Page two has enough meaningful report text for this HTML extraction test.",
                },
            ],
        )

    def test_matching_plain_txt_is_used_as_nasa_fulltext(self) -> None:
        report_text = "This is a sufficiently long report body for the extraction smoke test."

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_folder = Path(temporary_directory) / "report-2"
            report_folder.mkdir()
            (report_folder / "report-2.pdf").write_bytes(b"not read when fulltext exists")
            (report_folder / "report-2.txt").write_text(report_text, encoding="utf-8")

            result = extract_text(report_folder)

        self.assertEqual(result["source_type"], "nasa_fulltext")
        self.assertEqual(result["source_filename"], "report-2.txt")
        self.assertEqual(result["pages"][0]["page_number"], None)
        self.assertEqual(result["raw_text"], report_text)

    def test_standalone_text_file_is_used_as_nasa_fulltext(self) -> None:
        report_text = "This standalone text file is sufficiently long for extraction."

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_file = Path(temporary_directory) / "19930091025_Update.pdf.txt"
            report_file.write_text(report_text, encoding="utf-8")

            result = extract_text(report_file)

        self.assertEqual(result["report_id"], "19930091025_Update")
        self.assertEqual(result["source_type"], "nasa_fulltext")
        self.assertEqual(result["source_filename"], "19930091025_Update.pdf.txt")
        self.assertEqual(result["raw_text"], report_text)

    def test_pdf_pages_are_preserved(self) -> None:
        report_text = "A page with enough readable text to pass the near-empty extraction check."
        fake_page = Mock()
        fake_page.get_text.return_value = report_text
        fake_page.get_textpage_ocr.return_value = Mock()
        fake_document = Mock()
        fake_document.page_count = 2
        fake_document.load_page.return_value = fake_page

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_folder = Path(temporary_directory) / "report-3"
            report_folder.mkdir()
            (report_folder / "report-3.pdf").write_bytes(b"placeholder")

            fake_fitz = Mock()
            fake_fitz.open.return_value = fake_document
            fake_fitz.FileDataError = RuntimeError
            fake_fitz.get_tessdata.return_value = "C:/tessdata"
            with patch.dict("sys.modules", {"fitz": fake_fitz}):
                result = extract_text(report_folder)

        fake_document.close.assert_called_once()
        self.assertEqual(result["source_type"], "pdf_ocr")
        self.assertTrue(result["ocr_used"])
        self.assertEqual(result["ocr_language"], "eng")
        self.assertEqual(result["ocr_dpi"], 300)
        self.assertEqual(result["page_count"], 2)
        self.assertEqual(
            [page["page_number"] for page in result["pages"]],
            [1, 2],
        )

    def test_missing_input_is_a_failure_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_folder = Path(temporary_directory) / "empty-report"
            report_folder.mkdir()

            result = extract_text(report_folder)

        self.assertEqual(result["source_type"], "failed")
        self.assertEqual(result["status"], "failed")
        self.assertIn("No fulltext", result["failure_reason"])

    def test_original_metadata_is_joined_by_report_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            metadata_file = Path(temporary_directory) / "metadata.json"
            metadata_file.write_text(
                (
                    '{"id":{"0":19930091025},"title":{"0":"Test report"},'
                    '"abstract":{"0":"Abstract"},'
                    '"authorAffiliations":{"0":[{"meta":{"author":{"name":"A"},'
                    '"organization":{"name":"NASA","location":"US"}}}]},'
                    '"publications":{"0":[{"doi":"10.1234/test",'
                    '"publicationDate":"2020-01-01","publisher":"NASA"}]},'
                    '"sourceIdentifiers":{"0":[]},'
                    '"otherReportNumbers":{"0":["NASA-1"]}}'
                ),
                encoding="utf-8",
            )

            records = dict(
                iter_metadata_records(
                    metadata_file,
                    ["19930091025"],
                )
            )

        self.assertEqual(records["19930091025"]["title"], "Test report")
        self.assertEqual(records["19930091025"]["id"], 19930091025)

    def test_structured_output_keeps_metadata_and_citations_separate(self) -> None:
        result = {
            "report_id": "19930091025",
            "source_type": "pdf_extracted",
            "source_filename": "report.pdf",
            "source_path": "data/raw/19930091025/report.pdf",
            "source_file_size_bytes": 123,
            "sha256": "a" * 64,
            "pdf_metadata": {"title": "PDF title"},
            "library_version": "1.26.7",
            "page_count": 1,
            "char_count": 70,
            "status": "success",
            "pages": [
                {
                    "page_number": 1,
                    "text": "Report text containing DOI 10.1234/example.",
                }
            ],
        }
        metadata = {
            "id": 19930091025,
            "title": "NTRS title",
            "publications": [{"doi": "10.1234/example"}],
            "sourceIdentifiers": [],
        }

        output = _output_record(result, metadata)

        self.assertEqual(output["title"], "NTRS title")
        self.assertEqual(output["pdf_metadata"]["title"], "PDF title")
        self.assertEqual(
            output["citations"]["metadata"][0]["value"],
            "10.1234/example",
        )
        self.assertEqual(
            output["citations"]["pdf_text"][0]["page_numbers"],
            [1],
        )

    def test_structured_output_handles_null_metadata_lists(self) -> None:
        result = {
            "report_id": "19930080719",
            "source_type": "pdf_extracted",
            "source_filename": "report.pdf",
            "source_path": "data/raw/19930080719/report.pdf",
            "source_file_size_bytes": 123,
            "sha256": "a" * 64,
            "pdf_metadata": {},
            "library_version": "1.26.7",
            "page_count": 1,
            "char_count": 70,
            "status": "success",
            "pages": [{"page_number": 1, "text": "Enough report text."}],
        }
        metadata = {
            "publications": None,
            "sourceIdentifiers": None,
        }

        output = _output_record(result, metadata)

        self.assertEqual(output["citations"]["metadata"], [])
        self.assertEqual(output["citations"]["pdf_text"], [])


if __name__ == "__main__":
    unittest.main()
