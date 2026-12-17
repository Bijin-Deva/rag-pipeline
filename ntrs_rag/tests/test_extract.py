"""Focused tests for NTRS text extraction and page handling."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from processing.extract import _normalize_whitespace, _parse_text_pages, extract_text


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
            with patch.dict("sys.modules", {"fitz": fake_fitz}):
                result = extract_text(report_folder)

        fake_document.close.assert_called_once()
        self.assertEqual(result["source_type"], "pdf_extracted")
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


if __name__ == "__main__":
    unittest.main()
