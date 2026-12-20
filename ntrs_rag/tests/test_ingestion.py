"""Focused tests for the NASA metadata and PDF ingestion helpers."""

import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ingestion.download_fulltext import (
    deduplicate_existing_pdfs,
    download_pdf,
    find_exact_result,
    get_public_pdf_downloads,
    run_ingestion,
)
from ingestion.inspect_metadata import iter_report_ids


class IngestionTests(unittest.TestCase):
    def test_metadata_report_ids_are_streamed_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            metadata_file = Path(temporary_directory) / "metadata.json"
            metadata_file.write_text(
                json.dumps(
                    {
                        "id": {
                            "0": 19930091025,
                            "1": "19930091026",
                            "2": "not-an-id",
                            "3": None,
                        }
                    }
                ),
                encoding="utf-8",
            )

            report_ids = list(iter_report_ids(metadata_file))

        self.assertEqual(report_ids, ["19930091025", "19930091026"])

    def test_exact_result_must_match_the_requested_report_id(self) -> None:
        payload = {"results": [{"id": 123}, {"id": 19930091025}]}

        self.assertEqual(
            find_exact_result(payload, "19930091025"),
            {"id": 19930091025},
        )
        self.assertIsNone(find_exact_result(payload, "999"),)

    def test_only_public_pdf_downloads_are_returned(self) -> None:
        result = {
            "distribution": "PUBLIC",
            "downloadsAvailable": True,
            "downloads": [
                {
                    "name": "report.pdf",
                    "mimetype": "application/pdf",
                    "links": {"pdf": "/api/citations/1/downloads/report.pdf"},
                },
                {
                    "name": "report.txt",
                    "mimetype": "text/plain",
                    "links": {"pdf": "/api/citations/1/downloads/report.txt"},
                },
            ],
        }

        self.assertEqual(
            get_public_pdf_downloads(result),
            [
                {
                    "name": "report.pdf",
                    "url": "/api/citations/1/downloads/report.pdf",
                }
            ],
        )

    def test_pdf_download_validates_and_saves_the_response(self) -> None:
        response = Mock()
        response.iter_content.return_value = [b"%PDF-1.7\n", b"pdf body"]
        session = Mock()
        session.get.return_value = response

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_dir = Path(temporary_directory) / "19930091025"
            target, size, sha256 = download_pdf(
                session,
                "/api/citations/19930091025/downloads/report.pdf",
                report_dir,
                "report.pdf",
            )

            self.assertEqual(target.read_bytes(), b"%PDF-1.7\npdf body")
            self.assertEqual(size, len(b"%PDF-1.7\npdf body"))
            self.assertEqual(len(sha256), 64)

        response.raise_for_status.assert_called_once_with()

    def test_duplicate_pdf_content_is_not_saved(self) -> None:
        response = Mock()
        response.iter_content.return_value = [b"%PDF-1.7\n", b"same content"]
        session = Mock()
        session.get.return_value = response
        pdf_content = b"%PDF-1.7\nsame content"

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_dir = Path(temporary_directory) / "report"
            known_hashes = {
                hashlib.sha256(pdf_content).hexdigest(),
            }
            with self.assertRaises(ValueError):
                download_pdf(
                    session,
                    "/api/citations/report/downloads/report.pdf",
                    report_dir,
                    "report.pdf",
                    known_hashes=known_hashes,
                )

            self.assertFalse((report_dir / "report.pdf").exists())

    def test_existing_duplicate_pdf_files_are_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            raw_dir = Path(temporary_directory)
            first = raw_dir / "report-1" / "first.pdf"
            second = raw_dir / "report-2" / "second.pdf"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_bytes(b"%PDF-1.7\nsame content")
            second.write_bytes(b"%PDF-1.7\nsame content")

            unique_count, hashes = deduplicate_existing_pdfs(raw_dir)

            self.assertEqual(unique_count, 1)
            self.assertEqual(len(hashes), 1)
            self.assertTrue(first.exists())
            self.assertFalse(second.exists())

    def test_ingestion_stops_after_150_unique_pdfs(self) -> None:
        def fake_process_report(
            _session,
            report_id,
            _raw_dir,
            _api_base_url,
            known_hashes,
            _remaining_pdf_slots,
        ):
            known_hashes.add(report_id)
            return {
                "report_id": report_id,
                "status": "downloaded",
                "result_id": report_id,
                "distribution": "PUBLIC",
                "downloads_available": "true",
                "pdf_count": 1,
                "downloaded_files": f"{report_id}.pdf",
                "failed_files": "",
                "error": "",
                "checked_at": "2026-12-20T00:00:00+00:00",
            }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            metadata_file = root / "metadata.json"
            raw_dir = root / "raw"
            csv_file = root / "download_results.csv"
            report_ids = [str(index) for index in range(151)]

            with (
                patch(
                    "ingestion.download_fulltext.iter_report_ids",
                    return_value=iter(report_ids),
                ),
                patch(
                    "ingestion.download_fulltext.process_report",
                    side_effect=fake_process_report,
                ) as process_report,
            ):
                counts = run_ingestion(
                    metadata_file,
                    raw_dir,
                    csv_file,
                    request_delay=0,
                    pdf_limit=150,
                )

            self.assertEqual(process_report.call_count, 150)
            self.assertEqual(counts["unique_pdf_count"], 150)
            self.assertEqual(counts["pdf_limit_reached"], 1)


if __name__ == "__main__":
    unittest.main()
