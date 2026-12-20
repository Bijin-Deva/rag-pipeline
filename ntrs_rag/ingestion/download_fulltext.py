"""Download public NASA NTRS PDFs and record every report result."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, TypedDict
from urllib.parse import unquote, urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from common.logging_config import setup_logging
from ingestion.inspect_metadata import iter_report_ids


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_METADATA_FILE = (
    _PROJECT_ROOT / "data" / "original" / "ntrs-public_uniques.json"
)
_DEFAULT_RAW_DIR = _PROJECT_ROOT / "data" / "raw"
_DEFAULT_CSV_FILE = _PROJECT_ROOT / "data" / "metadata" / "download_results.csv"
NASA_API_BASE_URL = "https://ntrs.nasa.gov"
DEFAULT_PDF_LIMIT = 150
_SUCCESS_STATUSES = {
    "downloaded",
    "duplicate",
    "no_public_pdf",
    "not_found",
}
_CSV_FIELDS = [
    "report_id",
    "status",
    "result_id",
    "distribution",
    "downloads_available",
    "pdf_count",
    "downloaded_files",
    "failed_files",
    "error",
    "checked_at",
]
_LOGGER = setup_logging("ingestion.download_fulltext")


class PdfCandidate(TypedDict):
    """A public PDF download advertised by NASA NTRS."""

    name: str
    url: str


class DownloadResult(TypedDict):
    """One CSV row describing a report's download outcome."""

    report_id: str
    status: str
    result_id: str
    distribution: str
    downloads_available: str
    pdf_count: int
    downloaded_files: str
    failed_files: str
    error: str
    checked_at: str


class DuplicatePdfError(ValueError):
    """Raised when downloaded PDF content already exists in raw data."""


def build_session() -> requests.Session:
    """Create a requests session with bounded retries for NASA API calls."""
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        allowed_methods={"GET"},
        status_forcelist=(429, 500, 502, 503, 504),
        backoff_factor=0.5,
    )
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json,application/pdf",
            "User-Agent": "ntrs-rag-ingestion/1.0",
        }
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def query_report(
    session: requests.Session,
    report_id: str,
    api_base_url: str = NASA_API_BASE_URL,
) -> dict[str, Any]:
    """Query NASA NTRS for a report ID."""
    response = session.get(
        f"{api_base_url.rstrip('/')}/api/citations/search",
        params={"q": report_id, "page": 0, "size": 100},
        timeout=(10, 60),
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("NASA NTRS search returned a non-object response")
    return payload


def find_exact_result(
    payload: dict[str, Any],
    report_id: str,
) -> dict[str, Any] | None:
    """Find the result whose NASA ID exactly matches report_id."""
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("NASA NTRS search response has no results list")

    for result in results:
        if isinstance(result, dict) and str(result.get("id")) == report_id:
            return result
    return None


def get_public_pdf_downloads(result: dict[str, Any]) -> list[PdfCandidate]:
    """Return public PDF download links advertised by an exact result."""
    if str(result.get("distribution", "")).upper() != "PUBLIC":
        return []
    if result.get("downloadsAvailable") is not True:
        return []

    downloads = result.get("downloads")
    if not isinstance(downloads, list):
        return []

    candidates: list[PdfCandidate] = []
    for download in downloads:
        if not isinstance(download, dict):
            continue

        name = str(download.get("name") or "")
        mimetype = str(download.get("mimetype") or "").split(";", 1)[0].lower()
        links = download.get("links")
        if not isinstance(links, dict):
            continue

        download_url = links.get("pdf") or links.get("original")
        if not isinstance(download_url, str) or not download_url.strip():
            continue
        if mimetype != "application/pdf" and not name.lower().endswith(".pdf"):
            continue

        candidates.append(
            {
                "name": name,
                "url": download_url.strip(),
            }
        )
    return candidates


def _safe_filename(name: str, url: str) -> str:
    candidate = name or Path(unquote(urlsplit(url).path)).name
    candidate = Path(unquote(candidate)).name
    if not candidate.lower().endswith(".pdf"):
        candidate = f"{candidate}.pdf"
    candidate = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", candidate)
    if candidate in {"", ".", ".."}:
        raise ValueError("NASA NTRS returned an unusable PDF filename")
    return candidate


def _is_pdf(path: Path) -> bool:
    try:
        with path.open("rb") as pdf:
            return pdf.read(5) == b"%PDF-"
    except OSError:
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as pdf:
        for chunk in iter(lambda: pdf.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate_existing_pdfs(raw_dir: Path) -> tuple[int, set[str]]:
    """Remove duplicate PDF files and return unique PDF count and hashes."""
    if not raw_dir.is_dir():
        return 0, set()

    seen_hashes: set[str] = set()
    unique_pdf_count = 0
    for pdf_path in sorted(raw_dir.rglob("*")):
        if (
            not pdf_path.is_file()
            or pdf_path.suffix.lower() != ".pdf"
            or not _is_pdf(pdf_path)
        ):
            continue

        pdf_hash = _sha256(pdf_path)
        if pdf_hash in seen_hashes:
            pdf_path.unlink()
            continue

        seen_hashes.add(pdf_hash)
        unique_pdf_count += 1

    return unique_pdf_count, seen_hashes


def download_pdf(
    session: requests.Session,
    download_url: str,
    report_dir: Path,
    filename: str,
    api_base_url: str = NASA_API_BASE_URL,
    known_hashes: set[str] | None = None,
) -> tuple[Path, int, str]:
    """Download and validate one PDF, reusing a valid existing file."""
    report_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = _safe_filename(filename, download_url)
    target = report_dir / safe_filename

    if target.is_file() and _is_pdf(target):
        return target, target.stat().st_size, _sha256(target)

    if target.exists():
        target.unlink()

    temporary = target.with_name(f"{target.name}.part")
    try:
        response = session.get(
            urljoin(f"{api_base_url.rstrip('/')}/", download_url),
            stream=True,
            timeout=(10, 120),
        )
        try:
            response.raise_for_status()
            with temporary.open("wb") as pdf:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        pdf.write(chunk)
        finally:
            response.close()

        if not _is_pdf(temporary):
            raise ValueError(
                f"Downloaded content is not a PDF: {target.name}"
            )
        pdf_hash = _sha256(temporary)
        if known_hashes is not None and pdf_hash in known_hashes:
            raise DuplicatePdfError(
                f"Duplicate PDF content: {target.name}"
            )
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()

    return target, target.stat().st_size, _sha256(target)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _base_result(report_id: str, status: str) -> DownloadResult:
    return {
        "report_id": report_id,
        "status": status,
        "result_id": "",
        "distribution": "",
        "downloads_available": "",
        "pdf_count": 0,
        "downloaded_files": "",
        "failed_files": "",
        "error": "",
        "checked_at": _timestamp(),
    }


def process_report(
    session: requests.Session,
    report_id: str,
    raw_dir: Path,
    api_base_url: str = NASA_API_BASE_URL,
    known_hashes: set[str] | None = None,
    remaining_pdf_slots: int | None = None,
) -> DownloadResult:
    """Query and download all public PDFs for one exact report ID."""
    try:
        payload = query_report(session, report_id, api_base_url)
    except (requests.RequestException, ValueError) as error:
        result = _base_result(report_id, "api_error")
        result["error"] = str(error)
        return result

    try:
        exact_result = find_exact_result(payload, report_id)
    except ValueError as error:
        result = _base_result(report_id, "api_error")
        result["error"] = str(error)
        return result

    if exact_result is None:
        return _base_result(report_id, "not_found")

    result = _base_result(report_id, "no_public_pdf")
    result["result_id"] = str(exact_result.get("id", ""))
    result["distribution"] = str(exact_result.get("distribution", ""))
    result["downloads_available"] = json.dumps(
        exact_result.get("downloadsAvailable", False)
    )

    candidates = get_public_pdf_downloads(exact_result)
    result["pdf_count"] = len(candidates)
    if not candidates:
        return result

    downloaded_files: list[str] = []
    duplicate_files: list[str] = []
    failed_files: list[str] = []
    errors: list[str] = []
    report_dir = raw_dir / report_id

    for candidate in candidates:
        if (
            remaining_pdf_slots is not None
            and remaining_pdf_slots <= 0
        ):
            break

        try:
            target, _, pdf_hash = download_pdf(
                session,
                candidate["url"],
                report_dir,
                candidate["name"],
                api_base_url,
                known_hashes,
            )
            downloaded_files.append(target.name)
            if remaining_pdf_slots is not None:
                remaining_pdf_slots -= 1
            if known_hashes is not None:
                known_hashes.add(pdf_hash)
        except DuplicatePdfError:
            duplicate_files.append(candidate["name"] or candidate["url"])
        except (requests.RequestException, OSError, ValueError) as error:
            failed_files.append(candidate["name"] or candidate["url"])
            errors.append(str(error))

    result["downloaded_files"] = ";".join(downloaded_files)
    result["failed_files"] = ";".join(failed_files)
    result["error"] = "; ".join(
        errors
        + [
            f"Duplicate PDF content: {name}"
            for name in duplicate_files
        ]
    )
    if downloaded_files and (failed_files or duplicate_files):
        result["status"] = "partial"
    elif failed_files:
        result["status"] = "download_error"
    elif duplicate_files:
        result["status"] = "duplicate"
    else:
        result["status"] = "downloaded"
    return result


def _load_existing_statuses(csv_file: Path) -> dict[str, str]:
    if not csv_file.is_file():
        return {}

    statuses: dict[str, str] = {}
    with csv_file.open("r", newline="", encoding="utf-8") as csv_input:
        reader = csv.DictReader(csv_input)
        if reader.fieldnames is None or not {
            "report_id",
            "status",
        }.issubset(reader.fieldnames):
            raise ValueError(f"Invalid download results CSV header: {csv_file}")
        for row in reader:
            report_id = row.get("report_id")
            status = row.get("status")
            if report_id and status:
                statuses[report_id] = status
    return statuses


def _append_result(csv_file: Path, result: DownloadResult) -> None:
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_file.exists()
    with csv_file.open("a", newline="", encoding="utf-8") as csv_output:
        writer = csv.DictWriter(csv_output, fieldnames=_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def run_ingestion(
    metadata_file: Path,
    raw_dir: Path,
    csv_file: Path,
    limit: int | None = None,
    request_delay: float = 0.2,
    api_base_url: str = NASA_API_BASE_URL,
    pdf_limit: int = DEFAULT_PDF_LIMIT,
) -> dict[str, int]:
    """Run the resumable metadata-to-PDF ingestion process."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if request_delay < 0:
        raise ValueError("request_delay cannot be negative")
    if pdf_limit < 1:
        raise ValueError("pdf_limit must be at least 1")

    existing_statuses = _load_existing_statuses(csv_file)
    _, known_hashes = deduplicate_existing_pdfs(raw_dir)
    session = build_session()
    counts = {
        "processed": 0,
        "skipped": 0,
        "downloaded": 0,
        "no_public_pdf": 0,
        "not_found": 0,
        "partial": 0,
        "download_error": 0,
        "api_error": 0,
        "duplicate": 0,
        "unique_pdf_count": len(known_hashes),
        "pdf_limit_reached": 0,
    }

    for report_id in iter_report_ids(metadata_file):
        if len(known_hashes) >= pdf_limit:
            counts["pdf_limit_reached"] = 1
            break

        if existing_statuses.get(report_id) in _SUCCESS_STATUSES:
            counts["skipped"] += 1
            continue

        result = process_report(
            session,
            report_id,
            raw_dir,
            api_base_url,
            known_hashes,
            pdf_limit - len(known_hashes),
        )
        _append_result(csv_file, result)
        existing_statuses[report_id] = result["status"]
        counts["processed"] += 1
        counts[result["status"]] += 1
        counts["unique_pdf_count"] = len(known_hashes)

        if limit is not None and counts["processed"] >= limit:
            break
        if request_delay:
            time.sleep(request_delay)

    if len(known_hashes) >= pdf_limit:
        counts["pdf_limit_reached"] = 1
    return counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download public NASA NTRS PDFs from the original metadata."
    )
    parser.add_argument(
        "--metadata",
        default=str(_DEFAULT_METADATA_FILE),
        help="Path to ntrs-public_uniques.json.",
    )
    parser.add_argument(
        "--raw-dir",
        default=str(_DEFAULT_RAW_DIR),
        help="Directory for report-ID PDF folders.",
    )
    parser.add_argument(
        "--csv",
        default=str(_DEFAULT_CSV_FILE),
        help="CSV file recording download results.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only this many new report IDs.",
    )
    parser.add_argument(
        "--pdf-limit",
        type=int,
        default=DEFAULT_PDF_LIMIT,
        help="Maximum number of unique PDF files to download.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.2,
        help="Delay in seconds between report API requests.",
    )
    parser.add_argument(
        "--api-base-url",
        default=NASA_API_BASE_URL,
        help="NASA NTRS base URL.",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    counts = run_ingestion(
        Path(args.metadata),
        Path(args.raw_dir),
        Path(args.csv),
        limit=args.limit,
        request_delay=args.request_delay,
        api_base_url=args.api_base_url,
        pdf_limit=args.pdf_limit,
    )
    _LOGGER.info("Ingestion complete: %s", counts)
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
