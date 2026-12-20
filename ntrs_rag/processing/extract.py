"""Extract and conservatively clean text from downloaded NTRS reports."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Iterator, TypedDict

import yaml

from common.logging_config import setup_logging
from processing.metadata import iter_metadata_records


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"
_MINIMUM_NON_WHITESPACE_CHARACTERS = 50
_NASA_SERVER_HEADER = "nasa technical reports server"
_OCR_LANGUAGE = "eng"
_OCR_DPI = 300
_PAGE_MARKER = re.compile(
    r"(?im)^[ \t]*(?:(?:-{3,}|={3,})[ \t]*)?Page[ \t]+(\d+)"
    r"(?:[ \t]+of[ \t]+\d+)?[ \t]*(?:(?:-{3,}|={3,})[ \t]*)?$"
)
_HTML_MARKUP = re.compile(r"<(?:!doctype|html|body|div)\b", re.IGNORECASE)
_BLOCK_TAGS = {
    "address",
    "article",
    "blockquote",
    "br",
    "dd",
    "div",
    "dl",
    "dt",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "td",
    "th",
    "tr",
    "ul",
}
_LOGGER = setup_logging(__name__)
_DOI_PATTERN = re.compile(
    r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+",
    re.IGNORECASE,
)


class Page(TypedDict):
    """Extracted page text with an optional source page number."""

    page_number: int | None
    text: str


class _FulltextHTMLParser(HTMLParser):
    """Extract body text and retain Tika-style page div boundaries."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.page_parts: list[list[str]] = []
        self.text_parts: list[str] = []
        self._page_div_depth: int | None = None
        self._div_depth = 0
        self._body_depth = 0
        self._head_depth = 0
        self._saw_body = False

    def _target_parts(self) -> list[str] | None:
        if self._page_div_depth is not None:
            return self.page_parts[-1]
        if self._body_depth or (not self._saw_body and not self._head_depth):
            return self.text_parts
        return None

    def _append(self, text: str) -> None:
        parts = self._target_parts()
        if parts is not None:
            parts.append(text)

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.lower()
        if tag == "head":
            self._head_depth += 1
        elif tag == "body":
            self._saw_body = True
            self._body_depth += 1

        if tag == "div":
            self._div_depth += 1
            class_value = next(
                (value for name, value in attrs if name.lower() == "class"),
                None,
            )
            classes = set((class_value or "").lower().split())
            if "page" in classes and self._page_div_depth is None:
                self.page_parts.append([])
                self._page_div_depth = self._div_depth

        if tag in _BLOCK_TAGS:
            self._append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _BLOCK_TAGS:
            self._append("\n")

        if tag == "div" and self._div_depth:
            if self._page_div_depth == self._div_depth:
                self._page_div_depth = None
            self._div_depth -= 1
        elif tag == "body" and self._body_depth:
            self._body_depth -= 1
        elif tag == "head" and self._head_depth:
            self._head_depth -= 1

    def handle_data(self, data: str) -> None:
        parts = self._target_parts()
        if parts is not None:
            parts.append(data)


def _read_settings() -> dict[str, Any]:
    with _CONFIG_FILE.open(encoding="utf-8") as settings_file:
        settings = yaml.safe_load(settings_file)
    if not isinstance(settings, dict) or not isinstance(settings.get("paths"), dict):
        raise ValueError(f"Expected a paths mapping in {_CONFIG_FILE}")
    return settings


def _resolve_project_path(path_value: Any, setting_name: str) -> Path:
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError(f"Missing or invalid paths.{setting_name} in {_CONFIG_FILE}")
    path = Path(path_value)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path


def get_report_sources() -> Iterator[tuple[str, Path]]:
    """Yield report IDs and source paths from the configured raw-data path."""
    paths = _read_settings()["paths"]
    raw_dir = _resolve_project_path(paths.get("raw_dir"), "raw_dir")
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Configured raw-data directory not found: {raw_dir}")

    for source in sorted(raw_dir.iterdir()):
        if source.is_dir():
            yield source.name, source
        elif source.is_file() and source.name.lower().endswith(".txt"):
            report_id = source.name[:-4]
            if report_id.lower().endswith(".pdf"):
                report_id = report_id[:-4]
            yield report_id, source


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n(?:[ \t]*\n){3,}", "\n\n", text)
    return text.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_source_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(_PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _pdf_metadata(document: Any) -> dict[str, Any]:
    metadata = document.metadata
    if not isinstance(metadata, dict):
        return {}
    return {
        key: metadata.get(key)
        for key in (
            "title",
            "author",
            "subject",
            "keywords",
            "creator",
            "producer",
            "creationDate",
            "modDate",
            "trapped",
            "encryption",
        )
    }


def _get_tessdata_path(fitz_module: Any) -> str:
    """Return a usable Tesseract tessdata path."""
    configured = os.environ.get("TESSDATA_PREFIX")
    if configured and Path(configured).is_dir():
        return configured

    executable = shutil.which("tesseract")
    if executable:
        candidate = Path(executable).parent / "tessdata"
        if candidate.is_dir():
            return str(candidate)

    windows_candidate = Path("C:/Program Files/Tesseract-OCR/tessdata")
    if windows_candidate.is_dir():
        return str(windows_candidate)

    try:
        return str(fitz_module.get_tessdata())
    except RuntimeError as error:
        raise RuntimeError(
            "Tesseract OCR is unavailable. Install Tesseract and ensure "
            "TESSDATA_PREFIX points to its tessdata directory."
        ) from error


def _ocr_page_text(
    page: Any,
    fitz_module: Any,
    tessdata: str,
) -> str:
    """OCR a complete scanned PDF page at 300 DPI."""
    text_page = page.get_textpage_ocr(
        full=True,
        dpi=_OCR_DPI,
        language=_OCR_LANGUAGE,
        tessdata=tessdata,
    )
    return page.get_text("text", textpage=text_page) or ""


def _normalize_ntrs_metadata(record: dict[str, Any]) -> dict[str, Any]:
    author_affiliations = record.get("authorAffiliations")
    authors: list[dict[str, Any]] = []
    if isinstance(author_affiliations, list):
        for affiliation in author_affiliations:
            if not isinstance(affiliation, dict):
                continue
            meta = affiliation.get("meta")
            if not isinstance(meta, dict):
                continue
            author = meta.get("author")
            organization = meta.get("organization")
            authors.append(
                {
                    "name": author.get("name") if isinstance(author, dict) else None,
                    "organization": (
                        organization.get("name")
                        if isinstance(organization, dict)
                        else None
                    ),
                    "organization_location": (
                        organization.get("location")
                        if isinstance(organization, dict)
                        else None
                    ),
                }
            )

    publications = record.get("publications")
    if not isinstance(publications, list):
        publications = []
    source_identifiers = record.get("sourceIdentifiers")
    if not isinstance(source_identifiers, list):
        source_identifiers = []
    report_numbers = record.get("otherReportNumbers")
    if not isinstance(report_numbers, list):
        report_numbers = []

    return {
        "id": record.get("id"),
        "title": record.get("title"),
        "abstract": record.get("abstract"),
        "authors": authors,
        "publications": publications,
        "publication_date": (
            publications[0].get("publicationDate")
            if publications and isinstance(publications[0], dict)
            else None
        ),
        "publisher": (
            publications[0].get("publisher")
            if publications and isinstance(publications[0], dict)
            else None
        ),
        "doi": next(
            (
                publication.get("doi")
                for publication in publications
                if isinstance(publication, dict) and publication.get("doi")
            ),
            None,
        ),
        "report_numbers": report_numbers,
        "source_identifiers": source_identifiers,
        "subject_categories": record.get("subjectCategories"),
        "distribution": record.get("distribution"),
        "sti_type": record.get("stiType"),
        "sti_type_details": record.get("stiTypeDetails"),
        "center": record.get("center"),
        "created": record.get("created"),
        "modified": record.get("modified"),
        "submitted_date": record.get("submittedDate"),
        "distribution_date": record.get("distributionDate"),
        "status": record.get("status"),
        "accession_number": (
            record.get("legacyMeta", {}).get("accessionNumber")
            if isinstance(record.get("legacyMeta"), dict)
            else None
        ),
    }


def _extract_doi_citations(
    pages: list[Page],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    metadata_citations: list[dict[str, Any]] = []
    publications = metadata.get("publications") or []
    source_identifiers = metadata.get("sourceIdentifiers") or []
    for publication in publications:
        if isinstance(publication, dict) and publication.get("doi"):
            metadata_citations.append(
                {
                    "type": "doi",
                    "value": publication["doi"],
                    "source": "ntrs_metadata",
                }
            )
    for identifier in source_identifiers:
        if not isinstance(identifier, dict):
            continue
        value = str(identifier.get("number") or "")
        doi_match = _DOI_PATTERN.search(value)
        if doi_match:
            metadata_citations.append(
                {
                    "type": "doi",
                    "value": doi_match.group(0),
                    "source": "ntrs_metadata",
                }
            )

    text_citations: dict[str, set[int]] = {}
    for page in pages:
        page_number = page["page_number"]
        for doi_match in _DOI_PATTERN.finditer(page["text"]):
            doi = doi_match.group(0).rstrip(".,;)")
            text_citations.setdefault(doi, set())
            if page_number is not None:
                text_citations[doi].add(page_number)

    return {
        "metadata": metadata_citations,
        "pdf_text": [
            {
                "type": "doi",
                "value": doi,
                "source": "pdf_text",
                "page_numbers": sorted(page_numbers),
            }
            for doi, page_numbers in sorted(text_citations.items())
        ],
        "parse_method": "regex",
        "warnings": [],
    }


def _parse_html_fulltext(text: str) -> list[Page]:
    parser = _FulltextHTMLParser()
    parser.feed(text)
    parser.close()

    if parser.page_parts:
        return [
            {"page_number": page_number, "text": "".join(parts)}
            for page_number, parts in enumerate(parser.page_parts, start=1)
        ]
    return [{"page_number": None, "text": "".join(parser.text_parts)}]


def _parse_text_pages(text: str) -> list[Page]:
    if _HTML_MARKUP.search(text[:4096]):
        return _parse_html_fulltext(text)

    if "\f" in text:
        return [
            {"page_number": page_number, "text": page_text}
            for page_number, page_text in enumerate(text.split("\f"), start=1)
        ]

    markers = list(_PAGE_MARKER.finditer(text))
    marker_numbers = [int(marker.group(1)) for marker in markers]
    has_ordered_page_markers = len(markers) > 1 and all(
        current > previous
        for previous, current in zip(marker_numbers, marker_numbers[1:])
    )
    if has_ordered_page_markers:
        pages: list[Page] = []
        prefix = text[: markers[0].start()]
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            page_text = text[marker.end() : end]
            if index == 0:
                page_text = prefix + page_text
            pages.append(
                {"page_number": int(marker.group(1)), "text": page_text}
            )
        return pages

    return [{"page_number": None, "text": text}]


def _clean_pages(pages: list[Page]) -> list[Page]:
    cleaned = [
        {"page_number": page["page_number"], "text": _normalize_whitespace(page["text"])}
        for page in pages
    ]

    if len(cleaned) > 1 and all(
        any(
            line.strip().casefold() == _NASA_SERVER_HEADER
            for line in page["text"].splitlines()
        )
        for page in cleaned
    ):
        for page in cleaned:
            page["text"] = "\n".join(
                line
                for line in page["text"].splitlines()
                if line.strip().casefold() != _NASA_SERVER_HEADER
            )
            page["text"] = _normalize_whitespace(page["text"])

    return cleaned


def _build_result(
    report_id: str,
    source_filename: str | None,
    source_type: str,
    pages: list[Page],
    page_count: int | None = None,
    failure_reason: str | None = None,
    source_path: str | None = None,
    source_file_size_bytes: int | None = None,
    sha256: str | None = None,
    pdf_metadata: dict[str, Any] | None = None,
    library_version: str | None = None,
    ocr_used: bool = False,
    ocr_language: str | None = None,
    ocr_dpi: int | None = None,
    ocr_tessdata: str | None = None,
    ocr_warnings: list[str] | None = None,
) -> dict[str, Any]:
    pages = _clean_pages(pages)
    raw_text = "\n\n".join(page["text"] for page in pages)
    char_count = len(raw_text)
    non_whitespace_count = sum(not character.isspace() for character in raw_text)

    if source_type != "failed" and non_whitespace_count < _MINIMUM_NON_WHITESPACE_CHARACTERS:
        source_type = "failed"
        failure_reason = (
            "Extracted text contained fewer than "
            f"{_MINIMUM_NON_WHITESPACE_CHARACTERS} non-whitespace characters"
        )

    status = "failed" if source_type == "failed" else "success"
    if status == "failed":
        _LOGGER.warning("Report %s failed extraction: %s", report_id, failure_reason)
    else:
        _LOGGER.info(
            "Extracted report %s from %s (%s characters)",
            report_id,
            source_type,
            char_count,
        )

    result: dict[str, Any] = {
        "report_id": report_id,
        "source_type": source_type,
        "source_filename": source_filename,
        "raw_text": raw_text,
        "pages": pages,
        "page_count": page_count,
        "char_count": char_count,
        "status": status,
        "source_path": source_path,
        "source_file_size_bytes": source_file_size_bytes,
        "sha256": sha256,
        "pdf_metadata": pdf_metadata or {},
        "library_version": library_version,
        "ocr_used": ocr_used,
        "ocr_language": ocr_language,
        "ocr_dpi": ocr_dpi,
        "ocr_tessdata": ocr_tessdata,
        "ocr_warnings": ocr_warnings or [],
    }
    if failure_reason is not None:
        result["failure_reason"] = failure_reason
    return result


def _find_fulltext_file(report_folder: Path) -> Path | None:
    pdf_fulltext_files = sorted(report_folder.glob("*.pdf.txt"))
    if pdf_fulltext_files:
        return pdf_fulltext_files[0]

    pdf_files = sorted(report_folder.glob("*.pdf"))
    plain_text_files = sorted(
        path
        for path in report_folder.glob("*.txt")
        if not path.name.lower().endswith(".pdf.txt")
    )
    if not pdf_files:
        return plain_text_files[0] if plain_text_files else None

    pdf_stems = {path.stem for path in pdf_files}
    matching_text_files = [path for path in plain_text_files if path.stem in pdf_stems]
    return matching_text_files[0] if matching_text_files else None


def extract_text(report_source: Path) -> dict[str, Any]:
    """Extract text and page references from one report folder or text file."""
    if report_source.is_file():
        report_id = report_source.name[:-4]
        if report_id.lower().endswith(".pdf"):
            report_id = report_id[:-4]
        try:
            source_text = report_source.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            return _build_result(
                report_id,
                report_source.name,
                "failed",
                [],
                failure_reason=f"Could not read fulltext file: {error}",
            )
        return _build_result(
            report_id,
            report_source.name,
            "nasa_fulltext",
            _parse_text_pages(source_text),
            source_path=_relative_source_path(report_source),
            source_file_size_bytes=report_source.stat().st_size,
            sha256=_sha256(report_source),
        )

    report_folder = report_source
    report_id = report_folder.name
    fulltext_file = _find_fulltext_file(report_folder)

    if fulltext_file is not None:
        try:
            source_text = fulltext_file.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            return _build_result(
                report_id,
                fulltext_file.name,
                "failed",
                [],
                failure_reason=f"Could not read fulltext file: {error}",
            )
        pages = _parse_text_pages(source_text)
        return _build_result(
            report_id,
            fulltext_file.name,
            "nasa_fulltext",
            pages,
            source_path=_relative_source_path(fulltext_file),
            source_file_size_bytes=fulltext_file.stat().st_size,
            sha256=_sha256(fulltext_file),
        )

    pdf_files = sorted(report_folder.glob("*.pdf"))
    if not pdf_files:
        return _build_result(
            report_id,
            None,
            "failed",
            [],
            failure_reason="No fulltext .txt or PDF file found",
        )

    pdf_file = pdf_files[0]
    import fitz

    pdf_metadata: dict[str, Any] = {}
    library_version = version("PyMuPDF")
    tessdata = _get_tessdata_path(fitz)
    ocr_warnings: list[str] = []
    try:
        document = fitz.open(str(pdf_file))
        try:
            pdf_metadata = _pdf_metadata(document)
            page_count = document.page_count
            pages = []
            for page_number in range(1, page_count + 1):
                page = document.load_page(page_number - 1)
                try:
                    text = _ocr_page_text(page, fitz, tessdata)
                except (OSError, RuntimeError, fitz.FileDataError) as error:
                    ocr_warnings.append(
                        f"Page {page_number}: OCR failed: {error}"
                    )
                    text = ""
                pages.append(
                    {
                        "page_number": page_number,
                        "text": text,
                    }
                )
        finally:
            document.close()
    except (OSError, RuntimeError, fitz.FileDataError) as error:
        return _build_result(
            report_id,
            pdf_file.name,
            "failed",
            [],
            failure_reason=f"Could not extract PDF text: {error}",
            source_path=_relative_source_path(pdf_file),
            source_file_size_bytes=pdf_file.stat().st_size,
            sha256=_sha256(pdf_file),
            pdf_metadata=pdf_metadata,
            library_version=library_version,
            ocr_used=True,
            ocr_language=_OCR_LANGUAGE,
            ocr_dpi=_OCR_DPI,
            ocr_tessdata=tessdata,
            ocr_warnings=ocr_warnings,
        )

    return _build_result(
        report_id,
        pdf_file.name,
        "pdf_ocr",
        pages,
        page_count=page_count,
        source_path=_relative_source_path(pdf_file),
        source_file_size_bytes=pdf_file.stat().st_size,
        sha256=_sha256(pdf_file),
        pdf_metadata=pdf_metadata,
        library_version=library_version,
        ocr_used=True,
        ocr_language=_OCR_LANGUAGE,
        ocr_dpi=_OCR_DPI,
        ocr_tessdata=tessdata,
        ocr_warnings=ocr_warnings,
    )


def _load_download_results(csv_file: Path) -> dict[str, dict[str, str]]:
    if not csv_file.is_file():
        return {}
    with csv_file.open("r", newline="", encoding="utf-8") as csv_input:
        return {
            row["report_id"]: row
            for row in csv.DictReader(csv_input)
            if row.get("report_id")
        }


def _output_record(
    result: dict[str, Any],
    ntrs_metadata: dict[str, Any] | None = None,
    download_result: dict[str, str] | None = None,
) -> dict[str, Any]:
    report_id = result["report_id"]
    metadata = ntrs_metadata or {}
    source_filename = result["source_filename"]
    source_url = (
        "https://ntrs.nasa.gov/api/citations/"
        f"{report_id}/downloads/{source_filename}"
        if source_filename
        else None
    )
    normalized_metadata = _normalize_ntrs_metadata(metadata)
    return {
        "schema_version": "1.0",
        "report_id": report_id,
        "title": normalized_metadata["title"],
        "source_type": result["source_type"],
        "source_filename": source_filename,
        "ntrs_metadata": normalized_metadata,
        "metadata_provenance": {
            "source": "data/original/ntrs-public_uniques.json",
            "status": "found" if metadata else "missing",
        },
        "source": {
            "pdf_path": result["source_path"],
            "source_url": source_url,
            "file_name": source_filename,
            "file_size_bytes": result["source_file_size_bytes"],
            "sha256": result["sha256"],
            "downloaded_at": (
                download_result.get("checked_at")
                if download_result
                else None
            ),
            "download_status": (
                download_result.get("status")
                if download_result
                else None
            ),
        },
        "pdf_metadata": result["pdf_metadata"],
        "extraction": {
            "method": (
                "pymupdf_tesseract_ocr"
                if result["source_type"] == "pdf_ocr"
                else "text"
            ),
            "library": (
                "PyMuPDF + Tesseract"
                if result["source_type"] == "pdf_ocr"
                else None
            ),
            "library_version": result["library_version"],
            "extracted_at": datetime.now(timezone.utc).isoformat(),
            "page_count": result["page_count"],
            "char_count": result["char_count"],
            "status": result["status"],
            "warnings": (
                [result["failure_reason"]]
                if result.get("failure_reason")
                else result.get("ocr_warnings", [])
            ),
            "ocr_used": result.get("ocr_used", False),
            "ocr_language": result.get("ocr_language"),
            "ocr_dpi": result.get("ocr_dpi"),
            "ocr_tessdata": result.get("ocr_tessdata"),
        },
        "pages": result["pages"],
        "citations": _extract_doi_citations(
            result["pages"],
            metadata,
        ),
    }


def main() -> None:
    """Extract every configured raw report and write one JSON file per report."""
    paths = _read_settings()["paths"]
    processed_dir = _resolve_project_path(paths.get("processed_dir"), "processed_dir")
    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_file = _resolve_project_path(
        paths.get("original_metadata_file"),
        "original_metadata_file",
    )
    download_results_file = _resolve_project_path(
        paths.get("download_results_csv"),
        "download_results_csv",
    )
    download_results = _load_download_results(download_results_file)

    report_sources = list(get_report_sources())
    metadata_records = dict(
        iter_metadata_records(
            metadata_file,
            [report_id for report_id, _ in report_sources],
        )
    )

    source_counts: Counter[str] = Counter()
    failures: list[str] = []
    total_processed = 0

    for report_id, report_source in report_sources:
        total_processed += 1
        result = extract_text(report_source)
        source_counts[result["source_type"]] += 1
        if result["status"] == "failed":
            failures.append(f"{report_id}: {result['failure_reason']}")

        output_file = processed_dir / f"{report_id}.json"
        try:
            output_file.write_text(
                json.dumps(
                    _output_record(
                        result,
                        metadata_records.get(report_id),
                        download_results.get(report_id),
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            _LOGGER.exception("Could not write extracted output for %s", report_id)
            failures.append(f"{report_id}: could not write {output_file}: {error}")

    print("Extraction summary")
    print(f"Total processed: {total_processed}")
    print("Counts by source_type:")
    for source_type in ("nasa_fulltext", "pdf_ocr", "failed"):
        print(f"  {source_type}: {source_counts[source_type]}")
    print("Failures:")
    if failures:
        for failure in failures:
            print(f"  - {failure}")
    else:
        print("  None")


if __name__ == "__main__":
    main()
