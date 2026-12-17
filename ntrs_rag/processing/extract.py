"""Extract and conservatively clean text from downloaded NTRS reports."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any, Iterator, TypedDict

import yaml

from common.logging_config import setup_logging


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"
_MINIMUM_NON_WHITESPACE_CHARACTERS = 50
_NASA_SERVER_HEADER = "nasa technical reports server"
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

    try:
        document = fitz.open(str(pdf_file))
        try:
            page_count = document.page_count
            pages = [
                {
                    "page_number": page_number,
                    "text": document.load_page(page_number - 1).get_text() or "",
                }
                for page_number in range(1, page_count + 1)
            ]
        finally:
            document.close()
    except (OSError, RuntimeError, fitz.FileDataError) as error:
        return _build_result(
            report_id,
            pdf_file.name,
            "failed",
            [],
            failure_reason=f"Could not extract PDF text: {error}",
        )

    return _build_result(
        report_id,
        pdf_file.name,
        "pdf_extracted",
        pages,
        page_count=page_count,
    )


def _output_record(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "report_id": result["report_id"],
        "title": None,
        "source_type": result["source_type"],
        "source_filename": result["source_filename"],
        "pages": result["pages"],
        "char_count": result["char_count"],
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    """Extract every configured raw report and write one JSON file per report."""
    paths = _read_settings()["paths"]
    processed_dir = _resolve_project_path(paths.get("processed_dir"), "processed_dir")
    processed_dir.mkdir(parents=True, exist_ok=True)

    source_counts: Counter[str] = Counter()
    failures: list[str] = []
    total_processed = 0

    for report_id, report_source in get_report_sources():
        total_processed += 1
        result = extract_text(report_source)
        source_counts[result["source_type"]] += 1
        if result["status"] == "failed":
            failures.append(f"{report_id}: {result['failure_reason']}")

        output_file = processed_dir / f"{report_id}.json"
        try:
            output_file.write_text(
                json.dumps(_output_record(result), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            _LOGGER.exception("Could not write extracted output for %s", report_id)
            failures.append(f"{report_id}: could not write {output_file}: {error}")

    print("Extraction summary")
    print(f"Total processed: {total_processed}")
    print("Counts by source_type:")
    for source_type in ("nasa_fulltext", "pdf_extracted", "failed"):
        print(f"  {source_type}: {source_counts[source_type]}")
    print("Failures:")
    if failures:
        for failure in failures:
            print(f"  - {failure}")
    else:
        print("  None")


if __name__ == "__main__":
    main()
