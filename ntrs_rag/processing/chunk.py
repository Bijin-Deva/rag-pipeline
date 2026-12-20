"""Split structured OCR reports into page-aware retrieval chunks."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterator
import unicodedata

from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
import yaml

from common.logging_config import setup_logging


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"
_TOKENIZER = "cl100k_base"
_TOKEN_ENCODING = tiktoken.get_encoding(_TOKENIZER)
_LOGGER = setup_logging(__name__)
_PAGE_NUMBER_PATTERN = re.compile(r"^\s*(?:page\s*)?\d+\s*$", re.IGNORECASE)
_WORD_PATTERN = re.compile(r"[A-Za-z]{2,}")
_GENERAL_DISCLAIMER = "general disclaimer"
_NASA_DISCLAIMER = "NASA Scientific and Technical Information Program"


def _read_settings() -> dict[str, Any]:
    with _CONFIG_FILE.open(encoding="utf-8") as settings_file:
        settings = yaml.safe_load(settings_file)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a mapping in {_CONFIG_FILE}")
    return settings


def _resolve_project_path(path_value: Any, setting_name: str) -> Path:
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError(f"Missing or invalid paths.{setting_name} in {_CONFIG_FILE}")
    path = Path(path_value)
    return path if path.is_absolute() else _PROJECT_ROOT / path


def _chunking_config() -> dict[str, Any]:
    settings = _read_settings()
    chunking = settings.get("chunking")
    if not isinstance(chunking, dict):
        raise ValueError("Missing chunking configuration")

    chunk_size = chunking.get("chunk_size")
    chunk_overlap = chunking.get("chunk_overlap")
    strategy = chunking.get("strategy")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunking.chunk_size must be a positive integer")
    if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValueError("chunking.chunk_overlap must be a non-negative integer")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunking.chunk_overlap must be smaller than chunk_size")
    if not isinstance(strategy, str) or not strategy:
        raise ValueError("chunking.strategy must be a non-empty string")

    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "strategy": strategy,
    }


def create_chunker() -> RecursiveCharacterTextSplitter:
    """Create the configured token-aware recursive text splitter."""
    chunking = _chunking_config()
    return RecursiveCharacterTextSplitter(
        chunk_size=chunking["chunk_size"],
        chunk_overlap=chunking["chunk_overlap"],
        length_function=lambda text: len(_TOKEN_ENCODING.encode(text)),
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        character
        for character in text
        if character.isprintable() or character in {"\n", "\t"}
    )
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", text)
    return text.strip()


def _is_disclaimer_page(text: str) -> bool:
    lower_text = text.casefold()
    return (
        _GENERAL_DISCLAIMER in lower_text
        and _NASA_DISCLAIMER.casefold() in lower_text
    )


def _is_low_quality_page(text: str) -> bool:
    alphanumeric_count = sum(character.isalnum() for character in text)
    word_count = len(_WORD_PATTERN.findall(text))
    return alphanumeric_count < 30 or word_count < 5


def _find_repeated_lines(pages: list[tuple[int, str]]) -> set[str]:
    line_counts: Counter[str] = Counter()
    for _, text in pages:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        candidates = lines[:2] + lines[-2:]
        for line in candidates:
            if (
                len(line) <= 80
                and not _PAGE_NUMBER_PATTERN.fullmatch(line)
            ):
                line_counts[line.casefold()] += 1

    return {
        line
        for line, count in line_counts.items()
        if count >= 3
    }


def _clean_page_text(
    text: str,
    repeated_lines: set[str],
) -> str:
    text = _normalize_text(text)
    if _is_disclaimer_page(text):
        return ""

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if _PAGE_NUMBER_PATTERN.fullmatch(stripped):
            continue
        if stripped.casefold() in repeated_lines:
            continue
        cleaned_lines.append(stripped)

    text = _normalize_text("\n".join(cleaned_lines))
    if _is_low_quality_page(text):
        return ""
    return text


def _prepare_pages(
    pages: list[Any],
) -> tuple[list[dict[str, Any]], list[int]]:
    normalized_pages: list[tuple[int, str]] = []
    for page in pages:
        if not isinstance(page, dict):
            raise ValueError("Extracted report has an invalid page")
        page_number = page.get("page_number")
        page_text = page.get("text")
        if not isinstance(page_number, int) or page_number < 1:
            raise ValueError("Extracted report has an invalid page_number")
        if not isinstance(page_text, str):
            raise ValueError("Extracted report has invalid page text")
        normalized_pages.append((page_number, _normalize_text(page_text)))

    repeated_lines = _find_repeated_lines(normalized_pages)
    cleaned_pages: list[dict[str, Any]] = []
    discarded_pages: list[int] = []
    for page_number, page_text in normalized_pages:
        cleaned_text = _clean_page_text(page_text, repeated_lines)
        if cleaned_text:
            cleaned_pages.append(
                {
                    "page_number": page_number,
                    "text": cleaned_text,
                }
            )
        else:
            discarded_pages.append(page_number)

    return cleaned_pages, discarded_pages


def _build_report_text(
    pages: list[dict[str, Any]],
) -> tuple[str, list[tuple[int, int, int]]]:
    report_parts: list[str] = []
    page_intervals: list[tuple[int, int, int]] = []
    report_length = 0

    for page in pages:
        if report_parts:
            report_parts.append("\n\n")
            report_length += 2
        page_start = report_length
        report_parts.append(page["text"])
        report_length += len(page["text"])
        page_end = report_length
        page_intervals.append(
            (page_start, page_end, int(page["page_number"]))
        )

    return "".join(report_parts), page_intervals


def _page_range(
    start_index: int,
    end_index: int,
    page_intervals: list[tuple[int, int, int]],
) -> tuple[int, int]:
    matched_pages = [
        page_number
        for page_start, page_end, page_number in page_intervals
        if start_index < page_end and end_index > page_start
    ]
    if not matched_pages:
        raise ValueError("Could not map chunk text to source pages")
    return min(matched_pages), max(matched_pages)


def _locate_chunk(
    report_text: str,
    chunk_text: str,
    reported_start_index: Any,
    previous_start_index: int,
) -> int:
    if isinstance(reported_start_index, int) and reported_start_index >= 0:
        return reported_start_index

    start_index = report_text.find(chunk_text, previous_start_index)
    if start_index < 0:
        start_index = report_text.find(chunk_text)
    if start_index < 0:
        raise ValueError("Could not locate chunk text in report")
    return start_index


def _report_metadata(report: dict[str, Any]) -> dict[str, Any]:
    ntrs_metadata = report.get("ntrs_metadata")
    source = report.get("source")
    extraction = report.get("extraction")
    if not isinstance(ntrs_metadata, dict):
        ntrs_metadata = {}
    if not isinstance(source, dict):
        source = {}
    if not isinstance(extraction, dict):
        extraction = {}

    return {
        "title": report.get("title"),
        "authors": ntrs_metadata.get("authors"),
        "publication_date": ntrs_metadata.get("publication_date"),
        "report_numbers": ntrs_metadata.get("report_numbers"),
        "subject_categories": ntrs_metadata.get("subject_categories"),
        "distribution": ntrs_metadata.get("distribution"),
        "source_url": source.get("source_url"),
        "sha256": source.get("sha256"),
        "ocr_method": extraction.get("method"),
        "ocr_language": extraction.get("ocr_language"),
        "ocr_dpi": extraction.get("ocr_dpi"),
    }


def chunk_report(
    report: dict[str, Any],
    splitter: RecursiveCharacterTextSplitter,
) -> dict[str, Any]:
    """Create report-level, page-aware chunks from one structured report."""
    report_id = report.get("report_id")
    pages = report.get("pages")
    if not isinstance(report_id, str) or not report_id:
        raise ValueError("Extracted report is missing report_id")
    if not isinstance(pages, list):
        raise ValueError(f"Extracted report {report_id} is missing pages")

    cleaned_pages, discarded_pages = _prepare_pages(pages)
    if not cleaned_pages:
        raise ValueError(f"Extracted report {report_id} has no usable text")

    report_text, page_intervals = _build_report_text(cleaned_pages)
    documents = splitter.create_documents(
        [report_text],
        metadatas=[{"report_id": report_id}],
    )

    chunks: list[dict[str, Any]] = []
    seen_chunk_text: set[str] = set()
    duplicate_chunk_count = 0
    previous_start_index = 0
    previous_end_index = 0
    for document in documents:
        chunk_text = document.page_content.strip()
        if not chunk_text:
            continue
        start_index = _locate_chunk(
            report_text,
            chunk_text,
            document.metadata.get("start_index"),
            previous_start_index,
        )
        page_start, page_end = _page_range(
            start_index,
            start_index + len(chunk_text),
            page_intervals,
        )
        end_index = start_index + len(chunk_text)
        overlap_text = (
            report_text[start_index:previous_end_index]
            if previous_end_index > start_index
            else ""
        )
        overlap_token_count = len(_TOKEN_ENCODING.encode(overlap_text))
        if chunk_text in seen_chunk_text:
            duplicate_chunk_count += 1
        seen_chunk_text.add(chunk_text)
        chunks.append(
            {
                "chunk_index": len(chunks),
                "page_start": page_start,
                "page_end": page_end,
                "source_start_index": start_index,
                "source_end_index": end_index,
                "overlap_token_count": overlap_token_count,
                "token_count": len(_TOKEN_ENCODING.encode(chunk_text)),
                "char_count": len(chunk_text),
                "text": chunk_text,
            }
        )
        previous_start_index = start_index + 1
        previous_end_index = end_index

    chunking = _chunking_config()
    result = {
        "schema_version": "1.0",
        "report_id": report_id,
        "title": report.get("title"),
        "source_filename": report.get("source_filename"),
        "source_type": report.get("source_type"),
        "report_metadata": _report_metadata(report),
        "source_page_count": len(pages),
        "cleaned_page_count": len(cleaned_pages),
        "discarded_page_numbers": discarded_pages,
        "duplicate_chunk_count": duplicate_chunk_count,
        "chunking_config": {
            "chunk_size_tokens": chunking["chunk_size"],
            "chunk_overlap_tokens": chunking["chunk_overlap"],
            "tokenizer": _TOKENIZER,
            "strategy": chunking["strategy"],
        },
        "chunk_count": len(chunks),
        "chunks": chunks,
        "chunked_at": datetime.now(timezone.utc).isoformat(),
    }
    validate_chunk_record(result)
    return result


def validate_chunk_record(record: dict[str, Any]) -> None:
    """Validate chunk indexes, page ranges, token limits, and text."""
    chunking = _chunking_config()
    chunk_size = chunking["chunk_size"]
    chunks = record.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("Chunk record has invalid chunks")
    if record.get("chunk_count") != len(chunks):
        raise ValueError("Chunk record has an invalid chunk_count")

    for expected_index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError("Chunk record has an invalid chunk")
        if chunk.get("chunk_index") != expected_index:
            raise ValueError("Chunk indexes are not sequential")
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chunk record has empty chunk text")
        token_count = chunk.get("token_count")
        if not isinstance(token_count, int) or token_count > chunk_size:
            raise ValueError("Chunk record exceeds configured token limit")
        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")
        if (
            not isinstance(page_start, int)
            or not isinstance(page_end, int)
            or page_start < 1
            or page_end < page_start
        ):
            raise ValueError("Chunk record has an invalid page range")
        source_start_index = chunk.get("source_start_index")
        source_end_index = chunk.get("source_end_index")
        if (
            not isinstance(source_start_index, int)
            or not isinstance(source_end_index, int)
            or source_start_index < 0
            or source_end_index <= source_start_index
        ):
            raise ValueError("Chunk record has invalid source offsets")
        overlap_token_count = chunk.get("overlap_token_count")
        if (
            not isinstance(overlap_token_count, int)
            or overlap_token_count < 0
            or overlap_token_count > chunking["chunk_overlap"]
        ):
            raise ValueError("Chunk record has invalid overlap")


def iter_extracted_reports(processed_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield valid extraction records from the configured processed directory."""
    for input_file in sorted(processed_dir.glob("*.json")):
        try:
            report = json.loads(input_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            _LOGGER.exception("Could not read extraction file %s", input_file)
            raise ValueError(f"Could not read {input_file}: {error}") from error
        if not isinstance(report, dict):
            raise ValueError(f"Expected an object in {input_file}")
        if report.get("source_type") == "failed":
            _LOGGER.warning("Skipping failed extraction file %s", input_file)
            continue
        yield report


def main() -> None:
    """Chunk every successful extracted report into data/chunks."""
    settings = _read_settings()
    paths = settings.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("Missing paths configuration")

    processed_dir = _resolve_project_path(paths.get("processed_dir"), "processed_dir")
    chunk_dir = _resolve_project_path(paths.get("chunk_dir"), "chunk_dir")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    splitter = create_chunker()

    for stale_file in chunk_dir.glob("*.json"):
        stale_file.unlink()

    processed_count = 0
    chunk_count = 0
    for report in iter_extracted_reports(processed_dir):
        result = chunk_report(report, splitter)
        output_file = chunk_dir / f"{result['report_id']}.json"
        output_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        processed_count += 1
        chunk_count += result["chunk_count"]

    print(f"Chunked reports: {processed_count}")
    print(f"Created chunks: {chunk_count}")


if __name__ == "__main__":
    main()
