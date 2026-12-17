"""Split extracted report content into token-aware retrieval chunks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterator

from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
import yaml

from common.logging_config import setup_logging


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"
_LOGGER = setup_logging(__name__)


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


def create_chunker() -> RecursiveCharacterTextSplitter:
    """Create the configured token-aware recursive text splitter."""
    settings = _read_settings()
    chunking = settings.get("chunking")
    if not isinstance(chunking, dict):
        raise ValueError("Missing chunking configuration")

    chunk_size = chunking.get("chunk_size")
    chunk_overlap = chunking.get("chunk_overlap")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunking.chunk_size must be a positive integer")
    if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValueError("chunking.chunk_overlap must be a non-negative integer")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunking.chunk_overlap must be smaller than chunk_size")

    encoding = tiktoken.get_encoding("cl100k_base")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=lambda text: len(encoding.encode(text)),
        separators=["\n\n", "\n", " ", ""],
    )


def chunk_report(
    report: dict[str, Any],
    splitter: RecursiveCharacterTextSplitter,
) -> dict[str, Any]:
    """Chunk one extracted report while retaining source page metadata."""
    report_id = report.get("report_id")
    pages = report.get("pages")
    if not isinstance(report_id, str) or not report_id:
        raise ValueError("Extracted report is missing report_id")
    if not isinstance(pages, list):
        raise ValueError(f"Extracted report {report_id} is missing pages")

    chunks: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict):
            raise ValueError(f"Extracted report {report_id} has an invalid page")
        page_text = page.get("text")
        page_number = page.get("page_number")
        if not isinstance(page_text, str):
            raise ValueError(f"Extracted report {report_id} has invalid page text")
        for chunk_text in splitter.split_text(page_text):
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "page_number": page_number,
                    "text": chunk_text,
                }
            )

    return {
        "report_id": report_id,
        "source_filename": report.get("source_filename"),
        "source_type": report.get("source_type"),
        "chunk_count": len(chunks),
        "chunks": chunks,
        "chunked_at": datetime.now(timezone.utc).isoformat(),
    }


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
    """Chunk every successful extracted report."""
    settings = _read_settings()
    paths = settings.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("Missing paths configuration")

    processed_dir = _resolve_project_path(paths.get("processed_dir"), "processed_dir")
    chunk_dir = _resolve_project_path(paths.get("chunk_dir"), "chunk_dir")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    splitter = create_chunker()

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
