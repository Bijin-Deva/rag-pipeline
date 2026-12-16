"""SQLite-backed manifest interface for tracking report processing stages."""

# Intended schema:
# CREATE TABLE manifest (
#     report_id TEXT PRIMARY KEY,
#     downloaded_status TEXT, extracted_status TEXT, chunked_status TEXT,
#     embedded_status TEXT,
#     downloaded_at TEXT, extracted_at TEXT, chunked_at TEXT, embedded_at TEXT
# );


class Manifest:
    """Declare the SQLite manifest operations shared across all pipelines."""

    def __init__(self, db_path: str) -> None:
        """Set up the manifest database location; implementation is pending."""
        ...

    def mark_downloaded(self, report_id: str) -> None:
        """TODO: Record that a report has been downloaded."""
        ...

    def mark_extracted(self, report_id: str) -> None:
        """TODO: Record that a report's content has been extracted."""
        ...

    def mark_chunked(self, report_id: str) -> None:
        """TODO: Record that a report's content has been chunked."""
        ...

    def mark_embedded(self, report_id: str) -> None:
        """TODO: Record that a report's chunks have been embedded."""
        ...

    def get_pending(self, stage: str) -> list[str]:
        """TODO: Return report IDs pending the requested pipeline stage."""
        ...

    def get_status(self, report_id: str) -> dict[str, str | None]:
        """TODO: Return the recorded pipeline-stage status for a report."""
        ...
