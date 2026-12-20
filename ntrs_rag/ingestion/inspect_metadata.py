"""Stream report IDs from the original NTRS metadata export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import ijson


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_METADATA_FILE = (
    _PROJECT_ROOT / "data" / "original" / "ntrs-public_uniques.json"
)


def normalize_report_id(value: object) -> str | None:
    """Return a numeric NASA report ID, or None for invalid values."""
    if isinstance(value, bool) or value is None:
        return None

    report_id = str(value).strip()
    if not report_id or not report_id.isdigit():
        return None
    return report_id


def iter_report_ids(metadata_file: str | Path) -> Iterator[str]:
    """Yield valid report IDs from the metadata's top-level id object."""
    path = Path(metadata_file)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}")

    with path.open("rb") as metadata:
        for _, value in ijson.kvitems(metadata, "id"):
            report_id = normalize_report_id(value)
            if report_id is not None:
                yield report_id


def inspect_metadata(
    metadata_file: str | Path,
    limit: int | None = None,
) -> dict[str, object]:
    """Count report IDs and detect duplicates without loading the full JSON."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")

    seen: set[str] = set()
    first_report_ids: list[str] = []
    duplicate_count = 0
    report_id_count = 0

    for report_id in iter_report_ids(metadata_file):
        report_id_count += 1
        if len(first_report_ids) < 5:
            first_report_ids.append(report_id)
        if report_id in seen:
            duplicate_count += 1
        else:
            seen.add(report_id)

        if limit is not None and report_id_count >= limit:
            break

    return {
        "metadata_file": str(Path(metadata_file)),
        "report_id_count": report_id_count,
        "unique_report_id_count": len(seen),
        "duplicate_count": duplicate_count,
        "first_report_ids": first_report_ids,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect report IDs in the original NTRS metadata export."
    )
    parser.add_argument(
        "--metadata",
        default=str(_DEFAULT_METADATA_FILE),
        help="Path to ntrs-public_uniques.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Stop after this many valid report IDs.",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    summary = inspect_metadata(args.metadata, args.limit)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
