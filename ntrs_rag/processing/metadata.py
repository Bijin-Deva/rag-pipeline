"""Stream NTRS metadata records from the original field-major JSON export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import ijson
from ijson.common import ObjectBuilder


def _consume_value(
    events: Iterator[tuple[str, str, Any]],
    event: str,
    value: Any,
) -> Any:
    builder = ObjectBuilder()
    builder.event(event, value)
    depth = 1 if event in {"start_map", "start_array"} else 0

    while depth:
        _, nested_event, nested_value = next(events)
        builder.event(nested_event, nested_value)
        if nested_event in {"start_map", "start_array"}:
            depth += 1
        elif nested_event in {"end_map", "end_array"}:
            depth -= 1

    return builder.value


def iter_metadata_records(
    metadata_file: str | Path,
    report_ids: list[str],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield metadata records for requested report IDs in one full-file pass."""
    path = Path(metadata_file)
    if not path.is_file():
        raise FileNotFoundError(f"NTRS metadata file not found: {path}")

    requested_ids = set(report_ids)
    index_by_report_id: dict[str, str] = {}
    with path.open("rb") as metadata:
        for index, value in ijson.kvitems(metadata, "id"):
            report_id = str(value).strip()
            if report_id in requested_ids:
                index_by_report_id[report_id] = index

    requested_indices = set(index_by_report_id.values())
    if not requested_indices:
        return

    records: dict[str, dict[str, Any]] = {
        index: {} for index in requested_indices
    }
    with path.open("rb") as metadata:
        events = iter(ijson.parse(metadata))
        for prefix, event, value in events:
            if prefix != "" or event != "map_key":
                continue

            field_name = str(value)
            prefix, event, value = next(events)
            if event != "start_map":
                continue

            while True:
                prefix, event, value = next(events)
                if prefix == field_name and event == "map_key":
                    index = str(value)
                    prefix, event, value = next(events)
                    field_value = _consume_value(events, event, value)
                    if index in requested_indices:
                        records[index][field_name] = field_value
                elif prefix == field_name and event == "end_map":
                    break

    for report_id in report_ids:
        index = index_by_report_id.get(report_id)
        if index is not None:
            yield report_id, records[index]
