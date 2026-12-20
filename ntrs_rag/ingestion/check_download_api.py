"""Probe the NASA NTRS API for one report ID."""

from __future__ import annotations

import argparse
import json

from ingestion.download_fulltext import (
    NASA_API_BASE_URL,
    build_session,
    find_exact_result,
    get_public_pdf_downloads,
    query_report,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query NASA NTRS and show its exact public PDF downloads."
    )
    parser.add_argument("--report-id", required=True)
    parser.add_argument(
        "--api-base-url",
        default=NASA_API_BASE_URL,
        help="NASA NTRS base URL.",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    session = build_session()
    payload = query_report(session, args.report_id, args.api_base_url)
    result = find_exact_result(payload, args.report_id)

    if result is None:
        print(json.dumps({"report_id": args.report_id, "found": False}, indent=2))
        return 0

    print(
        json.dumps(
            {
                "report_id": args.report_id,
                "found": True,
                "result_id": result.get("id"),
                "distribution": result.get("distribution"),
                "downloads_available": result.get("downloadsAvailable"),
                "public_pdf_downloads": get_public_pdf_downloads(result),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
