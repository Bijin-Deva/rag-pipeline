"""Command-line interface for querying the NTRS RAG agent."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from rag.agent import NTRSAgent, format_page_range
from rag.retriever import create_retriever


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_FILE = _PROJECT_ROOT / "config" / "settings.yaml"


def _read_llm_settings() -> dict[str, Any]:
    with _CONFIG_FILE.open(encoding="utf-8") as settings_file:
        settings = yaml.safe_load(settings_file)
    if not isinstance(settings, dict) or not isinstance(settings.get("llm"), dict):
        raise ValueError("Missing llm configuration")
    return settings["llm"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask a question about the indexed NASA NTRS reports.",
    )
    parser.add_argument("question", nargs="*", help="Question to ask")
    parser.add_argument("--top-k", type=int, default=10, help="Retrieved chunks")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    question = " ".join(args.question).strip()
    if not question:
        question = input("Question: ").strip()
    if not question:
        raise ValueError("A question is required")

    llm = _read_llm_settings()
    retriever = create_retriever()
    try:
        agent = NTRSAgent(
            retriever,
            host=llm.get("ollama_host"),
            model=llm.get("model_name"),
            temperature=llm.get("temperature"),
            num_ctx=llm.get("num_ctx"),
            num_predict=llm.get("num_predict"),
        )
        result = agent.answer(question, top_k=args.top_k)
        print(result["answer"])
        if result["sources"]:
            print("\nSources:")
            for source in result["sources"]:
                payload = source["payload"]
                print(
                    f"- {payload.get('report_id', 'unknown')} "
                    f"(pages {format_page_range(payload)}, "
                    f"score {source['score']:.4f})"
                )
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
