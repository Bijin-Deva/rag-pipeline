"""Coordinate retrieved NTRS context and an Ollama language model."""

from __future__ import annotations

from typing import Any

import ollama

from rag.retriever import NTRSRetriever


class NTRSAgent:
    """Answer questions using retrieved NTRS report context."""

    def __init__(
        self,
        retriever: NTRSRetriever,
        *,
        host: str,
        model: str,
        temperature: float = 0.1,
        num_ctx: int = 8192,
        num_predict: int = 512,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature < 0
            or temperature > 2
        ):
            raise ValueError("temperature must be between 0 and 2")
        if not isinstance(num_ctx, int) or num_ctx <= 0:
            raise ValueError("num_ctx must be a positive integer")
        if not isinstance(num_predict, int) or num_predict <= 0:
            raise ValueError("num_predict must be a positive integer")
        self._retriever = retriever
        self._client = ollama.Client(host=host)
        self._model = model
        self._temperature = float(temperature)
        self._num_ctx = num_ctx
        self._num_predict = num_predict

    def answer(self, question: str, top_k: int = 10) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("question must not be empty")
        sources = self._retriever.retrieve(question, limit=top_k)
        if not sources:
            return {
                "answer": "No relevant NTRS report context was found.",
                "sources": [],
            }

        context_parts = []
        for source in sources:
            payload = source["payload"]
            report_id = payload.get("report_id", "unknown")
            title = payload.get("title") or "Unknown title"
            page_label = format_page_range(payload)
            source_url = payload.get("source_url")
            if source_url is None:
                report_metadata = payload.get("report_metadata")
                if isinstance(report_metadata, dict):
                    source_url = report_metadata.get("source_url")
            context_parts.append(
                f"[Source {len(context_parts) + 1}]\n"
                f"Report ID: {report_id}\n"
                f"Title: {title}\n"
                f"Pages: {page_label}\n"
                f"Source URL: {source_url or 'Unavailable'}\n"
                f"Text:\n{payload.get('text', '')}"
            )

        context = "\n\n".join(context_parts)
        response = self._client.chat(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer only from the provided NTRS report context. "
                        "If the context does not contain the answer, say so clearly. "
                        "Cite the report ID and page range for every factual claim. "
                        "Do not invent report details or citations."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Context:\n{context}"
                    ),
                },
            ],
            options={
                "temperature": self._temperature,
                "num_ctx": self._num_ctx,
                "num_predict": self._num_predict,
            },
        )
        answer = _response_content(response)
        return {"answer": answer, "sources": sources}


def format_page_range(payload: dict[str, Any]) -> str:
    """Format a chunk page range with backward-compatible page_number support."""
    page_start = payload.get("page_start")
    page_end = payload.get("page_end")
    if isinstance(page_start, int) and isinstance(page_end, int):
        if page_start == page_end:
            return str(page_start)
        return f"{page_start}-{page_end}"

    page_number = payload.get("page_number")
    if isinstance(page_number, int):
        return str(page_number)
    return "unknown"


def _response_content(response: Any) -> str:
    if isinstance(response, dict):
        message = response.get("message")
    else:
        message = getattr(response, "message", None)
    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama chat response did not contain answer text")
    return content.strip()
