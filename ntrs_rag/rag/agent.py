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
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self._retriever = retriever
        self._client = ollama.Client(host=host)
        self._model = model

    def answer(self, question: str, top_k: int = 5) -> dict[str, Any]:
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
            page_number = payload.get("page_number")
            page_label = f" page {page_number}" if page_number is not None else ""
            context_parts.append(
                f"[{report_id}{page_label}]\n{payload.get('text', '')}"
            )

        context = "\n\n".join(context_parts)
        response = self._client.chat(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer only from the provided NTRS report context. "
                        "If the context does not contain the answer, say so clearly."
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
        )
        answer = _response_content(response)
        return {"answer": answer, "sources": sources}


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
