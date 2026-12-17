"""Focused tests for grounded NTRS answer generation."""

from unittest.mock import Mock, patch
import unittest

from rag.agent import NTRSAgent


class NTRSAgentTests(unittest.TestCase):
    def test_uses_retrieved_context_when_generating_an_answer(self) -> None:
        retriever = Mock()
        retriever.retrieve.return_value = [
            {
                "score": 0.9,
                "payload": {
                    "report_id": "report-1",
                    "page_number": 3,
                    "text": "The report states the result.",
                },
            }
        ]
        response = {"message": {"content": "The report states the result."}}

        with patch("rag.agent.ollama.Client") as client_class:
            client_class.return_value.chat.return_value = response
            agent = NTRSAgent(
                retriever,
                host="http://localhost:11434",
                model="llama3.1:8b",
            )
            result = agent.answer("What does the report state?")

        messages = client_class.return_value.chat.call_args.kwargs["messages"]
        self.assertIn("The report states the result.", messages[1]["content"])
        self.assertEqual(result["answer"], "The report states the result.")


if __name__ == "__main__":
    unittest.main()
