"""Mocked HTTP tests for OpenAI, Gemini, and Ollama provider adapters."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dialog_scoring.providers import (  # noqa: E402
    GeminiScoringProvider,
    OllamaScoringProvider,
    OpenAIScoringProvider,
    get_provider,
)
from dialog_scoring.providers.base import extract_json_object  # noqa: E402
from dialog_scoring.schemas import Dialog, Turn  # noqa: E402


def _mock_score_json() -> str:
    return json.dumps(
        {
            "dimension_scores": {
                dim: {
                    "score": 4,
                    "reason": f"Good {dim} shown in Turn 1.",
                    "confidence": 0.9,
                    "evidence": [
                        {
                            "turn_index": 1,
                            "speaker": "agent",
                            "quote": "Happy to help",
                        }
                    ],
                }
                for dim in ("accuracy", "resolution", "empathy", "clarity", "compliance")
            },
            "overall_reason": "Balanced performance across accuracy, resolution, empathy, clarity, and compliance.",
            "strengths": ["Clear tone in Turn 1."],
            "improvements": ["Add a reference number."],
            "critical_flags": [],
        }
    )


class TestProviderAdapters(unittest.TestCase):
    def setUp(self) -> None:
        self.dialog = Dialog(
            dialog_id="llm_1",
            turns=[
                Turn(turn_index=0, speaker="customer", text="Need help with my order."),
                Turn(turn_index=1, speaker="agent", text="Happy to help check that order!"),
            ],
        )

    def test_extract_json_strips_code_fence(self) -> None:
        raw = '```json\n{"a": 1, "b": "ok"}\n```'
        self.assertEqual(extract_json_object(raw), {"a": 1, "b": "ok"})

    def test_openai_adapter(self) -> None:
        fake_resp = {"choices": [{"message": {"content": _mock_score_json()}}]}
        provider = OpenAIScoringProvider(api_key="test-key", model="gpt-4o-mini")
        with patch(
            "dialog_scoring.providers.openai_provider.post_json",
            return_value=fake_resp,
        ) as mocked:
            res = provider.score_dialog(self.dialog)
        self.assertEqual(res.provider, "openai")
        self.assertEqual(res.overall_score_100, 75.0)
        self.assertTrue(mocked.call_args.args[0].endswith("/chat/completions"))

    def test_gemini_adapter(self) -> None:
        fake_resp = {
            "candidates": [
                {"content": {"parts": [{"text": _mock_score_json()}]}}
            ]
        }
        provider = GeminiScoringProvider(api_key="test-key", model="gemini-2.0-flash")
        with patch(
            "dialog_scoring.providers.gemini_provider.post_json",
            return_value=fake_resp,
        ) as mocked:
            res = provider.score_dialog(self.dialog)
        self.assertEqual(res.provider, "gemini")
        self.assertEqual(res.overall_score_100, 75.0)
        self.assertIn("generateContent", mocked.call_args.args[0])

    def test_ollama_adapter(self) -> None:
        fake_resp = {"message": {"content": _mock_score_json()}}
        provider = OllamaScoringProvider(model="llama3.1")
        with patch(
            "dialog_scoring.providers.ollama_provider.post_json",
            return_value=fake_resp,
        ) as mocked:
            res = provider.score_dialog(self.dialog)
        self.assertEqual(res.provider, "ollama")
        self.assertEqual(res.overall_score_100, 75.0)
        self.assertTrue(mocked.call_args.args[0].endswith("/api/chat"))

    def test_factory_rejects_unknown_provider(self) -> None:
        with self.assertRaises(ValueError):
            get_provider("does-not-exist")


if __name__ == "__main__":
    unittest.main()
