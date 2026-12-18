import os
import unittest
from unittest.mock import patch

os.environ["LLM_MODEL"] = os.environ.get("LLM_MODEL") or "test-model"

import rag


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class AnswerResponseTests(unittest.TestCase):
    def setUp(self):
        self.rag = object.__new__(rag.MarchesPublicsRAG)
        self.sources = [{"article": "64", "source": "code.pdf", "page": 24, "text": "Extrait"}]
        self.rag.retrieve = lambda question: self.sources

    def run_answer_with_payload(self, payload):
        with (
            patch("rag.LLM_API_KEY", "test-key"),
            patch("rag.requests.post", return_value=FakeResponse(payload)),
        ):
            return self.rag.answer("Question de test")

    def test_returns_answer_and_sources_for_valid_response(self):
        with patch.object(self.rag, "_search_web", side_effect=AssertionError("unexpected web search")):
            answer, sources = self.run_answer_with_payload({
                "choices": [{"finish_reason": "stop", "message": {"content": " Réponse utile. "}}]
            })

        self.assertEqual(answer, "Réponse utile.")
        self.assertEqual(sources, self.sources)

    def test_rejects_missing_or_none_answer(self):
        for content in (None, "None", "  "):
            with self.subTest(content=content):
                with self.assertRaisesRegex(ValueError, "pas généré de réponse exploitable"):
                    self.run_answer_with_payload({
                        "choices": [{"finish_reason": "stop", "message": {"content": content}}]
                    })

    def test_rejects_truncated_answer(self):
        with self.assertRaisesRegex(ValueError, "tronquée"):
            self.run_answer_with_payload({
                "choices": [{"finish_reason": "length", "message": {"content": "Réponse incomplète"}}]
            })

    def test_chat_completion_requires_api_key(self):
        with patch("rag.LLM_API_KEY", ""), patch("rag.requests.post") as post:
            with self.assertRaisesRegex(RuntimeError, "LLM_API_KEY"):
                self.rag._chat_completion([])

        post.assert_not_called()

    def test_uses_web_fallback_only_when_local_context_is_insufficient(self):
        web_source = {
            "kind": "web",
            "source": "ARCOP",
            "title": "ARCOP",
            "url": "https://arcop.sn/reglement",
            "text": "Extrait officiel",
        }
        with (
            patch.object(
                self.rag,
                "_chat_completion",
                side_effect=[rag.WEB_SEARCH_REQUIRED, "Réponse appuyée par [Web 1]."],
            ) as chat,
            patch.object(self.rag, "_search_web", return_value=[web_source]) as search,
        ):
            answer, sources = self.rag.answer("Question hors du document")

        self.assertEqual(answer, "Réponse appuyée par [Web 1].")
        self.assertEqual(sources, self.sources + [web_source])
        self.assertEqual(chat.call_count, 2)
        search.assert_called_once_with("Question hors du document")
        self.assertIn("[Web 1 | ARCOP | https://arcop.sn/reglement]", chat.call_args_list[1].args[0][1]["content"])

    def test_web_search_requires_a_key_and_filters_unofficial_urls(self):
        results = [
            {"title": "ARCOP", "url": "https://arcop.sn/reglement", "content": "Source officielle"},
            {"title": "Blog", "url": "https://example.com/reglement", "content": "Source non officielle"},
            {"title": "HTTP", "url": "http://gouv.sn/texte", "content": "Connexion non sécurisée"},
        ]
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            with patch("rag.requests.post", return_value=FakeResponse({"results": results})) as post:
                sources = self.rag._search_web("Question de test")

        self.assertEqual([source["url"] for source in sources], ["https://arcop.sn/reglement"])
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["include_domains_mode"], "restrict")
        self.assertEqual(payload["include_domains"], list(rag.OFFICIAL_DOMAINS))

        with patch.dict(os.environ, {"TAVILY_API_KEY": ""}):
            with self.assertRaisesRegex(RuntimeError, "TAVILY_API_KEY"):
                self.rag._search_web("Question de test")
