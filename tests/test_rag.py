import json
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


class FakeUpload:
    def __init__(self, name, mime_type, data):
        self.name = name
        self.type = mime_type
        self.data = data

    def getvalue(self):
        return self.data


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

    def test_chat_completion_limits_response_length(self):
        with (
            patch("rag.LLM_API_KEY", "test-key"),
            patch("rag.requests.post", return_value=FakeResponse({
                "choices": [{"finish_reason": "stop", "message": {"content": "Réponse courte."}}]
            })) as post,
        ):
            self.rag._chat_completion([{"role": "user", "content": "Question"}])

        self.assertLessEqual(post.call_args.kwargs["json"]["max_tokens"], 240)

    def test_chat_completion_caps_responses_at_60_words(self):
        long_response = " ".join(["mot"] * 61)
        with (
            patch("rag.LLM_API_KEY", "test-key"),
            patch("rag.requests.post", return_value=FakeResponse({
                "choices": [{"finish_reason": "stop", "message": {"content": long_response}}]
            })),
        ):
            answer = self.rag._chat_completion([{"role": "user", "content": "Question"}])

        self.assertEqual(len(answer.split()), 60)
        self.assertTrue(answer.endswith("…"))

    def test_transcribes_audio_with_meta_voice_api(self):
        audio = FakeUpload("question.wav", "audio/wav", b"wav-data")
        with patch.dict(os.environ, {"MODEL_API_KEY": "meta-test-key"}):
            with patch(
                "rag.requests.post",
                return_value=FakeResponse({"transcript": "Quel est le délai ?"}),
            ) as post:
                transcript = rag.MarchesPublicsRAG.transcribe_audio(audio)

        self.assertEqual(transcript, "Quel est le délai ?")
        self.assertEqual(post.call_args.args[0], f"{rag.META_API_BASE_URL}/asr/transcribe")
        request_part = post.call_args.kwargs["files"]["request"]
        self.assertEqual(json.loads(request_part[1])["model"], rag.META_ASR_MODEL)
        self.assertEqual(post.call_args.kwargs["files"]["audio"][1], b"wav-data")

    def test_extracts_image_and_pdf_context_with_meta_responses_api(self):
        attachments = [
            FakeUpload("avis.png", "image/png", b"image-bytes"),
            FakeUpload("dossier.pdf", "application/pdf", b"pdf-bytes"),
        ]
        response = FakeResponse({
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "Date limite : 12 juin."}],
            }]
        })
        with patch.dict(os.environ, {"MODEL_API_KEY": "meta-test-key"}):
            with patch("rag.requests.post", return_value=response) as post:
                context = rag.MarchesPublicsRAG._extract_media_context(
                    "Quelle est la date limite ?", attachments
                )

        self.assertEqual(context, "Date limite : 12 juin.")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], rag.META_VISION_MODEL)
        self.assertFalse(payload["store"])
        blocks = payload["input"][0]["content"]
        self.assertEqual(blocks[1]["type"], "input_image")
        self.assertTrue(blocks[1]["image_url"].startswith("data:image/png;base64,"))
        self.assertEqual(blocks[2]["type"], "input_file")
        self.assertEqual(blocks[2]["filename"], "dossier.pdf")
        self.assertTrue(blocks[2]["file_data"].startswith("data:application/pdf;base64,"))

    def test_rejects_too_many_attachments_before_calling_meta(self):
        attachments = [
            FakeUpload(f"{index}.png", "image/png", b"image")
            for index in range(rag.MAX_ATTACHMENT_COUNT + 1)
        ]
        with patch.dict(os.environ, {"MODEL_API_KEY": "meta-test-key"}):
            with patch("rag.requests.post") as post:
                with self.assertRaisesRegex(ValueError, "au maximum 3 fichiers"):
                    rag.MarchesPublicsRAG._extract_media_context("Question", attachments)

        post.assert_not_called()

    def test_answer_uses_extracted_attachment_context_for_retrieval_and_prompt(self):
        context = "L'avis indique une date limite au 12 juin."
        with (
            patch.object(self.rag, "_extract_media_context", return_value=context),
            patch.object(self.rag, "retrieve", return_value=self.sources) as retrieve,
            patch.object(self.rag, "_chat_completion", return_value="Réponse (art. 64).") as completion,
        ):
            answer, sources = self.rag.answer(
                "Quel est le délai ?", [FakeUpload("avis.png", "image/png", b"image")]
            )

        self.assertEqual(answer, "Réponse (art. 64).")
        self.assertEqual(sources, self.sources)
        self.assertIn(context, retrieve.call_args.args[0])
        self.assertIn(context, completion.call_args.args[0][1]["content"])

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
