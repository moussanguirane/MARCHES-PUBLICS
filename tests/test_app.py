import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class SourceToggleTests(unittest.TestCase):
    def test_chat_input_accepts_audio_and_document_files(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

        self.assertFalse(app.exception)
        input_proto = app.chat_input[0].proto
        self.assertTrue(input_proto.accept_audio)
        self.assertTrue(input_proto.accept_file)
        self.assertEqual(input_proto.max_upload_size_mb, 10)

    def test_sources_are_collapsed_until_requested(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20)
        app.session_state["history"] = [
            {
                "role": "assistant",
                "content": "Le délai est de 30 jours (art. 64).",
                "sources": [
                    {
                        "article": "64",
                        "source": "code.pdf",
                        "page": 24,
                        "text": "Extrait officiel.",
                    }
                ],
                "theme": "Toutes",
            }
        ]

        app.run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.expander), 1)
        self.assertEqual(app.expander[0].label, "Afficher les sources (1)")
        self.assertFalse(app.expander[0].proto.expanded)

    def test_sources_button_is_omitted_when_no_sources_exist(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20)
        app.session_state["history"] = [
            {
                "role": "assistant",
                "content": "Le texte local ne suffit pas.",
                "sources": [],
                "theme": "Toutes",
            }
        ]

        app.run()

        self.assertFalse(app.exception)
        self.assertFalse(app.expander)

    def test_clear_history_still_works_with_multimodal_chat_input(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20)
        app.session_state["history"] = [
            {"role": "user", "content": "Question", "theme": "Toutes"}
        ]
        app.run()

        app.button(key="clear-history").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["history"], [])
