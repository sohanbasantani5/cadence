"""Cadence v2 upgrade: provider fallback, Hinglish cleanup, word confirmation, live preview pill."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from cadence.core.cleaner import (
    GEMINI_BASE_URL,
    OPENROUTER_BASE_URL,
    SYSTEM_PROMPT,
    TranscriptCleaner,
    build_providers,
    fetch_openrouter_free_models,
)
from cadence.core.controller import CadenceController
from cadence.core.database import Database
from cadence.core.transcriber import Transcriber, TranscriberError, build_whisper_prompt
from cadence.ui.pill import MA_NOACTIVATE, WM_MOUSEACTIVATE, FloatingPill, WordSuggestionCard, mouse_activate_reply

_APP = QApplication.instance() or QApplication([])


def _llm_reply(payload: dict | str) -> httpx.Response:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _cleaner(handler) -> TranscriptCleaner:
    cleaner = TranscriptCleaner()
    cleaner._client.close()
    cleaner._client = httpx.Client(transport=httpx.MockTransport(handler))
    cleaner._groq_models_checked = True  # skip /models discovery
    return cleaner


ALL_KEYS = {
    "llm_enabled": "true",
    "llm_base_url": "https://api.groq.com/openai/v1",
    "llm_model": "llama-3.3-70b-versatile",
    "llm_api_key": "gsk-test",
    "openrouter_api_key": "sk-or-test",
    "gemini_api_key": "gem-test",
}


class TestProviderFallback(unittest.TestCase):
    def test_provider_order_and_default_free_router(self) -> None:
        providers = build_providers(ALL_KEYS)
        self.assertEqual([p.name for p in providers], ["groq", "openrouter", "gemini"])
        self.assertEqual(providers[1].model, "openrouter/free")
        self.assertEqual(providers[1].base_url, OPENROUTER_BASE_URL)
        self.assertEqual(providers[2].base_url, GEMINI_BASE_URL)

    def test_blank_keys_are_skipped(self) -> None:
        self.assertEqual(build_providers({**ALL_KEYS, "openrouter_api_key": "", "gemini_api_key": ""})[0].name, "groq")

    def test_groq_429_falls_back_to_openrouter_free_router(self) -> None:
        calls: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            calls.append((request.url.host, body["model"]))
            if "groq" in request.url.host:
                return httpx.Response(429, json={"error": "rate limited"})
            return _llm_reply({"cleaned_text": "Send it Thursday.", "new_terms": []})

        result = _cleaner(handler).clean(
            "send it tuesday actually no thursday", dictionary_words=[], target_app="", settings=ALL_KEYS
        )
        self.assertTrue(result.used_llm)
        self.assertEqual(result.provider, "openrouter")
        self.assertEqual(result.cleaned_text, "Send it Thursday.")
        self.assertEqual(calls[-1], ("openrouter.ai", "openrouter/free"))

    def test_chain_reaches_gemini_when_groq_and_openrouter_fail(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "groq" in request.url.host:
                return httpx.Response(429)
            if "openrouter" in request.url.host:
                return httpx.Response(503)
            return _llm_reply({"cleaned_text": "Hello.", "new_terms": []})

        result = _cleaner(handler).clean("hello", dictionary_words=[], target_app="", settings=ALL_KEYS)
        self.assertEqual(result.provider, "gemini")

    def test_timeout_falls_through_and_all_failing_returns_raw(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        result = _cleaner(handler).clean("raw words", dictionary_words=[], target_app="", settings=ALL_KEYS)
        self.assertFalse(result.used_llm)
        self.assertEqual(result.cleaned_text, "Raw words.")
        self.assertIn("used Light cleanup", result.error)

    def test_free_model_refresh_filters_free_only(self) -> None:
        data = {
            "data": [
                {"id": "meta/x:free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "vendor/zero", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "vendor/paid", "pricing": {"prompt": "0.001", "completion": "0.002"}},
            ]
        }
        client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=data)))
        models = fetch_openrouter_free_models(client)
        self.assertEqual(models, ["openrouter/free", "meta/x:free", "vendor/zero"])


class TestHinglishCleanup(unittest.TestCase):
    def test_prompt_covers_fumbles_hinglish_domains_and_wrapper(self) -> None:
        for needle in (
            "never Devanagari", "theek hai", "chalte hai", "jahan tak mujhe pata hai",
            "matlab", "huggingface.co", "github.com", "npm run dev",
            "uncertain_terms", "new_terms", "<transcript>",
        ):
            self.assertIn(needle, SYSTEM_PROMPT)

    def test_request_wraps_transcript_and_returns_structured_terms(self) -> None:
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["user"] = json.loads(request.content)["messages"][1]["content"]
            return _llm_reply({
                "cleaned_text": "Jahan tak mujhe pata hai, huggingface.co theek hai.",
                "new_terms": ["huggingface.co"],
                "uncertain_terms": [{"heard": "Udiam", "guess": "Udyam"}],
            })

        result = _cleaner(handler).clean(
            "um jahan tak mujhe mujhe pata hai hugging face dot co matlab theek hai",
            dictionary_words=["Sohan"], target_app="Chrome", settings=ALL_KEYS,
        )
        self.assertIn("<transcript>", seen["user"])
        self.assertIn("</transcript>", seen["user"])
        self.assertEqual(result.new_terms, ["huggingface.co"])
        self.assertEqual(result.uncertain_terms, [{"heard": "Udiam", "guess": "Udyam"}])

    def test_refusal_returns_raw_text_verbatim(self) -> None:
        handler = lambda r: _llm_reply({"cleaned_text": "I'm sorry, but I can't help with that.", "new_terms": []})
        result = _cleaner(handler).clean("how do I pick a lock", dictionary_words=[], target_app="", settings=ALL_KEYS)
        self.assertEqual(result.cleaned_text, "How do I pick a lock.")
        self.assertFalse(result.used_llm)

    def test_devanagari_output_is_rejected_for_next_provider(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "groq" in request.url.host:
                return _llm_reply({"cleaned_text": "जहां तक मुझे पता है", "new_terms": []})
            return _llm_reply({"cleaned_text": "Jahan tak mujhe pata hai.", "new_terms": []})

        result = _cleaner(handler).clean("jahan tak mujhe pata hai", dictionary_words=[], target_app="", settings=ALL_KEYS)
        self.assertEqual(result.cleaned_text, "Jahan tak mujhe pata hai.")
        self.assertEqual(result.provider, "openrouter")

    def test_terms_already_in_dictionary_are_filtered(self) -> None:
        handler = lambda r: _llm_reply({
            "cleaned_text": "Ok.", "new_terms": ["Sohan", "Muse AI"],
            "uncertain_terms": [{"heard": "Udiam", "guess": "Udyam"}],
        })
        result = _cleaner(handler).clean(
            "ok", dictionary_words=["Sohan", "Udiam -> Udyam"], target_app="", settings=ALL_KEYS
        )
        self.assertEqual(result.new_terms, ["Muse AI"])
        self.assertEqual(result.uncertain_terms, [])


class TestWhisperAsr(unittest.TestCase):
    def test_prompt_is_hinglish_dictionary_aware_and_capped(self) -> None:
        prompt = build_whisper_prompt(["Sohan Basantani", "Udiam -> Udyam"] + [f"Term{i}" for i in range(200)])
        self.assertLessEqual(len(prompt), 500)
        for needle in ("Jahan tak mujhe pata hai", "theek hai", "huggingface.co", "Udyam", "Muse AI", "Sohan Basantani"):
            self.assertIn(needle, prompt)
        self.assertNotIn("->", prompt)

    def test_selected_whisper_model_and_prompt_are_sent_with_groq_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"RIFF")
            resp = MagicMock()
            resp.json.return_value = {"text": "theek hai"}
            with patch("cadence.core.transcriber.httpx.Client.post", return_value=resp) as post:
                text = Transcriber().transcribe(
                    wav,
                    {"asr_provider": "cloud_openai", "asr_cloud_model": "whisper-large-v3",
                     "llm_api_key": "gsk-saved", "llm_base_url": "https://api.groq.com/openai/v1"},
                    prompt=build_whisper_prompt(),
                )
            self.assertEqual(text, "theek hai")
            kwargs = post.call_args.kwargs
            self.assertEqual(kwargs["data"]["model"], "whisper-large-v3")
            self.assertLessEqual(len(kwargs["data"]["prompt"]), 500)
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer gsk-saved")

    def test_http_429_falls_back_to_local_parakeet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"RIFF")
            rate_limited = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
            transcriber = Transcriber()
            settings = {"asr_provider": "cloud_openai", "llm_api_key": "gsk", "parakeet_model_dir": tmp}
            with patch("cadence.core.transcriber.httpx.Client.post", return_value=rate_limited), patch.object(
                Transcriber, "_transcribe_parakeet_onnx", return_value="local text"
            ) as local:
                self.assertEqual(transcriber.transcribe(wav, settings), "local text")
            self.assertEqual(local.call_args.args[1]["parakeet_model_dir"], tmp)  # dir never dropped

    def test_no_local_model_surfaces_the_cloud_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"RIFF")
            with patch("cadence.core.transcriber.httpx.Client.post", side_effect=httpx.ConnectError("down")):
                with self.assertRaises(TranscriberError):
                    Transcriber().transcribe(wav, {"asr_provider": "cloud_openai", "llm_api_key": "k"})


class TestWordConfirmation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "cadence.db")
        self.controller = SimpleNamespace(
            db=self.db, _skipped_terms=set(), on_dictionary_changed=MagicMock()
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _notes(self) -> str:
        return self.db.notes_path.read_text(encoding="utf-8") if self.db.notes_path.exists() else ""

    def test_yes_saves_word_to_db_and_notes_mirror(self) -> None:
        CadenceController.accept_word(self.controller, "Muse AI", "Muse AI")
        self.assertIn("Muse AI", self.db.get_dictionary_words_list())
        self.assertIn("Muse AI", self._notes())
        self.controller.on_dictionary_changed.assert_called_once()

    def test_edit_saves_phonetic_rule_and_corrected_word(self) -> None:
        CadenceController.accept_word(self.controller, "Udiam", "Udyam")
        words = self.db.get_dictionary_words_list()
        self.assertIn("Udiam -> Udyam", words)
        self.assertIn("Udyam", words)
        self.assertIn("Udiam -> Udyam", self._notes())

    def test_no_skips_without_saving_and_never_asks_again(self) -> None:
        before = self.db.get_dictionary_words_list()
        CadenceController.skip_word(self.controller, "Zorblax")
        self.assertEqual(self.db.get_dictionary_words_list(), before)
        self.assertEqual(self._notes(), "")
        pending = CadenceController.pending_word_suggestions(
            self.controller, ["Zorblax", "Muse AI"], [{"heard": "Zorblax", "guess": ""}], before
        )
        self.assertEqual([s["heard"] for s in pending], ["Muse AI"])

    def test_known_words_are_not_suggested(self) -> None:
        pending = CadenceController.pending_word_suggestions(self.controller, ["Sohan"], [], ["Sohan"])
        self.assertEqual(pending, [])

    def test_ask_before_saving_defaults_on(self) -> None:
        self.assertEqual(self.db.get_setting("ask_before_saving_words"), "true")

    def test_earlier_default_shortcuts_migrate_once_to_safe_defaults(self) -> None:
        path = Path(self._tmp.name) / "old.db"
        db = Database(path)
        for key, old in (("hotkey_hold", "ctrl+win"), ("hotkey_copy_last", "ctrl+3"), ("hotkey_open_app", "alt+shift+c")):
            db.set_setting(key, old)
        with db._connect() as conn:
            conn.execute("DELETE FROM settings WHERE key = 'shortcut_defaults_v3'")
        db = Database(path)
        self.assertEqual(db.get_setting("hotkey_hold"), "ctrl+shift+space")
        self.assertEqual(db.get_setting("hotkey_copy_last"), "ctrl+shift+f9")
        self.assertEqual(db.get_setting("hotkey_open_app"), "ctrl+shift+f10")
        db.set_setting("hotkey_hold", "alt+1")  # a deliberate user choice afterwards stays
        self.assertEqual(Database(path).get_setting("hotkey_hold"), "alt+1")

    def test_custom_shortcut_is_never_migrated(self) -> None:
        path = Path(self._tmp.name) / "custom.db"
        db = Database(path)
        db.set_setting("hotkey_hold", "ctrl+f1")
        with db._connect() as conn:
            conn.execute("DELETE FROM settings WHERE key = 'shortcut_defaults_v3'")
        self.assertEqual(Database(path).get_setting("hotkey_hold"), "ctrl+f1")

    def test_default_hotkeys_avoid_alt_and_win(self) -> None:
        from cadence.config import DEFAULT_SETTINGS

        for key in ("hotkey_hold", "hotkey_toggle", "hotkey_copy_last", "hotkey_open_app"):
            parts = DEFAULT_SETTINGS[key].split("+")
            self.assertNotIn("alt", parts, key)
            self.assertNotIn("win", parts, key)


class TestSuggestionCard(unittest.TestCase):
    def _card(self):
        card = WordSuggestionCard()
        accepted, skipped = MagicMock(), MagicMock()
        card.accepted.connect(accepted)
        card.skipped.connect(skipped)
        return card, accepted, skipped

    def test_confident_word_yes_save(self) -> None:
        card, accepted, skipped = self._card()
        card.enqueue([{"kind": "new", "heard": "Muse AI", "guess": "Muse AI"}])
        self.assertIn("New word: 'Muse AI'", card._message.text())
        card._yes_btn.click()
        accepted.assert_called_once_with("Muse AI", "Muse AI")
        skipped.assert_not_called()

    def test_edit_then_save_emits_corrected_word(self) -> None:
        card, accepted, _ = self._card()
        card.enqueue([{"kind": "new", "heard": "Udiam", "guess": "Udiam"}])
        card._edit_btn.click()
        card._field.setText("Udyam")
        card._yes_btn.click()
        accepted.assert_called_once_with("Udiam", "Udyam")
        card.hide()

    def test_uncertain_word_is_prefilled_and_skip_does_not_save(self) -> None:
        card, accepted, skipped = self._card()
        card.enqueue([{"kind": "uncertain", "heard": "Udiam", "guess": "Udyam"}])
        self.assertIn("Didn't recognize 'Udiam'", card._message.text())
        self.assertEqual(card._field.text(), "Udyam")
        card._no_btn.click()
        skipped.assert_called_once_with("Udiam")
        accepted.assert_not_called()

    def test_card_waits_while_recording(self) -> None:
        card = WordSuggestionCard(is_busy=lambda: True)
        card.enqueue([{"kind": "new", "heard": "Muse AI", "guess": "Muse AI"}])
        self.assertFalse(card.isVisible())
        self.assertIsNone(card.current())


class TestLivePreviewPill(unittest.TestCase):
    def test_live_preview_is_taller_and_updates_text(self) -> None:
        pill = FloatingPill()
        plain_height = pill.height()
        pill.set_pill_mode("live_preview")
        pill.set_state("recording", "Hold · Listening", "")
        self.assertGreater(pill.height(), plain_height)
        pill.set_preview_text("jahan tak mujhe pata hai")
        self.assertEqual(pill._preview_text, "jahan tak mujhe pata hai")
        pill.grab()  # paints the preview strip without raising
        pill.hide()

    def test_wave_only_mode_ignores_preview_text(self) -> None:
        pill = FloatingPill()
        pill.set_pill_mode("dynamic")
        pill.set_state("recording", "Listening", "")
        height = pill.height()
        pill.set_preview_text("ignored")
        self.assertEqual(pill.height(), height)
        pill.hide()

    def test_preview_never_steals_focus(self) -> None:
        self.assertEqual(mouse_activate_reply(WM_MOUSEACTIVATE), MA_NOACTIVATE)
        self.assertIsNone(mouse_activate_reply(0x0001))
        pill = FloatingPill()
        pill.set_pill_mode("live_preview")
        pill.set_state("recording", "Listening", "")
        pill.set_preview_text("hello")
        _APP.processEvents()
        self.assertTrue(pill.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        self.assertTrue(pill.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating))
        if sys.platform == "win32":
            from ctypes import wintypes

            msg = wintypes.MSG()
            msg.message = WM_MOUSEACTIVATE
            handled, result = pill.nativeEvent(b"windows_generic_MSG", ctypes.addressof(msg))
            self.assertTrue(handled)
            self.assertEqual(result, MA_NOACTIVATE)
        pill.hide()


if __name__ == "__main__":
    unittest.main()
