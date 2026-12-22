"""Onboarding Step 2: card sizing, installed-model detection, Cancel, and API-key preservation."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication

from cadence.core import models
from cadence.core.database import Database
from cadence.core.models import MODEL_REGISTRY, default_model
from cadence.ui.onboarding import OnboardingModelCard, OnboardingWizard

_APP = QApplication.instance() or QApplication([])


def _fill_model(folder: Path, spec) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in spec.required_files:
        (folder / name).write_bytes(b"x" * 256)


class TestModelCards(unittest.TestCase):
    def test_card_has_minimum_height_and_visible_text(self) -> None:
        card = OnboardingModelCard(default_model())
        card.show()
        _APP.processEvents()
        self.assertGreaterEqual(card.height(), OnboardingModelCard.MIN_HEIGHT)
        self.assertTrue(card._name.text())
        self.assertTrue(card._meta.text())
        self.assertGreater(card._name.height(), 0)
        card.close()

    def test_installed_card_shows_badge_and_hides_download_icon(self) -> None:
        card = OnboardingModelCard(default_model(), installed=True)
        self.assertEqual(card._badge.text(), "Installed")
        self.assertFalse(card._download_icon.isVisibleTo(card))
        card.close()

    def test_selection_is_a_property_not_a_native_checked_state(self) -> None:
        card = OnboardingModelCard(default_model())
        card.set_selected(True)
        self.assertEqual(card.property("selected"), "true")
        card.set_selected(False)
        self.assertEqual(card.property("selected"), "false")
        card.close()


class TestStep2Wizard(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.db = Database(self.root / "cadence.db")
        patcher = patch.object(models, "get_models_dir", lambda: self.root / "models")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _wizard(self) -> OnboardingWizard:
        wizard = OnboardingWizard(self.db)
        self.addCleanup(wizard.close)
        return wizard

    def test_all_four_cards_render_with_names_and_full_height(self) -> None:
        wizard = self._wizard()
        wizard.show()
        _APP.processEvents()
        self.assertEqual(len(wizard._model_cards), len(MODEL_REGISTRY))
        for card in wizard._model_cards:
            self.assertTrue(card._name.text())
            self.assertGreaterEqual(card.height(), OnboardingModelCard.MIN_HEIGHT)

    def test_installed_model_is_detected_and_offered_as_use(self) -> None:
        spec = MODEL_REGISTRY["canary_180m"]
        _fill_model(spec.model_dir(), spec)
        wizard = self._wizard()
        wizard._scan_installed(auto_select=True)
        card = next(c for c in wizard._model_cards if c.spec.id == spec.id)
        self.assertTrue(card.is_installed())
        self.assertEqual(wizard._spec.id, spec.id, "installed model becomes the selection")
        self.assertTrue(wizard._model_ready)
        self.assertEqual(wizard._dl_btn.text(), "Use")

    def test_partial_model_is_not_detected_as_installed(self) -> None:
        spec = MODEL_REGISTRY["canary_180m"]
        _fill_model(spec.model_dir(), spec)
        (spec.model_dir() / (spec.required_files[0] + ".part")).write_bytes(b"x")
        wizard = self._wizard()
        wizard._scan_installed(auto_select=True)
        self.assertFalse(next(c for c in wizard._model_cards if c.spec.id == spec.id).is_installed())
        self.assertEqual(wizard._dl_btn.text(), "Download")

    def test_cancel_button_only_shows_while_downloading(self) -> None:
        wizard = self._wizard()
        wizard.show()
        _APP.processEvents()
        self.assertTrue(wizard._cancel_btn.isHidden())
        wizard._set_busy(True)
        self.assertFalse(wizard._cancel_btn.isHidden())
        wizard._set_busy(False)
        self.assertTrue(wizard._cancel_btn.isHidden())

    def test_cancel_signals_the_worker(self) -> None:
        wizard = self._wizard()

        class _Worker:
            cancelled = False

            def cancel(self) -> None:
                self.cancelled = True

        wizard._worker = _Worker()
        wizard._cancel_download()
        self.assertTrue(wizard._worker.cancelled)
        self.assertFalse(wizard._cancel_btn.isEnabled())

    def test_cards_lock_during_download(self) -> None:
        wizard = self._wizard()
        wizard._set_busy(True)
        self.assertFalse(any(c._interactive for c in wizard._model_cards))
        wizard._set_busy(False)
        self.assertTrue(all(c._interactive for c in wizard._model_cards))


class TestApiKeyPreservation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Database(Path(self._tmp.name) / "cadence.db")
        self.db.set_setting("llm_api_key", "gsk_SAVED_KEY_DO_NOT_TOUCH")
        self.db.set_setting("openrouter_api_key", "sk-or-SAVED")
        self.db.set_setting("gemini_api_key", "gem-SAVED")
        self.db.set_setting("asr_cloud_model", "whisper-large-v3")
        self.db.set_setting("pill_mode", "live_preview")

    def test_finishing_wizard_with_blank_key_keeps_every_saved_key(self) -> None:
        wizard = OnboardingWizard(self.db)
        self.addCleanup(wizard.close)
        wizard._name_input.setText("Sohan")
        wizard._on_name_changed("Sohan")
        wizard._api_key = ""  # nothing typed on Step 3
        wizard._model_ready = True
        with patch("cadence.core.models.activate_model"):
            wizard.accept()
        self.assertEqual(self.db.get_setting("llm_api_key"), "gsk_SAVED_KEY_DO_NOT_TOUCH")
        self.assertEqual(self.db.get_setting("openrouter_api_key"), "sk-or-SAVED")
        self.assertEqual(self.db.get_setting("gemini_api_key"), "gem-SAVED")
        self.assertEqual(self.db.get_setting("asr_cloud_model"), "whisper-large-v3")
        self.assertEqual(self.db.get_setting("pill_mode"), "live_preview")
        self.assertEqual(self.db.get_setting("onboarding_complete"), "true")

    def test_typing_a_new_key_replaces_only_the_groq_key(self) -> None:
        wizard = OnboardingWizard(self.db)
        self.addCleanup(wizard.close)
        wizard._name_input.setText("Sohan")
        wizard._on_name_changed("Sohan")
        wizard._api_key = "gsk_NEW"
        with patch("cadence.core.models.activate_model"):
            wizard.accept()
        self.assertEqual(self.db.get_setting("llm_api_key"), "gsk_NEW")
        self.assertEqual(self.db.get_setting("openrouter_api_key"), "sk-or-SAVED")


if __name__ == "__main__":
    unittest.main()
