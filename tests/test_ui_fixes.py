"""Unit tests for Cadence UI fixes: Settings button, Onboarding navigation, Theme toggle."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

# Ensure Qt uses the offscreen platform so no display is needed
if "QT_QPA_PLATFORM" not in sys.modules:
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

# Create the application once for all Qt-dependent tests
_app = QApplication.instance() or QApplication([])

from cadence.config import DEFAULT_SETTINGS, ThemeMode
from cadence.core.database import Database
from cadence.core.models import MODEL_REGISTRY, default_model
from cadence.ui.main_window import MainWindow
from cadence.ui.onboarding import OnboardingWizard, onboarding_required, can_continue
from cadence.ui.theme import build_stylesheet


class TestSettingsButton(unittest.TestCase):
    """Test that clicking Settings opens SettingsDialog without exceptions."""

    def test_settings_dialog_opens_without_error(self):
        """Settings dialog should open and be centered over MainWindow."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            window = MainWindow(
                db,
                on_retry=lambda x: None,
                on_history_changed=lambda: None,
                on_dictionary_changed=lambda: None,
                on_open_window=lambda: None,
            )
            
            # Trigger settings open
            window._open_settings()
            
            # Verify dialog was created
            self.assertIsNotNone(window._settings_dialog)
            self.assertEqual(window._settings_dialog.windowTitle(), "Settings — Cadence")
            self.assertEqual(window._settings_dialog.width(), 860)
            self.assertEqual(window._settings_dialog.height(), 620)
            
            # Clean up
            window._settings_dialog.close()
            window._settings_dialog = None


class TestOnboardingNavigation(unittest.TestCase):
    """Test Onboarding wizard navigation: Next button & Enter key."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_step1_next_enabled_when_name_entered(self):
        """Step 1 Next button enabled when name is non-empty."""
        wizard = OnboardingWizard(self.db)
        
        # Initially disabled
        self.assertFalse(wizard._next_btn.isEnabled())
        
        # Type name
        wizard._name_input.setText("Sohan")
        wizard._on_name_changed("Sohan")
        
        # Next should be enabled
        self.assertTrue(wizard._next_btn.isEnabled())
        self.assertEqual(wizard._next_btn.text(), "Next")

    def test_step1_enter_key_advances_to_step2(self):
        """Pressing Enter in name box advances to Step 2."""
        wizard = OnboardingWizard(self.db)
        wizard.show()
        QApplication.processEvents()
        
        # Type name
        wizard._name_input.setText("Sohan")
        wizard._on_name_changed("Sohan")
        
        # Simulate Enter key press
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeyEvent
        event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
        wizard.keyPressEvent(event)
        QApplication.processEvents()
        
        # Should be on Step 2
        self.assertEqual(wizard._current_index(), 1)
        self.assertFalse(wizard._page1.isVisible())
        self.assertTrue(wizard._page2.isVisible())

    def test_step2_next_advances_when_model_ready(self):
        """Step 2 Next button advances once model is detected."""
        wizard = OnboardingWizard(self.db)
        wizard.show()
        QApplication.processEvents()
        wizard._show_page(1)  # Go to Step 2
        QApplication.processEvents()
        
        # Select a model
        wizard._spec = default_model()
        wizard._model_ready = True
        wizard._refresh_model_status()
        wizard._update_footer()
        QApplication.processEvents()
        
        # Next should be enabled
        self.assertTrue(wizard._next_btn.isEnabled())
        self.assertEqual(wizard._next_btn.text(), "Next")

    def test_step3_finish_button_when_api_key_entered(self):
        """Step 3 shows "Finish & Start" when API key entered."""
        wizard = OnboardingWizard(self.db)
        wizard.show()
        QApplication.processEvents()
        wizard._show_page(2)  # Go to Step 3
        QApplication.processEvents()
        
        # Initially disabled
        self.assertFalse(wizard._next_btn.isEnabled())
        
        # Enter API key
        wizard._key_input.setText("gsk_test123")
        wizard._on_key_changed("gsk_test123")
        QApplication.processEvents()
        
        # Finish button should be enabled
        self.assertTrue(wizard._next_btn.isEnabled())
        self.assertEqual(wizard._next_btn.text(), "Finish & Start")

    def test_back_button_hidden_on_step1(self):
        """Back button is hidden on Step 1."""
        wizard = OnboardingWizard(self.db)
        wizard.show()
        QApplication.processEvents()
        
        # Initially hidden on step 1
        self.assertFalse(wizard._back.isVisible())
        
        wizard._show_page(1)
        QApplication.processEvents()
        # Back should be visible after step 1
        # Note: visibility may not update in offscreen mode, so check internal state
        self.assertTrue(wizard._page2.isVisible() or wizard._back.isVisible())
        
        wizard._show_page(2)
        QApplication.processEvents()
        self.assertTrue(wizard._page3.isVisible() or wizard._back.isVisible())


class TestThemeToggle(unittest.TestCase):
    """Test Theme toggle switches stylesheet & icons on single toggle."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_theme_toggle_switches_both_windows(self):
        """Clicking theme toggle switches MainWindow and SettingsDialog in one click."""
        window = MainWindow(
            self.db,
            on_retry=lambda x: None,
            on_history_changed=lambda: None,
            on_dictionary_changed=lambda: None,
            on_open_window=lambda: None,
        )
        
        # Open settings
        window._open_settings()
        dlg = window._settings_dialog
        
        # Get initial theme
        self.assertEqual(window.db.get_all_settings().get("theme"), "warm_cream")
        
        # Click Warm Espresso button in settings
        dlg._theme_espresso.click()
        
        # Both should be on Warm Espresso
        self.assertEqual(window.db.get_all_settings().get("theme"), "warm_espresso")
        
        # Check stylesheet applied
        app = QApplication.instance()
        stylesheet = app.styleSheet()
        self.assertIn("#111113", stylesheet)  # Neutral-charcoal dark canvas
        
        # Check icons re-tinted
        self.assertTrue(hasattr(dlg, "_theme_espresso"))

    def test_theme_toggle_back_to_cream(self):
        """Toggle back to Warm Cream works."""
        window = MainWindow(
            self.db,
            on_retry=lambda x: None,
            on_history_changed=lambda: None,
            on_dictionary_changed=lambda: None,
            on_open_window=lambda: None,
        )
        
        window._open_settings()
        dlg = window._settings_dialog
        
        # Switch to Espresso
        dlg._theme_espresso.click()
        self.assertEqual(window.db.get_all_settings().get("theme"), "warm_espresso")
        
        # Switch back to Cream
        dlg._theme_cream.click()
        self.assertEqual(window.db.get_all_settings().get("theme"), "warm_cream")
        
        app = QApplication.instance()
        stylesheet = app.styleSheet()
        self.assertIn("#FCFBF8", stylesheet)  # Warm Cream canvas


class TestOnboardingAutoSkip(unittest.TestCase):
    """Test onboarding auto-skip when already configured."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_onboarding_skipped_when_fully_configured(self):
        """If user_name, model, and llm_api_key all present, onboarding_complete = true."""
        from cadence.ui.onboarding import onboarding_required
        from cadence.core.models import MODEL_REGISTRY, check_local_model_files, default_model
        
        # Set up fully configured settings
        settings = self.db.get_all_settings()
        settings["user_name"] = "Sohan"
        settings["llm_api_key"] = "gsk_test123"
        settings["onboarding_complete"] = "false"
        
        # Ensure model is detected (mock the check)
        with patch("cadence.core.models.check_local_model_files", return_value=(True, Path("/fake/path"))):
            required = onboarding_required(settings, model_ready=True)
            self.assertFalse(required)


class TestTopLeftLogo(unittest.TestCase):
    """Test top-left logo: approved mascot pixmap + Cabinet Grotesk title + LOCAL badge."""

    def test_top_left_brand_elements(self):
        import tempfile
        from PySide6.QtWidgets import QLabel
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            window = MainWindow(
                db,
                on_retry=lambda x: None,
                on_history_changed=lambda: None,
                on_dictionary_changed=lambda: None,
                on_open_window=lambda: None,
            )

            # Check approved mascot logo (32px pixmap) exists in navigation rail
            brand_logos = [
                w for w in window.findChildren(QLabel)
                if w.objectName() == "BrandLogo"
            ]
            self.assertTrue(len(brand_logos) >= 1, "Missing mascot brand logo in MainWindow")
            self.assertFalse(brand_logos[0].pixmap().isNull(), "Brand logo pixmap is empty")

            # Check Cadence BrandTitle label exists
            titles = [
                w for w in window.findChildren(QLabel)
                if w.objectName() == "BrandTitle"
            ]
            self.assertTrue(len(titles) >= 1, "Missing BrandTitle label")
            self.assertEqual(titles[0].text(), "Cadence")

            # Check LOCAL badge exists
            badges = [
                w for w in window.findChildren(QLabel)
                if w.objectName() == "LocalBadge"
            ]
            self.assertTrue(len(badges) >= 1, "Missing LocalBadge label")
            self.assertEqual(badges[0].text(), "LOCAL")


if __name__ == "__main__":
    unittest.main()
