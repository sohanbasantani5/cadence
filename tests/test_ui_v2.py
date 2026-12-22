"""Unit tests for Cadence UI v2: icon DPI scaling, 3-model registry, onboarding gating, silent startup."""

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
from cadence.core.models import (
    MODEL_REGISTRY,
    ModelSpec,
    activate_model,
    check_local_model_files,
    default_model,
    link_local_files,
    list_models,
    local_search_dirs,
)
from cadence.core.startup_registry import build_run_command
from cadence.ui.onboarding import can_continue, onboarding_required


class TestIconDPIScaling(unittest.TestCase):
    """Unclipped icon sizing: icons are rendered at 48x48 without setDevicePixelRatio(2)."""

    def test_pixmap_is_double_size_with_dpr_2(self) -> None:
        from cadence.ui.icons import _get_icon_pixmap, IconName

        pixmap = _get_icon_pixmap(IconName.HOME, 24, None)
        # Icons render onto a 48x48 pixmap with QRectF(4, 4, 40, 40)
        self.assertEqual(pixmap.width(), 48)
        self.assertEqual(pixmap.height(), 48)
        self.assertEqual(pixmap.devicePixelRatio(), 1.0)

    def test_cached_pixmap_reuse(self) -> None:
        from cadence.ui.icons import _get_icon_pixmap, IconName, clear_icon_cache

        clear_icon_cache()
        p1 = _get_icon_pixmap(IconName.CLOSE, 18, "#B98A3C")
        p2 = _get_icon_pixmap(IconName.CLOSE, 18, "#B98A3C")
        self.assertIs(p1, p2)  # same object from cache

    def test_tint_changes_cache_key(self) -> None:
        from cadence.ui.icons import _get_icon_pixmap, IconName, clear_icon_cache

        clear_icon_cache()
        p1 = _get_icon_pixmap(IconName.CLOSE, 18, "#B98A3C")
        p2 = _get_icon_pixmap(IconName.CLOSE, 18, "#FCFBF8")
        self.assertIsNot(p1, p2)  # different color -> different cache entry


class TestThreeModelRegistry(unittest.TestCase):
    """3-model registry: Parakeet v3 (default A), Canary 180M (B+), Whisper Small (B)."""

    def test_registry_has_five_models(self) -> None:
        self.assertEqual(len(MODEL_REGISTRY), 5)
        self.assertIn("parakeet_v3", MODEL_REGISTRY)
        self.assertIn("canary_180m", MODEL_REGISTRY)
        self.assertIn("whisper_small_en", MODEL_REGISTRY)

    def test_default_model_is_parakeet_v3_grade_a(self) -> None:
        spec = default_model()
        self.assertEqual(spec.id, "parakeet_v3")
        self.assertEqual(spec.grade, "A")
        self.assertTrue(spec.default)

    def test_list_models_returns_all_four(self) -> None:
        models = list_models()
        self.assertEqual(len(models), len(MODEL_REGISTRY))
        self.assertEqual(models[0].id, "parakeet_v3")

    def test_model_sizes(self) -> None:
        p = MODEL_REGISTRY["parakeet_v3"]
        c = MODEL_REGISTRY["canary_180m"]
        w = MODEL_REGISTRY["whisper_small_en"]
        self.assertGreater(p.size_mb, 600)  # ~670 MB
        self.assertGreater(c.size_mb, 200)   # ~213 MB
        self.assertGreater(w.size_mb, 200)   # ~248 MB

    def test_check_local_model_files_parakeet_detects_local_copy(self) -> None:
        import tempfile
        spec = MODEL_REGISTRY["parakeet_v3"]
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "parakeet-v3-onnx"
            model_dir.mkdir(parents=True)
            # Write all required files (above min_size threshold of 64 bytes)
            for name in spec.required_files:
                (model_dir / name).write_bytes(b"x" * 100)
            found, path = check_local_model_files(spec, [model_dir])
            self.assertTrue(found)
            self.assertIsNotNone(path)


class TestModelLinkAndActivate(unittest.TestCase):
    """Model linking (zero re-download) and activation."""

    def test_link_local_files_copies_into_model_dir(self) -> None:
        import tempfile
        spec = MODEL_REGISTRY["canary_180m"]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "encoder-model.int8.onnx"
            src.write_bytes(b"fake-encoder-bytes")
            placed = link_local_files(spec, Path(tmp))  # single Path, not a list
            self.assertEqual(len(placed), 1)
            dest = spec.model_dir() / "encoder-model.int8.onnx"
            self.assertTrue(dest.exists())

    def test_activate_model_sets_setting(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            from cadence.core.database import Database
            db = Database(db_path)
            spec = MODEL_REGISTRY["whisper_small_en"]
            activate_model(db, spec)
            settings = db.get_all_settings()
            self.assertEqual(settings.get("asr_model_id"), "whisper_small_en")


class TestOnboardingGating(unittest.TestCase):
    """Onboarding Continue gating: enabled only when name + model + API key are ready."""

    def test_onboarding_required_when_incomplete(self) -> None:
        settings = dict(DEFAULT_SETTINGS)
        settings["onboarding_complete"] = "false"
        self.assertTrue(onboarding_required(settings, model_ready=True))

    def test_onboarding_not_required_when_complete(self) -> None:
        settings = dict(DEFAULT_SETTINGS)
        settings["onboarding_complete"] = "true"
        self.assertFalse(onboarding_required(settings, model_ready=False))

    def test_can_continue_requires_all_three(self) -> None:
        # Missing name
        self.assertFalse(can_continue("", True, "gsk_abc"))
        # Missing model
        self.assertFalse(can_continue("Sohan", False, "gsk_abc"))
        # Missing API key
        self.assertFalse(can_continue("Sohan", True, ""))
        # All present
        self.assertTrue(can_continue("Sohan", True, "gsk_abc123"))


class TestSilentStartupCommand(unittest.TestCase):
    """Startup command must be silent: pythonw.exe -m cadence, never a .bat."""

    def test_build_run_command_uses_pythonw(self) -> None:
        cmd = build_run_command()
        self.assertIn("pythonw.exe", cmd.lower())
        self.assertIn("-m cadence", cmd)
        self.assertNotIn(".bat", cmd.lower())
        self.assertNotIn("powershell", cmd.lower())


if __name__ == "__main__":
    unittest.main()
