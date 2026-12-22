"""Phase 3 regression tests: model cards, real delete, cancellable download, pill, icons."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if "QT_QPA_PLATFORM" not in sys.modules:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QObject, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QPushButton

_app = QApplication.instance() or QApplication([])

from cadence.core.database import Database
from cadence.core.models import MODEL_REGISTRY, delete_model
from cadence.ui.icons import CADENCE_ICON_ICO, CADENCE_ICON_PNG
from cadence.ui.main_window import MainWindow
from cadence.ui.pill import FloatingPill


def _make_window(tmp: str) -> MainWindow:
    db = Database(Path(tmp) / "test.db")
    return MainWindow(
        db,
        on_retry=lambda x: None,
        on_history_changed=lambda: None,
        on_dictionary_changed=lambda: None,
        on_open_window=lambda: None,
    )


class TestGpuDownloadUiThread(unittest.TestCase):
    """The GPU download crashed Qt (Qt6Gui.dll) because progress/finished ran on the worker thread."""

    def test_gpu_download_updates_ui_on_ui_thread(self) -> None:
        import threading
        import time

        from cadence.core import gpu

        ui_thread = threading.get_ident()
        seen: dict[str, object] = {}

        def fake_download(progress, cancel):
            progress(50, 100, 0.0)
            time.sleep(0.2)
            progress(100, 100, 0.0)
            return True, "ok"

        with tempfile.TemporaryDirectory() as tmp:
            window = _make_window(tmp)
            window.show()
            QApplication.processEvents()
            original_refresh = window._refresh_models

            def recording_refresh() -> None:
                seen["refresh_on_ui_thread"] = threading.get_ident() == ui_thread
                original_refresh()

            with patch.object(gpu, "has_nvidia_gpu", return_value=True), \
                    patch.object(gpu, "is_installed", return_value=False), \
                    patch.object(gpu, "download_gpu_pack", side_effect=fake_download), \
                    patch.object(window, "_refresh_models", side_effect=recording_refresh):
                window._download_gpu_pack()
                deadline = time.monotonic() + 5
                while getattr(window, "_gpu_job", None) is not None and time.monotonic() < deadline:
                    QApplication.processEvents()
                    time.sleep(0.01)
            self.assertIsNone(window._gpu_job)
            self.assertEqual(window._models_message, "ok")
            self.assertTrue(seen.get("refresh_on_ui_thread"))
            window.close()


class TestModelCardsNoDuplicates(unittest.TestCase):
    def test_refresh_models_twice_renders_exactly_four_cards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _make_window(tmp)
            window.show()
            QApplication.processEvents()

            window._refresh_models()
            QApplication.processEvents()
            first = window.findChildren(QFrame)
            cards_first = [c for c in first if c.objectName() == "ModelCard"]
            self.assertEqual(len(cards_first), len(MODEL_REGISTRY), "first refresh renders one card per model")

            window._refresh_models()
            QApplication.processEvents()
            cards_second = [c for c in window.findChildren(QFrame) if c.objectName() == "ModelCard"]
            self.assertEqual(len(cards_second), len(MODEL_REGISTRY), "second refresh must not duplicate cards")
            window.close()


class TestDeleteModel(unittest.TestCase):
    def test_delete_model_physically_removes_files(self) -> None:
        spec = MODEL_REGISTRY["canary_180m"]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "model"
            target.mkdir()
            for name in spec.required_files:
                (target / name).write_bytes(b"x" * 128)
            (target / "stale.tmp").write_bytes(b"partial")
            self.assertTrue(target.exists())

            ok, msg = delete_model(spec, model_dir=target)
            self.assertTrue(ok, msg)
            self.assertFalse(target.exists(), "model directory should be gone from disk")


class TestDownloadCancellation(unittest.TestCase):
    def test_download_model_cancellation_stops_cleanly(self) -> None:
        import httpx

        from cadence.core import downloader, models

        spec = MODEL_REGISTRY["whisper_small_en"]
        flag = {"cancel": False}
        body = b"x" * (downloader.BLOCK * 2 + 5)

        def handler(request: httpx.Request) -> httpx.Response:
            flag["cancel"] = True  # user presses Cancel as soon as the transfer starts
            start = int(request.headers["range"].split("=")[1].split("-")[0])
            end = min(len(body) - 1, int(request.headers["range"].split("-")[1] or len(body) - 1))
            return httpx.Response(
                206,
                content=body[start : end + 1],
                headers={"content-range": f"bytes {start}-{end}/{len(body)}"},
            )

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "m"
            client = downloader.make_client(httpx.MockTransport(handler))
            ok, msg = models.download_model(
                spec, cancel=lambda: flag["cancel"], dest_dir=target, client=client
            )
            self.assertFalse(ok)
            self.assertIn("cancel", msg.lower())
            # unfinished temp files must be cleaned up and nothing counts as installed
            self.assertEqual(list(target.glob("*.part*")) + list(target.glob("*.tmp")), [])
            self.assertFalse(models._files_complete(target, spec.required_files))


class TestPillVisibility(unittest.TestCase):
    def test_set_state_recording_makes_pill_visible_and_opaque(self) -> None:
        pill = FloatingPill()
        pill.set_state("recording", "Hold · Listening", "Esc to cancel")
        QTest.qWait(320)  # let the 140ms fade-in finish (+ safety net)
        self.assertTrue(pill.isVisible(), "pill must be visible after set_state('recording')")
        self.assertGreater(pill.windowOpacity(), 0.9, "pill must end fully opaque")

        # Alias used by the queued bridge connection
        pill.set_pill_state("done", "Pasted", "3 words")
        QTest.qWait(60)
        self.assertTrue(pill.isVisible())
        pill.hide()


class TestLogoAssets(unittest.TestCase):
    def test_icon_assets_exist_and_load(self) -> None:
        self.assertTrue(CADENCE_ICON_PNG.is_file(), "cadence_icon.png missing")
        self.assertTrue(CADENCE_ICON_ICO.is_file(), "cadence.ico missing")

        pixmap = QPixmap(str(CADENCE_ICON_PNG))
        self.assertFalse(pixmap.isNull(), "cadence_icon.png failed to load")
        self.assertEqual(pixmap.width(), 512)
        self.assertEqual(pixmap.height(), 512)

        icon = QIcon(str(CADENCE_ICON_ICO))
        self.assertFalse(icon.isNull(), "cadence.ico failed to load")


class TestStartDictationButton(unittest.TestCase):
    def test_start_button_has_single_text_and_icon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = _make_window(tmp)
            btn = window._start_btn
            self.assertIsInstance(btn, QPushButton)
            self.assertEqual(btn.text(), "Start Dictation")
            self.assertFalse(btn.icon().isNull(), "Start Dictation must have an icon")
            self.assertEqual(btn.iconSize().width(), 15)
            # No nested duplicate text label living inside the button
            inner_labels = [w for w in btn.findChildren(QLabel) if w.text().strip()]
            self.assertEqual(inner_labels, [], "no duplicate text label inside the button")
            window.close()


class TestLogoTransparency(unittest.TestCase):
    def test_icon_corners_transparent_and_character_opaque(self) -> None:
        from PIL import Image

        icon = Image.open(str(CADENCE_ICON_PNG)).convert("RGBA")
        w, h = icon.size
        for xy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            self.assertEqual(icon.getpixel(xy)[3], 0, f"corner {xy} is not transparent")
        # Interior pearl-cream character stays fully opaque
        self.assertEqual(icon.getpixel((w // 2, h // 2))[3], 255)

        ico = Image.open(str(CADENCE_ICON_ICO))
        sizes = sorted({s[0] for s in ico.info.get("sizes", [ico.size])})
        self.assertEqual(sizes, [16, 24, 32, 48, 64, 128, 256])
        self.assertFalse(QIcon(str(CADENCE_ICON_ICO)).isNull())


class TestDynamicHardwareLabels(unittest.TestCase):
    def test_no_hardcoded_gpu_name_and_dynamic_status(self) -> None:
        from cadence.core import hardware
        from cadence.ui import main_window as mw

        source = Path(mw.__file__).read_text(encoding="utf-8")
        self.assertNotIn("RTX 4060", source)
        self.assertNotIn("CUDA Ready", source)

        with tempfile.TemporaryDirectory() as tmp:
            window = _make_window(tmp)
            from cadence.core.models import default_model

            with patch.object(mw, "downloaded_models", return_value=[default_model()]), patch.object(
                hardware, "gpu_ready", return_value=True
            ):
                window.update_engine_status()
                self.assertEqual(window._gpu_label.text(), "Local · GPU Ready")
                self.assertIn("Ready", window._engine_status.text())
                self.assertNotIn("RTX", window._engine_status.text())
            with patch.object(hardware, "gpu_ready", return_value=False):
                window.update_engine_status()
                self.assertEqual(window._gpu_label.text(), "Local · CPU Ready")
            window.close()


class TestStartupCommand(unittest.TestCase):
    def test_frozen_registers_exe_dev_registers_pythonw(self) -> None:
        from cadence.core import startup_registry as sr

        with patch.object(sys, "frozen", True, create=True), patch.object(
            sys, "executable", r"C:\Program Files\Cadence\Cadence.exe"
        ):
            self.assertEqual(
                sr.build_run_command(), '"C:\\Program Files\\Cadence\\Cadence.exe"'
            )
        with patch.object(sys, "frozen", False, create=True), patch.object(
            sys, "executable", r"C:\dev\.venv\Scripts\python.exe"
        ):
            cmd = sr.build_run_command()
            self.assertIn("pythonw.exe", cmd)
            self.assertIn("-m cadence", cmd)


class _Bridge(QObject):
    pill_state = Signal(str, str, str)


class TestControllerPillTransitions(unittest.TestCase):
    def _controller(self, tmp: str, bridge: _Bridge):
        from types import SimpleNamespace

        from cadence.core.controller import CadenceController

        db = Database(Path(tmp) / "test.db")
        with (
            patch(
                "cadence.core.controller.inspect_focused_window",
                return_value=SimpleNamespace(app_name="TestApp"),
            ),
            patch("cadence.core.controller.AudioRecorder") as recorder_cls,
            patch("cadence.core.controller.GlobalHotkeyManager"),
            patch("cadence.core.controller.play_start_listening"),
            patch("cadence.core.controller.play_cancel_error"),
        ):
            recorder = recorder_cls.return_value
            recorder.is_recording = False
            recorder.start.side_effect = lambda: setattr(recorder, "is_recording", True)
            recorder.stop_and_save.return_value = None
            controller = CadenceController(
                db,
                on_pill_state=bridge.pill_state.emit,
                on_audio_levels=lambda levels: None,
                on_history_changed=lambda: None,
                on_dictionary_changed=lambda: None,
                on_open_window=lambda: None,
            )
        return controller, recorder

    def test_toggle_and_hold_each_show_opaque_pill(self) -> None:
        pill = FloatingPill()
        bridge = _Bridge()
        bridge.pill_state.connect(pill.set_pill_state, Qt.ConnectionType.QueuedConnection)
        with tempfile.TemporaryDirectory() as tmp:
            controller, recorder = self._controller(tmp, bridge)
            for trigger in (controller.toggle_recording, controller.start_hold_recording):
                recorder.is_recording = False
                # Machine-independent: pretend a speech model is installed.
                with patch("cadence.core.controller.downloaded_models", return_value=[object()]):
                    trigger()
                QApplication.processEvents()
                QTest.qWait(320)
                self.assertTrue(pill.isVisible(), "pill must be visible after trigger")
                self.assertAlmostEqual(pill.windowOpacity(), 1.0, delta=0.01)
                self.assertEqual(pill._state, "recording")
                self.assertTrue(pill._anim_timer.isActive(), "waveform bars should be animating")
        pill.hide()

    def test_all_state_transitions_are_logged(self) -> None:
        pill = FloatingPill()
        with self.assertLogs("cadence.pill", level="INFO") as captured:
            for state, title in (
                ("recording", "Listening"),
                ("processing", "Transcribing"),
                ("done", "Pasted"),
                ("hidden", ""),
            ):
                pill.set_state(state, title)
                QApplication.processEvents()
        joined = "\n".join(captured.output)
        for state in ("recording", "processing", "done", "hidden"):
            self.assertIn(f"'{state}'", joined)
        pill.hide()


if __name__ == "__main__":
    unittest.main()
