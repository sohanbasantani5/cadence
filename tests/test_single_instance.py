"""Single-instance guard regression tests."""

from __future__ import annotations

import os
import sys
import unittest
import uuid

if "QT_QPA_PLATFORM" not in sys.modules:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

_app = QApplication.instance() or QApplication([])

from cadence.__main__ import SingleInstanceGuard


class TestSingleInstanceGuard(unittest.TestCase):
    def test_second_instance_sends_show_without_starting_duplicate_server(self) -> None:
        name = f"cadence_single_instance_test_{uuid.uuid4().hex[:8]}"
        shown: list[bool] = []

        primary = SingleInstanceGuard(
            lambda: shown.append(True), server_name=name, use_mutex=False
        )
        self.assertTrue(primary.try_acquire(), "primary instance must claim the server")
        self.assertIsNotNone(primary._server)

        secondary = SingleInstanceGuard(server_name=name, use_mutex=False)
        self.assertFalse(secondary.try_acquire(), "secondary launch must not listen")
        self.assertIsNone(secondary._server, "duplicate server must not be created")

        self.assertTrue(secondary.notify_primary(), "SHOW must reach the primary")
        QTest.qWait(150)
        QApplication.processEvents()
        self.assertEqual(shown, [True], "primary SHOW callback should fire exactly once")

        primary._server.close()

    def test_stale_server_is_removed_before_listening(self) -> None:
        name = f"cadence_single_instance_test_{uuid.uuid4().hex[:8]}"
        guard = SingleInstanceGuard(server_name=name, use_mutex=False)

        # First instance leaves a server object behind without an explicit close.
        first = SingleInstanceGuard(server_name=name, use_mutex=False)
        self.assertTrue(first.try_acquire())
        first._server.close()  # simulate a dead listener left by a crash

        self.assertTrue(guard.try_acquire(), "stale socket should be cleaned up")
        self.assertIsNotNone(guard._server)
        guard._server.close()


if __name__ == "__main__":
    unittest.main()
