"""Unit tests for Cadence icon rendering - 4-quadrant non-clipped pixel check."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# Ensure Qt uses the offscreen platform so no display is needed
if "QT_QPA_PLATFORM" not in sys.modules:
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

# Create the application once for all Qt-dependent tests
_app = QApplication.instance() or QApplication([])

from cadence.ui.icons import (
    IconName,
    _get_icon_pixmap,
    _render_svg_to_pixmap,
    clear_icon_cache,
)


class TestIconRendering(unittest.TestCase):
    """Test that SVG icons render without clipping in all 4 quadrants."""

    def _check_quadrants(self, pixmap, icon_name):
        """Assert non-transparent pixels exist in all 4 quadrants of the 48x48 pixmap."""
        # Convert to QImage for pixel inspection
        image = pixmap.toImage()
        
        width = image.width()
        height = image.height()
        self.assertEqual(width, 48)
        self.assertEqual(height, 48)
        
        mid_x = width // 2
        mid_y = height // 2
        
        # Check all 4 quadrants have non-transparent pixels
        quadrants = [
            ("top-left", 0, 0, mid_x, mid_y),
            ("top-right", mid_x, 0, width, mid_y),
            ("bottom-left", 0, mid_y, mid_x, height),
            ("bottom-right", mid_x, mid_y, width, height),
        ]
        
        for quad_name, x1, y1, x2, y2 in quadrants:
            has_non_transparent = False
            for x in range(x1, x2):
                for y in range(y1, y2):
                    color = image.pixelColor(x, y)
                    if color.alpha() > 0:
                        has_non_transparent = True
                        break
                if has_non_transparent:
                    break
            
            self.assertTrue(
                has_non_transparent,
                "Icon %r has no visible pixels in %s quadrant" % (icon_name, quad_name)
            )

    def test_home_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.HOME)
        self._check_quadrants(pixmap, "home")

    def test_dictionary_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.DICTIONARY)
        self._check_quadrants(pixmap, "dictionary")

    def test_models_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.MODELS)
        self._check_quadrants(pixmap, "models")

    def test_shortcuts_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.SHORTCUTS)
        self._check_quadrants(pixmap, "shortcuts")

    def test_settings_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.SETTINGS)
        self._check_quadrants(pixmap, "settings")

    def test_brand_logo_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.BRAND_LOGO)
        self._check_quadrants(pixmap, "brand_logo")

    def test_play_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.PLAY)
        self._check_quadrants(pixmap, "play")

    def test_copy_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.COPY)
        self._check_quadrants(pixmap, "copy")

    def test_more_icon_quadrants(self):
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.MORE)
        self._check_quadrants(pixmap, "more")

    def test_render_size_is_48x48(self):
        """Verify all icons render to exactly 48x48."""
        for icon_name in [
            IconName.HOME, IconName.DICTIONARY, IconName.MODELS,
            IconName.SHORTCUTS, IconName.SETTINGS, IconName.BRAND_LOGO,
            IconName.PLAY, IconName.COPY, IconName.MORE
        ]:
            clear_icon_cache()
            pixmap = _get_icon_pixmap(icon_name)
            self.assertEqual(pixmap.width(), 48, "%s width not 48" % icon_name.value)
            self.assertEqual(pixmap.height(), 48, "%s height not 48" % icon_name.value)

    def test_brand_logo_has_gold_bars(self):
        """Verify brand logo renders with warm gold (#B98A3C) bars."""
        clear_icon_cache()
        pixmap = _get_icon_pixmap(IconName.BRAND_LOGO)
        image = pixmap.toImage()
        
        # Check for warm gold pixels (#B98A3C = RGB 185, 138, 60)
        gold_found = False
        for x in range(48):
            for y in range(48):
                color = image.pixelColor(x, y)
                if color.alpha() > 0:
                    # Check if it is close to warm gold
                    if (160 <= color.red() <= 210 and 
                        110 <= color.green() <= 160 and 
                        40 <= color.blue() <= 80):
                        gold_found = True
                        break
            if gold_found:
                break
        
        self.assertTrue(gold_found, "Brand logo missing warm gold (#B98A3C) bars")


if __name__ == "__main__":
    unittest.main()
