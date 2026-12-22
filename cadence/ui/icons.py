"""Lucide-style SVG icon system for Cadence — crisp SVG paths rendered via QSvgRenderer into high-DPI QPixmap/QIcon."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QWidget

from cadence.config import THEME, ThemeMode


class IconName(Enum):
    # Navigation (24×24)
    HOME = "home"
    MEETINGS = "meetings"
    DICTIONARY = "dictionary"
    SHORTCUTS = "shortcuts"
    SETTINGS = "settings"
    ACCOUNT = "account"
    MODELS = "models"

    # Row hover actions (20×20)
    PLAY = "play"
    STOP = "stop"
    COPY = "copy"
    COPY_CHECK = "copy_check"
    MORE = "more"
    SEARCH = "search"
    IMPORT = "import"
    PLUS = "plus"
    TRASH = "trash"
    DOWNLOAD = "download"
    EDIT = "edit"
    PIN = "pin"
    CHECK_CIRCLE = "check_circle"
    CLOUD = "cloud"

    # Pill controls (18×18)
    CLOSE = "close"
    CHECK = "check"

    # Brand
    BRAND_LOGO = "brand_logo"  # 5-bar acoustic emblem


# ----------------------------------------------------------------------
# Lucide-style SVG paths (24×24 viewBox, stroke-width=1.6, stroke-linecap=round, stroke-linejoin=round)
# ----------------------------------------------------------------------


_SVG_PATHS = {
    IconName.HOME: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/>'
        '</svg>'
    ),
    IconName.MEETINGS: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>'
        '</svg>'
    ),
    IconName.DICTIONARY: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>'
        '</svg>'
    ),
    IconName.SHORTCUTS: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M6 8h.01M10 8h.01M14 8h.01M18 8h.01M8 12h8M8 16h8"/>'
        '</svg>'
    ),
    IconName.SETTINGS: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/>'
        '</svg>'
    ),
    IconName.ACCOUNT: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>'
        '</svg>'
    ),
    IconName.MODELS: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22c5.523 0 10-4.477 10-10S17.523 2 12 2 2 6.477 2 12s4.477 10 10 10z"/><path d="M12 6v6l4 2"/>'
        '</svg>'
    ),
    IconName.PLAY: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="5 3 19 12 5 21 5 3"/>'
        '</svg>'
    ),
    IconName.STOP: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="6" y="6" width="12" height="12" rx="2"/>'
        '</svg>'
    ),
    IconName.COPY: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'
        '</svg>'
    ),
    IconName.COPY_CHECK: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/><polyline points="20 6 9 17 4 12"/>'
        '</svg>'
    ),
    IconName.MORE: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/>'
        '</svg>'
    ),
    IconName.SEARCH: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>'
        '</svg>'
    ),
    IconName.IMPORT: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>'
        '</svg>'
    ),
    IconName.PLUS: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>'
        '</svg>'
    ),
    IconName.TRASH: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><line x1="10" y1="11" x2="10" y2="17"/><line x1="14" y1="11" x2="14" y2="17"/>'
        '</svg>'
    ),
    IconName.PIN: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 17v5"/><path d="M9 3h6l-1 6 3 3H7l3-3-1-6Z"/>'
        '</svg>'
    ),
    IconName.EDIT: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/><path d="m15 5 4 4"/>'
        '</svg>'
    ),
    IconName.DOWNLOAD: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>'
        '</svg>'
    ),
    IconName.CHECK_CIRCLE: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>'
        '</svg>'
    ),
    IconName.CLOUD: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M18 10h-1.26A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z"/>'
        '</svg>'
    ),
    IconName.CLOSE: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>'
        '</svg>'
    ),
    IconName.CHECK: (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="20 6 9 17 4 12"/>'
        '</svg>'
    ),
}


# ----------------------------------------------------------------------
# Brand logo SVG (5-bar acoustic emblem in warm gold)
# ----------------------------------------------------------------------


# 5-bar acoustic wave icon: heights short, medium, tall, medium, short
# Warm gold color: #B98A3C
_BRAND_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none">'
    '<rect x="8" y="22" width="4" height="12" rx="2" fill="#B98A3C"/>'
    '<rect x="16" y="16" width="4" height="18" rx="2" fill="#B98A3C"/>'
    '<rect x="24" y="10" width="4" height="24" rx="2" fill="#B98A3C"/>'
    '<rect x="32" y="16" width="4" height="18" rx="2" fill="#B98A3C"/>'
    '<rect x="40" y="22" width="4" height="12" rx="2" fill="#B98A3C"/>'
    '</svg>'
)


# ----------------------------------------------------------------------
# SVG rendering utilities
# ----------------------------------------------------------------------


# Fixed 48x48 render size with 4px margin for all icons
_RENDER_SIZE = 48
_RENDER_MARGIN = 4
_RENDER_AREA = 40  # 48 - 2*4 = 40


def _render_svg_to_pixmap(svg_content: str, color: Optional[str] = None) -> QPixmap:
    """Render SVG content to a 48x48 transparent QPixmap with 4px margin."""
    # Replace currentColor with actual color if provided
    if color:
        svg_content = svg_content.replace('stroke="currentColor"', f'stroke="{color}"')
        svg_content = svg_content.replace('fill="currentColor"', f'fill="{color}"')

    renderer = QSvgRenderer(svg_content.encode("utf-8"))
    # Allocate 48x48 transparent pixmap
    pixmap = QPixmap(_RENDER_SIZE, _RENDER_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    # Render into centered 40x40 area (4px margin on all sides)
    renderer.render(painter, QRectF(_RENDER_MARGIN, _RENDER_MARGIN, _RENDER_AREA, _RENDER_AREA))
    painter.end()

    return pixmap


# Cache rendered pixmaps keyed by (icon_name, color) so re-tinting on theme
# switches is fast and every icon is rendered exactly once per color.
_PIXMAP_CACHE: dict[tuple[IconName, str | None], QPixmap] = {}


def _get_icon_pixmap(icon_name: IconName, size: int = 48, color: Optional[str] = None) -> QPixmap:
    """Get a 48x48 pixmap for the given icon name (cached). Size parameter kept for backwards compatibility."""
    key = (icon_name, color)
    cached = _PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached
    if icon_name == IconName.BRAND_LOGO:
        svg = _BRAND_LOGO_SVG
    else:
        svg = _SVG_PATHS.get(icon_name, _SVG_PATHS[IconName.HOME])
    pixmap = _render_svg_to_pixmap(svg, color)
    _PIXMAP_CACHE[key] = pixmap
    return pixmap


# Pixel-exact renders for sidebar / toolbar icons: (name, px size, colour, stroke px, dpr) -> pixmap
_CRISP_CACHE: dict[tuple, QPixmap] = {}


def crisp_ink() -> str:
    """Full-contrast icon ink: near-black on Warm Cream, near-white on Warm Espresso."""
    return "#FAF8F5" if THEME.mode == ThemeMode.WARM_ESPRESSO else "#1C1917"


def render_crisp_icon(icon_name: IconName, size: int, color: str, stroke_px: float, dpr: float = 1.0) -> QPixmap:
    """Render an icon at exactly ``size`` px with a ``stroke_px`` wide line (device-pixel sharp).

    The 24-unit SVG viewBox is scaled to the widget size and the stroke width is converted
    so the on-screen line is the requested thickness (e.g. 1.7 px), with no extra margin
    and no later down-scaling that would blur it.
    """
    key = (icon_name, size, color, round(stroke_px, 2), round(dpr, 2))
    cached = _CRISP_CACHE.get(key)
    if cached is not None:
        return cached
    svg = _SVG_PATHS.get(icon_name, _SVG_PATHS[IconName.HOME])
    units = stroke_px * 24.0 / size
    svg = svg.replace('stroke="currentColor"', f'stroke="{color}"').replace(
        'stroke-width="1.6"', f'stroke-width="{units:.3f}"'
    )
    px = max(1, int(round(size * dpr)))
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    QSvgRenderer(svg.encode("utf-8")).render(painter, QRectF(0, 0, px, px))
    painter.end()
    pixmap.setDevicePixelRatio(dpr)
    _CRISP_CACHE[key] = pixmap
    return pixmap


def clear_icon_cache() -> None:
    """Drop all rendered pixmaps (call before re-tinting everything after a theme switch)."""
    _PIXMAP_CACHE.clear()
    _CRISP_CACHE.clear()


def theme_icon_ink(*, active: bool = False) -> str:
    """Icon stroke colour for the active theme — light ink on dark, never black.

    Dark mode uses the exact ``#F4F4F5`` token so sidebar, header and row-action
    icons stay crisp against ``#111113`` / ``#1E1E22`` surfaces.
    """
    if THEME.mode == ThemeMode.WARM_ESPRESSO:
        return "#F4F4F5"
    return THEME.text_primary if active else THEME.text_secondary


# ----------------------------------------------------------------------
# Icon widgets
# ----------------------------------------------------------------------


class IconWidget(QWidget):
    """Self-contained icon widget that renders SVG at 48x48 and scales down smoothly."""

    def __init__(
        self,
        icon_name: IconName,
        size: int = 24,
        color_getter: Optional[Callable[[], str]] = None,
        parent: Optional[QWidget] = None,
        stroke_px: Optional[float] = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._size = size
        self._color_getter = color_getter
        self._stroke_px = stroke_px  # set => pixel-exact crisp render at this line width
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def current_color(self) -> Optional[str]:
        return self._color_getter() if self._color_getter else None

    def refresh_theme(self) -> None:
        """Always re-render under the current theme ink (no stale dark pixmaps)."""
        color = self.current_color()
        # Drop every colour variant for this glyph so a theme switch cannot leave
        # a cached black/secondary pixmap painted over a dark surface.
        for cached_key in [k for k in _PIXMAP_CACHE if k[0] == self._icon_name]:
            _PIXMAP_CACHE.pop(cached_key, None)
        for cached_key in [k for k in _CRISP_CACHE if k[0] == self._icon_name]:
            _CRISP_CACHE.pop(cached_key, None)
        self._cached_pixmap = _get_icon_pixmap(self._icon_name, 48, color)
        self.update()

    def paintEvent(self, event) -> None:
        del event
        color = self.current_color()
        if self._stroke_px is not None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            pm = render_crisp_icon(self._icon_name, self._size, color or crisp_ink(), self._stroke_px, self.devicePixelRatioF())
            painter.drawPixmap(0, 0, pm)
            painter.end()
            return
        key = (self._icon_name, color)
        cached = _PIXMAP_CACHE.get(key)
        if cached is None:
            cached = _get_icon_pixmap(self._icon_name, 48, color)
        self._cached_pixmap = cached
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        # Scale the 48x48 pixmap down to widget size with smooth transformation
        target_rect = QRect(0, 0, self.width(), self.height())
        painter.drawPixmap(target_rect, self._cached_pixmap)
        painter.end()


def refresh_icon_widgets(root) -> None:
    """Walk every descendant of `root` and re-tint all IconWidgets for the active theme."""
    for widget in root.findChildren(IconWidget):
        widget.refresh_theme()


def create_icon_widget(
    icon_name: IconName,
    size: int = 24,
    color_getter: Optional[Callable[[], str]] = None,
    stroke_px: Optional[float] = None,
) -> IconWidget:
    """Factory for creating icon widgets."""
    return IconWidget(icon_name, size, color_getter, stroke_px=stroke_px)


# Convenience functions for specific sizes
def nav_icon(name: IconName, color_getter: Optional[Callable[[], str]] = None) -> IconWidget:
    """Sidebar icon: crisp 18x18 glyph, 1.7px stroke, full-contrast ink (#1C1917 / #FAF8F5)."""
    return IconWidget(name, 18, color_getter or crisp_ink, stroke_px=1.7)


def action_icon(name: IconName, color_getter: Optional[Callable[[], str]] = None) -> IconWidget:
    return IconWidget(name, 20, color_getter)


def pill_icon(name: IconName, color_getter: Optional[Callable[[], str]] = None) -> IconWidget:
    return IconWidget(name, 18, color_getter)


def brand_logo(size: int = 28, color_getter: Optional[Callable[[], str]] = None) -> IconWidget:
    return IconWidget(IconName.BRAND_LOGO, size, color_getter or (lambda: THEME.warning))


# ----------------------------------------------------------------------
# Approved Cadence mascot assets (transparent PNG + multi-res .ico)
# ----------------------------------------------------------------------

_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
CADENCE_ICON_PNG = _ASSETS_DIR / "cadence_icon.png"
CADENCE_ICON_ICO = _ASSETS_DIR / "cadence.ico"


def cadence_app_icon() -> QIcon:
    """Return the best available window/taskbar/tray icon.

    Prefers the multi-resolution ``cadence.ico`` then the 512px transparent PNG,
    and finally falls back to the vector 5-bar emblem so the app never ships
    without an icon.
    """
    if CADENCE_ICON_ICO.is_file():
        icon = QIcon(str(CADENCE_ICON_ICO))
        if not icon.isNull():
            return icon
    if CADENCE_ICON_PNG.is_file():
        icon = QIcon(str(CADENCE_ICON_PNG))
        if not icon.isNull():
            return icon
    # Vector fallback
    return QIcon(_get_icon_pixmap(IconName.BRAND_LOGO, 64, THEME.warning))


def cadence_logo_pixmap(size: int = 32) -> QPixmap:
    """Load the mascot logo and smooth-scale it to ``size`` px (crisp on HiDPI).

    Falls back to the vector emblem if the PNG asset is missing.
    """
    if CADENCE_ICON_PNG.is_file():
        src = QPixmap(str(CADENCE_ICON_PNG))
        if not src.isNull():
            return src.scaled(
                size,
                size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
    return _get_icon_pixmap(IconName.BRAND_LOGO, size, THEME.warning).scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )