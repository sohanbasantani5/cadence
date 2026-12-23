"""Architectural QSS stylesheet for Cadence — Warm Cream (default light) & Warm Espresso (optional dark) themes."""

from __future__ import annotations

import sys
from dataclasses import replace

from cadence.config import THEME, ThemeMode, ui_font_family


def tooltip_colors(theme_mode: ThemeMode) -> tuple[str, str]:
    """(background, text): inverted against the theme so tooltips always have strong contrast."""
    if theme_mode == ThemeMode.WARM_ESPRESSO:
        return "#FAF8F5", "#1C1917"
    return "#1C1917", "#FAF8F5"


def meeting_viewer_colors(theme_mode: ThemeMode | None = None) -> tuple[str, str, str]:
    """(background, text, border) for the Meetings overview and transcript viewers."""
    mode = THEME._mode if theme_mode is None else theme_mode
    if mode == ThemeMode.WARM_ESPRESSO:
        return "#231F1C", "#F5F0E8", "#3A332E"
    return "#FFFFFF", "#1C1917", "#E5DFD5"


def style_meeting_viewer(widget, theme_mode: ThemeMode | None = None) -> None:
    """Force viewer colors onto the widget and its viewport. Qt ignores QSS text color here."""
    from PySide6.QtGui import QColor, QPalette

    bg, fg, border = meeting_viewer_colors(theme_mode)
    family = ui_font_family()
    widget.setStyleSheet(
        f"background-color: {bg}; color: {fg}; border: 1px solid {border};"
        f"border-radius: 10px; padding: 16px; font-family: \"{family}\"; font-size: 10.5pt;"
        f"selection-background-color: #C4A882; selection-color: {fg};"
    )
    palette = widget.palette()
    for role in (QPalette.ColorRole.Base, QPalette.ColorRole.Window):
        palette.setColor(role, QColor(bg))
    palette.setColor(QPalette.ColorRole.Text, QColor(fg))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(fg))
    widget.setPalette(palette)
    viewport = widget.viewport()
    viewport.setAutoFillBackground(True)
    viewport.setPalette(palette)


def apply_tooltip_palette(theme_mode: ThemeMode) -> None:
    """Set the application ToolTip palette too, so a tooltip is readable even if QSS is skipped."""
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QToolTip

    bg, fg = tooltip_colors(theme_mode)
    palette = QToolTip.palette()
    for role, color in ((QPalette.ColorRole.ToolTipBase, bg), (QPalette.ColorRole.ToolTipText, fg),
                        (QPalette.ColorRole.Window, bg), (QPalette.ColorRole.WindowText, fg)):
        palette.setColor(role, QColor(color))
    QToolTip.setPalette(palette)


BRAND_INDIGO = "#6366F1"  # the Cadence brand colour (pill waveform, logo, active states)


def refined_layer(theme_mode: ThemeMode) -> str:
    """The "Refined" look: brand-indigo accents, a softer sidebar, pill-shaped navigation, roomier cards
    and clearer dictionary rows. Appended AFTER the base stylesheet, so Qt's later-rule-wins ordering
    applies it; leaving it out gives back the Classic look exactly (Settings -> Appearance -> Design)."""
    dark = theme_mode == ThemeMode.WARM_ESPRESSO
    t = THEME.espresso if dark else THEME.warm_cream
    indigo = BRAND_INDIGO
    indigo_soft = "rgba(99, 102, 241, 0.16)" if dark else "rgba(99, 102, 241, 0.10)"
    indigo_text = "#A5A7FF" if dark else "#4F46E5"
    return f"""
    /* ---- Refined design layer ---- */
    QWidget#SidebarRail {{
        background-color: {t.rail};
        border-right: 1px solid {t.border};
    }}

    QPushButton#NavButton {{
        border-radius: 12px;
        padding: 11px 14px;
        font-size: 13.5px;
    }}

    /* Sidebar stays black/grey in every state. The selected page is shown by a neutral background
       and bold text only (no indigo), as requested. */
    QPushButton#NavButton:hover {{
        background-color: {t.surface_hover};
        color: {t.text_primary};
    }}

    QPushButton#NavButton:pressed {{
        background-color: {t.surface_active};
        color: {t.text_primary};
    }}

    QPushButton#NavButton:hover QLabel#NavLabel, QPushButton#NavButton:pressed QLabel#NavLabel {{
        color: {t.text_primary};
    }}

    QPushButton#NavButton[active="true"] {{
        background-color: {t.surface_active};
        border: 1px solid {t.border};
        color: {t.text_primary};
        font-weight: 600;
    }}

    QPushButton#NavButton[active="true"] QLabel#NavLabel {{
        color: {t.text_primary};
        font-weight: 600;
    }}

    QPushButton#PrimaryButton {{
        background-color: {indigo};
        color: #FFFFFF;
        border-radius: 11px;
    }}

    QPushButton#PrimaryButton:hover {{
        background-color: #5558E6;
    }}

    QPushButton#PrimaryButton:pressed {{
        background-color: #4F46E5;
    }}

    QPushButton#SecondaryButton {{
        border-radius: 11px;
    }}

    QFrame#FeedCard, QFrame#Card, QFrame#StatCard, QFrame#EngineCard {{
        border-radius: 14px;
    }}

    QFrame#FeedRow:hover {{
        background-color: {t.surface_hover};
    }}

    QFrame#RowCard, QFrame#DictionaryRow {{
        border-radius: 0px;
        border-bottom: 1px solid {t.border};
    }}

    QFrame#RowCard:hover, QFrame#DictionaryRow:hover {{
        background-color: {t.surface_hover};
    }}

    QPushButton#ThemeBtn {{
        border-radius: 9px;
        padding: 8px 16px;
    }}

    QPushButton#ThemeBtn[active="true"] {{
        background-color: {indigo};
        color: #FFFFFF;
        border: 1px solid {indigo};
        font-weight: 600;
    }}

    QLabel#DictTag[category="auto"] {{
        color: {indigo_text};
        background-color: {indigo_soft};
        border-radius: 8px;
        padding: 3px 10px;
    }}

    QLabel#DictTag[category="custom"] {{
        border-radius: 8px;
        padding: 3px 10px;
    }}

    QLabel#DictSparkle {{
        color: {indigo_text};
    }}

    QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
        border: 1px solid {indigo};
    }}

    QLineEdit#HomeSearch:focus, QLineEdit#DictionarySearch:focus, QLineEdit#DictionaryAddInput:focus,
    QLineEdit#DictEditInput:focus {{
        border: 1px solid {indigo};
    }}

    QDialog#DictEditDialog {{
        border-radius: 16px;
    }}

    QPushButton#DictActionBtn:hover {{
        border: 1px solid {indigo};
        color: {indigo_text};
    }}
    """


def build_stylesheet(theme_mode: ThemeMode = ThemeMode.WARM_CREAM, design: str = "classic") -> str:
    """Build QSS for the specified theme mode. ``design`` is "classic" (the original look) or "refined"."""
    sheet = _base_stylesheet(theme_mode)
    return sheet + refined_layer(theme_mode) if design == "refined" else sheet


def _base_stylesheet(theme_mode: ThemeMode) -> str:
    if theme_mode == ThemeMode.WARM_ESPRESSO:
        base = THEME.espresso
    else:
        base = THEME.warm_cream

    # Single global face for every heading, label, button, numeral and transcript.
    # JetBrains Mono stays reserved for timestamps/keycaps via font_mono.
    family = ui_font_family()
    if sys.platform.startswith("linux"):
        # Linux Mint / Ubuntu: no Segoe UI; Inter then the generic sans is the fallback.
        font_stack = f'"{family}", "Inter", "Sans Serif", sans-serif'
    else:
        font_stack = f'"{family}", "Plus Jakarta Sans", "Inter", "Segoe UI", sans-serif'
    t = replace(base, font_ui=font_stack, font_display=font_stack, font_body=font_stack)

    # Scrollbar thumb colours (track itself is fully transparent — see sub-control rules below).
    if theme_mode == ThemeMode.WARM_ESPRESSO:
        scroll_handle, scroll_hover = "#5A524B", "#7A7067"
    else:
        scroll_handle, scroll_hover = "#C2B9AE", "#8F8579"

    tip_bg, tip_fg = tooltip_colors(theme_mode)

    return f"""
    * {{
        font-family: {t.font_ui};
        color: {t.text_primary};
        outline: none;
    }}

    QMainWindow, QWidget#RootCanvas {{
        background-color: {t.canvas};
    }}

    QWidget#SidebarRail {{
        background-color: {t.rail};
        border-right: 1px solid {t.border};
    }}

    QLabel#BrandTitle {{
        font-family: {t.font_display};
        font-size: 22px;
        font-weight: 700;
        letter-spacing: 0px;
        color: {t.text_primary};
    }}

    QLabel#BrandSubtitle {{
        font-size: 11px;
        color: {t.text_muted};
        letter-spacing: 0px;
    }}

    QLabel#LocalBadge {{
        font-family: {t.font_display};
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.8px;
        color: {t.warning};
        background-color: {t.warning_subtle};
        border-radius: 4px;
        padding: 2px 6px;
    }}

    QFrame#GpuPill {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 12px;
    }}

    QLabel#GpuLabel {{
        font-family: {t.font_display};
        font-size: 11px;
        font-weight: 600;
        color: {t.text_secondary};
        background: transparent;
    }}

    QFrame#GpuDot {{
        background-color: {t.text_muted};
        border-radius: 4px;
    }}

    QFrame#GpuDot[gpu="true"] {{
        background-color: {t.success};
    }}

    QLabel#NavLabel {{
        font-family: {t.font_display};
        font-size: 13px;
        font-weight: 500;
        letter-spacing: 0px;
        color: {t.text_secondary};
        background: transparent;
    }}

    QPushButton#NavButton:hover QLabel#NavLabel {{
        color: {t.text_primary};
        font-weight: 500;
    }}

    QPushButton#NavButton[active="true"] QLabel#NavLabel {{
        color: {t.text_primary};
        font-weight: 600;
    }}

    QLabel#PageTitle {{
        font-family: {t.font_display};
        font-size: 28px;
        font-weight: 700;
        letter-spacing: 0px;
        color: {t.text_primary};
    }}

    QLabel#PageSubtitle {{
        font-size: 13px;
        color: {t.text_secondary};
    }}

    QLabel#SectionLabel {{
        font-family: {t.font_display};
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0px;
        color: {t.text_muted};
    }}

    QLabel#StatNumber {{
        font-family: {t.font_display};
        font-size: 38px;
        font-weight: 700;
        letter-spacing: 0px;
        color: {t.text_primary};
    }}

    QLabel#StatLabel {{
        font-size: 12px;
        color: {t.text_secondary};
    }}

    QLabel#GreetingLabel {{
        font-family: {t.font_display};
        font-size: 30px;
        font-weight: 700;
        letter-spacing: 0px;
        color: {t.text_primary};
    }}

    QLabel#ActiveEngineLabel {{
        background-color: {t.accent_subtle};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 10px 12px;
        font-size: 13px;
        font-weight: 600;
        color: {t.text_primary};
    }}

    QLabel#EngineStatusLabel {{
        font-size: 13px;
        color: {t.success};
        font-weight: 500;
    }}

    QPushButton#NavButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 10px 12px;
        text-align: left;
        font-size: 13px;
        font-weight: 500;
        color: {t.text_secondary};
    }}

    QPushButton#NavButton:hover {{
        background-color: {t.surface_hover};
        color: {t.text_primary};
    }}

    QPushButton#NavButton:pressed {{
        background-color: {t.surface_active};
    }}

    QPushButton#NavButton[active="true"] {{
        background-color: {t.surface_active};
        border: 1px solid {t.border};
        color: {t.text_primary};
        font-weight: 600;
    }}

    QFrame#Card {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 16px;
    }}

    QFrame#Card:hover {{
        border: 1px solid {t.border_strong};
    }}

    QFrame#RowCard, QFrame#DictionaryRow {{
        background-color: transparent;
        border: none;
        border-radius: 10px;
    }}

    QFrame#RowCard:hover, QFrame#DictionaryRow:hover {{
        background-color: {t.surface_hover};
    }}

    QFrame#FeedCard {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 16px;
    }}

    QFrame#FeedRow {{
        background-color: transparent;
        border: none;
        border-radius: 0px;
    }}

    QFrame#FeedRow:hover {{
        background-color: {t.surface_hover};
    }}

    QFrame#StatCard {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 16px;
    }}

    QFrame#EngineCard {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 16px;
    }}

    QLineEdit#HomeSearch, QLineEdit#DictionarySearch, QLineEdit#DictionaryAddInput {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 8px 12px;
        font-family: {t.font_ui};
        font-size: 12.5px;
        color: {t.text_primary};
    }}

    QLineEdit#HomeSearch:focus, QLineEdit#DictionarySearch:focus, QLineEdit#DictionaryAddInput:focus {{
        border: 1px solid {t.accent};
    }}

    QPlainTextEdit#MeetingTranscript, QTextEdit#MeetingOverview {{
        background-color: {meeting_viewer_colors(theme_mode)[0]};
        color: {meeting_viewer_colors(theme_mode)[1]};
        border: 1px solid {meeting_viewer_colors(theme_mode)[2]};
        border-radius: 10px;
        padding: 16px;
        font-family: {t.font_ui};
        font-size: 10.5pt;
        selection-background-color: #C4A882;
        selection-color: {meeting_viewer_colors(theme_mode)[1]};
    }}

    QLineEdit, QComboBox, QSpinBox {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 13px;
        color: {t.text_primary};
        selection-background-color: {t.accent_subtle};
        selection-color: {t.text_primary};
    }}

    QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
        border: 1px solid {t.accent};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 40px;
        border: none;
        background: transparent;
    }}

    QComboBox::down-arrow {{
        image: none;
        width: 0px;
        height: 0px;
    }}

    /* Popup list: Cadence highlight only. No default Windows blue bar or outline. */
    QComboBox QAbstractItemView {{
        background-color: {t.surface};
        color: {t.text_primary};
        border: 1px solid {t.border_strong};
        border-radius: 10px;
        padding: 6px;
        outline: none;
        selection-background-color: {t.accent_subtle};
        selection-color: {t.text_primary};
    }}

    QComboBox QAbstractItemView::item {{
        min-height: 30px;
        padding: 6px 10px;
        border: none;
        border-radius: 6px;
        background: transparent;
    }}

    QComboBox QAbstractItemView::item:hover,
    QComboBox QAbstractItemView::item:selected {{
        background-color: {t.accent_subtle};
        color: {t.text_primary};
        border: none;
    }}

    QPushButton#PrimaryButton {{
        background-color: {t.accent};
        color: {t.accent_text};
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-size: 13px;
        font-weight: 600;
    }}

    QPushButton#PrimaryButton:hover {{
        background-color: {t.accent_hover};
    }}

    QPushButton#PrimaryButton:pressed {{
        background-color: {t.accent};
        padding-top: 11px;
        padding-bottom: 9px;
    }}

    QPushButton#SecondaryButton {{
        background-color: {t.surface};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 8px 16px;
        font-size: 12.5px;
        font-weight: 500;
    }}

    QPushButton#SecondaryButton:hover {{
        background-color: {t.surface_hover};
        border: 1px solid {t.border_strong};
    }}

    QPushButton#SecondaryButton:pressed {{
        background-color: {t.surface_active};
    }}

    QPushButton#GhostIconButton {{
        background-color: transparent;
        color: {t.text_secondary};
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 14px;
        font-weight: 600;
    }}

    QPushButton#GhostIconButton:hover {{
        background-color: {t.surface_active};
        border: 1px solid {t.border};
        color: {t.text_primary};
    }}

    QPushButton#KeycapButton {{
        background-color: {t.canvas};
        color: {t.text_primary};
        border: 1px solid {t.border_strong};
        border-radius: 8px;
        padding: 8px 16px;
        font-family: {t.font_mono};
        font-size: 12px;
        font-weight: 600;
        min-width: 112px;
    }}

    QPushButton#KeycapButton:hover, QLabel#KeycapButton:hover {{
        border: 1px solid {t.accent};
    }}

    QPushButton#KeycapButton:pressed {{
        background-color: {t.surface_active};
    }}

    QPushButton#KeycapButton[recording="true"] {{
        background-color: {t.accent_subtle};
        border: 1px solid {t.accent};
        color: {t.accent};
    }}

    QPushButton#SettingsNavButton {{
        background-color: transparent;
        border: none;
        border-radius: 10px;
        padding: 12px 16px;
        text-align: left;
        font-size: 13px;
        font-weight: 500;
        color: {t.text_secondary};
    }}

    QPushButton#SettingsNavButton:hover {{
        background-color: {t.surface_hover};
        color: {t.text_primary};
    }}

    QPushButton#SettingsNavButton[active="true"] {{
        background-color: {t.surface_active};
        color: {t.text_primary};
        font-weight: 600;
    }}

    QPushButton#FilterTab {{
        background-color: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        padding: 10px 18px;
        font-size: 12.5px;
        font-weight: 500;
        color: {t.text_secondary};
    }}

    QPushButton#FilterTab:hover {{
        color: {t.text_primary};
        background-color: {t.surface_hover};
        border-radius: 8px;
    }}

    QPushButton#FilterTab[active="true"] {{
        border-bottom: 2px solid {t.accent};
        color: {t.accent};
        font-weight: 600;
    }}

    QCheckBox {{
        spacing: 8px;
        font-size: 13px;
        color: {t.text_primary};
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 1px solid {t.border_strong};
        background-color: {t.canvas};
    }}

    QCheckBox::indicator:checked {{
        background-color: {t.accent};
        border: 1px solid {t.accent};
    }}

    QMenu {{
        background-color: {t.surface};
        border: 1px solid {t.border_strong};
        border-radius: 10px;
        padding: 6px;
    }}

    QMenu::item {{
        padding: 8px 18px;
        border-radius: 6px;
        font-size: 12.5px;
        color: {t.text_primary};
    }}

    QMenu::item:selected {{
        background-color: {t.surface_active};
        color: {t.accent};
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollArea > QWidget > QWidget {{
        background-color: transparent;
    }}

    QWidget#HomeScrollArea, QWidget#HomeScrollViewport {{
        background-color: transparent;
    }}

    QWidget#ContentSheet {{
        background-color: {t.sheet};
        border-radius: 18px;
        border: 1px solid {t.border};
    }}

    QWidget#SettingsDialog {{
        background-color: {t.surface};
    }}

    QWidget#SettingsSidebar {{
        background-color: {t.canvas};
        border-right: 1px solid {t.border};
    }}

    QWidget#SettingsContent {{
        background-color: {t.surface};
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 4px 2px 4px 0px;
        border: none;
    }}

    QScrollBar::handle:vertical {{
        background: {scroll_handle};
        border-radius: 3px;
        min-height: 44px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {scroll_hover};
    }}

    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        width: 0px;
        border: none;
        background: none;
    }}

    QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {{
        width: 0px;
        height: 0px;
        background: none;
        border: none;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 6px;
        margin: 0px 4px 2px 4px;
        border: none;
    }}

    QScrollBar::handle:horizontal {{
        background: {scroll_handle};
        border-radius: 3px;
        min-width: 44px;
    }}

    QScrollBar::handle:horizontal:hover {{
        background: {scroll_hover};
    }}

    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        height: 0px;
        border: none;
        background: none;
    }}

    QScrollBar::left-arrow:horizontal, QScrollBar::right-arrow:horizontal {{
        width: 0px;
        height: 0px;
        background: none;
        border: none;
    }}

    /* Settings modal specific */
    QWidget#SettingsModal {{
        background-color: {t.surface};
        border: 1px solid {t.border_strong};
        border-radius: 18px;
    }}

    /* Tab filter buttons for Dictionary */
    /* Already covered by QPushButton#FilterTab above */

    /* Toast/Notification */
    QFrame#Toast, QLabel#Toast {{
        background-color: {t.surface};
        border: 1px solid {t.border_strong};
        border-radius: 12px;
        color: {t.text_primary};
        font-family: {t.font_ui};
        font-size: 12px;
        font-weight: 600;
        padding: 6px 16px;
    }}

    /* Progress bar for static pill mode */
    QProgressBar#PillProgress {{
        background-color: {t.canvas};
        border: 1px solid {t.border};
        border-radius: 8px;
        text-align: center;
        font-size: 11px;
        color: {t.text_secondary};
    }}

    QProgressBar#PillProgress::chunk {{
        background-color: {t.accent};
        border-radius: 7px;
    }}

    /* Model Card specific */
    QFrame#ModelCard, QFrame#GpuCard {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 16px;
    }}

    QFrame#ModelCard:hover, QFrame#GpuCard:hover {{
        border: 1px solid {t.accent};
    }}

    QFrame#ModelCard[selected="true"] {{
        border: 2px solid {t.accent};
        background-color: {t.accent_subtle};
    }}

    QLabel#ModelName {{
        font-size: 14px;
        font-weight: 600;
        color: {t.text_primary};
    }}

    QLabel#ModelMeta {{
        font-size: 11.5px;
        color: {t.text_secondary};
    }}

    QLabel#ModelBadge {{
        font-size: 10px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 10px;
    }}

    QLabel#ModelBadge[grade="A"] {{ background-color: {t.success_subtle}; color: {t.success}; }}
    QLabel#ModelBadge[grade="B+"] {{ background-color: {t.warning_subtle}; color: {t.warning}; }}
    QLabel#ModelBadge[grade="B"] {{ background-color: {t.accent_subtle}; color: {t.accent}; }}

    /* Onboarding Step 2 model cards: themed frame, no native blue selection/focus */
    QFrame#OnboardingModelCard {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 14px;
        outline: none;
        selection-background-color: {t.accent_subtle};
        selection-color: {t.text_primary};
    }}

    QFrame#OnboardingModelCard:hover {{
        border: 1px solid {t.border_strong};
        background-color: {t.surface_hover};
    }}

    QFrame#OnboardingModelCard[selected="true"] {{
        border: 2px solid {t.accent};
        background-color: {t.accent_subtle};
    }}

    QFrame#OnboardingModelCard QLabel {{
        background: transparent;
        border: none;
    }}

    QLabel#ModelBadge[grade="installed"] {{ background-color: {t.success_subtle}; color: {t.success}; }}

    QDialog#OnboardingWizard {{
        selection-background-color: {t.accent_subtle};
        selection-color: {t.text_primary};
    }}

    /* Settings toggle rows: rounded card, bold title, muted description */
    QFrame#ToggleRow {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 12px;
    }}

    QLabel#ToggleTitle {{
        font-size: 13.5px;
        font-weight: 600;
        color: {t.text_primary};
    }}

    QLabel#ToggleDesc {{
        font-size: 12px;
        color: {t.text_secondary};
    }}

    /* Tooltips: inverted against the theme (dark chip on Cream, light chip on Espresso) */
    QToolTip {{
        background-color: {tip_bg};
        color: {tip_fg};
        border: 1px solid {tip_bg};
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 12px;
        font-weight: 500;
    }}

    /* Home feed row */
    QLabel#FeedRecoverLabel {{
        font-size: 12px;
        color: {t.text_muted};
    }}

    QFrame#FeedDivider {{
        background-color: {t.border};
        border: none;
        min-height: 1px;
        max-height: 1px;
    }}

    QLabel#FeedMeta {{
        font-size: 12px;
        font-weight: 600;
        color: {t.text_secondary};
        font-family: {t.font_mono};
    }}

    QLabel#FeedDay {{
        font-size: 11px;
        color: {t.text_muted};
    }}

    QLabel#FeedBody {{
        font-size: 13.5px;
        line-height: 1.5;
        letter-spacing: 0px;
        color: {t.text_primary};
        font-family: {t.font_body};
    }}

    QLabel#FeedBodyRaw {{
        font-size: 12.5px;
        color: {t.text_secondary};
        font-style: italic;
        font-family: {t.font_body};
    }}

    QLabel#FeedNote {{
        font-size: 11.5px;
        color: {t.warning};
        font-family: {t.font_ui};
    }}

    /* FeedActionBtn paints its own vector glyph + round hover chip (FeedIconButton) */
    QPushButton#FeedActionBtn {{
        background: transparent;
        border: none;
        padding: 0;
    }}

    /* Stat card */
    QLabel#StatTitle {{
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0px;
        color: {t.text_muted};
    }}

    /* Dictionary row */
    QLabel#DictWord {{
        font-size: 13.5px;
        font-weight: 500;
        color: {t.text_primary};
    }}

    QDialog#DictEditDialog {{
        background-color: {t.sheet};
        border: 1px solid {t.border};
        border-radius: 14px;
    }}

    QLineEdit#DictEditInput {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 6px 12px;
        font-size: 13.5px;
        color: {t.text_primary};
    }}

    QLineEdit#DictEditInput:focus {{
        border: 1px solid {t.accent};
    }}

    QLabel#DictEditError {{
        font-size: 12px;
        color: {t.recording};
    }}

    QLabel#DictTag[category="auto"] {{
        font-size: 11px;
        color: {t.accent};
        background-color: {t.accent_subtle};
        border-radius: 5px;
        padding: 2px 8px;
    }}

    QLabel#DictTag[category="custom"] {{
        font-size: 11px;
        color: {t.text_secondary};
        background-color: {t.canvas};
        border-radius: 5px;
        padding: 2px 8px;
    }}

    QLabel#DictSparkle {{
        font-size: 14px;
        color: {t.accent};
    }}

    QPushButton#DictActionBtn {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 14px;
        color: {t.text_secondary};
        padding: 0;
    }}

    QPushButton#DictActionBtn:hover {{
        background-color: {t.surface_active};
        border: 1px solid {t.border};
        color: {t.text_primary};
    }}

    QPushButton#DictActionBtn[kind="delete"]:hover {{
        background-color: {t.recording_subtle};
        border: 1px solid {t.recording};
        color: {t.recording};
    }}

    /* Dialogs — explicit high contrast in BOTH themes (no dark-on-dark text) */
    QMessageBox {{
        background-color: {t.sheet};
        color: {t.text_primary};
    }}

    QMessageBox QLabel {{
        background-color: transparent;
        color: {t.text_primary};
        font-family: {t.font_ui};
        font-size: 13px;
        font-weight: 500;
    }}

    QMessageBox QPushButton {{
        background-color: {t.surface};
        color: {t.text_primary};
        border: 1px solid {t.border_strong};
        border-radius: 8px;
        padding: 8px 18px;
        min-width: 84px;
        font-family: {t.font_ui};
        font-size: 12.5px;
        font-weight: 600;
    }}

    QMessageBox QPushButton:hover {{
        background-color: {t.surface_hover};
        border: 1px solid {t.accent};
        color: {t.text_primary};
    }}

    QMessageBox QPushButton:pressed {{
        background-color: {t.surface_active};
    }}

    QPushButton#ThemeBtn {{
        background-color: {t.surface};
        color: {t.text_secondary};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 9px 16px;
        font-family: {t.font_ui};
        font-size: 12.5px;
        font-weight: 500;
    }}

    QPushButton#ThemeBtn:hover {{
        background-color: {t.surface_hover};
        color: {t.text_primary};
    }}

    QPushButton#ThemeBtn[active="true"] {{
        background-color: {t.accent_subtle};
        color: {t.text_primary};
        border: 1px solid {t.accent};
        font-weight: 700;
    }}

    QLabel#DialogTitle {{
        font-size: 18px;
        font-weight: 600;
        color: {t.text_primary};
    }}

    QLabel#DialogSubtitle {{
        font-size: 12.5px;
        color: {t.text_secondary};
    }}

    QLabel#DialogPreviewLabel {{
        font-size: 12px;
        font-weight: 500;
        color: {t.text_secondary};
    }}

    QLabel#PreviewWord {{
        font-size: 12.5px;
        color: {t.text_primary};
        padding: 2px 8px;
    }}

    QLabel#PreviewMore {{
        font-size: 12px;
        color: {t.text_muted};
        padding: 4px 8px;
    }}

    /* Progress bar in model cards */
    QProgressBar#ModelProgress {{
        background-color: {t.canvas};
        border: 1px solid {t.border};
        border-radius: 6px;
        text-align: center;
        font-size: 11px;
        color: {t.text_secondary};
        height: 8px;
    }}

    QProgressBar#ModelProgress::chunk {{
        background-color: {t.accent};
        border-radius: 5px;
    }}

    /* Model card actions & download progress */
    QPushButton#ModelDownloadBtn {{
        background-color: {t.accent};
        color: {t.accent_text};
        border: none;
        border-radius: 10px;
        font-size: 12px;
        font-weight: 600;
        padding: 6px 14px;
    }}

    QPushButton#ModelDownloadBtn:hover {{
        background-color: {t.accent_hover};
    }}

    QPushButton#ModelDownloadBtn:pressed {{
        background-color: {t.accent};
    }}

    QPushButton#ModelDownloadBtn:disabled {{
        background-color: {t.border};
        color: {t.text_muted};
    }}

    QPushButton#ModelActionBtn {{
        background-color: {t.surface};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: 10px;
        font-size: 12px;
        font-weight: 600;
        padding: 6px 14px;
    }}

    QPushButton#ModelActionBtn:hover {{
        background-color: {t.surface_hover};
    }}

    QPushButton#ModelDeleteBtn {{
        background-color: transparent;
        color: {t.text_secondary};
        border: 1px solid {t.border};
        border-radius: 10px;
        font-size: 12px;
        font-weight: 600;
        padding: 6px 14px;
    }}

    QPushButton#ModelDeleteBtn:hover {{
        background-color: {t.recording_subtle};
        border: 1px solid {t.recording};
        color: {t.recording};
    }}

    QPushButton#ModelDeleteBtn:pressed {{
        background-color: {t.recording_subtle};
    }}

    QPushButton#ModelCancelBtn {{
        background-color: transparent;
        color: {t.text_secondary};
        border: 1px solid {t.border_strong};
        border-radius: 9px;
        font-size: 11.5px;
        font-weight: 600;
        padding: 4px 10px;
    }}

    QPushButton#ModelCancelBtn:hover {{
        background-color: {t.recording_subtle};
        border: 1px solid {t.recording};
        color: {t.recording};
    }}

    QLabel#ModelStatus {{
        font-size: 11.5px;
        color: {t.text_secondary};
    }}

    QLabel#ModelStatus[status="ready"] {{
        color: {t.success};
    }}

    QLabel#ModelStatus[status="error"] {{
        color: {t.recording};
    }}

    /* Onboarding Wizard */
    QWidget#OnboardingWizard {{
        background-color: {t.surface};
        border: 1px solid {t.border_strong};
        border-radius: 18px;
    }}

    QLabel#OnboardingTitle {{
        font-family: {t.font_display};
        font-size: 24px;
        font-weight: 600;
        color: {t.text_primary};
    }}

    QLabel#OnboardingSubtitle {{
        font-size: 13px;
        color: {t.text_secondary};
    }}

    QLabel#OnboardingStepLabel {{
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0px;
        color: {t.text_muted};
    }}

    QPushButton#OnboardingNext {{
        background-color: {t.accent};
        color: {t.accent_text};
        border: none;
        border-radius: 10px;
        padding: 12px 24px;
        font-size: 13px;
        font-weight: 600;
    }}

    QPushButton#OnboardingNext:hover {{
        background-color: {t.accent_hover};
    }}

    QPushButton#OnboardingNext:disabled {{
        background-color: {t.border};
        color: {t.text_muted};
    }}

    QPushButton#OnboardingBack {{
        background-color: transparent;
        color: {t.text_secondary};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 10px 20px;
        font-size: 13px;
        font-weight: 500;
    }}

    QPushButton#OnboardingBack:hover {{
        background-color: {t.surface_hover};
        border: 1px solid {t.border_strong};
        color: {t.text_primary};
    }}

    QLineEdit#OnboardingInput {{
        background-color: {t.surface};
        border: 1px solid {t.border};
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 14px;
        color: {t.text_primary};
    }}

    QLineEdit#OnboardingInput:focus {{
        border: 1px solid {t.accent};
    }}

    QLabel#OnboardingLink {{
        color: {t.accent};
        text-decoration: underline;
    }}

    QLabel#OnboardingLink:hover {{
        color: {t.accent_hover};
    }}

    QFrame#WelcomeBanner {{
        background-color: {t.accent_subtle};
        border: 1px solid {t.accent};
        border-radius: 12px;
    }}

    QLabel#WelcomeBannerText {{
        font-size: 13px;
        color: {t.text_primary};
    }}

    QPushButton#WelcomeBannerDismiss {{
        background-color: transparent;
        color: {t.text_secondary};
        border: none;
        font-size: 14px;
        font-weight: 600;
    }}

    QPushButton#WelcomeBannerDismiss:hover {{
        color: {t.text_primary};
    }}
    """