"""AnnotationEngine Desktop - Theme model and application-wide owner.

The theme used to be applied in four places at two different scopes
(``QApplication`` at startup, ``MainWindow`` on every settings change), which
meant a theme chosen from the welcome screen was persisted and then ignored,
and an in-app switch left every parentless dialog on the old palette.

This module is the single owner.  ``ThemeManager.apply()`` is the only function
that installs a stylesheet; it writes the application sheet *and* a matching
``QPalette``, then emits ``themeChanged`` so widgets that paint by hand can
refresh their own colours.
"""
from dataclasses import dataclass, replace
from typing import Optional

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

THEME_SETTING_KEY = "theme"
DEFAULT_THEME = "light"

# The three values the Settings dialog offers, keyed by the stored string.
THEME_CHOICES = (("light", "Light"), ("dark", "Dark"), ("system", "System"))


@dataclass(frozen=True)
class Theme:
    """One resolved colour scheme.

    Surfaces, text and border tiers are kept separate from the accent colours so
    the QSS and the hand-painted widgets read the same values.  ``text_muted``
    and ``border`` are chosen to stay legible: muted text is the smallest tier
    used for body copy and must clear 4.5:1 on the primary surface.
    """

    name: str
    is_dark: bool

    bg_primary: str
    bg_secondary: str
    bg_tertiary: str
    bg_canvas: str

    text_primary: str
    text_secondary: str
    text_muted: str

    border: str
    border_strong: str

    primary: str
    primary_hover: str
    primary_pressed: str
    primary_rgb: str  # for rgba() tints

    selection_bg: str
    selection_text: str

    success_text: str
    warning_text: str
    danger_text: str
    danger_bg: str
    danger_border: str

    # Icons referenced from the stylesheet cannot be recoloured, so each theme
    # points at its own resource path.
    icon_chevron_down: str
    icon_chevron_up: str
    icon_close: str
    icon_maximize: str

    def colours(self) -> dict:
        """Token dict for ``str.format`` style QSS interpolation."""
        return {
            field: getattr(self, field)
            for field in self.__dataclass_fields__
            if field not in ("name", "is_dark")
        }


LIGHT = Theme(
    name="light",
    is_dark=False,
    bg_primary="#ffffff",
    bg_secondary="#f9fafb",
    bg_tertiary="#f3f4f6",
    bg_canvas="#1a1a2e",
    text_primary="#111827",
    text_secondary="#374151",
    text_muted="#6b7280",
    border="#e5e7eb",
    border_strong="#d1d5db",
    primary="#3b82f6",
    primary_hover="#2563eb",
    primary_pressed="#1d4ed8",
    primary_rgb="59, 130, 246",
    selection_bg="#dbeafe",
    selection_text="#1e40af",
    success_text="#15803d",
    warning_text="#b45309",
    danger_text="#dc2626",
    danger_bg="#fef2f2",
    danger_border="#fecaca",
    icon_chevron_down=":/icons/chevron-down.svg",
    icon_chevron_up=":/icons/chevron-up.svg",
    icon_close=":/icons/close.svg",
    icon_maximize=":/icons/maximize.svg",
)

# Dark keeps the original surfaces (#111827 / #1f2937) but lifts the two tiers
# that were unreadable: muted text #6b7280 (3.67:1) and borders #374151
# (1.72:1).  #9ca3af is 6.99:1 and #4b5563 is 2.35:1 on the primary surface.
DARK = Theme(
    name="dark",
    is_dark=True,
    bg_primary="#111827",
    bg_secondary="#1f2937",
    bg_tertiary="#374151",
    bg_canvas="#030712",
    text_primary="#f9fafb",
    text_secondary="#d1d5db",
    text_muted="#9ca3af",
    border="#4b5563",
    border_strong="#6b7280",
    primary="#3b82f6",
    primary_hover="#60a5fa",
    primary_pressed="#93c5fd",
    primary_rgb="96, 165, 250",
    selection_bg="#1e3a8a",
    selection_text="#dbeafe",
    success_text="#4ade80",
    warning_text="#fbbf24",
    danger_text="#fca5a5",
    danger_bg="#2b1214",
    danger_border="#7f1d1d",
    icon_chevron_down=":/icons/chevron-down-dark.svg",
    icon_chevron_up=":/icons/chevron-up-dark.svg",
    icon_close=":/icons/close-dark.svg",
    icon_maximize=":/icons/maximize-dark.svg",
)

THEMES = {"light": LIGHT, "dark": DARK}


def stored_theme_name() -> str:
    """The raw value from settings (``light`` / ``dark`` / ``system``)."""
    value = str(QSettings().value(THEME_SETTING_KEY, DEFAULT_THEME))
    value = value.strip().lower()
    return value if value in ("light", "dark", "system") else DEFAULT_THEME


def system_is_dark() -> bool:
    """Whether the OS reports a dark colour scheme."""
    hints = QGuiApplication.styleHints()
    scheme = getattr(hints, "colorScheme", None)
    if scheme is None:
        return False
    try:
        from PySide6.QtCore import Qt

        return scheme() == Qt.ColorScheme.Dark
    except Exception:  # pragma: no cover - older Qt without ColorScheme
        return False


def resolve_theme(name: Optional[str] = None) -> Theme:
    """Map a stored setting (including ``system``) onto a concrete theme."""
    if name is None:
        name = stored_theme_name()
    name = str(name).strip().lower()
    if name == "system":
        return DARK if system_is_dark() else LIGHT
    return THEMES.get(name, LIGHT)


def build_palette(theme: Theme) -> QPalette:
    """A palette matching the theme.

    The stylesheet covers the widgets we style explicitly, but Fusion still
    paints some sub-controls and native dialogs from the palette.  Keeping the
    two in sync is what stops parentless dialogs from staying light.
    """
    palette = QPalette()
    window = QColor(theme.bg_primary)
    text = QColor(theme.text_primary)
    muted = QColor(theme.text_muted)
    base = QColor(theme.bg_primary)
    button = QColor(theme.bg_secondary)

    palette.setColor(QPalette.Window, window)
    palette.setColor(QPalette.WindowText, text)
    palette.setColor(QPalette.Base, base)
    palette.setColor(QPalette.AlternateBase, QColor(theme.bg_secondary))
    palette.setColor(QPalette.Text, text)
    palette.setColor(QPalette.Button, button)
    palette.setColor(QPalette.ButtonText, text)
    palette.setColor(QPalette.ToolTipBase, QColor(theme.bg_secondary))
    palette.setColor(QPalette.ToolTipText, text)
    palette.setColor(QPalette.PlaceholderText, muted)
    palette.setColor(QPalette.Highlight, QColor(theme.selection_bg))
    palette.setColor(QPalette.HighlightedText, QColor(theme.selection_text))
    palette.setColor(QPalette.Link, QColor(theme.primary))
    palette.setColor(QPalette.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.Mid, QColor(theme.border))
    palette.setColor(QPalette.Midlight, QColor(theme.border))
    palette.setColor(QPalette.Dark, QColor(theme.border_strong))
    palette.setColor(QPalette.Light, QColor(theme.bg_primary))
    palette.setColor(QPalette.Shadow, QColor(theme.bg_canvas))

    for role in (
        QPalette.WindowText, QPalette.Text, QPalette.ButtonText,
        QPalette.PlaceholderText,
    ):
        palette.setColor(QPalette.Disabled, role, muted)

    return palette


class ThemeManager(QObject):
    """Owns the active theme for the whole application."""

    themeChanged = Signal(str)  # the resolved theme name, e.g. "dark"

    _instance: Optional["ThemeManager"] = None

    @classmethod
    def instance(cls) -> "ThemeManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        super().__init__()
        self._current: Theme = LIGHT
        hints = QGuiApplication.styleHints()
        signal = getattr(hints, "colorSchemeChanged", None)
        if signal is not None:
            # Only matters while "System" is selected, but connecting once is
            # cheaper than tracking the selection.
            signal.connect(self._onSystemSchemeChanged)

    # ---------------------------------------------------------------- access
    @property
    def current(self) -> Theme:
        return self._current

    @property
    def is_dark(self) -> bool:
        return self._current.is_dark

    # ----------------------------------------------------------------- apply
    def apply(self, name: Optional[str] = None, *, persist: bool = True) -> Theme:
        """Install the theme application-wide and notify listeners."""
        if name is not None:
            name = str(name).strip().lower()
            if persist:
                QSettings().setValue(THEME_SETTING_KEY, name)
        theme = resolve_theme(name)

        app = QApplication.instance()
        if app is not None:
            from annotation_engine.ui.styles import build_stylesheet

            # Palette first: installing a stylesheet re-polishes every widget,
            # so the palette must already be in place for sub-controls that
            # Fusion still paints itself.
            app.setPalette(build_palette(theme))
            app.setStyleSheet(build_stylesheet(theme))

        changed = theme.name != self._current.name
        self._current = theme
        self.themeChanged.emit(theme.name)
        return theme

    def refresh(self) -> Theme:
        """Re-resolve and re-apply the stored setting (e.g. after System flips)."""
        return self.apply(persist=False)

    def _onSystemSchemeChanged(self, *_args):
        if stored_theme_name() == "system":
            self.refresh()


def current_theme() -> Theme:
    """Convenience accessor for widgets that paint by hand."""
    return ThemeManager.instance().current


def set_role(widget, role: str):
    """Tag a widget with a semantic QSS role.

    Hand-written ``setStyleSheet("color: #6b7280")`` calls freeze a light-mode
    colour into the widget.  Tagging it instead lets the stylesheet decide, so
    it follows the theme.
    """
    widget.setProperty("role", role)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    return widget
