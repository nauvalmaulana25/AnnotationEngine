"""AnnotationEngine Desktop - QSS Design System (Tailwind-Inspired).

The stylesheet is generated from a :class:`~annotation_engine.ui.theme.Theme`
so light and dark share one source of truth.  ``string.Template`` is used for
interpolation because QSS is full of braces, which ``str.format`` would need
doubled on every line.

Two rules matter for theming:

* there is no universal ``* { background-color }`` rule.  It painted an opaque
  surface on every widget, including layout holders, which produced the seam
  between the two toolbars and a filled block inside selected label rows.
  Backgrounds are now set on the widgets that actually own them.
* colours that used to be written inline per widget are expressed as roles
  (``QLabel[role="muted"]``) so they follow the active theme.
"""
from string import Template

from annotation_engine.ui.theme import LIGHT, Theme


def build_stylesheet(theme: Theme) -> str:
    """Return the complete QSS for ``theme``."""
    return Template(_STYLESHEET).substitute(theme.colours())


def get_application_stylesheet(dark_mode: bool = False) -> str:
    """Backwards-compatible entry point used by tests and ``main.py``."""
    from annotation_engine.ui.theme import DARK

    return build_stylesheet(DARK if dark_mode else LIGHT)


def get_dark_stylesheet() -> str:
    """Get dark mode stylesheet."""
    from annotation_engine.ui.theme import DARK

    return build_stylesheet(DARK)


def get_light_stylesheet() -> str:
    """Get light mode stylesheet."""
    return build_stylesheet(LIGHT)


_STYLESHEET = """
/* ========================================
   AnnotationEngine - Design System QSS
   ======================================== */

* {
    font-family: "Inter", "Segoe UI", "Helvetica Neue", sans-serif;
    font-size: 14px;
    color: $text_primary;
}

QMainWindow, QDialog {
    background-color: $bg_primary;
}

QWidget#canvas_scroll_area, QWidget#canvas_scroll_area > QWidget {
    background-color: $bg_canvas;
    border: none;
}

/* ---------------------------------------------------------------- buttons */
QPushButton {
    padding: 8px 16px;
    border-radius: 6px;
    border: 1px solid $border;
    background-color: $bg_primary;
    color: $text_primary;
    font-weight: 500;
    min-height: 28px;
}
QPushButton:hover { background-color: $bg_tertiary; }
QPushButton:pressed { background-color: $bg_secondary; }
QPushButton:disabled {
    color: $text_muted;
    border-color: $border;
    background-color: $bg_secondary;
}
QPushButton:focus { border-color: $primary; outline: none; }

/* Checkable buttons ("Show Labels", the grid/list toggles) need a visible
   on-state; without this they looked identical checked and unchecked. */
QPushButton:checked {
    background-color: rgba($primary_rgb, 0.18);
    border-color: rgba($primary_rgb, 0.55);
    color: $text_primary;
}
QPushButton:checked:hover { background-color: rgba($primary_rgb, 0.26); }

QPushButton[primary="true"] {
    background-color: $primary;
    color: #ffffff;
    border-color: $primary;
}
QPushButton[primary="true"]:hover { background-color: $primary_hover; border-color: $primary_hover; }
QPushButton[primary="true"]:pressed { background-color: $primary_pressed; }
QPushButton[primary="true"]:disabled { background-color: $bg_tertiary; color: $text_muted; border-color: $border; }

QPushButton[danger="true"] {
    background-color: $danger_bg;
    color: $danger_text;
    border-color: $danger_border;
}
QPushButton[danger="true"]:hover {
    background-color: $danger_bg;
    border-color: $danger_text;
}

QPushButton[flat="true"] {
    border: none;
    background: transparent;
    padding: 8px;
}
QPushButton[flat="true"]:hover { background-color: $bg_tertiary; border-radius: 4px; }

/* ----------------------------------------------------------------- toolbars */
QToolBar {
    background-color: $bg_secondary;
    border-bottom: 1px solid $border;
    padding: 6px;
    spacing: 4px;
}
QToolBar::separator { background: $border; width: 1px; margin: 4px 8px; }

/* Tool buttons are icon-only, so give them a hit area and a visible
   checked state for the exclusive drawing tools. */
QToolBar QToolButton {
    padding: 4px;
    border: 1px solid transparent;
    border-radius: 6px;
    background: transparent;
}
QToolBar QToolButton:hover { background-color: $bg_tertiary; }
QToolBar QToolButton:pressed { background-color: $bg_tertiary; }
QToolBar QToolButton:checked {
    background-color: rgba($primary_rgb, 0.16);
    border-color: rgba($primary_rgb, 0.45);
}
QToolBar QToolButton:checked:hover { background-color: rgba($primary_rgb, 0.24); }
QToolBar QToolButton:disabled { background: transparent; }

/* The zoom controls live in their own toolbar; its holder must not paint a
   second surface over the toolbar background. */
QToolBar#zoom_toolbar QWidget { background: transparent; }

/* ---------------------------------------------------------------- menu bar */
QMenuBar {
    background-color: $bg_secondary;
    border-bottom: 1px solid $border;
    padding: 4px 12px;
}
QMenuBar::item { padding: 8px 16px; border-radius: 4px; color: $text_primary; background: transparent; }
QMenuBar::item:selected { background-color: $bg_tertiary; }

QMenu {
    background-color: $bg_primary;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 8px;
}
QMenu::item { padding: 8px 16px; border-radius: 4px; color: $text_primary; background: transparent; }
QMenu::item:selected { background-color: $bg_tertiary; }
QMenu::item:disabled { color: $text_muted; }
QMenu::separator { height: 1px; background: $border; margin: 8px 16px; }

/* ------------------------------------------------------------------- docks */
QDockWidget {
    titlebar-close-icon: url($icon_close);
    titlebar-normal-icon: url($icon_maximize);
    border: 1px solid $border;
    border-radius: 12px;
    color: $text_primary;
}
QDockWidget::title {
    background-color: $bg_secondary;
    padding: 12px 16px;
    border-bottom: 1px solid $border;
    font-weight: 600;
    color: $text_primary;
}
/* The two title-bar buttons are icon-only.  Qt reserves ~19 px slots and
   paints dock-title icons at 10 px, so 20 px hit areas with a 2 px gap fit
   inside the panel and keep the icons as close together as the old layout;
   24 px buttons had to sit 8 px apart to avoid overlapping. */
QDockWidget::close-button, QDockWidget::float-button {
    background: transparent; border: none; border-radius: 4px;
    min-width: 20px; min-height: 20px; padding: 0; top: 11px;
}
QDockWidget::close-button { right: 4px; }
QDockWidget::float-button { right: 26px; }
QDockWidget::close-button:hover, QDockWidget::float-button:hover { background-color: $bg_tertiary; }
QDockWidget::close-button:pressed, QDockWidget::float-button:pressed {
    background-color: $border;
}

/* ------------------------------------------------------------------- views */
QListView, QTreeView {
    background-color: $bg_primary;
    border: none; outline: none;
    show-decoration-selected: 1;
    alternate-background-color: $bg_secondary;
}
QListView::item, QTreeView::item {
    padding: 8px; border-radius: 4px; margin: 4px; border: 2px solid transparent;
}
QListView::item:selected, QTreeView::item:selected {
    background-color: $selection_bg; border-color: $primary; color: $selection_text;
}
QListView::item:hover, QTreeView::item:hover { background-color: $bg_tertiary; }

/* ------------------------------------------------------------------ inputs */
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    padding: 8px 12px; border: 1px solid $border; border-radius: 6px;
    background-color: $bg_primary; color: $text_primary;
    selection-background-color: $selection_bg; selection-color: $selection_text;
    min-height: 28px;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: $primary; outline: none;
}
QLineEdit:disabled, QTextEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background-color: $bg_secondary; color: $text_muted; border-color: $border;
}

QComboBox::drop-down {
    border: none; width: 24px;
    subcontrol-origin: padding; subcontrol-position: top right;
}
QComboBox::down-arrow {
    image: url($icon_chevron_down); width: 16px; height: 16px;
}
QComboBox QAbstractItemView {
    border: 1px solid $border; border-radius: 6px;
    background-color: $bg_primary; color: $text_primary;
    selection-background-color: $primary; selection-color: #ffffff; padding: 4px;
}

/* Spin boxes: the buttons need their own arrow images.  Styling only the
   button background left Qt with nothing to draw, so the arrows vanished. */
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right;
    border: none; background: $bg_tertiary; width: 20px;
    border-radius: 0 6px 0 0;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right;
    border: none; background: $bg_tertiary; width: 20px;
    border-radius: 0 0 6px 0;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background: $border;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url($icon_chevron_up); width: 12px; height: 12px;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url($icon_chevron_down); width: 12px; height: 12px;
}

/* --------------------------------------------------------------- progress */
QProgressBar {
    border: none; border-radius: 3px; background-color: $bg_tertiary;
    text-align: center; height: 6px; color: transparent;
}
QProgressBar::chunk { background-color: $primary; border-radius: 3px; }

/* ------------------------------------------------------------- scrollbars */
/* The handle margin must stay narrower than half the track, otherwise the
   handle is inset to zero width and the scrollbar disappears entirely. */
QScrollBar:vertical { width: 10px; background: transparent; margin: 0; }
QScrollBar::handle:vertical {
    background: $text_muted; border-radius: 3px; min-height: 30px; margin: 4px 3px;
}
QScrollBar::handle:vertical:hover { background: $text_secondary; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QScrollBar:horizontal { height: 10px; background: transparent; margin: 0; }
QScrollBar::handle:horizontal {
    background: $text_muted; border-radius: 3px; min-width: 30px; margin: 3px 4px;
}
QScrollBar::handle:horizontal:hover { background: $text_secondary; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* ---------------------------------------------------------------- dialogs */
QDialog { border-radius: 12px; background-color: $bg_primary; }
QDialog QDialogButtonBox { padding: 16px; }

QToolTip {
    background-color: $bg_secondary; color: $text_primary;
    border: 1px solid $border; border-radius: 4px; padding: 8px 12px;
    font-size: 13px; font-family: "JetBrains Mono", "Consolas", monospace;
}

/* --------------------------------------------------------------- splitters */
QSplitter { background-color: $bg_primary; }
QSplitter::handle { background: $border; width: 1px; height: 1px; }
QSplitter::handle:hover { background: $primary; }
QSplitter::handle:horizontal { width: 4px; }
QSplitter::handle:vertical { height: 4px; }

/* -------------------------------------------------------------- status bar */
QStatusBar {
    background-color: $bg_secondary; border-top: 1px solid $border;
    padding: 4px 12px; color: $text_muted; font-size: 13px;
}
QStatusBar::item { border: none; padding: 4px 8px; }
QStatusBar QLabel { color: $text_muted; background: transparent; }

/* ------------------------------------------------------------------- tabs */
QTabWidget::pane {
    border: 1px solid $border; border-radius: 6px;
    background-color: $bg_primary; top: -1px;
}
QTabBar::tab {
    padding: 8px 16px; margin-right: 4px;
    border-top-left-radius: 6px; border-top-right-radius: 6px;
    background-color: $bg_secondary; color: $text_muted;
    border: 1px solid transparent; border-bottom: none; min-width: 80px;
}
QTabBar::tab:selected {
    background-color: $bg_primary; color: $text_primary;
    border-color: $border; border-bottom-color: $bg_primary;
}
QTabBar::tab:hover:!selected { background-color: $bg_tertiary; color: $text_primary; }

/* -------------------------------------------------------------- group boxes */
QGroupBox {
    font-weight: 600; border: 1px solid $border; border-radius: 6px;
    margin-top: 16px; padding-top: 16px;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 16px; padding: 0 8px;
    color: $text_muted; font-size: 13px;
}

/* ------------------------------------------------------------------ checks */
QCheckBox, QRadioButton { spacing: 8px; color: $text_primary; background: transparent; }
QCheckBox::indicator, QRadioButton::indicator {
    width: 18px; height: 18px; border-radius: 3px;
    border: 2px solid $border_strong; background-color: $bg_primary;
}
QCheckBox::indicator:checked {
    background-color: $primary; border-color: $primary; image: url(:/icons/check.svg);
}
QRadioButton::indicator { border-radius: 9px; }
QRadioButton::indicator:checked { background-color: $primary; border-color: $primary; }

QSlider::groove:horizontal {
    border: none; height: 4px; background: $bg_tertiary; border-radius: 2px;
}
QSlider::handle:horizontal {
    background: $primary; border: none; width: 16px; height: 16px;
    margin: -6px 0; border-radius: 8px;
}
QSlider::handle:horizontal:hover { background: $primary_hover; }

/* ----------------------------------------------------------------- canvas */
AnnotationCanvas { background-color: $bg_canvas; border: none; }

/* ------------------------------------------------------------- label list */
LabelListWidget { background-color: $bg_primary; border: 1px solid $border; border-radius: 6px; }
LabelListWidget::item { padding: 8px 12px; border-radius: 4px; }
LabelListWidget::item:selected { background-color: $selection_bg; color: $selection_text; }

/* ------------------------------------------------------------ zoom widget */
ZoomWidget { background: transparent; border: none; }
ZoomWidget QPushButton {
    background: transparent; border: 1px solid transparent; border-radius: 4px;
    padding: 0;
}
ZoomWidget QPushButton:hover { background-color: $bg_tertiary; }
ZoomWidget QPushButton:pressed { background-color: $border; }
ZoomWidget QPushButton:disabled { background-color: transparent; }
ZoomWidget QComboBox { min-width: 72px; padding: 2px 6px; min-height: 24px; }

/* ------------------------------------------------- semantic label roles ---
   Replaces the inline ``color: #6b7280`` calls that froze light-mode colours
   into individual labels. */
QLabel { background: transparent; }
QLabel[role="muted"] { color: $text_muted; font-size: 12px; }
QLabel[role="secondary"] { color: $text_muted; }
QLabel[role="accent"] { color: $primary; font-weight: 500; }
QLabel[role="heading"] { color: $text_primary; font-weight: 600; }
QLabel[role="success"] { color: $success_text; font-size: 12px; }
QLabel[role="warning"] { color: $warning_text; font-size: 12px; }
QLabel[role="danger"] { color: $danger_text; font-size: 12px; }
QLabel[role="title"] { color: $text_primary; font-size: 26px; font-weight: 700; }
QLabel[role="tagline"] { color: $text_muted; font-size: 13px; }

/* ------------------------------------------------------- empty-project banner */
QFrame#empty_project_banner {
    background-color: rgba($primary_rgb, 0.10);
    border-bottom: 1px solid rgba($primary_rgb, 0.35);
}
QFrame#empty_project_banner QLabel { background: transparent; }

/* ------------------------------------------------------------ welcome window */
QPushButton[welcomeAction="true"] {
    background-color: $bg_secondary;
    color: $text_primary;
    border: 1px solid $border;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 500;
}
QPushButton[welcomeAction="true"]:hover { background-color: $bg_tertiary; border-color: $border_strong; }
QPushButton[welcomeAction="true"]:pressed { background-color: $border; }
QPushButton[welcomeAction="true"][primary="true"] {
    background-color: $primary; color: #ffffff; border-color: $primary;
    font-weight: 600;
}
QPushButton[welcomeAction="true"][primary="true"]:hover {
    background-color: $primary_hover; border-color: $primary_hover;
}

QPushButton[role="link"] {
    background: transparent; border: none; padding: 8px 16px;
    font-size: 13px; color: $text_muted;
}
QPushButton[role="link"]:hover { color: $primary; }

QPushButton[role="dangerLink"] {
    background: transparent; border: none; padding: 8px 16px;
    font-size: 13px; color: $danger_text;
}
QPushButton[role="dangerLink"]:hover { color: $primary_hover; }

QLabel#welcomeAppName { color: $text_primary; font-size: 26px; font-weight: 700; }
QLabel#welcomeTagline { color: $text_muted; font-size: 13px; }
QLabel#welcomeSectionTitle { color: $text_primary; font-size: 15px; font-weight: 600; }
QLabel#welcomeEmptyState { color: $text_muted; padding: 12px 18px; }
QFrame#welcomeSeparator { background-color: $border; border: none; max-height: 1px; }

QScrollArea#recentScroll {
    border: 1px solid $border; border-radius: 10px;
    background-color: $bg_primary;
}
QScrollArea#recentScroll > QWidget > QWidget { background-color: $bg_primary; }
QWidget#recentContainer { background-color: $bg_primary; }

QFrame#recentRow {
    background-color: transparent;
    border-bottom: 1px solid $border;
}
QFrame#recentRow:hover { background-color: $bg_secondary; }
QFrame#recentRow QLabel { background: transparent; }
QLabel#recentName { color: $text_primary; font-weight: 600; font-size: 15px; }
QLabel#recentPath { color: $text_muted; font-size: 13px; }

/* ------------------------------------------------------- dialog info blocks */
QLabel#infoBlock {
    color: $text_muted; font-size: 12px; padding: 8px;
    background-color: $bg_secondary; border: 1px solid $border; border-radius: 4px;
}
QLabel#dangerHeading { color: $danger_text; font-weight: 600; font-size: 13px; }
"""
