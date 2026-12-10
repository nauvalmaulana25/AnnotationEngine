"""AnnotationEngine Desktop - Theme-aware icon loading.

Icons used to be plain ``QIcon(str(path))``.  Two problems followed:

* 23 of the SVGs hard-code ``stroke="#6b7280"``, so they never change colour.
* the other 7 use ``stroke="currentColor"``, which Qt's SVG renderer does not
  resolve — it falls back to black, which is invisible on a dark toolbar.

Both are solved by rendering the SVG once and recolouring it with
``CompositionMode_SourceIn``.  The result is cached per (name, colour, size),
so repainting a toolbar does not re-render anything.
"""
from typing import Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

from annotation_engine.config import ICONS_DIR
from annotation_engine.ui.theme import Theme, current_theme

# Render at 2x and let Qt downscale: the toolbar uses 24 px icons, and SVG
# rasterised at exactly that size looks soft on high-DPI screens.
_RENDER_SCALE = 2
_cache: dict = {}


def icon_colour(theme: Optional[Theme] = None) -> str:
    """The colour toolbar and sidebar icons should use."""
    theme = theme or current_theme()
    # Light keeps the original muted grey; dark needs a light tone or the icon
    # disappears into the toolbar surface.
    return theme.text_secondary if theme.is_dark else theme.text_muted


def _recolour(pixmap: QPixmap, colour: str) -> QPixmap:
    """Replace every non-transparent pixel's colour, keeping the alpha mask."""
    tinted = QPixmap(pixmap.size())
    tinted.fill(Qt.GlobalColor.transparent)
    painter = QPainter(tinted)
    painter.drawPixmap(0, 0, pixmap)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(tinted.rect(), QColor(colour))
    painter.end()
    return tinted


def themed_icon(
    name: str,
    colour: Optional[str] = None,
    size: int = 24,
    theme: Optional[Theme] = None,
) -> QIcon:
    """Load ``name`` from the icons directory, tinted for the active theme.

    Returns an empty ``QIcon`` when the file is missing, matching the previous
    behaviour so a missing asset degrades to "no icon" rather than a crash.
    """
    path = ICONS_DIR / name
    if not path.exists():
        return QIcon()

    colour = colour or icon_colour(theme)
    key = (name, colour, size)
    cached = _cache.get(key)
    if cached is not None:
        return QIcon(cached)

    source = QIcon(str(path)).pixmap(QSize(size * _RENDER_SCALE, size * _RENDER_SCALE))
    if source.isNull():
        return QIcon(str(path))
    icon = QIcon(_recolour(source, colour))
    _cache[key] = icon
    return QIcon(icon)


def clear_icon_cache():
    """Drop cached renders (used by tests after switching themes)."""
    _cache.clear()
