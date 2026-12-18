"""
AnnotationEngine Desktop - Sidebar Widget (Image Grid)
"""
import os
import math
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListView, QAbstractItemView,
    QStyledItemDelegate, QStyleOptionViewItem, QLabel, QPushButton,
    QComboBox, QLineEdit, QSpinBox, QToolBar, QMenu
)
from PySide6.QtCore import (
    Qt, Signal, Slot, QSize, QRect, QModelIndex, QSortFilterProxyModel,
    QAbstractListModel, QMimeData, QPoint, QItemSelectionModel
)
from PySide6.QtGui import (
    QPixmap, QImage, QPainter, QColor, QFont, QIcon, QCursor,
    QStandardItemModel, QStandardItem, QAction, QPen, QPolygon
)
from PySide6.QtWidgets import QStyle

from annotation_engine.config import (
    SUPPORTED_IMAGE_FORMATS, COLORS, THUMBNAIL_SIZE_PRESETS,
    DEFAULT_THUMBNAIL_SIZE,
)
from annotation_engine.core.database import get_project
from annotation_engine.core.image_store import is_db_image, read_image_bytes
from annotation_engine.services.thumbnail_cache import (
    load_thumb_pixmap, purge_thumbnails, thumb_cache_path,
)
from annotation_engine.ui.colors import resolve_label_color
from annotation_engine.ui.icons import themed_icon
from annotation_engine.ui.theme import Theme, current_theme


# Shape-type filter choices, mirroring the Convert-To names in ui/canvas.py.
# The value is the LabelMe ``shape_type`` stored in each annotation.
SHAPE_TYPE_FILTERS = (
    ("Any shape type", None),
    ("Bounding box", "rectangle"),
    ("Polygon", "polygon"),
    ("Oriented box", "oriented_rectangle"),
    ("Circle", "circle"),
    ("Line", "line"),
    ("Line strip", "linestrip"),
    ("Point", "point"),
    ("Mask", "mask"),
)


class ImageGridModel(QAbstractListModel):
    """Model for image grid with thumbnails."""
    
    # Cap on cached pixmaps so a long session across many projects does not
    # accumulate unbounded memory. Entries beyond this are evicted LRU-style.
    CACHE_LIMIT = 256
    
    def __init__(self, images: List[Dict] = None, parent=None):
        super().__init__(parent)
        self.images = images or []
        # OrderedDict as an LRU: get/put move the key to the end, eviction pops
        # from the front.
        self.thumbnails = OrderedDict()  # Cache for base thumbnails
        self.overlays = OrderedDict()    # Cache for overlay-composited thumbnails
        self.thumbnail_size = QSize(
            DEFAULT_THUMBNAIL_SIZE, DEFAULT_THUMBNAIL_SIZE
        )
        # Label overlay state, fed by the main window.
        self.annotations: Dict[int, List[dict]] = {}
        self.label_colors: Dict[str, str] = {}
        self.label_visibility: Dict[str, bool] = {}
        self.show_overlays: bool = True
        # Image the project should reopen on; marked in the delegates.
        self.last_seen_id: Optional[int] = None
        # Optional callback(image) -> local path, used to fetch remote (SSH)
        # images on demand when the local cache file is missing.
        self.image_fetcher = None
        # Optional callback(image) -> bool, used to enqueue a background fetch
        # so painting never blocks on network I/O.
        self.prefetch_request = None
        # Optional callback(image, QSize) -> bool, used to enqueue a background
        # decode for local/DB images so paint never loads/scales on the UI thread.
        self.thumbnail_request = None
        # Image ids whose decode already failed; don't retry them every repaint.
        self._thumb_failures: set = set()
        # Project rows keyed by id, so paint does not issue a SQLite query per
        # tile. All images in one grid belong to one project.
        self._project_cache: Dict[int, dict] = {}

    def _projectFor(self, image: Dict) -> Optional[dict]:
        """Return the image's project row, memoised across paints."""
        project_id = image.get('project_id')
        if project_id is None:
            return None
        cached = self._project_cache.get(project_id)
        if cached is None:
            cached = get_project(project_id)
            if cached is not None:
                self._project_cache[project_id] = cached
        return cached

    def _cacheGet(self, cache: "OrderedDict", key):
        """LRU lookup: return the value and mark it most-recently used."""
        value = cache.get(key)
        if value is not None:
            cache.move_to_end(key)
        return value

    def _cachePut(self, cache: "OrderedDict", key, value):
        """LRU insert: store the value and evict the oldest beyond the cap."""
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self.CACHE_LIMIT:
            cache.popitem(last=False)
    
    def rowCount(self, parent=QModelIndex()) -> int:
        return len(self.images)
    
    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.images):
            return None
        
        image = self.images[index.row()]
        
        if role == Qt.DisplayRole:
            return image['filename']
        
        elif role == Qt.DecorationRole:
            # Return the cached thumbnail pixmap directly (no QIcon wrapping).
            if self.show_overlays:
                return self.getOverlayThumbnail(image)
            return self.getThumbnail(image)
        
        elif role == Qt.ToolTipRole:
            return f"{image['filename']}\n{image.get('width', '?')}x{image.get('height', '?')}"
        
        elif role == Qt.UserRole:
            return image
        
        elif role == Qt.UserRole + 1:
            # 1-based index number (position in the ordered image list).
            return index.row() + 1
        
        elif role == Qt.UserRole + 2:
            # Whether this is the image the project last opened on.
            return self.last_seen_id is not None and image.get('id') == self.last_seen_id
        
        elif role == Qt.CheckStateRole:
            return Qt.Checked if image.get('_selected', False) else Qt.Unchecked
        
        return None
    
    def setData(self, index: QModelIndex, value, role: int = Qt.EditRole) -> bool:
        if role == Qt.CheckStateRole and index.isValid():
            image = self.images[index.row()]
            image['_selected'] = (value == Qt.Checked)
            self.dataChanged.emit(index, index, [role])
            return True
        return False
    
    def flags(self, index: QModelIndex) -> Qt.ItemFlags:
        return super().flags(index) | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable
    
    def setImages(self, images: List[Dict]):
        """Update images list."""
        self.beginResetModel()
        self.images = images
        self.thumbnails.clear()
        self.overlays.clear()
        self._thumb_failures.clear()
        # Project rows can change between loads (e.g. backup toggle), so drop
        # the memoised copies.
        self._project_cache.clear()
        self.endResetModel()

    def setAnnotationData(
        self,
        annotations: Optional[Dict[int, List[dict]]] = None,
        label_colors: Optional[Dict[str, str]] = None,
        label_visibility: Optional[Dict[str, bool]] = None,
    ):
        """Feed annotation shapes and label metadata for overlay rendering."""
        if annotations is not None:
            self.annotations = annotations
        if label_colors is not None:
            self.label_colors = label_colors
        if label_visibility is not None:
            self.label_visibility = label_visibility
        self.overlays.clear()

    def setShowOverlays(self, show: bool):
        """Toggle label overlays on/off and refresh the view."""
        if show == self.show_overlays:
            return
        self.show_overlays = show
        # Only the DecorationRole thumbnails changed — signal a data change,
        # not a layout reset (layoutChanged mid-event crashes the view).
        if self.images:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(self.images) - 1, 0),
                [Qt.DecorationRole],
            )

    def setLastSeen(self, image_id: Optional[int]):
        """Mark which image the project should reopen on."""
        if self.last_seen_id == image_id:
            return
        self.last_seen_id = image_id
        if self.images:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(self.images) - 1, 0),
                [Qt.UserRole + 2],
            )

    def updateImageField(self, image_ids, field: str, value):
        """Set one field on the matching image rows and repaint just those.

        Used for cheap in-place edits (e.g. a split change) that must not reset
        the model, which would drop the selection and the thumbnail caches.
        """
        wanted = {int(image_id) for image_id in image_ids or []}
        if not wanted:
            return 0
        changed = 0
        for row, image in enumerate(self.images):
            if image.get('id') not in wanted:
                continue
            image[field] = value
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx, [Qt.UserRole])
            changed += 1
        return changed

    def updateImageMetadata(self, rows):
        """Refresh existing rows' metadata in place from fresh DB rows.

        Images imported over SSH start with unknown dimensions and no
        annotation flag; backfilling the database is not enough because the
        grid holds its own copies. Updating them in place (rather than a model
        reset) keeps selection, scroll position and cached thumbnails, while
        clearing overlays and stale decode failures for rows that changed.
        """
        latest = {
            int(row['id']): row
            for row in (rows or [])
            if row and row.get('id') is not None
        }
        if not latest:
            return 0
        fields = ('width', 'height', 'has_annotation', 'filename', 'split')
        changed = 0
        for row, image in enumerate(self.images):
            fresh = latest.get(image.get('id'))
            if not fresh:
                continue
            if not any(
                field in fresh and image.get(field) != fresh.get(field)
                for field in fields
            ):
                continue
            for field in fields:
                if field in fresh:
                    image[field] = fresh.get(field)
            self.overlays.pop(image.get('id'), None)
            self._thumb_failures.discard(image.get('id'))
            idx = self.index(row, 0)
            self.dataChanged.emit(
                idx, idx, [Qt.UserRole, Qt.DecorationRole, Qt.DisplayRole]
            )
            changed += 1
        return changed

    def invalidateOverlay(self, image_id: int):
        """Drop a single image's cached overlay so it is recomposed next paint."""
        self.overlays.pop(image_id, None)

    def invalidateThumbnail(self, image_id: int):
        """Drop a single image's cached thumbnail (e.g. after a remote fetch)."""
        self.thumbnails.pop(image_id, None)
        self.overlays.pop(image_id, None)
        self._thumb_failures.discard(image_id)
        # The fetched bytes have a different fingerprint, so the old on-disk
        # entry is now orphaned; drop it rather than leave it to the size cap.
        purge_thumbnails(image_id=image_id)

    def getThumbnail(self, image: Dict) -> Optional[QPixmap]:
        """Get or create the base (unannotated) thumbnail for an image."""
        image_id = image['id']
        cached = self._cacheGet(self.thumbnails, image_id)
        if cached is not None:
            return cached
        
        # Generate thumbnail path
        project = self._projectFor(image)
        if not project:
            return None

        # A disk hit skips the decode entirely. When a background loader is
        # wired the worker repeats this check on its own thread, keeping I/O
        # off the UI thread; without one, check inline so pre-wiring paints
        # and tests still benefit from the persisted thumbnail.
        if self.thumbnail_request is None:
            hit = load_thumb_pixmap(
                thumb_cache_path(image, project, self.thumbnail_size)
            )
            if hit is not None:
                self._cachePut(self.thumbnails, image_id, hit)
                return hit

        # Database-backed images decode straight from their blob: no file
        # exists to load, and materialising one per tile would churn the cache.
        if is_db_image(image):
            # Decode off the UI thread when a loader is wired; paint shows a
            # placeholder until the scaled image lands.
            if self._enqueueDecode(image):
                return None
            data = read_image_bytes(image, project)
            if data:
                pixmap = QPixmap()
                if pixmap.loadFromData(data):
                    thumb = pixmap.scaled(
                        self.thumbnail_size,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation
                    )
                    self._cachePut(self.thumbnails, image_id, thumb)
                    return thumb
            return None

        image_path = os.path.join(project['base_path'], image['relative_path'])
        
        if not os.path.exists(image_path):
            # Never fetch inside paintEvent: a network round-trip per visible
            # tile would freeze the UI. Enqueue a background fetch instead and
            # let the delegate show its placeholder until it lands.
            if self.prefetch_request is not None:
                try:
                    self.prefetch_request(image)
                except Exception:
                    pass
                return None
            # No prefetcher configured: fall back to the blocking fetcher.
            if self.image_fetcher is not None:
                try:
                    fetched = self.image_fetcher(image)
                except Exception:
                    fetched = None
                if fetched:
                    image_path = fetched
        
        if os.path.exists(image_path):
            # Decode off the UI thread when a loader is wired.
            if self._enqueueDecode(image):
                return None
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                thumb = pixmap.scaled(
                    self.thumbnail_size, 
                    Qt.KeepAspectRatio, 
                    Qt.SmoothTransformation
                )
                self._cachePut(self.thumbnails, image_id, thumb)
                return thumb
        
        return None

    def _enqueueDecode(self, image: Dict) -> bool:
        """Ask the background loader to decode this thumbnail.

        Returns True when a request was queued (the caller should paint a
        placeholder), False when no loader is wired or the image already
        failed and inline decoding should proceed.
        """
        if self.thumbnail_request is None:
            return False
        image_id = image['id']
        if image_id in self._thumb_failures:
            return False
        try:
            self.thumbnail_request(image, self.thumbnail_size)
        except Exception:
            return False
        return True

    def setDecodedThumbnail(self, image_id: int, pixmap: QPixmap):
        """Store a background-decoded thumbnail and repaint that row."""
        self._thumb_failures.discard(image_id)
        self._cachePut(self.thumbnails, image_id, pixmap)
        self.overlays.pop(image_id, None)
        self._emitThumbnailChanged(image_id)

    def markThumbnailFailed(self, image_id: int):
        """Remember a decode failure so paint stops retrying it."""
        self._thumb_failures.add(image_id)
        self._emitThumbnailChanged(image_id)

    def _emitThumbnailChanged(self, image_id: int):
        """Emit dataChanged for the row holding ``image_id``."""
        for row, image in enumerate(self.images):
            if image.get('id') == image_id:
                idx = self.index(row, 0)
                self.dataChanged.emit(idx, idx, [Qt.DecorationRole])
                return

    def setImageFetcher(self, fetcher):
        """Set a callback(image) -> local path for on-demand (SSH) images."""
        self.image_fetcher = fetcher

    def setPrefetchRequest(self, request):
        """Set a callback(image) -> bool that enqueues a background fetch."""
        self.prefetch_request = request

    def setThumbnailRequest(self, request):
        """Set a callback(image, QSize) -> bool that enqueues a decode."""
        self.thumbnail_request = request

    def getOverlayThumbnail(self, image: Dict) -> Optional[QPixmap]:
        """Return the thumbnail with saved annotation shapes drawn on top."""
        image_id = image['id']
        cached = self._cacheGet(self.overlays, image_id)
        if cached is not None:
            return cached

        base = self.getThumbnail(image)
        if base is None:
            return None

        shapes = self.annotations.get(image_id) or []
        composed = self._composeOverlay(base, shapes, image)
        self._cachePut(self.overlays, image_id, composed)
        return composed

    def _composeOverlay(self, base: QPixmap, shapes: List[dict], image: Dict) -> QPixmap:
        """Paint annotation shapes onto a copy of the base thumbnail."""
        if not shapes:
            return base

        composed = QPixmap(base)
        painter = QPainter(composed)
        painter.setRenderHint(QPainter.Antialiasing)

        img_w = image.get('width') or 1
        img_h = image.get('height') or 1
        sx = base.width() / img_w
        sy = base.height() / img_h

        for shape in shapes:
            label = shape.get('label') or ''
            if label and self.label_visibility.get(label) is False:
                continue
            color = resolve_label_color(label, self.label_colors)

            shape_type = shape.get('shape_type') or 'polygon'
            points = shape.get('points') or []
            pts = []
            for p in points:
                if not isinstance(p, (list, tuple)) or len(p) < 2:
                    continue
                x = self._scaledCoord(p[0], sx)
                y = self._scaledCoord(p[1], sy)
                if x is None or y is None:
                    continue
                pts.append(QPoint(int(x), int(y)))
            if not pts:
                continue

            if shape_type == 'mask':
                self._paintMaskShape(painter, color, shape, img_w, img_h, sx, sy)
                continue

            fill = QColor(color)
            fill.setAlpha(60)
            pen = QPen(QColor(color))
            pen.setWidth(max(1, round(1.5 * sx)))
            painter.setPen(pen)

            if shape_type == 'point':
                # A plain 2px dot is nearly invisible at thumbnail scale; draw a
                # small filled dot with a contrasting outline instead.
                painter.setBrush(QColor(color))
                painter.setPen(QPen(QColor(255, 255, 255), 1))
                painter.drawEllipse(pts[0], 3, 3)
            elif shape_type == 'line':
                painter.setBrush(Qt.NoBrush)
                painter.drawLine(pts[0], pts[-1])
            elif shape_type in ('linestrip', 'polyline'):
                painter.setBrush(Qt.NoBrush)
                painter.drawPolyline(pts)
            elif shape_type == 'circle' and len(pts) >= 2:
                painter.setBrush(fill)
                center = pts[0]
                radius = int(((pts[1].x() - center.x()) ** 2 +
                              (pts[1].y() - center.y()) ** 2) ** 0.5)
                painter.drawEllipse(center, radius, radius)
            elif shape_type == 'rectangle' and len(pts) >= 2:
                # LabelMe stores a rectangle as two corner points; expand them
                # into a real box (normalized in case the corners are inverted).
                painter.setBrush(fill)
                painter.drawRect(QRect(pts[0], pts[1]).normalized())
            else:
                # polygon, rectangle, oriented_rectangle
                painter.setBrush(fill)
                painter.drawPolygon(QPolygon(pts))

        painter.end()
        return composed

    @staticmethod
    def _scaledCoord(coord, scale, limit: float = 1_000_000.0):
        """Scale one coordinate, rejecting non-finite values and clamping huge ones.

        A non-numeric or non-finite coordinate (NaN/inf) would otherwise be fed
        into ``QPoint(int(...))``, which can overflow and crash the C++ painter.
        """
        try:
            value = float(coord) * scale
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return max(-limit, min(limit, value))

    def _paintMaskShape(self, painter: QPainter, color: QColor, shape: dict,
                        img_w: int, img_h: int, sx: float, sy: float):
        """Draw a mask shape, falling back to its bounding box outline."""
        mask = shape.get('mask')
        if isinstance(mask, (list, tuple)):
            fill = QColor(color)
            fill.setAlpha(70)
            pen = QPen(QColor(color))
            pen.setWidth(1)
            painter.setPen(pen)
            painter.setBrush(fill)
            for rect in mask:
                if not isinstance(rect, (list, tuple)) or len(rect) < 4:
                    continue
                x0 = self._scaledCoord(rect[0], sx)
                y0 = self._scaledCoord(rect[1], sy)
                x1 = self._scaledCoord(rect[2], sx)
                y1 = self._scaledCoord(rect[3], sy)
                if None in (x0, y0, x1, y1):
                    continue
                painter.drawRect(
                    QRect(int(x0), int(y0), int(x1 - x0) + 1, int(y1 - y0) + 1)
                )
        else:
            points = shape.get('points') or []
            xs, ys = [], []
            for p in points:
                if not isinstance(p, (list, tuple)) or len(p) < 2:
                    continue
                x = self._scaledCoord(p[0], sx)
                y = self._scaledCoord(p[1], sy)
                if x is None or y is None:
                    continue
                xs.append(x)
                ys.append(y)
            if not xs:
                return
            pen = QPen(QColor(color))
            pen.setWidth(1)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(
                QRect(int(min(xs)), int(min(ys)),
                      int(max(xs) - min(xs)) + 1,
                      int(max(ys) - min(ys)) + 1)
            )
    
    def getImage(self, row: int) -> Optional[Dict]:
        """Get image data by row."""
        if 0 <= row < len(self.images):
            return self.images[row]
        return None

    def labelCounts(self, image_id: int) -> Dict[str, int]:
        """Return ``{label: count}`` for one image's saved shapes."""
        counts: Dict[str, int] = {}
        for shape in self.annotations.get(image_id) or []:
            label = (shape or {}).get('label') or ''
            if label:
                counts[label] = counts.get(label, 0) + 1
        return counts

    @staticmethod
    def shapeType(shape: dict) -> str:
        """Normalize a shape's type; LabelMe's default is ``polygon``."""
        return (shape.get('shape_type') or 'polygon').lower()

    def shapeTypeCounts(self, image_id: int) -> Dict[str, int]:
        """Return ``{shape_type: count}`` for one image's saved shapes."""
        counts: Dict[str, int] = {}
        for shape in self.annotations.get(image_id) or []:
            shape_type = self.shapeType(shape or {})
            counts[shape_type] = counts.get(shape_type, 0) + 1
        return counts

    def countShapes(
        self,
        image_id: int,
        label: Optional[str] = None,
        shape_type: Optional[str] = None,
    ) -> int:
        """Count shapes matching ``label`` and/or ``shape_type``.

        ``None`` means "any" for that dimension, so the shape-type filter can
        stand alone or narrow a specific label ("eyes that are keypoints").
        """
        count = 0
        for shape in self.annotations.get(image_id) or []:
            shape = shape or {}
            if label is not None and (shape.get('label') or '') != label:
                continue
            if (
                shape_type is not None
                and self.shapeType(shape) != shape_type
            ):
                continue
            count += 1
        return count

    def annotationState(self, image_id: int, minimum: int = 2) -> str:
        """Classify an image: 'none', 'has', or 'duplicate'.

        ``minimum`` is the instance count a label needs to count as a
        duplicate; the sidebar exposes it as an adjustable threshold.
        """
        counts = self.labelCounts(image_id)
        if not counts:
            return 'none'
        if any(n >= max(2, int(minimum)) for n in counts.values()):
            return 'duplicate'
        return 'has'


class ImageThumbnailDelegate(QStyledItemDelegate):
    """Custom delegate for rendering image thumbnails in grid view."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.thumb_size = DEFAULT_THUMBNAIL_SIZE
        self.padding = 8
        # The delegate paints its own tile, so it cannot rely on the
        # stylesheet.  It reads tokens from the active theme instead of the
        # fixed light-mode COLORS table, and MainWindow refreshes it when the
        # theme changes.
        self.theme: Theme = current_theme()
    
    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        # Get image data
        image = index.data(Qt.UserRole)
        if not image:
            return
        
        rect = option.rect
        
        theme = self.theme
        # Background
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(rect, QColor(theme.selection_bg))
            painter.setPen(QColor(theme.primary))
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(rect, QColor(theme.bg_tertiary))
        
        # Thumbnail area
        thumb_rect = QRect(
            rect.x() + self.padding,
            rect.y() + self.padding,
            self.thumb_size,
            self.thumb_size
        )
        
        # Draw thumbnail at its native (cached) size, centered, so painting
        # never re-scales the pixmap — this is the main grid-scroll cost.
        pixmap = index.data(Qt.DecorationRole)
        if pixmap and not pixmap.isNull():
            x = thumb_rect.x() + (thumb_rect.width() - pixmap.width()) // 2
            y = thumb_rect.y() + (thumb_rect.height() - pixmap.height()) // 2
            painter.drawPixmap(x, y, pixmap)
        else:
            # Placeholder
            painter.fillRect(thumb_rect, QColor(theme.bg_tertiary))
            painter.setPen(QColor(theme.text_muted))
            painter.drawText(thumb_rect, Qt.AlignCenter, "No Preview")
        
        # Filename
        text_rect = QRect(
            rect.x() + self.padding,
            thumb_rect.bottom() + 4,
            self.thumb_size,
            40
        )
        painter.setPen(QColor(theme.text_primary))
        painter.drawText(text_rect, Qt.AlignHCenter | Qt.TextWordWrap, image['filename'])
        
        # Dimensions
        if image.get('width') and image.get('height'):
            dim_text = f"{image['width']}x{image['height']}"
            painter.setPen(QColor(theme.text_muted))
            painter.drawText(text_rect.adjusted(0, 20, 0, 0), Qt.AlignHCenter, dim_text)
        
        # Split badge
        if image.get('split'):
            split_colors = {'train': COLORS['green_500'], 'val': COLORS['blue_500'], 'test': COLORS['purple_500']}
            color = split_colors.get(image['split'], COLORS['gray_500'])
            badge_rect = QRect(
                rect.right() - 60,
                rect.top() + 8,
                52, 20
            )
            painter.fillRect(badge_rect, QColor(color))
            painter.setPen(Qt.white)
            painter.drawText(badge_rect, Qt.AlignCenter, image['split'].upper())
        
        # Index badge (top-left, mirroring the split badge top-right)
        number = index.data(Qt.UserRole + 1)
        if number is not None:
            index_badge = QRect(
                rect.x() + self.padding,
                rect.y() + self.padding,
                28, 20
            )
            painter.fillRect(index_badge, QColor(theme.bg_tertiary))
            painter.setPen(QColor(theme.text_primary))
            painter.drawText(index_badge, Qt.AlignCenter, str(number))
        
        # Annotation indicator (bottom-right of the thumbnail)
        if image.get('has_annotation'):
            painter.setPen(QColor(theme.primary))
            painter.setFont(QFont("Arial", 10, QFont.Bold))
            painter.drawText(
                QRect(thumb_rect.right() - 20, thumb_rect.bottom() - 20, 20, 20),
                Qt.AlignCenter, "✓"
            )

        # "Last seen" marker: the image the project reopens on.
        if index.data(Qt.UserRole + 2):
            badge_rect = QRect(
                rect.x() + self.padding,
                rect.y() + self.padding + 24,
                62, 18
            )
            painter.fillRect(badge_rect, QColor(theme.primary))
            painter.setPen(Qt.white)
            painter.setFont(QFont("Arial", 8, QFont.Bold))
            painter.drawText(badge_rect, Qt.AlignCenter, "LAST SEEN")
    
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(self.thumb_size + self.padding * 2, self.thumb_size + self.padding * 2 + 60)


class ImageListDelegate(QStyledItemDelegate):
    """Compact text-only delegate for the list view."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.row_height = 26
        self.padding = 6
        self.theme: Theme = current_theme()

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        image = index.data(Qt.UserRole)
        if not image:
            return

        theme = self.theme
        rect = option.rect
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(rect, QColor(theme.selection_bg))
            painter.setPen(QColor(theme.primary))
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(rect, QColor(theme.bg_tertiary))

        number = index.data(Qt.UserRole + 1)
        text = f"{number}. {image['filename']}"
        painter.setPen(QColor(theme.text_primary))
        text_rect = QRect(
            rect.x() + self.padding,
            rect.y(),
            rect.width() - self.padding * 2,
            self.row_height,
        )
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, text)

        # "Last seen" marker: the image the project reopens on.
        if index.data(Qt.UserRole + 2):
            badge_rect = QRect(
                rect.right() - 78,
                rect.y() + 3,
                72, self.row_height - 6
            )
            painter.fillRect(badge_rect, QColor(theme.primary))
            painter.setPen(Qt.white)
            painter.setFont(QFont("Arial", 8, QFont.Bold))
            painter.drawText(badge_rect, Qt.AlignCenter, "LAST SEEN")

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(0, self.row_height)


class ImageFilterProxyModel(QSortFilterProxyModel):
    """Filter by filename, 1-based index number, and split."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._search = ""
        self._split = "All"
        self._annotation = "all"  # "all" | "has" | "none" | "duplicate"
        self._label = None        # a specific label name, or None for "Any"
        self._shape_type = None   # a LabelMe shape_type, or None for "Any"
        # Instance count that makes a label / shape type a "duplicate".
        self._duplicate_threshold = 2

    def setSearch(self, text: str):
        self._search = (text or "").strip().lower()
        self.invalidateFilter()

    def setSplit(self, split: str):
        self._split = split or "All"
        self.invalidateFilter()

    def setAnnotationFilter(self, category: str):
        self._annotation = category or "all"
        self.invalidateFilter()

    def setLabelFilter(self, label: Optional[str]):
        self._label = label or None
        self.invalidateFilter()

    def setShapeTypeFilter(self, shape_type: Optional[str]):
        self._shape_type = shape_type or None
        self.invalidateFilter()

    def setDuplicateThreshold(self, minimum: int):
        """Set the instance count required by the duplicate filter."""
        threshold = max(2, int(minimum))
        if threshold == self._duplicate_threshold:
            return
        self._duplicate_threshold = threshold
        self.invalidateFilter()

    def duplicateThreshold(self) -> int:
        return self._duplicate_threshold

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        model = self.sourceModel()
        index = model.index(source_row, 0, source_parent)
        image = model.data(index, Qt.UserRole)
        if not image:
            return False

        if self._split != "All" and image.get('split') != self._split.lower():
            return False

        if self._search:
            filename = (image.get('filename') or "").lower()
            if self._search in filename:
                return True
            # A numeric query matches the 1-based index number.
            if self._search.isdigit() and self._search == str(source_row + 1):
                return True
            return False

        if self._annotation != "all":
            state = model.annotationState(
                image['id'], self._duplicate_threshold
            )
            if self._annotation == "none" and state != "none":
                return False
            if self._annotation == "has" and state == "none":
                return False
            if self._annotation == "duplicate" and state != "duplicate":
                return False

        if self._label is not None or self._shape_type is not None:
            # A label and a shape type narrow each other; either can stand
            # alone. "Duplicate" keeps its per-label meaning, now per label+type.
            needed = (
                self._duplicate_threshold
                if self._annotation == "duplicate" else 1
            )
            count = model.countShapes(
                image['id'], self._label, self._shape_type
            )
            if count < needed:
                return False

        return True


class ImageSelectionView(QListView):
    """Image list view with an optional click-to-toggle selection mode.

    In selection mode a plain left click adds/removes the item instead of
    replacing the whole selection, so a batch can be built without holding
    Ctrl.  Double click still opens the image and leaves the set untouched.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._select_mode = False
        # Tracks the plain-click toggle so a following double-click can undo
        # it before opening the image.
        self._last_press_index = None
        self._last_press_plain = False

    def setSelectMode(self, enabled: bool):
        self._select_mode = bool(enabled)

    def isSelectMode(self) -> bool:
        return self._select_mode

    def mousePressEvent(self, event):
        if self._select_mode and event.button() == Qt.MouseButton.LeftButton:
            index = self.indexAt(event.position().toPoint())
            self._last_press_index = None
            self._last_press_plain = False
            if not index.isValid():
                self.selectionModel().clearSelection()
                return
            modifiers = event.modifiers()
            if modifiers & (
                Qt.KeyboardModifier.ControlModifier
                | Qt.KeyboardModifier.ShiftModifier
            ):
                super().mousePressEvent(event)
                return
            self.selectionModel().select(
                index,
                QItemSelectionModel.SelectionFlag.Toggle
                | QItemSelectionModel.SelectionFlag.Rows,
            )
            self._last_press_index = index
            self._last_press_plain = True
            return
        self._last_press_index = None
        self._last_press_plain = False
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._select_mode and event.button() == Qt.MouseButton.LeftButton:
            index = self.indexAt(event.position().toPoint())
            if index.isValid():
                # Undo the plain-click toggle that the preceding press applied,
                # then open the image without disturbing the rest of the set.
                if self._last_press_plain and index == self._last_press_index:
                    self.selectionModel().select(
                        index,
                        QItemSelectionModel.SelectionFlag.Toggle
                        | QItemSelectionModel.SelectionFlag.Rows,
                    )
                self.doubleClicked.emit(index)
                return
        super().mouseDoubleClickEvent(event)


class ImageGridWidget(QWidget):
    """Sidebar widget with image grid/list view."""
    
    imageSelected = Signal(int)          # image_id
    imageDoubleClicked = Signal(int)     # image_id
    selectionChanged = Signal(list)      # list of selected image_ids
    # Bulk actions requested from the grid's context menu.
    splitReassignRequested = Signal(list, object)   # image_ids, split|None
    deleteImagesRequested = Signal(list)            # image_ids
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.project_id: Optional[int] = None
        self.view_mode = "grid"  # "grid" or "list"
        self._current_image_id: Optional[int] = None
        self._select_mode = False
        
        self.setupUI()
    
    def setupUI(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        
        # Header
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(8, 4, 8, 4)
        
        # View mode toggle
        self.grid_btn = QPushButton()
        self.grid_btn.setCheckable(True)
        self.grid_btn.setChecked(True)
        self.grid_btn.setToolTip("Grid View")
        grid_icon = themed_icon("grid.svg", size=16)
        if not grid_icon.isNull():
            self.grid_btn.setIcon(grid_icon)
        self.grid_btn.clicked.connect(lambda: self.setViewMode("grid"))
        
        self.list_btn = QPushButton()
        self.list_btn.setCheckable(True)
        self.list_btn.setToolTip("List View")
        list_icon = themed_icon("list.svg", size=16)
        if not list_icon.isNull():
            self.list_btn.setIcon(list_icon)
        self.list_btn.clicked.connect(lambda: self.setViewMode("list"))
        
        header_layout.addWidget(QLabel("Images"))
        header_layout.addStretch()
        header_layout.addWidget(self.grid_btn)
        header_layout.addWidget(self.list_btn)
        
        layout.addWidget(header)
        
        # Filter/Search
        filter_layout = QHBoxLayout()
        
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search by name or index...")
        self.search_input.textChanged.connect(self.filterImages)
        filter_layout.addWidget(self.search_input)
        
        self.split_filter = QComboBox()
        self.split_filter.addItems(["All", "train", "val", "test"])
        self.split_filter.currentTextChanged.connect(self._onFilterComboChanged)
        filter_layout.addWidget(self.split_filter)
        
        self.overlay_check = QPushButton()
        self.overlay_check.setCheckable(True)
        self.overlay_check.setChecked(True)
        self.overlay_check.setToolTip("Show Labels")
        self.overlay_check.setText("Show Labels")
        self.overlay_check.toggled.connect(self._onOverlayToggled)
        filter_layout.addWidget(self.overlay_check)
        
        layout.addLayout(filter_layout)
        
        # Annotation-state filter (has / no / duplicate labels, per-label)
        annot_layout = QHBoxLayout()
        
        self.annotation_filter = QComboBox()
        self.annotation_filter.addItem("All images", "all")
        self.annotation_filter.addItem("Has labels", "has")
        self.annotation_filter.addItem("No labels", "none")
        self.annotation_filter.addItem("Duplicate labels", "duplicate")
        self.annotation_filter.currentIndexChanged.connect(self._onAnnotationFilterChanged)
        annot_layout.addWidget(self.annotation_filter)
        
        self.label_filter = QComboBox()
        self.label_filter.addItem("Any label", None)
        self.label_filter.setEnabled(False)
        self.label_filter.currentIndexChanged.connect(self._onFilterComboChanged)
        annot_layout.addWidget(self.label_filter)
        
        # Duplicate threshold: how many instances of the chosen label / shape
        # type an image needs before the "Duplicate labels" filter keeps it.
        self.duplicate_threshold = QSpinBox()
        self.duplicate_threshold.setRange(2, 999)
        self.duplicate_threshold.setValue(2)
        self.duplicate_threshold.setPrefix("≥ ")
        self.duplicate_threshold.setFixedWidth(68)
        self.duplicate_threshold.setToolTip(
            "Show images where the matching label or shape type appears at "
            "least this many times"
        )
        self.duplicate_threshold.setEnabled(False)
        self.duplicate_threshold.valueChanged.connect(
            self._onDuplicateThresholdChanged
        )
        annot_layout.addWidget(self.duplicate_threshold)
        
        layout.addLayout(annot_layout)
        
        # Shape-type filter: works alone or narrows the chosen label, e.g.
        # "eyes that are keypoints" rather than "images with eyes".
        self.shape_filter = QComboBox()
        for text, value in SHAPE_TYPE_FILTERS:
            self.shape_filter.addItem(text, value)
        self.shape_filter.setToolTip(
            "Show images containing this shape type; combines with the label"
        )
        self.shape_filter.currentIndexChanged.connect(self._onFilterComboChanged)
        layout.addWidget(self.shape_filter)
        
        # Image list view
        self.list_view = ImageSelectionView()
        self.list_view.setViewMode(QListView.IconMode)
        self.list_view.setMovement(QListView.Static)
        self.list_view.setResizeMode(QListView.Adjust)
        self.list_view.setSpacing(8)
        self.list_view.setUniformItemSizes(True)
        self.list_view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        # ScrollPerPixel keeps a stable pixel-based wheel step after the
        # grid <-> list delegate swap. ScrollPerItem collapses singleStep to 1
        # when uniformItemSizes is re-applied, making wheel scrolling crawl.
        self.list_view.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.grid_delegate = ImageThumbnailDelegate()
        self.list_delegate = ImageListDelegate()
        self.list_view.setItemDelegate(self.grid_delegate)
        # Right-click actions for the selected images (split / delete).
        self.list_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_view.customContextMenuRequested.connect(
            self._showContextMenu
        )
        
        # Model
        self.model = ImageGridModel()
        self.proxy_model = ImageFilterProxyModel()
        self.proxy_model.setSourceModel(self.model)
        self.list_view.setModel(self.proxy_model)
        
        # Connect signals
        self.list_view.clicked.connect(self.onItemClicked)
        self.list_view.doubleClicked.connect(self.onItemDoubleClicked)
        self.list_view.selectionModel().selectionChanged.connect(self.onSelectionChanged)
        
        layout.addWidget(self.list_view)
    
    def setImages(self, images: List[Dict]):
        """Set images to display."""
        previous_project = self.project_id
        self.model.setImages(images)
        self.project_id = images[0]['project_id'] if images else None
        self._current_image_id = None
        # A filter carried over from another project would silently hide its
        # images (e.g. "Point" on a project annotated with boxes only).
        if previous_project is not None and previous_project != self.project_id:
            self._resetShapeFilter()
            self._resetDuplicateThreshold()

    def _resetShapeFilter(self):
        """Return the shape-type filter to "Any shape type"."""
        self.shape_filter.blockSignals(True)
        self.shape_filter.setCurrentIndex(0)
        self.shape_filter.blockSignals(False)

    def _resetDuplicateThreshold(self):
        """Return the duplicate filter to its default of two instances."""
        self.duplicate_threshold.blockSignals(True)
        self.duplicate_threshold.setValue(2)
        self.duplicate_threshold.blockSignals(False)
        self.proxy_model.setDuplicateThreshold(2)

    def setImageFetcher(self, fetcher):
        """Set an on-demand image fetch callback for remote projects."""
        self.model.setImageFetcher(fetcher)

    def setPrefetchRequest(self, request):
        """Set a background prefetch callback so painting never blocks."""
        self.model.setPrefetchRequest(request)

    def setThumbnailRequest(self, request):
        """Set a background decode callback for local/DB thumbnails."""
        self.model.setThumbnailRequest(request)

    def updateImageMetadata(self, rows):
        """Refresh grid image rows in place (dimensions, annotated flag)."""
        changed = self.model.updateImageMetadata(rows)
        if changed:
            self.list_view.viewport().update()
        return changed

    def setThumbnailSize(self, size: int):
        """Resize grid tiles and drop cached pixmaps so they rebuild.

        The size is part of the on-disk cache key, so a change simply misses
        the old entries instead of painting mismatched pixmaps.
        """
        size = int(size)
        if size not in THUMBNAIL_SIZE_PRESETS:
            size = DEFAULT_THUMBNAIL_SIZE
        if (self.model.thumbnail_size.width() == size
                and self.grid_delegate.thumb_size == size):
            return
        self.model.thumbnail_size = QSize(size, size)
        self.grid_delegate.thumb_size = size
        self.model.thumbnails.clear()
        self.model.overlays.clear()
        self.model._thumb_failures.clear()
        # The delegate's sizeHint changed, so the view must lay its tiles out
        # again rather than keep the old grid metrics. Reset drops the current
        # index, so restore the open image afterwards.
        current = self._current_image_id
        self.list_view.reset()
        if current is not None:
            self.revealImage(current)
        self.list_view.viewport().update()

    def onThumbnailDecoded(self, image_id: int, pixmap):
        """Store a background-decoded thumbnail and repaint its row."""
        self.model.setDecodedThumbnail(image_id, pixmap)

    def onThumbnailDecodeFailed(self, image_id: int):
        """Mark a failed decode so the grid stops retrying it."""
        self.model.markThumbnailFailed(image_id)

    def invalidateThumbnail(self, image_id: int):
        """Drop a cached thumbnail and repaint that row (after a fetch)."""
        self.model.invalidateThumbnail(image_id)
        for row in range(self.proxy_model.rowCount()):
            proxy_idx = self.proxy_model.index(row, 0)
            source_idx = self.proxy_model.mapToSource(proxy_idx)
            image = self.model.getImage(source_idx.row())
            if image and image['id'] == image_id:
                self.model.dataChanged.emit(
                    source_idx, source_idx, [Qt.DecorationRole]
                )
                return

    def setAnnotationData(
        self,
        annotations: Optional[Dict[int, List[dict]]] = None,
        label_colors: Optional[Dict[str, str]] = None,
        label_visibility: Optional[Dict[str, bool]] = None,
    ):
        """Feed annotation shapes and label metadata into the grid model."""
        self.model.setAnnotationData(
            annotations=annotations,
            label_colors=label_colors,
            label_visibility=label_visibility,
        )
        if label_colors is not None:
            self._refreshFilterCombos()
        self.proxy_model.invalidateFilter()
        # Re-select the current image: annotation changes (save/import/auto) also
        # reset the view's current index via the re-filter above.
        if self._current_image_id is not None:
            self.revealImage(self._current_image_id)
        self.list_view.viewport().update()

    def _labelImageCounts(self) -> Dict[str, int]:
        """Images containing at least one shape of each label.

        Computed once per filter refresh so the dropdown can show ``car (3)``
        without a per-row scan.
        """
        counts: Dict[str, int] = {}
        for shapes in self.model.annotations.values():
            seen = set()
            for shape in shapes or []:
                label = (shape or {}).get('label') or ''
                if label and label not in seen:
                    seen.add(label)
                    counts[label] = counts.get(label, 0) + 1
        return counts

    def _refreshFilterCombos(self):
        """Populate the per-label filter and gate both dependent combos."""
        current = self.label_filter.currentData()
        counts = self._labelImageCounts()
        self.label_filter.blockSignals(True)
        self.label_filter.clear()
        self.label_filter.addItem("Any label", None)
        for label in sorted(self.model.label_colors.keys()):
            count = counts.get(label, 0)
            text = f"{label} ({count})" if count else label
            self.label_filter.addItem(text, label)
        if current is not None:
            index = self.label_filter.findData(current)
            if index >= 0:
                self.label_filter.setCurrentIndex(index)
        self.label_filter.blockSignals(False)

        category = self.annotation_filter.currentData()
        self.label_filter.setEnabled(category in ("has", "duplicate"))
        self.duplicate_threshold.setEnabled(category == "duplicate")
        # "No labels" can never contain a shape, so a stale type filter would
        # silently hide every row. Reset it instead of leaving it dead.
        self.shape_filter.setEnabled(category != "none")
        if category == "none" and self.shape_filter.currentIndex() != 0:
            self.shape_filter.blockSignals(True)
            self.shape_filter.setCurrentIndex(0)
            self.shape_filter.blockSignals(False)

    def applyLabelDuplicateFilter(self, label: str, minimum: int = 2):
        """Drive the sidebar to "images with ≥N of this label"."""
        if not label:
            return
        minimum = max(2, int(minimum))
        self.annotation_filter.blockSignals(True)
        self.annotation_filter.setCurrentIndex(
            self.annotation_filter.findData("duplicate")
        )
        self.annotation_filter.blockSignals(False)
        self.duplicate_threshold.blockSignals(True)
        self.duplicate_threshold.setValue(minimum)
        self.duplicate_threshold.blockSignals(False)
        self._refreshFilterCombos()
        self.label_filter.blockSignals(True)
        self.label_filter.setCurrentIndex(self.label_filter.findData(label))
        self.label_filter.blockSignals(False)
        self.proxy_model.setDuplicateThreshold(minimum)
        self.filterImages()
        self.list_view.setFocus()

    def _onAnnotationFilterChanged(self, *args):
        """Gate the dependent combos for the new category, then re-filter."""
        self._refreshFilterCombos()
        self.filterImages()
        self.list_view.setFocus()

    def _onFilterComboChanged(self, *args):
        """Re-filter after a split/label combo change and return arrow keys to."""
        self.filterImages()
        self.list_view.setFocus()

    def _onDuplicateThresholdChanged(self, value: int):
        """Apply a new duplicate instance threshold and re-filter."""
        self.proxy_model.setDuplicateThreshold(value)
        self.filterImages()
        self.list_view.setFocus()

    def _onOverlayToggled(self, checked: bool):
        self.model.setShowOverlays(checked)

    def invalidateOverlay(self, image_id: int):
        """Refresh a single image's overlay (e.g. after saving its annotation)."""
        self.model.invalidateOverlay(image_id)
        self.list_view.viewport().update()
    
    def clear(self):
        """Clear all images."""
        self.model.setImages([])
        self.project_id = None
        self._resetShapeFilter()
        self._resetDuplicateThreshold()
    
    def refreshTheme(self):
        """Re-read the theme for the delegates and re-tint the view toggles.

        The tiles are painted by hand, so a stylesheet change does not reach
        them; the cached overlay pixmaps are cleared so they are rebuilt with
        the new surface colour.
        """
        theme = current_theme()
        self.grid_delegate.theme = theme
        self.list_delegate.theme = theme
        self.model.overlays.clear()
        grid_icon = themed_icon("grid.svg", size=16)
        if not grid_icon.isNull():
            self.grid_btn.setIcon(grid_icon)
        list_icon = themed_icon("list.svg", size=16)
        if not list_icon.isNull():
            self.list_btn.setIcon(list_icon)
        self.list_view.viewport().update()

    def setViewMode(self, mode: str):
        """Set view mode (grid or list)."""
        self.view_mode = mode
        self.grid_btn.setChecked(mode == "grid")
        self.list_btn.setChecked(mode == "list")
        
        if mode == "grid":
            self.list_view.setViewMode(QListView.IconMode)
            self.list_view.setFlow(QListView.LeftToRight)
            self.list_view.setWrapping(True)
            self.list_view.setSpacing(8)
            self.list_view.setUniformItemSizes(True)
            self.list_view.setItemDelegate(self.grid_delegate)
        else:
            self.list_view.setViewMode(QListView.ListMode)
            self.list_view.setFlow(QListView.TopToBottom)
            self.list_view.setWrapping(False)
            self.list_view.setSpacing(2)
            self.list_view.setUniformItemSizes(True)
            self.list_view.setItemDelegate(self.list_delegate)

    def filterImages(self):
        """Filter images by search text, split, and annotation state."""
        self.proxy_model.setSearch(self.search_input.text())
        self.proxy_model.setSplit(self.split_filter.currentText())
        self.proxy_model.setAnnotationFilter(self.annotation_filter.currentData())
        # A disabled combo must not keep filtering in the background: its old
        # choice is remembered for when the category makes it usable again.
        self.proxy_model.setLabelFilter(
            self.label_filter.currentData()
            if self.label_filter.isEnabled() else None
        )
        self.proxy_model.setShapeTypeFilter(
            self.shape_filter.currentData()
            if self.shape_filter.isEnabled() else None
        )
        self.proxy_model.setDuplicateThreshold(
            self.duplicate_threshold.value()
        )
        # Keep the current image selected: a filter change resets the view's
        # current index, which would otherwise leave no image highlighted.
        if self._current_image_id is not None:
            self.revealImage(self._current_image_id)
    
    def onItemClicked(self, index: QModelIndex):
        """Handle single click."""
        # Selection mode clicks are consumed by the view, but guard here too so
        # a stray programmatic click can never load an image while picking.
        if self._select_mode:
            return
        proxy_index = self.proxy_model.mapToSource(index)
        image = self.model.getImage(proxy_index.row())
        if image:
            self.imageSelected.emit(image['id'])
    
    def onItemDoubleClicked(self, index: QModelIndex):
        """Handle double click."""
        proxy_index = self.proxy_model.mapToSource(index)
        image = self.model.getImage(proxy_index.row())
        if image:
            self.imageDoubleClicked.emit(image['id'])
    
    def onSelectionChanged(self):
        """Handle selection change."""
        selected = self.list_view.selectionModel().selectedRows()
        image_ids = []
        for idx in selected:
            proxy_idx = self.proxy_model.mapToSource(idx)
            image = self.model.getImage(proxy_idx.row())
            if image:
                image_ids.append(image['id'])
        self.selectionChanged.emit(image_ids)
    
    def setSelectMode(self, enabled: bool):
        """Toggle click-to-toggle image selection (does not open images)."""
        self._select_mode = bool(enabled)
        self.list_view.setSelectMode(self._select_mode)

    def isSelectMode(self) -> bool:
        return self._select_mode

    def getSelectedImageIds(self) -> List[int]:
        """Get currently selected image IDs."""
        selected = self.list_view.selectionModel().selectedRows()
        image_ids = []
        for idx in selected:
            proxy_idx = self.proxy_model.mapToSource(idx)
            image = self.model.getImage(proxy_idx.row())
            if image:
                image_ids.append(image['id'])
        return image_ids

    def _contextTargets(self, index: QModelIndex) -> List[int]:
        """Image ids a context-menu action should apply to.

        The grid selection when the clicked row is part of it, otherwise just
        the clicked image, so right-clicking an unselected tile acts on it.
        """
        proxy_idx = self.proxy_model.mapToSource(index)
        image = self.model.getImage(proxy_idx.row())
        if not image:
            return []
        selected = self.getSelectedImageIds()
        if image['id'] in selected:
            return selected
        return [image['id']]

    def _showContextMenu(self, pos):
        """Offer bulk split/delete actions for the clicked image(s)."""
        index = self.list_view.indexAt(pos)
        if not index.isValid():
            return
        image_ids = self._contextTargets(index)
        if not image_ids:
            return

        menu = QMenu(self.list_view)
        split_menu = menu.addMenu(
            f"Assign split ({len(image_ids)} image(s))"
        )
        for label, value in (("train", "train"), ("val", "val"),
                             ("test", "test")):
            action = split_menu.addAction(label)
            action.triggered.connect(
                lambda checked=False, v=value, ids=list(image_ids):
                    self.splitReassignRequested.emit(ids, v)
            )
        split_menu.addSeparator()
        clear_action = split_menu.addAction("Unassigned")
        clear_action.triggered.connect(
            lambda checked=False, ids=list(image_ids):
                self.splitReassignRequested.emit(ids, None)
        )
        menu.addSeparator()
        delete_action = menu.addAction(f"Delete {len(image_ids)} image(s)…")
        delete_action.triggered.connect(
            lambda checked=False, ids=list(image_ids):
                self.deleteImagesRequested.emit(ids)
        )
        menu.exec(self.list_view.viewport().mapToGlobal(pos))
    
    def setSelectedIndices(self, indices: List[int]):
        """Set selected indices."""
        self.list_view.selectionModel().clearSelection()
        for i, image in enumerate(self.model.images):
            if image['id'] in indices:
                proxy_idx = self.proxy_model.mapFromSource(self.model.index(i))
                self.list_view.selectionModel().select(
                    proxy_idx,
                    QItemSelectionModel.SelectionFlag.Select
                    | QItemSelectionModel.SelectionFlag.Rows,
                )

    def visibleImageIds(self) -> List[int]:
        """Image ids in display order, honouring the active filter."""
        ids = []
        for row in range(self.proxy_model.rowCount()):
            proxy_idx = self.proxy_model.index(row, 0)
            source_idx = self.proxy_model.mapToSource(proxy_idx)
            image = self.model.getImage(source_idx.row())
            if image:
                ids.append(image['id'])
        return ids

    def revealImage(self, image_id: int):
        """Select an image and scroll it into view."""
        self._current_image_id = image_id
        for row in range(self.proxy_model.rowCount()):
            proxy_idx = self.proxy_model.index(row, 0)
            source_idx = self.proxy_model.mapToSource(proxy_idx)
            image = self.model.getImage(source_idx.row())
            if image and image['id'] == image_id:
                # Selection mode must not set the current index: that would
                # replace the multi-selection every time autosave refreshes.
                if not self._select_mode:
                    self.list_view.setCurrentIndex(proxy_idx)
                self.list_view.scrollTo(
                    proxy_idx, self.list_view.ScrollHint.EnsureVisible
                )
                return

    def setLastSeen(self, image_id: Optional[int]):
        """Mark which image the project reopens on."""
        self.model.setLastSeen(image_id)
        self.list_view.viewport().update()