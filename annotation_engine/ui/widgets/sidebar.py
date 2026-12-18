"""
AnnotationEngine Desktop - Sidebar Widget
"""
from typing import List, Dict

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QToolBar, QMenu
)
from PySide6.QtCore import Signal, Slot, Qt
from PySide6.QtGui import QIcon, QAction

from annotation_engine.ui.widgets.image_grid import ImageGridWidget


class SidebarWidget(QWidget):
    """Main sidebar containing image grid and controls."""
    
    imageSelected = Signal(int)
    imageDoubleClicked = Signal(int)
    selectionChanged = Signal(list)
    splitReassignRequested = Signal(list, object)   # image_ids, split|None
    deleteImagesRequested = Signal(list)            # image_ids
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setupUI()
    
    def setupUI(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Image grid
        self.image_grid = ImageGridWidget(self)
        self.image_grid.imageSelected.connect(self.imageSelected)
        self.image_grid.imageDoubleClicked.connect(self.imageDoubleClicked)
        self.image_grid.selectionChanged.connect(self.selectionChanged)
        self.image_grid.splitReassignRequested.connect(
            self.splitReassignRequested
        )
        self.image_grid.deleteImagesRequested.connect(
            self.deleteImagesRequested
        )
        
        layout.addWidget(self.image_grid)
    
    def refreshTheme(self):
        """Forward a theme change to the grid, which paints its own tiles."""
        self.image_grid.refreshTheme()

    def setImages(self, images: List[Dict]):
        """Set images in grid."""
        self.image_grid.setImages(images)

    def setImageFetcher(self, fetcher):
        """Set an on-demand image fetch callback for remote (SSH) projects."""
        self.image_grid.setImageFetcher(fetcher)

    def setPrefetchRequest(self, request):
        """Set a background prefetch callback so painting never blocks."""
        self.image_grid.setPrefetchRequest(request)

    def setThumbnailRequest(self, request):
        """Set a background decode callback for local/DB thumbnails."""
        self.image_grid.setThumbnailRequest(request)

    def setThumbnailSize(self, size: int):
        """Resize grid tiles (settings)."""
        self.image_grid.setThumbnailSize(size)

    def updateImageField(self, image_ids, field: str, value):
        """Apply an in-place edit to the matching grid rows."""
        return self.image_grid.model.updateImageField(
            image_ids, field, value
        )

    def updateImageMetadata(self, rows):
        """Refresh grid image rows in place (dimensions, annotated flag)."""
        return self.image_grid.updateImageMetadata(rows)

    def onThumbnailDecoded(self, image_id: int, pixmap):
        """Store a background-decoded thumbnail and repaint its row."""
        self.image_grid.onThumbnailDecoded(image_id, pixmap)

    def onThumbnailDecodeFailed(self, image_id: int):
        """Mark a failed decode so the grid stops retrying it."""
        self.image_grid.onThumbnailDecodeFailed(image_id)

    def invalidateThumbnail(self, image_id: int):
        """Drop a cached thumbnail so it is regenerated from the local file."""
        self.image_grid.invalidateThumbnail(image_id)

    def setAnnotationData(
        self,
        annotations: Dict[int, List[dict]] = None,
        label_colors: Dict[str, str] = None,
        label_visibility: Dict[str, bool] = None,
    ):
        """Feed annotation shapes and label metadata into the grid."""
        self.image_grid.setAnnotationData(
            annotations=annotations,
            label_colors=label_colors,
            label_visibility=label_visibility,
        )

    def invalidateOverlay(self, image_id: int):
        """Refresh a single image's overlay."""
        self.image_grid.invalidateOverlay(image_id)
    
    def clear(self):
        """Clear images."""
        self.image_grid.clear()
    
    def getSelectedImageIds(self) -> List[int]:
        """Get selected image IDs."""
        return self.image_grid.getSelectedImageIds()

    def setSelectMode(self, enabled: bool):
        """Click-to-toggle image selection mode on the grid."""
        self.image_grid.setSelectMode(enabled)

    def isSelectMode(self) -> bool:
        return self.image_grid.isSelectMode()
    
    def setSelectedIndices(self, indices: List[int]):
        """Set selected indices."""
        self.image_grid.setSelectedIndices(indices)

    def visibleImageIds(self) -> List[int]:
        """Image ids in display order, honouring the active filter."""
        return self.image_grid.visibleImageIds()

    def revealImage(self, image_id: int):
        """Select an image and scroll it into view."""
        self.image_grid.revealImage(image_id)

    def setLastSeen(self, image_id: int):
        """Mark which image the project reopens on."""
        self.image_grid.setLastSeen(image_id)