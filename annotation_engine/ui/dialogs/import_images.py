"""
AnnotationEngine Desktop - Import Images Dialog
"""
import shutil
from pathlib import Path
from typing import List, Optional

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QFileDialog, QComboBox, QCheckBox, QListWidget,
    QMessageBox, QFormLayout
)
from PySide6.QtCore import QSettings

from annotation_engine.config import SUPPORTED_IMAGE_FORMATS
from annotation_engine.core.database import (
    add_image, get_project, get_project_backup, next_available_relative_path,
)
from annotation_engine.ui.theme import set_role


class ImportImagesDialog(QDialog):
    """Dialog for importing images into a project."""
    
    def __init__(self, parent=None, project_id=None):
        super().__init__(parent)
        
        self.project_id = project_id
        self.selected_files: List[str] = []
        self.selected_folder: Optional[str] = None
        
        self.setWindowTitle("Import Images")
        self.setModal(True)
        self.resize(600, 500)
        
        self.setupUI()
    
    def setupUI(self):
        layout = QVBoxLayout(self)
        
        # Source selection
        source_group = QGroupBox("Source")
        source_layout = QVBoxLayout(source_group)
        
        # Files
        files_layout = QHBoxLayout()
        files_btn = QPushButton("Select Files...")
        files_btn.clicked.connect(self.selectFiles)
        files_layout.addWidget(files_btn)
        
        self.files_label = QLabel("No files selected")
        files_layout.addWidget(self.files_label)
        files_layout.addStretch()
        source_layout.addLayout(files_layout)
        
        # Folder
        folder_layout = QHBoxLayout()
        folder_btn = QPushButton("Select Folder...")
        folder_btn.clicked.connect(self.selectFolder)
        folder_layout.addWidget(folder_btn)
        
        self.folder_label = QLabel("No folder selected")
        folder_layout.addWidget(self.folder_label)
        folder_layout.addStretch()
        source_layout.addLayout(folder_layout)
        
        layout.addWidget(source_group)
        
        # Options
        options_group = QGroupBox("Options")
        options_layout = QFormLayout(options_group)
        
        self.split_combo = QComboBox()
        self.split_combo.addItem("None", None)
        self.split_combo.addItem("train", "train")
        self.split_combo.addItem("val", "val")
        self.split_combo.addItem("test", "test")
        # Seed from Settings; the stored value is "" for "unassigned".
        try:
            default_split = QSettings().value("default_split", "")
        except Exception:
            default_split = ""
        index = self.split_combo.findData(default_split or None)
        if index >= 0:
            self.split_combo.setCurrentIndex(index)
        options_layout.addRow("Default Split:", self.split_combo)
        
        self.recursive_check = QCheckBox("Include subfolders (for folder import)")
        self.recursive_check.setChecked(True)
        options_layout.addRow(self.recursive_check)

        # Backup: copy the file into <project>/images, or store the bytes in
        # the database. Seeded from the project so the choice sticks.
        self.backup_check = QCheckBox(
            "Copy imported images into the project folder"
        )
        try:
            self.backup_check.setChecked(get_project_backup(self.project_id))
        except Exception:
            self.backup_check.setChecked(True)
        self.backup_check.toggled.connect(self._onBackupToggled)
        options_layout.addRow(self.backup_check)

        self.backup_hint = QLabel(
            "Applies to this import only. Images are stored in the database "
            "and can be written to the folder later with the Backup toggle "
            "in the toolbar."
        )
        self.backup_hint.setWordWrap(True)
        set_role(self.backup_hint, "muted")
        self.backup_hint.setVisible(not self.backup_check.isChecked())
        options_layout.addRow(self.backup_hint)
        
        layout.addWidget(options_group)
        
        # Preview
        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        
        self.preview_list = QListWidget()
        self.preview_list.setMaximumHeight(200)
        preview_layout.addWidget(self.preview_list)
        
        layout.addWidget(preview_group)
        
        # Buttons
        buttons = QHBoxLayout()
        buttons.addStretch()
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        
        self.import_btn = QPushButton("Import")
        self.import_btn.setDefault(True)
        self.import_btn.setEnabled(False)
        self.import_btn.clicked.connect(self.doImport)
        buttons.addWidget(self.import_btn)
        
        layout.addLayout(buttons)
    
    def selectFiles(self):
        """Select image files."""
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Images", str(Path.home()),
            f"Images ({' '.join(f'*{ext}' for ext in SUPPORTED_IMAGE_FORMATS)})"
        )
        if files:
            self.selected_files = files
            self.selected_folder = None
            self.updatePreview()
            self.import_btn.setEnabled(True)
    
    def selectFolder(self):
        """Select image folder."""
        folder = QFileDialog.getExistingDirectory(
            self, "Select Folder", str(Path.home())
        )
        if folder:
            self.selected_folder = folder
            self.selected_files = []
            self.updatePreview()
            self.import_btn.setEnabled(True)
    
    def updatePreview(self):
        """Update preview list."""
        self.preview_list.clear()
        
        if self.selected_files:
            for f in self.selected_files[:50]:
                self.preview_list.addItem(f)
            if len(self.selected_files) > 50:
                self.preview_list.addItem(f"... and {len(self.selected_files) - 50} more")
        elif self.selected_folder:
            # Scan folder
            folder = Path(self.selected_folder)
            recursive = self.recursive_check.isChecked()
            pattern = "**/*" if recursive else "*"
            count = 0
            for ext in SUPPORTED_IMAGE_FORMATS:
                for f in folder.glob(f"{pattern}{ext}"):
                    if count < 50:
                        self.preview_list.addItem(str(f.relative_to(folder)))
                    count += 1
            if count > 50:
                self.preview_list.addItem(f"... and {count - 50} more")
            self.preview_list.addItem(f"Total: {count} images")
    
    def _onBackupToggled(self, enabled: bool):
        """Show the storage hint only when backup is off."""
        if hasattr(self, "backup_hint"):
            self.backup_hint.setVisible(not enabled)

    def doImport(self):
        """Perform the import."""
        if not self.project_id:
            return
        
        project = get_project(self.project_id)
        if not project:
            return
        
        base_path = Path(project['base_path'])
        images_dir = base_path / 'images'
        backup = self.backup_check.isChecked()
        if backup:
            images_dir.mkdir(parents=True, exist_ok=True)
        
        # Get files to import
        files_to_import = []
        if self.selected_files:
            files_to_import = [Path(f) for f in self.selected_files]
        elif self.selected_folder:
            folder = Path(self.selected_folder)
            recursive = self.recursive_check.isChecked()
            pattern = "**/*" if recursive else "*"
            for ext in SUPPORTED_IMAGE_FORMATS:
                files_to_import.extend(folder.glob(f"{pattern}{ext}"))
        
        if not files_to_import:
            return
        
        # Import each file
        split = self.split_combo.currentData()  # None when "None" is chosen
        imported = 0
        failed = 0
        errors = []
        
        for src_path in files_to_import:
            try:
                if backup:
                    relative = next_available_relative_path(
                        self.project_id, src_path.name, base_path=base_path
                    )
                    dst_path = base_path / relative
                    dst_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_path, dst_path)

                    from PIL import Image
                    with Image.open(dst_path) as img:
                        width, height = img.size
                    file_size = dst_path.stat().st_size

                    add_image(
                        self.project_id,
                        dst_path.name,
                        relative,
                        width, height, file_size, split,
                    )
                else:
                    # No copy: store the bytes in the database. The file is
                    # read once and verified before the row is written, so a
                    # corrupt source never becomes a broken row.
                    data = src_path.read_bytes()
                    from PIL import Image
                    import io
                    with Image.open(io.BytesIO(data)) as img:
                        img.load()
                        width, height = img.size

                    relative = next_available_relative_path(
                        self.project_id, src_path.name, base_path=base_path
                    )
                    add_image(
                        self.project_id,
                        Path(relative).name,
                        relative,
                        width, height, len(data), split,
                        storage='db', data=data,
                    )
                
                imported += 1
            except Exception as e:
                failed += 1
                errors.append(f"{src_path.name}: {e}")
        
        message = f"Successfully imported {imported} images."
        if failed:
            message += f"\n{failed} file(s) could not be imported."
            message += "\n\n" + "\n".join(errors[:10])
            if len(errors) > 10:
                message += f"\n… and {len(errors) - 10} more"
        QMessageBox.information(self, "Import Complete", message)
        self.accept()