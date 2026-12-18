"""
AnnotationEngine Desktop - Settings Dialog
"""
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QFormLayout, QLabel,
    QLineEdit, QPushButton, QComboBox, QSpinBox, QCheckBox,
    QTabWidget, QWidget, QHBoxLayout, QMessageBox
)

from PySide6.QtCore import QSettings

from annotation_engine.core.database import (
    clean_database, get_setting, set_setting,
)
from annotation_engine.config import (
    DEFAULT_IMPORT_SPLIT, DEFAULT_THUMBNAIL_SIZE, THUMBNAIL_SIZE_PRESETS,
)
from annotation_engine.utils.encryption import EncryptionManager
from annotation_engine.ui.theme import (
    THEME_CHOICES, THEME_SETTING_KEY, ThemeManager, set_role,
)


class SettingsDialog(QDialog):
    """Settings dialog."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.resize(500, 400)
        
        self.encryption = EncryptionManager()
        self.setupUI()
        self.loadSettings()
    
    def setupUI(self):
        layout = QVBoxLayout(self)
        
        tabs = QTabWidget()
        
        # General tab
        general = QWidget()
        general_layout = QFormLayout(general)
        
        self.theme_combo = QComboBox()
        for value, label in THEME_CHOICES:
            self.theme_combo.addItem(label, value)
        general_layout.addRow("Theme:", self.theme_combo)
        
        self.auto_save = QSpinBox()
        self.auto_save.setRange(0, 300)
        self.auto_save.setValue(30)
        self.auto_save.setSuffix(" seconds (0 = disabled)")
        general_layout.addRow("Auto-save interval:", self.auto_save)
        
        self.thumbnail_size = QComboBox()
        for size in THUMBNAIL_SIZE_PRESETS:
            self.thumbnail_size.addItem(f"{size} px", size)
        self.thumbnail_size.setToolTip(
            "Edge length of the image-grid thumbnails."
        )
        general_layout.addRow("Thumbnail size:", self.thumbnail_size)
        
        self.default_split = QComboBox()
        self.default_split.addItem("Unassigned", None)
        for split in ("train", "val", "test"):
            self.default_split.addItem(split, split)
        self.default_split.setToolTip(
            "Split pre-selected in the Import Images dialog."
        )
        general_layout.addRow("Default import split:", self.default_split)
        
        tabs.addTab(general, "General")
        
        # API Keys tab
        api = QWidget()
        api_layout = QFormLayout(api)
        
        self.hf_api_key = QLineEdit()
        self.hf_api_key.setEchoMode(QLineEdit.Password)
        self.hf_api_key.setPlaceholderText(
            "Optional token for Hub model downloads"
        )
        api_layout.addRow("Hugging Face token:", self.hf_api_key)
        
        self.show_key = QCheckBox("Show key")
        self.show_key.toggled.connect(lambda checked: self.hf_api_key.setEchoMode(
            QLineEdit.Normal if checked else QLineEdit.Password
        ))
        api_layout.addRow(self.show_key)
        
        tabs.addTab(api, "API Keys")
        
        # Advanced tab
        advanced = QWidget()
        advanced_layout = QFormLayout(advanced)
        
        self.models_dir = QLineEdit()
        self.models_dir.setReadOnly(True)
        browse_btn = QPushButton("Browse...")
        dir_layout = QHBoxLayout()
        dir_layout.addWidget(self.models_dir)
        dir_layout.addWidget(browse_btn)
        advanced_layout.addRow("Models Directory:", dir_layout)
        
        # Danger zone - Clean Database
        danger_group = QWidget()
        danger_layout = QVBoxLayout(danger_group)
        danger_layout.setContentsMargins(0, 0, 0, 0)
        danger_layout.setSpacing(8)
        
        danger_label = QLabel("⚠️ Danger Zone")
        danger_label.setObjectName("dangerHeading")
        danger_layout.addWidget(danger_label)
        
        clean_desc = QLabel("This will permanently delete ALL projects, their folders, and reset the database to empty state. This action cannot be undone.")
        clean_desc.setWordWrap(True)
        set_role(clean_desc, "muted")
        danger_layout.addWidget(clean_desc)
        
        self.clean_db_btn = QPushButton("Clean Database (Reset to Empty)")
        self.clean_db_btn.setProperty("danger", True)
        self.clean_db_btn.clicked.connect(self.cleanDatabase)
        danger_layout.addWidget(self.clean_db_btn)
        
        advanced_layout.addRow(danger_group)
        
        tabs.addTab(advanced, "Advanced")
        
        layout.addWidget(tabs)
        
        # Buttons
        buttons = QHBoxLayout()
        buttons.addStretch()
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        
        save_btn = QPushButton("Save")
        save_btn.setDefault(True)
        save_btn.clicked.connect(self.saveSettings)
        buttons.addWidget(save_btn)
        
        layout.addLayout(buttons)
    
    def selectedTheme(self) -> str:
        """The stored theme value ("light" / "dark" / "system")."""
        value = self.theme_combo.currentData()
        if value is None:
            value = self.theme_combo.currentText().strip().lower()
        return str(value).strip().lower()

    def loadSettings(self):
        settings = QSettings()
        # setCurrentText is a no-op when no item matches, so a stored "dark"
        # used to leave the combo on "Light" and the next Save wrote "light"
        # back. Match on the item's data instead.
        stored = str(settings.value(THEME_SETTING_KEY, "light")).strip().lower()
        index = self.theme_combo.findData(stored)
        self.theme_combo.setCurrentIndex(index if index >= 0 else 0)
        self.auto_save.setValue(settings.value("auto_save", 30, type=int))
        
        try:
            size = int(
                settings.value("thumbnail_size", DEFAULT_THUMBNAIL_SIZE)
            )
        except (TypeError, ValueError):
            size = DEFAULT_THUMBNAIL_SIZE
        index = self.thumbnail_size.findData(size)
        self.thumbnail_size.setCurrentIndex(
            index if index >= 0
            else self.thumbnail_size.findData(DEFAULT_THUMBNAIL_SIZE)
        )
        
        stored_split = (
            settings.value("default_split", "") or DEFAULT_IMPORT_SPLIT
        )
        index = self.default_split.findData(stored_split or None)
        self.default_split.setCurrentIndex(index if index >= 0 else 0)
        
        # Models directory
        from annotation_engine.config import MODELS_DIR
        self.models_dir.setText(str(MODELS_DIR))
        
        # Hugging Face API key (stored encrypted)
        self.hf_api_key.setText(
            self.encryption.decrypt(get_setting('hf_api_key_encrypted', ''))
        )
    
    def saveSettings(self):
        settings = QSettings()
        # Apply before writing: ThemeManager owns the key, and applying here is
        # what makes the change take effect from the welcome screen too, where
        # there is no editor to call applySettings().
        ThemeManager.instance().apply(self.selectedTheme())
        settings.setValue("auto_save", self.auto_save.value())
        settings.setValue("thumbnail_size", self.thumbnail_size.currentData())
        settings.setValue(
            "default_split", self.default_split.currentData() or ""
        )
        
        # Hugging Face API key (stored encrypted)
        key = self.hf_api_key.text().strip()
        set_setting(
            'hf_api_key_encrypted',
            self.encryption.encrypt(key) if key else '',
        )
        self.accept()
    
    def cleanDatabase(self):
        """Clean the entire database with confirmation."""
        reply = QMessageBox.question(
            self, "⚠️ Clean Database",
            "This will PERMANENTLY DELETE:\n\n"
            "• ALL projects\n"
            "• ALL project folders on disk\n"
            "• ALL images, annotations, and jobs\n"
            "• Recent projects history\n\n"
            "The database will be reset to empty state (AUTOINCREMENT reset to 1).\n\n"
            "THIS ACTION CANNOT BE UNDONE.\n\n"
            "Are you absolutely sure?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Double confirmation
            reply2 = QMessageBox.question(
                self, "Final Confirmation",
                "This is your LAST CHANCE to cancel.\n\n"
                "Type 'DELETE' in the text field below to confirm:",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply2 == QMessageBox.Yes:
                # Show text input for final confirmation
                from PySide6.QtWidgets import QInputDialog
                text, ok = QInputDialog.getText(
                    self, "Final Confirmation",
                    "Type 'DELETE' to confirm:",
                    text=""
                )
                
                if ok and text == "DELETE":
                    try:
                        from annotation_engine.core.database import clean_database
                        clean_database()
                        QMessageBox.information(self, "Done", "Database cleaned successfully. AUTOINCREMENT reset to 1.")
                        self.accept()
                    except Exception as e:
                        QMessageBox.critical(self, "Error", f"Failed to clean database: {e}")