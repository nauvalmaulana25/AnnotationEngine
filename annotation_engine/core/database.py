"""
AnnotationEngine Desktop - Database Module
"""
import sqlite3
import json
import logging
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, List, Dict, Any, Generator
from datetime import datetime
from annotation_engine.config import DATABASE_PATH

logger = logging.getLogger(__name__)

SCHEMA = """
-- Projects
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT,
    base_path TEXT NOT NULL,
    remote_host TEXT,
    remote_port INTEGER,
    remote_user TEXT,
    remote_dir TEXT,
    remote_secret TEXT,
    backup_enabled INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Images
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    file_size INTEGER,
    imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    split TEXT DEFAULT 'train',
    has_annotation BOOLEAN DEFAULT 0,
    storage TEXT NOT NULL DEFAULT 'file',
    UNIQUE(project_id, relative_path)
);

-- Annotations (LabelMe JSON)
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    data TEXT NOT NULL,  -- LabelMe JSON as text
    version INTEGER DEFAULT 1,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(image_id)
);

-- Jobs (Background processing)
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    job_type TEXT NOT NULL,  -- 'grounding_dino', 'mobile_sam', 'dinov2_keypoint', 'export'
    status TEXT DEFAULT 'pending',  -- 'pending', 'running', 'completed', 'failed'
    progress INTEGER DEFAULT 0,
    payload TEXT,  -- JSON
    result TEXT,   -- JSON
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP
);

-- Settings
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Project label metadata (colors, visibility)
CREATE TABLE IF NOT EXISTS project_labels (
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    color TEXT NOT NULL,
    visible INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (project_id, name)
);

-- Image bytes for projects whose images are not copied into the folder.
-- Kept out of the images table so SELECT * FROM images never pulls a blob.
CREATE TABLE IF NOT EXISTS image_blobs (
    image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    data BLOB NOT NULL
);

-- Auto-annotate per-engine progress. "Done" records which images an engine has
-- already annotated (drives the "Unannotated images" scope and skip-on-resume);
-- "runs" records the state of a multi-image run so an interrupted job can be
-- resumed from where it stopped.
CREATE TABLE IF NOT EXISTS engine_done (
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    engine TEXT NOT NULL,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (project_id, engine, image_id)
);

CREATE TABLE IF NOT EXISTS engine_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    engine TEXT NOT NULL,
    config TEXT NOT NULL,   -- JSON: prompts, threshold, device, scope_kind (legacy low_spec ignored)
    image_order TEXT NOT NULL,  -- JSON: ordered list of image ids
    total_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',  -- 'running' | 'completed' | 'cancelled'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_images_project ON images(project_id);
CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs(project_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_engine_done_project ON engine_done(project_id, engine);
CREATE INDEX IF NOT EXISTS idx_engine_runs_project ON engine_runs(project_id, engine, status);
"""

class Database:
    """SQLite database manager with connection pooling."""
    
    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize database with schema."""
        with self.get_connection() as conn:
            conn.executescript(SCHEMA)
            conn.commit()
        self._migrate()
        logger.info(f"Database initialized at {self.db_path}")

    def _migrate(self):
        """Apply lightweight, idempotent schema migrations to older databases."""
        remote_columns = {
            'remote_host': 'TEXT',
            'remote_port': 'INTEGER',
            'remote_user': 'TEXT',
            'remote_dir': 'TEXT',
            'remote_secret': 'TEXT',
        }
        project_columns = {
            **remote_columns,
            # 1 keeps the historical behaviour: imports are copied into the
            # project folder. 0 stores images in image_blobs and skips the
            # label mirror files. Existing projects keep backing up until the
            # user flips the toggle.
            'backup_enabled': 'INTEGER NOT NULL DEFAULT 1',
        }
        image_columns = {
            # 'file' = bytes live at <base>/<relative_path>; 'db' = image_blobs.
            'storage': "TEXT NOT NULL DEFAULT 'file'",
        }
        with self.get_connection() as conn:
            existing = {
                row['name'] for row in conn.execute("PRAGMA table_info(projects)")
            }
            for column, ddl in project_columns.items():
                if column not in existing:
                    conn.execute(f"ALTER TABLE projects ADD COLUMN {column} {ddl}")

            existing_images = {
                row['name'] for row in conn.execute("PRAGMA table_info(images)")
            }
            for column, ddl in image_columns.items():
                if column not in existing_images:
                    conn.execute(f"ALTER TABLE images ADD COLUMN {column} {ddl}")
            conn.commit()
    
    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Get database connection with row factory.

        ``busy_timeout`` matters because the UI thread autosaves while
        background jobs (imports, exports, the backup toggle) write from
        worker threads; without it a collision raises "database is locked"
        immediately. WAL keeps those readers and the single writer from
        blocking each other.
        """
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            # NORMAL is safe with WAL (a crash can lose the last transaction
            # but never corrupt the file) and is markedly faster than FULL,
            # which fsyncs on every autosave write.
            conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.OperationalError:
            # A read-only or locked database keeps its current journal mode;
            # that only costs concurrency, not correctness.
            pass
        try:
            yield conn
        finally:
            conn.close()
    
    def execute(self, query: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute a write query."""
        with self.get_connection() as conn:
            cursor = conn.execute(query, params)
            conn.commit()
            return cursor
    
    def fetch_one(self, query: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        """Fetch single row."""
        with self.get_connection() as conn:
            return conn.execute(query, params).fetchone()
    
    def fetch_all(self, query: str, params: tuple = ()) -> List[sqlite3.Row]:
        """Fetch all rows."""
        with self.get_connection() as conn:
            return conn.execute(query, params).fetchall()

# Global database instance
_db_instance: Optional[Database] = None

def get_database() -> Database:
    """Get global database instance."""
    global _db_instance
    if _db_instance is None:
        _db_instance = Database()
    return _db_instance

# Project CRUD
def create_project(name: str, base_path: str, description: str = "",
                   backup_enabled: bool = True) -> int:
    """Create a new project with folder structure.

    ``backup_enabled`` records the storage choice made in the create dialog:
    when true, imports are copied into the project folder; when false, they
    live only in the database.
    """
    import shutil
    from pathlib import Path
    
    db = get_database()
    now = datetime.now().isoformat()
    
    # Create project folder structure
    project_path = Path(base_path) / name
    project_path.mkdir(parents=True, exist_ok=True)
    (project_path / "images").mkdir(exist_ok=True)
    (project_path / "labels").mkdir(exist_ok=True)
    (project_path / "exports").mkdir(exist_ok=True)
    
    cursor = db.execute(
        "INSERT INTO projects (name, description, base_path, created_at, updated_at, backup_enabled) VALUES (?, ?, ?, ?, ?, ?)",
        (name, description, str(project_path), now, now, 1 if backup_enabled else 0)
    )
    return cursor.lastrowid


def create_remote_project(name: str, cache_path, remote_host: str,
                          remote_port: int, remote_user: str,
                          remote_dir: str, remote_secret: str = '',
                          description: str = "") -> int:
    """Create a project whose images live on a remote SSH server.

    ``cache_path`` is the local working directory (image cache, labels, exports).
    The remote connection details are stored on the project row.
    """
    from pathlib import Path

    db = get_database()
    now = datetime.now().isoformat()

    cache_path = Path(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    (cache_path / "images").mkdir(exist_ok=True)
    (cache_path / "labels").mkdir(exist_ok=True)
    (cache_path / "exports").mkdir(exist_ok=True)

    cursor = db.execute(
        "INSERT INTO projects (name, description, base_path, remote_host, "
        "remote_port, remote_user, remote_dir, remote_secret, created_at, "
        "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            name, description, str(cache_path), remote_host,
            int(remote_port or 22), remote_user, remote_dir,
            remote_secret or '', now, now,
        ),
    )
    return cursor.lastrowid

def get_project(project_id: int) -> Optional[Dict]:
    """Get project by ID."""
    db = get_database()
    row = db.fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    return dict(row) if row else None

def get_all_projects() -> List[Dict]:
    """Get all projects ordered by updated_at desc."""
    db = get_database()
    rows = db.fetch_all("SELECT * FROM projects ORDER BY updated_at DESC")
    return [dict(row) for row in rows]

def update_project(project_id: int, **kwargs) -> bool:
    """Update project fields."""
    if not kwargs:
        return False
    db = get_database()
    fields = ", ".join(f"{k} = ?" for k in kwargs.keys())
    kwargs['updated_at'] = datetime.now().isoformat()
    kwargs['id'] = project_id
    cursor = db.execute(
        f"UPDATE projects SET {fields}, updated_at = ? WHERE id = ?",
        tuple(kwargs.values())
    )
    return cursor.rowcount > 0

def delete_project(project_id: int) -> bool:
    """Delete project and all related data (cascades), including folder on disk."""
    db = get_database()
    
    # Get project path before deleting from DB
    project = get_project(project_id)
    if project:
        project_path = Path(project['base_path'])
        if project_path.exists():
            import shutil
            shutil.rmtree(project_path)
    
    cursor = db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    deleted = cursor.rowcount > 0
    if deleted:
        # Drop the id from the recent list too. Leaving it behind used to
        # consume one of the ten slots forever, so a handful of deleted
        # projects could push every real project off the welcome screen.
        recent = get_setting('recent_projects', [])
        if project_id in recent:
            recent = [pid for pid in recent if pid != project_id]
            set_setting('recent_projects', recent)
        try:
            from annotation_engine.core.image_store import purge_cache
            purge_cache(project_id)
        except Exception:  # cache cleanup must never fail a delete
            pass
        try:
            from annotation_engine.services.thumbnail_cache import (
                purge_thumbnails,
            )
            purge_thumbnails(project_id)
        except Exception:  # thumbnail cleanup must never fail a delete
            pass
    return deleted

def clean_database() -> bool:
    """
    Clean the entire database - delete all projects and reset AUTOINCREMENT counters.
    WARNING: This is destructive and irreversible.
    """
    db = get_database()
    
    # Get all project paths before deleting
    projects = get_all_projects()
    for project in projects:
        project_path = Path(project['base_path'])
        if project_path.exists():
            import shutil
            shutil.rmtree(project_path)
    
    with db.get_connection() as conn:
        # Delete all data from tables
        conn.execute("DELETE FROM engine_done")
        conn.execute("DELETE FROM engine_runs")
        conn.execute("DELETE FROM image_blobs")
        conn.execute("DELETE FROM annotations")
        conn.execute("DELETE FROM project_labels")
        conn.execute("DELETE FROM images")
        conn.execute("DELETE FROM jobs")
        conn.execute("DELETE FROM projects")
        
        # Reset AUTOINCREMENT counters
        conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('projects', 'images', 'annotations', 'jobs', 'engine_runs')")
        
        conn.commit()
    
    try:
        from annotation_engine.core.image_store import purge_cache
        purge_cache()
    except Exception:  # cache cleanup must never fail a reset
        pass
    
    # Clear recent projects
    set_setting('recent_projects', [])
    
    logger.warning("Database cleaned - all projects deleted, AUTOINCREMENT reset")
    return True

# Settings CRUD
def add_image(project_id: int, filename: str, relative_path: str, 
              width: int = None, height: int = None, file_size: int = None,
              split: str = "train", storage: str = "file",
              data: Optional[bytes] = None) -> int:
    """Add image to project.

    When ``storage`` is ``'db'`` the bytes are written to ``image_blobs`` in
    the same transaction as the row, so a crash can never leave an image row
    pointing at bytes that were never stored. ``data`` is required for that
    mode and ignored otherwise.
    """
    db = get_database()
    now = datetime.now().isoformat()
    storage = 'db' if storage == 'db' else 'file'
    if storage == 'db' and data is None:
        raise ValueError("storage='db' requires image data")

    with db.get_connection() as conn:
        cursor = conn.execute(
            """INSERT INTO images (project_id, filename, relative_path, width,
                                   height, file_size, split, imported_at, storage)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (project_id, filename, relative_path, width, height, file_size,
             split, now, storage)
        )
        image_id = cursor.lastrowid
        if storage == 'db':
            conn.execute(
                "INSERT OR REPLACE INTO image_blobs (image_id, data) VALUES (?, ?)",
                (image_id, sqlite3.Binary(data))
            )
        conn.commit()
    return image_id


def next_available_relative_path(
    project_id: int, filename: str, folder: str = "images",
    base_path: Optional[Path] = None,
) -> str:
    """Return a ``relative_path`` that is free for this project.

    Duplicate detection used to ask the filesystem, which fails when images
    live only in the database: the second import of ``a.jpg`` would collide
    with ``UNIQUE(project_id, relative_path)`` and be dropped silently. Ask the
    database instead, and also avoid a file that happens to exist on disk (a
    project can mix both storage modes).
    """
    db = get_database()
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = filename
    counter = 1
    while True:
        relative = f"{folder}/{candidate}"
        taken = db.fetch_one(
            "SELECT 1 FROM images WHERE project_id = ? AND relative_path = ?",
            (project_id, relative)
        )
        on_disk = base_path is not None and (Path(base_path) / relative).exists()
        if not taken and not on_disk:
            return relative
        candidate = f"{stem}_{counter}{suffix}"
        counter += 1


def get_image_blob(image_id: int) -> Optional[bytes]:
    """Return the stored bytes for an image, or None when it lives on disk."""
    db = get_database()
    row = db.fetch_one(
        "SELECT data FROM image_blobs WHERE image_id = ?", (image_id,)
    )
    if not row:
        return None
    return bytes(row['data'])


def put_image_blob(image_id: int, data: bytes) -> None:
    """Store image bytes, replacing any previous blob."""
    db = get_database()
    with db.get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO image_blobs (image_id, data) VALUES (?, ?)",
            (image_id, sqlite3.Binary(data))
        )
        conn.commit()


def drop_image_blob(image_id: int) -> None:
    """Forget an image's stored bytes (after they were written to disk)."""
    db = get_database()
    db.execute("DELETE FROM image_blobs WHERE image_id = ?", (image_id,))


def set_image_storage(image_id: int, storage: str) -> None:
    """Record where an image's bytes currently live."""
    db = get_database()
    db.execute(
        "UPDATE images SET storage = ? WHERE id = ?",
        ('db' if storage == 'db' else 'file', image_id)
    )


def set_image_split(image_id: int, split: Optional[str]) -> bool:
    """Assign an image's dataset split, or clear it when ``split`` is None.

    Only ``train``/``val``/``test`` are accepted; any other value (including
    ``None``) stores an unassigned image, matching the import dialog's "None".
    """
    value = split if split in ('train', 'val', 'test') else None
    return update_image(image_id, split=value)


def get_project_backup(project_id: int) -> bool:
    """Whether imports for this project are copied into the project folder."""
    project = get_project(project_id)
    if not project:
        return True
    # Old rows read as NULL before the migration ran; default to on.
    value = project.get('backup_enabled')
    return True if value is None else bool(value)


def set_project_backup(project_id: int, enabled: bool) -> bool:
    """Persist the project-wide backup choice."""
    return update_project(project_id, backup_enabled=1 if enabled else 0)

def get_image(image_id: int) -> Optional[Dict]:
    """Get image by ID."""
    db = get_database()
    row = db.fetch_one("SELECT * FROM images WHERE id = ?", (image_id,))
    return dict(row) if row else None

def get_project_images(project_id: int, split: str = None) -> List[Dict]:
    """Get all images for a project."""
    db = get_database()
    if split:
        rows = db.fetch_all("SELECT * FROM images WHERE project_id = ? AND split = ? ORDER BY imported_at", (project_id, split))
    else:
        rows = db.fetch_all("SELECT * FROM images WHERE project_id = ? ORDER BY imported_at", (project_id,))
    return [dict(row) for row in rows]

def update_image(image_id: int, **kwargs) -> bool:
    """Update image fields."""
    if not kwargs:
        return False
    db = get_database()
    fields = ", ".join(f"{k} = ?" for k in kwargs.keys())
    kwargs['id'] = image_id
    cursor = db.execute(
        f"UPDATE images SET {fields} WHERE id = ?",
        tuple(kwargs.values())
    )
    return cursor.rowcount > 0

def delete_image(image_id: int) -> bool:
    """Delete image and its annotation.

    The blob cascades with the row; the materialised cache copy is removed
    explicitly so a deleted image never lingers in app data.
    """
    db = get_database()
    image = get_image(image_id)
    cursor = db.execute("DELETE FROM images WHERE id = ?", (image_id,))
    deleted = cursor.rowcount > 0
    if deleted and image:
        try:
            from annotation_engine.core.image_store import purge_cache
            purge_cache(image.get('project_id'), image_id)
        except Exception:  # cache cleanup must never fail a delete
            pass
        try:
            from annotation_engine.services.thumbnail_cache import (
                purge_thumbnails,
            )
            purge_thumbnails(image.get('project_id'), image_id)
        except Exception:  # thumbnail cleanup must never fail a delete
            pass
    return deleted

# Annotation CRUD
def save_annotation(image_id: int, data: Dict, version: int = 1) -> int:
    """Save or update annotation for image."""
    db = get_database()
    now = datetime.now().isoformat()
    data_json = json.dumps(data)
    
    # Check if exists
    existing = db.fetch_one("SELECT id FROM annotations WHERE image_id = ?", (image_id,))
    
    if existing:
        db.execute(
            "UPDATE annotations SET data = ?, version = ?, updated_at = ? WHERE image_id = ?",
            (data_json, version, now, image_id)
        )
        return existing['id']
    else:
        cursor = db.execute(
            "INSERT INTO annotations (image_id, data, version, updated_at) VALUES (?, ?, ?, ?)",
            (image_id, data_json, version, now)
        )
        return cursor.lastrowid

def get_annotation(image_id: int) -> Optional[Dict]:
    """Get annotation for image."""
    db = get_database()
    row = db.fetch_one("SELECT * FROM annotations WHERE image_id = ?", (image_id,))
    if row:
        data = dict(row)
        data['data'] = json.loads(data['data'])
        return data
    return None

def delete_annotation(image_id: int) -> bool:
    """Delete annotation for image."""
    db = get_database()
    cursor = db.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
    return cursor.rowcount > 0


def _annotation_has_shapes(data) -> bool:
    """Whether a stored LabelMe document contains at least one shape."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (TypeError, json.JSONDecodeError):
            return False
    if not isinstance(data, dict):
        return False
    shapes = data.get('shapes')
    return isinstance(shapes, list) and any(
        isinstance(shape, dict) for shape in shapes
    )

def annotated_image_ids(project_id: int) -> set:
    """Return ids of project images whose saved annotation has shapes.

    An annotation row with an empty ``shapes`` list still counts as
    unannotated: the image has no visible labels.
    """
    db = get_database()
    rows = db.fetch_all(
        """SELECT a.image_id, a.data FROM annotations a
           JOIN images i ON i.id = a.image_id
           WHERE i.project_id = ?""",
        (project_id,)
    )
    return {
        int(row['image_id'])
        for row in rows
        if _annotation_has_shapes(row['data'])
    }

def unannotated_image_ids(project_id: int) -> List[int]:
    """Return project image ids that have no saved shapes, in grid order."""
    annotated = annotated_image_ids(project_id)
    return [
        int(image['id'])
        for image in get_project_images(project_id)
        if int(image['id']) not in annotated
    ]

def get_project_annotations(project_id: int) -> Dict[int, List[Dict]]:
    """Return every saved shape, keyed by image id, for a project.

    Loads all annotations in one query (rather than one per image) so the image
    grid can render overlays without an N+1 fetch on the UI thread.
    """
    db = get_database()
    rows = db.fetch_all(
        """SELECT a.image_id, a.data FROM annotations a
           JOIN images i ON i.id = a.image_id
           WHERE i.project_id = ?""",
        (project_id,)
    )

    result: Dict[int, List[Dict]] = {}
    for row in rows:
        try:
            data = json.loads(row['data'])
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        shapes = data.get('shapes')
        result[int(row['image_id'])] = (
            list(shapes) if isinstance(shapes, list) else []
        )
    return result

# Project label metadata
def get_project_labels(project_id: int) -> List[Dict]:
    """Return persisted label metadata for a project."""
    db = get_database()
    rows = db.fetch_all(
        "SELECT name, color, visible FROM project_labels "
        "WHERE project_id = ? ORDER BY rowid",
        (project_id,)
    )
    return [
        {
            'name': row['name'],
            'color': row['color'],
            'visible': bool(row['visible']),
        }
        for row in rows
    ]

def save_project_labels(project_id: int, labels: List[Dict]) -> None:
    """Replace the persisted label metadata for a project."""
    db = get_database()
    with db.get_connection() as conn:
        conn.execute(
            "DELETE FROM project_labels WHERE project_id = ?", (project_id,)
        )
        conn.executemany(
            "INSERT INTO project_labels (project_id, name, color, visible) "
            "VALUES (?, ?, ?, ?)",
            [
                (
                    project_id,
                    label['name'],
                    label.get('color') or '',
                    1 if label.get('visible', True) else 0,
                )
                for label in labels
                if label.get('name')
            ]
        )
        conn.commit()

def label_in_use(
    project_id: int, label: str, exclude_image_id: Optional[int] = None
) -> bool:
    """Return whether any saved annotation of the project uses the label.

    ``exclude_image_id`` skips one image, used for the canvas that is currently
    open: while it has unsaved edits its saved row is stale and must not keep a
    label alive.
    """
    if not label:
        return False

    db = get_database()
    base_sql = """
        SELECT a.data
        FROM annotations a
        JOIN images i ON i.id = a.image_id
        WHERE i.project_id = ?
    """
    base_params: List[Any] = [project_id]
    if exclude_image_id is not None:
        base_sql += " AND a.image_id != ?"
        base_params.append(exclude_image_id)

    try:
        row = db.fetch_one(
            base_sql
            + """
              AND EXISTS (
                  SELECT 1 FROM json_each(a.data, '$.shapes') AS shape
                  WHERE json_extract(shape.value, '$.label') = ?
              )
            """,
            tuple(base_params) + (label,)
        )
        return bool(row)
    except sqlite3.OperationalError:
        # SQLite without the JSON1 extension: inspect the rows in Python.
        for row in db.fetch_all(base_sql, tuple(base_params)):
            try:
                data = json.loads(row['data'])
            except (TypeError, json.JSONDecodeError):
                continue
            if any(
                (shape or {}).get('label') == label
                for shape in data.get('shapes') or []
            ):
                return True
        return False


def rename_label_in_project(project_id: int, old: str, new: str) -> int:
    """Rename a label inside every saved annotation of a project."""
    if not old or not new or old == new:
        return 0

    db = get_database()
    rows = db.fetch_all(
        """SELECT a.id, a.image_id, a.data FROM annotations a
           JOIN images i ON i.id = a.image_id
           WHERE i.project_id = ?""",
        (project_id,)
    )

    updated = 0
    with db.get_connection() as conn:
        for row in rows:
            try:
                data = json.loads(row['data'])
            except (TypeError, json.JSONDecodeError):
                continue

            shapes = data.get('shapes') or []
            changed = False
            for shape in shapes:
                if shape.get('label') == old:
                    shape['label'] = new
                    changed = True
            if not changed:
                continue

            now = datetime.now().isoformat()
            conn.execute(
                "UPDATE annotations SET data = ?, updated_at = ? WHERE id = ?",
                (json.dumps(data), now, row['id'])
            )
            updated += 1
        conn.commit()

    return updated

# Job CRUD
def create_job(project_id: int, job_type: str, payload: Dict) -> str:
    """Create a new job."""
    import uuid
    db = get_database()
    job_id = str(uuid.uuid4())[:8]
    now = datetime.now().isoformat()
    payload_json = json.dumps(payload)
    db.execute(
        """INSERT INTO jobs (id, project_id, job_type, status, payload, created_at)
           VALUES (?, ?, ?, 'pending', ?, ?)""",
        (job_id, project_id, job_type, payload_json, now)
    )
    return job_id

def get_job(job_id: str) -> Optional[Dict]:
    """Get job by ID."""
    db = get_database()
    row = db.fetch_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if row:
        data = dict(row)
        data['payload'] = json.loads(data['payload'])
        if data['result']:
            data['result'] = json.loads(data['result'])
        return data
    return None

def get_project_jobs(project_id: int, status: str = None) -> List[Dict]:
    """Get jobs for project."""
    db = get_database()
    if status:
        rows = db.fetch_all("SELECT * FROM jobs WHERE project_id = ? AND status = ? ORDER BY created_at DESC", (project_id, status))
    else:
        rows = db.fetch_all("SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC", (project_id,))
    result = []
    for row in rows:
        data = dict(row)
        data['payload'] = json.loads(data['payload'])
        if data['result']:
            data['result'] = json.loads(data['result'])
        result.append(data)
    return result

def update_job_status(job_id: str, status: str, progress: int = None, 
                      result: Dict = None, error: str = None) -> bool:
    """Update job status."""
    db = get_database()
    now = datetime.now().isoformat()
    
    if status == 'running':
        db.execute(
            "UPDATE jobs SET status = ?, progress = ?, started_at = ? WHERE id = ?",
            (status, progress or 0, now, job_id)
        )
    elif status == 'completed':
        result_json = json.dumps(result) if result else None
        db.execute(
            "UPDATE jobs SET status = ?, progress = 100, result = ?, completed_at = ? WHERE id = ?",
            (status, result_json, now, job_id)
        )
    elif status == 'failed':
        db.execute(
            "UPDATE jobs SET status = ?, error = ?, completed_at = ? WHERE id = ?",
            (status, error, now, job_id)
        )
    else:
        db.execute(
            "UPDATE jobs SET status = ?, progress = ? WHERE id = ?",
            (status, progress or 0, job_id)
        )
    return True

# Settings CRUD
def get_setting(key: str, default: Any = None) -> Any:
    """Get setting value."""
    db = get_database()
    row = db.fetch_one("SELECT value FROM settings WHERE key = ?", (key,))
    if row:
        try:
            return json.loads(row['value'])
        except json.JSONDecodeError:
            return row['value']
    return default

def set_setting(key: str, value: Any) -> bool:
    """Set setting value."""
    db = get_database()
    value_json = json.dumps(value)
    cursor = db.execute(
        "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
        (key, value_json)
    )
    return cursor.rowcount > 0


def get_last_image_id(project_id: int) -> Optional[int]:
    """Return the image a project was last left on, if still known."""
    value = get_setting(f"last_image:{project_id}")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def set_last_image_id(project_id: int, image_id: Optional[int]) -> None:
    """Remember which image a project was last viewing."""
    if not project_id or image_id is None:
        return
    set_setting(f"last_image:{project_id}", int(image_id))

# Engine progress (auto-annotate resume / "unannotated" scope)
def engine_done_ids(project_id: int, engine: str) -> set:
    """Return the set of image ids an engine has already annotated."""
    db = get_database()
    rows = db.fetch_all(
        "SELECT image_id FROM engine_done WHERE project_id = ? AND engine = ?",
        (project_id, engine),
    )
    return {int(row['image_id']) for row in rows}


def upsert_engine_done(project_id: int, engine: str, image_id: int) -> None:
    """Mark an image as annotated by an engine (idempotent)."""
    db = get_database()
    db.execute(
        "INSERT OR IGNORE INTO engine_done (project_id, engine, image_id) "
        "VALUES (?, ?, ?)",
        (project_id, engine, int(image_id)),
    )


def delete_engine_done(project_id: int, engine: str, image_id: int) -> None:
    """Remove an image from an engine's done set."""
    db = get_database()
    db.execute(
        "DELETE FROM engine_done WHERE project_id = ? AND engine = ? AND image_id = ?",
        (project_id, engine, int(image_id)),
    )


def clear_engine_done(project_id: int, engine: str) -> None:
    """Clear every done record for an engine in a project."""
    db = get_database()
    db.execute(
        "DELETE FROM engine_done WHERE project_id = ? AND engine = ?",
        (project_id, engine),
    )


def create_engine_run(project_id: int, engine: str, config: dict,
                      image_order: list) -> int:
    """Record a new run, cancelling any stale running run for the engine."""
    db = get_database()
    db.execute(
        "UPDATE engine_runs SET status = 'cancelled' "
        "WHERE project_id = ? AND engine = ? AND status = 'running'",
        (project_id, engine),
    )
    cursor = db.execute(
        "INSERT INTO engine_runs (project_id, engine, config, image_order, "
        "total_count, status) VALUES (?, ?, ?, ?, ?, 'running')",
        (project_id, engine, json.dumps(config), json.dumps(list(image_order)),
         len(image_order)),
    )
    return cursor.lastrowid


def get_resumable_engine_run(project_id: int, engine: str) -> Optional[Dict]:
    """Return the latest unfinished run for an engine, or ``None``.

    ``config`` and ``image_order`` are decoded back from JSON.
    """
    db = get_database()
    row = db.fetch_one(
        "SELECT * FROM engine_runs "
        "WHERE project_id = ? AND engine = ? AND status = 'running' "
        "ORDER BY id DESC LIMIT 1",
        (project_id, engine),
    )
    if not row:
        return None
    data = dict(row)
    data['config'] = json.loads(data['config'])
    data['image_order'] = json.loads(data['image_order'])
    return data


def update_engine_run(run_id: int, status: str) -> None:
    """Update a run's status."""
    db = get_database()
    db.execute(
        "UPDATE engine_runs SET status = ? WHERE id = ?",
        (status, int(run_id)),
    )


def complete_engine_run(run_id: int) -> None:
    """Mark a run completed."""
    update_engine_run(run_id, 'completed')

# Recent projects
def _existing_project_ids() -> set:
    """Every project id currently in the database."""
    db = get_database()
    return {int(row['id']) for row in db.fetch_all("SELECT id FROM projects")}

def _prune_recent(recent: List[int]) -> List[int]:
    """Drop ids whose project no longer exists."""
    if not isinstance(recent, (list, tuple)):
        # A corrupted setting must not break the welcome screen.
        return []
    existing = _existing_project_ids()
    pruned = []
    for pid in recent:
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            continue
        if pid in existing:
            pruned.append(pid)
    return pruned

def add_recent_project(project_id: int) -> None:
    """Add project to recent list."""
    from annotation_engine.config import DEFAULT_SETTINGS
    # Prune first: a deleted project's id must not cost a real project a slot.
    recent = _prune_recent(get_setting('recent_projects', []))
    project_id = int(project_id)
    if project_id in recent:
        recent.remove(project_id)
    recent.insert(0, project_id)
    recent = recent[:DEFAULT_SETTINGS['max_recent_projects']]
    set_setting('recent_projects', recent)

def get_recent_projects() -> List[int]:
    """Get recent project IDs, ignoring projects that no longer exist.

    Deleted projects used to stay in this list forever. Because the list is
    capped, a handful of deletions could push every real project off the
    welcome screen, so the stored value is pruned (and healed) on every read.
    """
    stored = get_setting('recent_projects', [])
    recent = _prune_recent(stored)
    if recent != stored:
        set_setting('recent_projects', recent)
    return recent

def get_projects_by_recency(limit: Optional[int] = None) -> List[Dict]:
    """Every project, most recently used first.

    The recent list decides the order for projects the user has opened; any
    project that was never opened (or was evicted from the capped list) is
    appended by ``updated_at`` so nothing can be hidden from the welcome
    screen.
    """
    recent = get_recent_projects()
    projects = {int(p['id']): dict(p) for p in get_all_projects()}
    ordered = [projects[pid] for pid in recent if pid in projects]
    seen = {int(p['id']) for p in ordered}
    # get_all_projects() is already ordered by updated_at desc.
    ordered.extend(p for pid, p in projects.items() if pid not in seen)
    if limit is not None:
        ordered = ordered[:limit]
    return ordered