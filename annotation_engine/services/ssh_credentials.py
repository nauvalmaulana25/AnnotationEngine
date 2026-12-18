"""Saved SSH connection credentials.

The Connect via SSH dialog remembers each server that has connected
successfully, keyed by host, port and username. Passwords are encrypted with
:class:`~annotation_engine.utils.encryption.EncryptionManager` (through
``encode_secret``) before they are written to ``QSettings``.

Credentials deliberately live in local application settings rather than the
project database: database snapshots are uploaded to the server during sync,
and saved server passwords must never leave this machine that way.
"""
import json
import logging
import time
from typing import Dict, List, Optional

from PySide6.QtCore import QSettings

from annotation_engine.services.ssh_client import decode_secret, encode_secret

logger = logging.getLogger(__name__)

SETTINGS_KEY = "ssh/saved_credentials"
MAX_SAVED_CONNECTIONS = 50


def _normalize_host(host: str) -> str:
    return (host or "").strip().lower()


def _normalize_port(port) -> int:
    try:
        return int(port or 22)
    except (TypeError, ValueError):
        return 22


def _normalize_user(username: str) -> str:
    return (username or "").strip()


def _record_key(host: str, port, username: str) -> tuple:
    return (
        _normalize_host(host),
        _normalize_port(port),
        _normalize_user(username),
    )


def _load_records() -> List[Dict]:
    """Return raw stored records, dropping anything malformed."""
    raw = QSettings().value(SETTINGS_KEY, "")
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return []
    else:
        data = raw
    if not isinstance(data, list):
        return []
    records: List[Dict] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        host = str(item.get("host") or "").strip()
        username = str(item.get("username") or "").strip()
        if not host or not username:
            continue
        records.append({
            "host": host,
            "port": _normalize_port(item.get("port")),
            "username": username,
            "secret": str(item.get("secret") or ""),
            "saved_at": item.get("saved_at") or 0,
        })
    return records


def _write_records(records: List[Dict]) -> None:
    settings = QSettings()
    settings.setValue(SETTINGS_KEY, json.dumps(records))
    settings.sync()


def _decode_record(record: Dict) -> Dict:
    password, key_file = decode_secret(record.get("secret") or "")
    return {
        "host": record["host"],
        "port": _normalize_port(record.get("port")),
        "username": record["username"],
        "password": password,
        "key_file": key_file,
    }


def _project_connections() -> List[Dict]:
    """Credentials already stored on remote project rows.

    Existing remote projects predate the saved-credentials list; surfacing
    their details lets the dialog prefill them without any migration.
    """
    try:
        from annotation_engine.core.database import get_all_projects
        projects = get_all_projects()
    except Exception:
        return []
    connections: List[Dict] = []
    for project in projects:
        host = (project.get("remote_host") or "").strip()
        username = (project.get("remote_user") or "").strip()
        if not host or not username:
            continue
        password, key_file = decode_secret(project.get("remote_secret") or "")
        connections.append({
            "host": host,
            "port": _normalize_port(project.get("remote_port")),
            "username": username,
            "password": password,
            "key_file": key_file,
        })
    return connections


def saved_connections() -> List[Dict]:
    """Return all known connections, most recently saved first.

    Saved records win over project-row fallbacks with the same
    ``(host, port, username)`` key. Once the history has been saved or
    cleared explicitly, project rows are not offered again.
    """
    settings = QSettings()
    history_initialized = settings.contains(SETTINGS_KEY)
    connections: List[Dict] = []
    seen = set()
    for record in _load_records():
        key = _record_key(record["host"], record.get("port"), record["username"])
        if key in seen:
            continue
        seen.add(key)
        connections.append(_decode_record(record))
    if history_initialized:
        return connections
    for connection in _project_connections():
        key = _record_key(
            connection["host"], connection.get("port"), connection["username"]
        )
        if key in seen:
            continue
        seen.add(key)
        connections.append(connection)
    return connections


def find_connection(host: str, port=None, username: Optional[str] = None
                    ) -> Optional[Dict]:
    """Find a saved connection for ``host``.

    ``port`` and ``username`` narrow the match when supplied; omitting them
    returns the most recently saved connection for the host.
    """
    wanted_host = _normalize_host(host)
    if not wanted_host:
        return None
    wanted_port = _normalize_port(port) if port is not None else None
    wanted_user = (
        _normalize_user(username) if username is not None else None
    )
    for connection in saved_connections():
        if _normalize_host(connection["host"]) != wanted_host:
            continue
        if wanted_port is not None and _normalize_port(connection["port"]) != wanted_port:
            continue
        if wanted_user is not None and _normalize_user(connection["username"]) != wanted_user:
            continue
        return connection
    return None


def save_connection(host: str, port, username: str, password: str = "",
                    key_file: str = "") -> bool:
    """Remember a connection after it has succeeded.

    Returns ``False`` when the host or username is empty (nothing to key on).
    """
    host = (host or "").strip()
    username = (username or "").strip()
    if not host or not username:
        return False
    key = _record_key(host, port, username)
    records = [
        record for record in _load_records()
        if _record_key(record["host"], record.get("port"), record["username"]) != key
    ]
    records.insert(0, {
        "host": host,
        "port": _normalize_port(port),
        "username": username,
        "secret": encode_secret(password or "", key_file or ""),
        "saved_at": time.time(),
    })
    del records[MAX_SAVED_CONNECTIONS:]
    try:
        _write_records(records)
    except Exception:
        logger.exception("Could not save SSH connection credentials")
        return False
    return True


def _materialized_records() -> List[Dict]:
    """Every currently visible connection as a writable stored record."""
    records: List[Dict] = []
    for connection in saved_connections():
        records.append({
            "host": connection["host"],
            "port": _normalize_port(connection.get("port")),
            "username": connection["username"],
            "secret": encode_secret(
                connection.get("password") or "",
                connection.get("key_file") or "",
            ),
            "saved_at": time.time(),
        })
    return records


def delete_connection(host: str, port=None, username: Optional[str] = None
                      ) -> bool:
    """Forget one saved connection.

    Materialises the list first so project-row fallbacks are not offered
    again after the history has been edited.
    """
    wanted_host = _normalize_host(host)
    if not wanted_host:
        return False
    wanted_port = _normalize_port(port) if port is not None else None
    wanted_user = (
        _normalize_user(username) if username is not None else None
    )
    records = _materialized_records()
    kept = []
    removed = False
    for record in records:
        matches = _normalize_host(record["host"]) == wanted_host
        if wanted_port is not None:
            matches = matches and _normalize_port(record["port"]) == wanted_port
        if wanted_user is not None:
            matches = matches and _normalize_user(record["username"]) == wanted_user
        if matches:
            removed = True
            continue
        kept.append(record)
    try:
        _write_records(kept)
    except Exception:
        logger.exception("Could not update saved SSH connections")
        return False
    return removed


def clear_connections() -> None:
    """Remove every saved connection."""
    try:
        _write_records([])
    except Exception:
        logger.exception("Could not clear saved SSH connections")
