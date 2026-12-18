"""Remote (SSH) projects: clients, prefetching, local cache."""

import logging
import os
import posixpath
import threading
from typing import Optional
from annotation_engine.core.database import (
    get_project, get_image, update_image,
)
from annotation_engine.core.image_store import is_db_image, resolve_image_path
from annotation_engine.services.ssh_client import SSHClient, decode_secret
from annotation_engine.services.thumbnail_prefetcher import (
    ThumbnailPrefetcher, ThumbnailLoader,
)

logger = logging.getLogger(__name__)


class SshMixin:

    # ------------------------------------------------------------------
    # SSH remote projects
    # ------------------------------------------------------------------
    def sshClientForProject(self, project_id: int) -> Optional[SSHClient]:
        """Return a connected SSH client for a remote project, cached per project."""
        project = get_project(project_id)
        if not project or not project.get('remote_host'):
            return None
        client = self._ssh_clients.get(project_id)
        if client is None:
            password, key_file = decode_secret(project.get('remote_secret') or '')
            client = SSHClient(
                project['remote_host'],
                project.get('remote_port') or 22,
                project.get('remote_user') or '',
                password,
                key_file,
            )
            client.connect()
            self._ssh_clients[project_id] = client
        return client

    def _newSshClient(self, project_id: int) -> Optional[SSHClient]:
        """Create a fresh, connected SSH client (for use on a worker thread).

        The prefetcher must not share the main-thread client: paramiko's
        ``SFTPClient`` is not thread-safe.
        """
        project = get_project(project_id)
        if not project or not project.get('remote_host'):
            return None
        password, key_file = decode_secret(project.get('remote_secret') or '')
        client = SSHClient(
            project['remote_host'],
            project.get('remote_port') or 22,
            project.get('remote_user') or '',
            password,
            key_file,
        )
        client.connect()
        return client

    def _closeAllSshClients(self):
        for client in self._ssh_clients.values():
            try:
                client.close()
            except Exception:
                pass
        self._ssh_clients.clear()

    def _remotePathFor(self, image: dict, project: dict) -> str:
        """Return the full remote path of an image for SFTP."""
        return posixpath.join(
            (project.get('remote_dir') or '').replace('\\', '/'),
            image['relative_path'].replace('\\', '/'),
        )

    def _prefetcherFor(self, project_id: int) -> ThumbnailPrefetcher:
        """Return the background thumbnail prefetcher for a remote project."""
        if self._prefetcher is not None and self._prefetch_project_id == project_id:
            return self._prefetcher
        self._stopPrefetcher()
        self._prefetcher = ThumbnailPrefetcher(
            lambda: self._newSshClient(project_id), parent=self
        )
        self._prefetcher.ready.connect(self._onThumbnailReady)
        self._prefetcher.failed.connect(self._onThumbnailFailed)
        self._prefetch_project_id = project_id
        return self._prefetcher

    def _stopPrefetcher(self):
        if self._prefetcher is not None:
            self._prefetcher.stop()
        self._prefetcher = None
        self._prefetch_project_id = None

    def _requestThumbnailPrefetch(self, image: dict) -> bool:
        """Enqueue a background fetch for a remote thumbnail (never blocks)."""
        project_id = image.get('project_id') or self.current_project_id
        project = get_project(project_id) if project_id else None
        if not project or not project.get('remote_host'):
            return False
        local_path = os.path.join(project['base_path'], image['relative_path'])
        if os.path.exists(local_path):
            return False
        prefetcher = self._prefetcherFor(project_id)
        return prefetcher.enqueue(
            image['id'], self._remotePathFor(image, project), local_path
        )

    def _backfillDimensions(self, image_id: int, width: int, height: int):
        """Store an image's real size once known (SSH imports start with NULL)."""
        if not width or not height:
            return
        image = get_image(image_id)
        if image and (not image.get('width') or not image.get('height')):
            update_image(image_id, width=width, height=height)

    def _onThumbnailReady(self, image_id: int, local_path: str,
                          width: int, height: int):
        self._backfillDimensions(image_id, width, height)
        if self.sidebar is not None:
            # The grid keeps its own row copies: push the backfilled size so
            # overlay scaling and the dimensions label update without a reload.
            image = get_image(image_id)
            if image:
                self.sidebar.updateImageMetadata([image])
            self.sidebar.invalidateThumbnail(image_id)

    def _onThumbnailFailed(self, image_id: int, error: str):
        logger.info("Thumbnail prefetch failed for image %s: %s", image_id, error)

    # -- local/DB thumbnail decoding (off the UI thread) ----------------
    def _thumbnailLoader(self) -> ThumbnailLoader:
        """Return the shared background thumbnail decoder, creating it lazily."""
        if self._thumb_loader is None:
            self._thumb_loader = ThumbnailLoader(parent=self)
            self._thumb_loader.ready.connect(self._onThumbnailDecoded)
            self._thumb_loader.failed.connect(self._onThumbnailDecodeFailed)
        return self._thumb_loader

    def _requestThumbnailDecode(self, image: dict, size) -> bool:
        """Enqueue a background decode for a local/DB thumbnail."""
        try:
            return self._thumbnailLoader().request(image, size)
        except Exception:
            return False

    def _onThumbnailDecoded(self, image_id: int, qimage):
        """Convert the decoded QImage to a QPixmap on the main thread."""
        if self.sidebar is None:
            return
        from PySide6.QtGui import QPixmap

        self.sidebar.onThumbnailDecoded(image_id, QPixmap.fromImage(qimage))

    def _onThumbnailDecodeFailed(self, image_id: int):
        if self.sidebar is not None:
            self.sidebar.onThumbnailDecodeFailed(image_id)

    def _stopThumbnailLoader(self):
        if self._thumb_loader is not None:
            self._thumb_loader.stop()
        self._thumb_loader = None

    def _resolveImagePath(self, image: dict, project: dict) -> str:
        """Return the path a model or exporter should read for this image.

        Database-backed images have no file in the project, so the resolver
        materialises one in the scratch cache. Returns an empty string when the
        bytes are missing, which callers treat as "skip this image".
        """
        return resolve_image_path(image, project) or ''

    def _remoteImageResolver(self, project_id: int):
        """Return a thread-safe ``resolver(image) -> local path`` for a project.

        Safe to call from a background job thread: for SSH projects it keeps
        its own connection (never the prefetcher or the main-thread client)
        and caches images into the project's local cache dir. Local and
        database-backed projects resolve synchronously. The resolver returns
        ``None`` when the image's bytes cannot be read; callers skip it.

        The returned callable has a ``close()`` method to release the SSH
        connection, and a ``remote`` flag so callers can report fetch progress.
        """
        project = get_project(project_id)
        if not project:
            def resolve_missing(_image):
                return None

            resolve_missing.close = lambda: None
            resolve_missing.remote = False
            return resolve_missing

        if not project.get('remote_host'):
            def resolve_local(image: dict):
                path = resolve_image_path(image, project)
                if not path or not os.path.exists(path):
                    return None
                return path

            resolve_local.close = lambda: None
            resolve_local.remote = False
            return resolve_local

        holder = {'client': None}

        def resolve(image: dict):
            local_path = os.path.join(project['base_path'], image['relative_path'])
            if os.path.exists(local_path):
                return local_path
            try:
                if holder['client'] is None:
                    holder['client'] = self._newSshClient(project_id)
                client = holder['client']
                if client is None:
                    return None
                remote_path = self._remotePathFor(image, project)
                # Fetch through a per-thread staging name: the prefetcher may
                # be downloading the same image for a visible tile, and both
                # use ``<path>.part`` internally.
                staging = local_path + f".fetch.{threading.get_ident()}"
                try:
                    if client.fetch(remote_path, staging):
                        os.replace(staging, local_path)
                        self._backfillFromFile(image, local_path)
                        return local_path
                finally:
                    try:
                        os.unlink(staging)
                    except OSError:
                        pass
            except Exception as exc:
                logger.warning(
                    "Remote fetch failed for %s: %s", image.get('id'), exc
                )
                holder['client'] = None
            return None

        def close():
            client = holder['client']
            holder['client'] = None
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

        resolve.close = close
        resolve.remote = True
        return resolve

    def ensure_local_image(self, image: dict) -> Optional[str]:
        """Return a local path for an image, fetching it from SSH on demand.

        Local projects are unchanged: the path is returned as-is. Remote
        projects fetch the file into the local cache the first time it is used.
        Database-backed images are materialised into the scratch cache.
        """
        project_id = image.get('project_id') or self.current_project_id
        project = get_project(project_id) if project_id else None
        if not project:
            return None
        if is_db_image(image):
            path = resolve_image_path(image, project)
            if path and os.path.exists(path):
                self._backfillFromFile(image, path)
            return path
        local_path = os.path.join(project['base_path'], image['relative_path'])
        if os.path.exists(local_path):
            self._backfillFromFile(image, local_path)
            return local_path
        if not project.get('remote_host'):
            return local_path  # local project: genuinely missing file

        # Route through the prefetcher so an in-flight thumbnail fetch is reused
        # and the SSH connection is never used from two threads at once.
        prefetcher = self._prefetcherFor(project_id)
        prefetcher.enqueue(
            image['id'], self._remotePathFor(image, project), local_path
        )
        if prefetcher.wait_for(image['id']) and os.path.exists(local_path):
            self._backfillFromFile(image, local_path)
            return local_path
        return None

    def _backfillFromFile(self, image: dict, local_path: str):
        """Fill in missing width/height for an already-downloaded image."""
        if image.get('width') and image.get('height'):
            return
        try:
            from PIL import Image

            with Image.open(local_path) as img:
                self._backfillDimensions(image['id'], img.width, img.height)
        except Exception:
            pass
