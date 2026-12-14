"""Behavioural mixins composed into :class:`MainWindow`."""

from .project import ProjectMixin
from .navigation import NavigationMixin
from .labels import LabelsMixin
from .persistence import PersistenceMixin
from .ssh import SshMixin
from .sync import SyncMixin
from .jobs import JobsMixin
from .auto_annotate import AutoAnnotateMixin
from .export import ExportMixin
from .image_actions import ImageActionsMixin

__all__ = [
    "ProjectMixin",
    "NavigationMixin",
    "LabelsMixin",
    "PersistenceMixin",
    "SshMixin",
    "SyncMixin",
    "JobsMixin",
    "AutoAnnotateMixin",
    "ExportMixin",
    "ImageActionsMixin",
]
