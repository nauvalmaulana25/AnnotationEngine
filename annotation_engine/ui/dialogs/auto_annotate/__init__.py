"""Auto Annotate dialog.

Split into one module per tab during the Section C refactor.  The public names
below are the historical surface of ``dialogs/auto_annotate.py`` and are
re-exported so both import styles keep working::

    from annotation_engine.ui.dialogs.auto_annotate import AutoAnnotateDialog
    from annotation_engine.ui.dialogs import auto_annotate as aa
"""
from . import (  # noqa: F401  (submodules are part of the public surface)
    common,
    dialog,
    grounding_dino_tab,
    keypoints_tab,
    mobile_sam_tab,
    prompt_obb_tab,
    yolo_tab,
    yoloe_tab,
)
from .common import (  # noqa: F401
    BOX_SOURCE_ALL,
    BOX_SOURCE_EXISTING,
    BOX_SOURCE_SELECTED,
    KEYPOINT_PAIRS_SETTING_KEY,
    KEYPOINT_REFERENCES_SETTING_KEY,
    KEYPOINT_SCOPE_SETTING_KEY,
    LABEL_LIST_MAX_HEIGHT,
    REFERENCE_LIST_MAX_HEIGHT,
    REFERENCE_LIST_MIN_HEIGHT,
    ReferenceListWidget,
    YOLOE_OUTPUT_POLYGON,
    YOLOE_OUTPUT_RECTANGLE,
    YOLOE_REFERENCES_SETTING_KEY,
    YOLO_SCOPE_ALL,
    YOLO_SCOPE_CURRENT,
    YOLO_SCOPE_SELECTED,
    YOLO_SCOPE_UNANNOTATED,
    load_reference_ids,
    reference_filter_button,
    reference_label,
    scrollable_page,
    store_reference_ids,
)
from .dialog import AutoAnnotateDialog

__all__ = [
    "AutoAnnotateDialog",
    "ReferenceListWidget",
    "BOX_SOURCE_ALL",
    "BOX_SOURCE_EXISTING",
    "BOX_SOURCE_SELECTED",
    "KEYPOINT_PAIRS_SETTING_KEY",
    "KEYPOINT_REFERENCES_SETTING_KEY",
    "KEYPOINT_SCOPE_SETTING_KEY",
    "LABEL_LIST_MAX_HEIGHT",
    "REFERENCE_LIST_MAX_HEIGHT",
    "REFERENCE_LIST_MIN_HEIGHT",
    "YOLOE_OUTPUT_POLYGON",
    "YOLOE_OUTPUT_RECTANGLE",
    "YOLOE_REFERENCES_SETTING_KEY",
    "YOLO_SCOPE_ALL",
    "YOLO_SCOPE_CURRENT",
    "YOLO_SCOPE_SELECTED",
    "YOLO_SCOPE_UNANNOTATED",
    "load_reference_ids",
    "reference_filter_button",
    "reference_label",
    "scrollable_page",
    "store_reference_ids",
]
