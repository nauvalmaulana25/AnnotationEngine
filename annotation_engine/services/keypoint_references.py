"""
AnnotationEngine Desktop - Keypoint Reference Builder

Turns saved LabelMe shapes into the reference objects the keypoint pipeline
needs: an object outline plus the point shapes that belong to it.

A reference is deliberately a plain dictionary so it can travel between the UI
thread and a background worker without touching the database there::

    {
        "image_id": 12,
        "image_path": "/project/images/eye_01.jpg",
        "width": 1920,
        "height": 1080,
        "objects": [
            {
                "label": "eye",
                "shape": {...original LabelMe shape...},
                "bbox": [x1, y1, x2, y2],
                "polygon": [[x, y], ...],
                "image_path": "/project/images/eye_01.jpg",
                "image_id": 12,
                "keypoints": [
                    {"label": "pupil", "x": 812.5, "y": 440.0,
                     "shape": {...original point shape...}},
                ],
            },
        ],
        "orphan_keypoints": [...],
        "state": "ready" | "object_only" | "points_only" | "empty",
    }

Points are attached to objects in this order: matching ``group_id``, point
inside the object polygon, point inside the object bounds, nearest object
within a small tolerance.  That makes existing annotations usable even when
they were drawn before grouping existed.
"""
import math
import os
import posixpath
import re
import threading
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from annotation_engine.core.database import (
    get_annotation,
    get_image,
    get_project,
    get_project_annotations,
    get_project_images,
)
from annotation_engine.core.image_store import cache_path_for, resolve_image_path

# LabelMe shape types that can act as the parent object of a keypoint.
OBJECT_SHAPE_TYPES = {"rectangle", "polygon", "circle", "ellipse", "linestrip"}
KEYPOINT_SHAPE_TYPES = {"point", "keypoint"}

# A keypoint just outside its object is still attached when it is this close,
# relative to the object's larger side.
NEAREST_OBJECT_FACTOR = 0.10
NEAREST_OBJECT_MIN_PX = 8.0

# Label tokens that mark the two members of a mirrored keypoint pair.  A pair
# is two labels that are identical except for one of these tokens, so
# ``left_eye``/``right_eye``, ``eye_left``/``eye_right`` and ``L_eye``/``R_eye``
# are all recognised without the user declaring anything.
LEFT_TOKENS = {"left", "l", "lt"}
RIGHT_TOKENS = {"right", "r", "rt"}

_LABEL_TOKEN = re.compile(r"[^a-z0-9]+")


def is_object_shape(shape: dict) -> bool:
    """Whether ``shape`` can be a keypoint parent."""
    return (shape.get("shape_type") or "").lower() in OBJECT_SHAPE_TYPES


def is_keypoint_shape(shape: dict) -> bool:
    """Whether ``shape`` is a point/keypoint annotation."""
    return (shape.get("shape_type") or "").lower() in KEYPOINT_SHAPE_TYPES


def shape_points(shape: dict) -> List[Tuple[float, float]]:
    """Return a shape's points as ``[(x, y), ...]``."""
    points = []
    for point in shape.get("points") or []:
        try:
            points.append((float(point[0]), float(point[1])))
        except (IndexError, TypeError, ValueError):
            continue
    return points


def shape_polygon(shape: dict) -> List[List[float]]:
    """Return a polygon representation of an object shape.

    LabelMe stores rectangles as two opposite corners; the rest of the pipeline
    wants a closed outline, so they are expanded to four corners here.
    """
    shape_type = (shape.get("shape_type") or "").lower()
    points = shape_points(shape)
    if not points:
        return []

    if shape_type == "rectangle":
        if len(points) >= 4:
            return [[x, y] for x, y in points]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    if shape_type in ("circle", "ellipse") and len(points) >= 2:
        # LabelMe circles are centre + edge point. Approximate with the bbox.
        (cx, cy), (ex, ey) = points[0], points[1]
        radius = math.hypot(ex - cx, ey - cy)
        if radius <= 0:
            return []
        x1, y1 = cx - radius, cy - radius
        x2, y2 = cx + radius, cy + radius
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    return [[x, y] for x, y in points]


def shape_bbox(shape: dict) -> Optional[List[float]]:
    """Return ``[x1, y1, x2, y2]`` for any shape, or ``None`` when empty."""
    points = shape_points(shape)
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def polygon_area(polygon: List[Iterable[float]]) -> float:
    """Absolute area of a polygon."""
    if len(polygon) < 3:
        return 0.0
    return abs(float(cv2.contourArea(np.asarray(polygon, dtype=np.float32))))


def point_in_polygon(point: Tuple[float, float], polygon: List) -> bool:
    """Whether ``point`` lies inside ``polygon`` (boundary counts)."""
    if len(polygon) < 3:
        return False
    result = cv2.pointPolygonTest(
        np.asarray(polygon, dtype=np.float32),
        (float(point[0]), float(point[1])),
        False,
    )
    return result >= 0


def point_in_bbox(point: Tuple[float, float], bbox: List[float]) -> bool:
    """Whether ``point`` lies inside ``[x1, y1, x2, y2]``."""
    if not bbox:
        return False
    x, y = float(point[0]), float(point[1])
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def distance_to_bbox(point: Tuple[float, float], bbox: List[float]) -> float:
    """Shortest distance from ``point`` to a bbox (0 when inside)."""
    x, y = float(point[0]), float(point[1])
    dx = max(bbox[0] - x, 0.0, x - bbox[2])
    dy = max(bbox[1] - y, 0.0, y - bbox[3])
    return math.hypot(dx, dy)


def polygon_centroid(polygon: List[Iterable[float]]) -> Optional[Tuple[float, float]]:
    """Area centroid of a polygon, falling back to the vertex mean."""
    if not polygon:
        return None
    if len(polygon) >= 3:
        moments = cv2.moments(np.asarray(polygon, dtype=np.float32))
        if moments["m00"]:
            return (
                float(moments["m10"] / moments["m00"]),
                float(moments["m01"] / moments["m00"]),
            )
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def object_axes(
    polygon: List[Iterable[float]],
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return ``(major, side)`` unit vectors for an object outline.

    ``major`` follows the outline's longest dimension (for a head: top to
    chin) and points down the image.  ``side`` is perpendicular to it and
    points right, so the sign of a point's projection on ``side`` says which
    half of the object it lies in.  That is what lets a left/right keypoint
    pair be assigned without relying on the model, which cannot tell mirror
    images apart.

    A roughly square outline has no meaningful orientation, so the image axes
    are returned instead of an unstable eigenvector.
    """
    points = [
        (float(point[0]), float(point[1]))
        for point in polygon or []
        if len(point) >= 2
    ]
    if len(points) < 3:
        return (0.0, 1.0), (1.0, 0.0)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)

    cov_xx = sum((x - mean_x) ** 2 for x in xs) / len(points)
    cov_yy = sum((y - mean_y) ** 2 for y in ys) / len(points)
    cov_xy = sum(
        (x - mean_x) * (y - mean_y) for x, y in points
    ) / len(points)

    # Closed-form 2x2 eigen-decomposition; the larger eigenvalue's vector is
    # the major axis.
    trace = cov_xx + cov_yy
    root = math.hypot(cov_xx - cov_yy, 2.0 * cov_xy)
    large = (trace + root) / 2.0
    small = (trace - root) / 2.0
    if large <= 1e-9 or large < small * 1.15:
        return (0.0, 1.0), (1.0, 0.0)

    if abs(cov_xy) > 1e-9:
        major = (large - cov_yy, cov_xy)
    elif cov_xx >= cov_yy:
        major = (1.0, 0.0)
    else:
        major = (0.0, 1.0)
    length = math.hypot(*major)
    if length <= 1e-9:
        return (0.0, 1.0), (1.0, 0.0)
    major = (major[0] / length, major[1] / length)

    # Canonicalise: the major axis points down, the side axis points right.
    # Both flips are arbitrary for an eigenvector, so fixing them makes the
    # sign convention comparable between a reference and a target.
    if major[1] < -1e-9 or (abs(major[1]) <= 1e-9 and major[0] < 0):
        major = (-major[0], -major[1])
    side = (major[1], -major[0])
    if side[0] < -1e-9 or (abs(side[0]) <= 1e-9 and side[1] > 0):
        side = (-side[0], -side[1])
    return major, side


def detect_keypoint_pairs(labels: Iterable[str]) -> List[Tuple[str, str]]:
    """Find labels that name the same keypoint on opposite sides.

    Returns ``[(left_label, right_label), ...]``.  Labels are compared as
    token lists, so ``left_eye`` pairs with ``right_eye`` but ``left_ear``
    pairs with nothing when ``right_ear`` is absent.  Order is preserved so
    the result is stable between runs.
    """
    token_lists: Dict[str, List[str]] = {}
    for label in labels:
        text = str(label)
        if not text or text in token_lists:
            continue
        token_lists[text] = [
            token for token in _LABEL_TOKEN.split(text.lower()) if token
        ]

    pairs: List[Tuple[str, str]] = []
    seen = set()
    for label, tokens in token_lists.items():
        for index, token in enumerate(tokens):
            if token not in LEFT_TOKENS:
                continue
            for replacement in RIGHT_TOKENS:
                wanted = tokens[:index] + [replacement] + tokens[index + 1:]
                for other, other_tokens in token_lists.items():
                    if other == label or other_tokens != wanted:
                        continue
                    key = tuple(sorted((label, other)))
                    if key in seen:
                        continue
                    seen.add(key)
                    pairs.append((label, other))
    return pairs


def next_group_id(shapes: List[dict]) -> int:
    """Return a group id that is not used by ``shapes`` yet."""
    used = set()
    for shape in shapes or []:
        value = shape.get("group_id")
        if isinstance(value, int) and not isinstance(value, bool):
            used.add(value)
        elif isinstance(value, str) and value.isdigit():
            used.add(int(value))
    return max(used, default=0) + 1


def assign_keypoints_to_objects(shapes: List[dict]) -> Tuple[List[dict], List[dict]]:
    """Attach point shapes to the object that contains them.

    Returns ``(objects, orphan_keypoints)``.  Each object keeps a ``keypoints``
    list of ``{"label", "x", "y", "shape"}`` entries.
    """
    objects: List[dict] = []
    for index, shape in enumerate(shapes or []):
        if not is_object_shape(shape):
            continue
        bbox = shape_bbox(shape)
        polygon = shape_polygon(shape)
        if bbox is None:
            continue
        objects.append({
            "index": index,
            "label": shape.get("label") or "object",
            "shape": shape,
            "bbox": bbox,
            "polygon": polygon,
            "keypoints": [],
        })

    # Map an existing group id to its object, so explicit grouping wins.
    by_group = {}
    for obj in objects:
        group_id = obj["shape"].get("group_id")
        if group_id is not None:
            by_group[str(group_id)] = obj

    orphans: List[dict] = []
    for shape in shapes or []:
        if not is_keypoint_shape(shape):
            continue
        points = shape_points(shape)
        if not points:
            continue
        point = points[0]
        entry = {
            "label": shape.get("label") or "keypoint",
            "x": point[0],
            "y": point[1],
            "shape": shape,
        }

        group_id = shape.get("group_id")
        target = by_group.get(str(group_id)) if group_id is not None else None

        if target is None:
            containing = [
                obj for obj in objects
                if point_in_polygon(point, obj["polygon"])
            ]
            if not containing:
                containing = [
                    obj for obj in objects
                    if point_in_bbox(point, obj["bbox"])
                ]
            if containing:
                # The smallest enclosing object is the most specific parent.
                target = min(
                    containing,
                    key=lambda obj: polygon_area(obj["polygon"])
                    or (
                        (obj["bbox"][2] - obj["bbox"][0])
                        * (obj["bbox"][3] - obj["bbox"][1])
                    ),
                )

        if target is None and objects:
            nearest = min(
                objects,
                key=lambda obj: distance_to_bbox(point, obj["bbox"]),
            )
            distance = distance_to_bbox(point, nearest["bbox"])
            width = nearest["bbox"][2] - nearest["bbox"][0]
            height = nearest["bbox"][3] - nearest["bbox"][1]
            tolerance = max(
                NEAREST_OBJECT_MIN_PX,
                NEAREST_OBJECT_FACTOR * max(width, height),
            )
            if distance <= tolerance:
                target = nearest

        if target is not None:
            target["keypoints"].append(entry)
        else:
            orphans.append(entry)

    return objects, orphans


def _state(objects: List[dict], orphans: List[dict]) -> str:
    if any(obj["keypoints"] for obj in objects):
        return "ready"
    if objects:
        return "object_only"
    if orphans:
        return "points_only"
    return "empty"


def build_reference(
    project_id: int,
    image_id: int,
    *,
    image: Optional[dict] = None,
    project: Optional[dict] = None,
    shapes: Optional[List[dict]] = None,
) -> Optional[dict]:
    """Build one reference description for ``image_id``.

    ``shapes`` may be supplied by a caller that already loaded the annotation
    (the dialog does this in one query); otherwise it is read here.
    """
    if image is None:
        image = get_image(image_id)
    if image is None:
        return None
    if project is None:
        project = get_project(project_id)
    if project is None:
        return None
    if shapes is None:
        annotation = get_annotation(image_id)
        shapes = list(annotation["data"].get("shapes") or []) if annotation else []

    objects, orphans = assign_keypoints_to_objects(shapes)
    # A database-backed image has no file in the project. Record the path it
    # *will* have once materialised: the picker builds a reference for every
    # image and must not copy blobs to disk on the UI thread. Callers that
    # actually open the image run :func:`materialise_reference` first.
    relative = image.get("relative_path") or image.get("filename") or ""
    if (image.get("storage") or "file") == "db":
        image_path = str(cache_path_for(image))
    else:
        image_path = os.path.join(project["base_path"], relative) if relative else ""
    # ``match_in_object`` crops the reference from its own image, so every
    # object must carry the source path.  Attaching it here (rather than in the
    # caller) keeps ``objects_with_keypoints`` usable on its own.
    for obj in objects:
        obj["image_path"] = image_path
        obj["image_id"] = int(image_id)
    return {
        "image_id": int(image_id),
        "image_path": image_path,
        "filename": image.get("filename") or os.path.basename(image_path),
        "width": image.get("width") or 0,
        "height": image.get("height") or 0,
        "objects": objects,
        "orphan_keypoints": orphans,
        "state": _state(objects, orphans),
        "shape_count": len(shapes),
    }


def materialise_reference(reference: Optional[dict]) -> Optional[dict]:
    """Make a reference's ``image_path`` point at a readable file.

    Database-backed images are written to the scratch cache here, on the
    worker thread that is about to read them, rather than while the picker is
    being populated. Remote (SSH) images are fetched on demand with a
    dedicated connection, so a reference that was never scrolled into view
    still resolves.
    """
    if not reference:
        return reference
    image = get_image(int(reference.get("image_id") or 0))
    if not image:
        return reference
    project = get_project(image.get("project_id"))
    path = resolve_image_path(image, project)
    if not path or not os.path.exists(path):
        path = _fetch_remote_reference(image, project)
    if not path:
        return reference
    reference["image_path"] = path
    for obj in reference.get("objects") or []:
        obj["image_path"] = path
    return reference


def _fetch_remote_reference(image: dict, project: Optional[dict]) -> Optional[str]:
    """Fetch a remote reference image with a one-shot SSH connection."""
    if not project or not project.get('remote_host'):
        return None
    local_path = os.path.join(project['base_path'], image['relative_path'])
    if os.path.exists(local_path):
        return local_path
    try:
        from annotation_engine.services.ssh_client import (
            SSHClient, decode_secret,
        )

        password, key_file = decode_secret(project.get('remote_secret') or '')
        client = SSHClient(
            project['remote_host'],
            project.get('remote_port') or 22,
            project.get('remote_user') or '',
            password,
            key_file,
        )
        try:
            client.connect()
            remote_path = posixpath.join(
                (project.get('remote_dir') or '').replace('\\', '/'),
                image['relative_path'].replace('\\', '/'),
            )
            staging = local_path + f".fetch.{threading.get_ident()}"
            try:
                if not client.fetch(remote_path, staging):
                    return None
                os.replace(staging, local_path)
            finally:
                try:
                    os.unlink(staging)
                except OSError:
                    pass
        finally:
            client.close()
    except Exception as exc:
        logger.warning(
            "Could not fetch reference image %s: %s", image.get('id'), exc
        )
        return None
    return local_path


def list_reference_candidates(
    project_id: int, image_ids: Optional[Iterable[int]] = None
) -> List[dict]:
    """Return every project image with its reference readiness.

    Unlike the older DINOv2 tab, this intentionally includes images without
    annotations: the user can pick an empty image and annotate it with the
    normal canvas tools before using it as a reference.
    """
    images = get_project_images(project_id)
    wanted = set(int(i) for i in image_ids) if image_ids else None
    if wanted is not None:
        images = [img for img in images if int(img["id"]) in wanted]
    if not images:
        return []

    project = get_project(project_id)
    if project is None:
        return []

    annotations = get_project_annotations(project_id)
    candidates = []
    for image in images:
        shapes = annotations.get(int(image["id"]), [])
        reference = build_reference(
            project_id,
            int(image["id"]),
            image=image,
            project=project,
            shapes=shapes,
        )
        if reference is not None:
            candidates.append(reference)
    return candidates


def reference_summary(reference: Optional[dict]) -> str:
    """Short human-readable status for the dialog.

    The picker distinguishes ``Ready`` (objects with keypoints), ``Objects
    only`` (objects but no keypoints yet) and ``Empty`` (no usable annotation
    at all).  A box count is included because boxes are a valid reference for
    YOLO-E's visual prompts even when they are not ready for DINOv2.
    """
    if not reference:
        return "No reference selected"
    objects = reference.get("objects") or []
    boxes = sum(
        1 for obj in objects
        if ((obj.get("shape") or {}).get("shape_type") or "").lower()
        == "rectangle"
    )
    keypoints = sum(len(obj.get("keypoints") or []) for obj in objects)
    if not objects:
        if reference.get("orphan_keypoints"):
            return "Missing object — points only"
        return "Empty — annotate this image first"

    detail = f"{len(objects)} object(s)"
    if boxes:
        detail += f" ({boxes} box{'es' if boxes != 1 else ''})"
    if keypoints:
        return f"Ready — {detail}, {keypoints} keypoint(s)"
    return f"Objects only — {detail}, no keypoints"


def objects_with_keypoints(reference: Optional[dict]) -> List[dict]:
    """Reference objects that can seed DINOv2 matching."""
    if not reference:
        return []
    return [obj for obj in reference.get("objects") or [] if obj.get("keypoints")]


def objects_for_prompts(reference: Optional[dict]) -> List[dict]:
    """Reference objects that can seed a YOLO-E visual prompt."""
    if not reference:
        return []
    return [
        obj for obj in reference.get("objects") or []
        if obj.get("bbox")
    ]


def visual_prompt_specs(reference: Optional[dict]) -> List[dict]:
    """Convert a reference into ``prepare_visual`` input.

    Only the bounding box is sent: YOLO-E's visual prompt is box-based, and
    ``bbox`` is derived from the object's points, so a hand-drawn polygon or a
    refined outline still produces a tight prompt.
    """
    if not reference:
        return []
    prompts = [
        {"bbox": list(obj["bbox"]), "label": obj["label"]}
        for obj in objects_for_prompts(reference)
    ]
    if not prompts:
        return []
    return [{
        "image_path": reference.get("image_path"),
        "prompts": prompts,
    }]
