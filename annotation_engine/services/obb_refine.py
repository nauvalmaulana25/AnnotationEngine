"""
AnnotationEngine Desktop - Prompt OBB helpers

Grounding DINO proposes axis-aligned boxes from a text prompt, MobileSAM turns
each box into a mask, and OpenCV fits the mask's minimum-area rotated
rectangle.  This module assembles the resulting shape dictionaries and owns
the corner ordering, so the pipeline can be tested without Qt or model weights.

Corner order matters: LabelMe draws an oriented rectangle's direction arrow
along the **first edge**, ``points[1] - points[0]``.  Every rectangle this
module produces therefore starts on its long axis, pointing right (or down for
a near-vertical object), which keeps the arrow stable across tilts.
"""
import math
from typing import List

import numpy as np

ORIENTED_SHAPE_TYPE = 'oriented_rectangle'
RECTANGLE_SHAPE_TYPE = 'rectangle'

# Edges flatter than this are treated as horizontal, so a hull that is
# "almost" horizontal still resolves to the same direction.
NEAR_VERTICAL_TOLERANCE = 1e-6

# Two edges within this ratio of each other count as equally long.  Below it
# the rectangle is effectively square and its "long axis" is arbitrary, so the
# arrow defaults to "right".  Keep this tight: a wide band would let a hull's
# *short* edge win whenever it happened to point right, which is exactly the
# perpendicular arrow this ordering exists to prevent.
SQUARE_TOLERANCE = 1.02


def canonical_oriented_points(corners) -> List[List[float]]:
    """Order four rectangle corners so the first edge is the long axis.

    LabelMe's arrow follows ``points[0] -> points[1]``, so the starting edge is
    what a user reads as "the direction".  Starting at the top-most corner (as
    an earlier version did) is not rotation-invariant: for a hull that rises to
    the right, the top-most corner is the top-right one, which makes the first
    edge the short vertical side and points the arrow downwards.

    Instead this keeps the winding order, finds the longest edge, and rotates
    the ring so that edge comes first, pointing right (or down when the object
    is near-vertical).  The same rectangle rotated slightly always yields the
    same ordering, so re-runs and edits stay consistent.

    Returns an empty list unless exactly four points are supplied.
    """
    points = np.asarray(corners, dtype=float).reshape(-1, 2)
    if len(points) != 4:
        return []

    centre = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    ring = points[np.argsort(angles)]

    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    longest_length = float(lengths.max())
    # Edges within this ratio of the longest count as equally long.  A
    # near-square mask has no meaningful long axis, so treating a 0.4 px
    # difference as decisive would let rounding choose the arrow direction.
    equally_long = longest_length / SQUARE_TOLERANCE

    def score(index):
        """Longest edge wins; ties prefer right, then down.

        Without the tie-break, a square's arrow would depend on where the
        contour happened to start, flipping between "right" and "down" from
        one run to the next.
        """
        direction = edges[index]
        return (
            float(lengths[index]) >= equally_long,
            direction[0] > NEAR_VERTICAL_TOLERANCE,
            abs(direction[0]) <= NEAR_VERTICAL_TOLERANCE and direction[1] > 0,
            float(lengths[index]),
        )

    longest = max(range(4), key=score)
    direction = edges[longest]
    points_right = direction[0] > NEAR_VERTICAL_TOLERANCE
    points_down = (
        abs(direction[0]) <= NEAR_VERTICAL_TOLERANCE
        and direction[1] > 0
    )
    if not (points_right or points_down):
        # The opposite edge points the canonical way; the ring is symmetric.
        longest = (longest + 2) % 4

    ordered = np.roll(ring, -longest, axis=0)
    return [[float(x), float(y)] for x, y in ordered]


def first_edge_angle(points) -> float:
    """Angle of the first edge in degrees, matching LabelMe's arrow.

    ``0`` points right, ``90`` points down (image coordinates, y grows down).
    """
    if len(points) < 2:
        return 0.0
    dx = float(points[1][0]) - float(points[0][0])
    dy = float(points[1][1]) - float(points[0][1])
    return math.degrees(math.atan2(dy, dx)) % 180


def long_axis_angle(points) -> float:
    """Angle of the rectangle's longest edge, in degrees modulo 180."""
    if len(points) < 4:
        return 0.0
    longest, best = None, -1.0
    for index in range(4):
        a = points[index]
        b = points[(index + 1) % 4]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length > best:
            best, longest = length, index
    return first_edge_angle([points[longest], points[(longest + 1) % 4]])


def rotate_obb_points(points, degrees: int):
    """Advance an oriented box's direction arrow by ``degrees``.

    Only the starting corner changes: the same four corners describe the same
    rectangle, but LabelMe draws the arrow along ``points[0] -> points[1]``, so
    rolling the ring turns the arrow.  ``+90`` goes right -> down, ``-90`` goes
    right -> up, and four presses return the original order.

    The input order is used as-is rather than re-canonicalised, so a manual
    rotation is not silently undone on the next edit.

    Returns an ``(N, 2)`` float array, matching ``Shape.points`` (LabelMe
    subtracts consecutive points, which a list cannot do).
    """
    array = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(array) != 4:
        return array
    step = int(round(degrees / 90.0)) % 4
    if not step:
        return array
    return np.roll(array, -step, axis=0)


def oriented_shape(label: str, corners: List[List[float]]) -> dict:
    """Build an ``oriented_rectangle`` shape from four corner points.

    The corners are re-ordered so the first edge is the long axis, which is the
    edge LabelMe draws the direction arrow along.
    """
    return {
        'label': label or 'object',
        'points': canonical_oriented_points(corners),
        'group_id': None,
        'description': '',
        'shape_type': ORIENTED_SHAPE_TYPE,
        'flags': {},
        'mask': None,
    }


def fallback_rectangle_shape(label: str, box: List[float]) -> dict:
    """Build an axis-aligned rectangle from a DINO ``[x1, y1, x2, y2]`` box."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return {
        'label': label or 'object',
        'points': [[x1, y1], [x2, y2]],
        'group_id': None,
        'description': '',
        'shape_type': RECTANGLE_SHAPE_TYPE,
        'flags': {},
        'mask': None,
    }