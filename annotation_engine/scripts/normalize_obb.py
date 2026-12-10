"""
AnnotationEngine Desktop - Oriented-rectangle point-order migration

Older Prompt OBB builds ordered a rotated rectangle's corners starting at its
top-most corner.  LabelMe draws the direction arrow along the first edge
(``points[1] - points[0]``), so for a hull that rose to the right the arrow
pointed down the short side instead of along the hull.

This script rewrites existing ``oriented_rectangle`` shapes so the first edge
is the long axis, matching what new runs produce.  Only the point order
changes: the rectangle itself is untouched, so no annotation is lost and
nothing has to be re-inferred.

Usage::

    python -m annotation_engine.scripts.normalize_obb --project "syauqi ganteng"
    python -m annotation_engine.scripts.normalize_obb --project 25 --dry-run
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from annotation_engine.core.database import (  # noqa: E402
    get_project,
    get_project_backup,
    get_project_images,
    save_annotation,
    get_annotation,
)
from annotation_engine.services.obb_refine import (  # noqa: E402
    canonical_oriented_points,
    first_edge_angle,
)
from annotation_engine.utils.file_ops import (  # noqa: E402
    build_labelme_payload,
    write_labelme_json,
)


def normalize_shapes(shapes):
    """Return ``(shapes, changed_count)`` with canonical oriented corners.

    Shapes whose direction was set by hand are skipped: re-canonicalising them
    would silently undo the user's correction.
    """
    changed = 0
    output = []
    for shape in shapes or []:
        if (
            shape.get('shape_type') == 'oriented_rectangle'
            and len(shape.get('points') or []) == 4
            and (shape.get('flags') or {}).get('direction') != 'manual'
        ):
            ordered = canonical_oriented_points(shape['points'])
            if ordered and ordered != shape['points']:
                shape = {**shape, 'points': ordered}
                changed += 1
        output.append(shape)
    return output, changed


def _resolve_project(name_or_id):
    if str(name_or_id).isdigit():
        return get_project(int(name_or_id))
    for project in _all_projects():
        if project['name'] == name_or_id:
            return project
    return None


def _all_projects():
    from annotation_engine.core.database import get_database

    rows = get_database().fetch_all("SELECT * FROM projects ORDER BY id")
    return [dict(row) for row in rows]


def normalize_project(project, *, dry_run=False):
    """Rewrite a project's oriented rectangles; return a summary dict."""
    base = Path(project['base_path'])
    labels_dir = base / 'labels'
    # When the project stores labels only in the database there is no mirror
    # file to rewrite; the annotation row is the single source of truth.
    write_mirrors = get_project_backup(project['id']) and labels_dir.is_dir()
    summary = {'images': 0, 'changed': 0, 'before': [], 'after': []}

    for image in get_project_images(project['id']):
        annotation = get_annotation(image['id'])
        if not annotation:
            continue
        data = annotation['data']
        shapes, changed = normalize_shapes(data.get('shapes') or [])
        if not changed:
            continue

        summary['images'] += 1
        summary['changed'] += changed
        for old, new in zip(data.get('shapes') or [], shapes):
            if old.get('points') != new.get('points'):
                summary['before'].append(round(first_edge_angle(old['points']), 1))
                summary['after'].append(round(first_edge_angle(new['points']), 1))

        if dry_run:
            continue

        relative = (image.get('relative_path') or '').replace(chr(92), '/')
        image_path = (
            image.get('filename') or ''
            if (image.get('storage') or 'file') == 'db'
            else f"../{relative}"
        )
        payload = build_labelme_payload(
            shapes=shapes,
            image_path=image_path,
            image_width=image.get('width') or 0,
            image_height=image.get('height') or 0,
        )
        save_annotation(image['id'], payload)
        filename = image.get('filename') or ''
        if write_mirrors and filename:
            write_labelme_json(payload, labels_dir / f"{Path(filename).stem}.json")

    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Re-order oriented-rectangle corners so LabelMe's "
                    "direction arrow follows the long axis."
    )
    parser.add_argument('--project', required=True,
                        help='Project name or numeric id')
    parser.add_argument('--dry-run', action='store_true',
                        help='Report what would change without writing')
    args = parser.parse_args(argv)

    project = _resolve_project(args.project)
    if not project:
        print(f"Project not found: {args.project}")
        return 1

    summary = normalize_project(project, dry_run=args.dry_run)
    verb = "would fix" if args.dry_run else "fixed"
    print(f"{project['name']}: {verb} {summary['changed']} shape(s) "
          f"across {summary['images']} image(s)")
    if summary['before']:
        pairs = ", ".join(
            f"{old}->{new}"
            for old, new in zip(summary['before'], summary['after'])
        )
        print(f"first-edge angles (deg): {pairs}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
