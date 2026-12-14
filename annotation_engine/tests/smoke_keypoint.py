"""Headless smoke test for the keypoint reference + transfer pipeline."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_keypoint_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PIL import Image, ImageDraw
from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def shape(label, points, shape_type="polygon", group_id=None):
    return {
        "label": label,
        "points": points,
        "shape_type": shape_type,
        "flags": {},
        "group_id": group_id,
        "description": "",
        "mask": None,
    }


# ------------------------------------------------------- reference helpers
from annotation_engine.services import keypoint_references as kr

rect = shape("eye", [[10, 10], [110, 110]], "rectangle")
check("rectangle polygon expands to four corners",
      kr.shape_polygon(rect) == [[10, 10], [110, 10], [110, 110], [10, 110]],
      kr.shape_polygon(rect))
check("rectangle bbox is min/max corners",
      kr.shape_bbox(rect) == [10.0, 10.0, 110.0, 110.0], kr.shape_bbox(rect))
check("polygon centroid is the area centre",
      kr.polygon_centroid(kr.shape_polygon(rect)) == (60.0, 60.0),
      kr.polygon_centroid(kr.shape_polygon(rect)))
check("point-in-polygon includes the interior",
      kr.point_in_polygon((50, 50), kr.shape_polygon(rect)))
check("point-in-bbox rejects outside points",
      not kr.point_in_bbox((5, 5), kr.shape_bbox(rect)))

shapes = [
    shape("left", [[0, 0], [100, 0], [100, 100], [0, 100]]),
    shape("right", [[200, 200], [300, 200], [300, 300], [200, 300]]),
    shape("grouped", [[400, 0], [500, 0], [500, 100], [400, 100]],
          group_id=3),
    shape("inside", [[50, 50]], "point"),
    shape("near", [[105, 50]], "point"),
    shape("far", [[700, 700]], "point"),
    shape("by-group", [[450, 50]], "point", group_id=3),
]
objects, orphans = kr.assign_keypoints_to_objects(shapes)
by_label = {obj["label"]: obj for obj in objects}
check("object shapes become references", len(objects) == 3, [o["label"] for o in objects])
check("inside point attaches by containment",
      "inside" in [k["label"] for k in by_label["left"]["keypoints"]],
      by_label["left"]["keypoints"])
check("near point attaches by tolerance",
      [k["label"] for k in by_label["left"]["keypoints"]] == ["inside", "near"],
      by_label["left"]["keypoints"])
check("explicit group id beats containment",
      [k["label"] for k in by_label["grouped"]["keypoints"]] == ["by-group"],
      by_label["grouped"]["keypoints"])
check("distant ungrouped point stays orphaned",
      [k["label"] for k in orphans] == ["far"], orphans)
check("next group id skips used ids",
      kr.next_group_id(shapes) == 4, kr.next_group_id(shapes))
check("next group id handles string ids",
      kr.next_group_id([{"group_id": "7"}]) == 8)

# ------------------------------------------------------- database references
project_id = dbm.create_project("Keypoints", TMP / "projects")
# QSettings persists between test runs; start from a clean few-shot selection.
QSettings().remove(f"auto_annotate/keypoint_references/{project_id}")
QSettings().remove(f"auto_annotate/yoloe_references/{project_id}")
QSettings().remove(f"auto_annotate/keypoint_pairs/{project_id}")
base = Path(dbm.get_project(project_id)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
image_ids = []
for name in ("ref.png", "target.png", "empty.png"):
    path = base / "images" / name
    pixmap = QPixmap(320, 240)
    pixmap.fill(QColor("white"))
    pixmap.save(str(path))
    image_ids.append(dbm.add_image(project_id, name, f"images/{name}", 320, 240))

dbm.save_annotation(image_ids[0], {
    "shapes": [
        shape("eye", [[10, 10], [110, 10], [110, 110], [10, 110]]),
        shape("pupil", [[60, 60]], "point", group_id=1),
    ],
    "imagePath": "ref.png",
    "imageWidth": 320,
    "imageHeight": 240,
})

reference = kr.build_reference(project_id, image_ids[0])
check("build_reference reads saved shapes",
      reference["state"] == "ready"
      and reference["objects"][0]["keypoints"][0]["label"] == "pupil",
      reference)
check("reference summary reports objects and points",
      kr.reference_summary(reference).startswith("Ready —")
      and "1 keypoint(s)" in kr.reference_summary(reference),
      kr.reference_summary(reference))

candidates = kr.list_reference_candidates(project_id)
check("reference picker lists every project image",
      len(candidates) == 3, [c["filename"] for c in candidates])
states = {c["filename"]: c["state"] for c in candidates}
check("empty images are still listed as references",
      states["empty.png"] == "empty", states)
check("objects with points are selected for DINOv2",
      len(kr.objects_with_keypoints(reference)) == 1)
check("reference objects carry their source image",
      kr.objects_with_keypoints(reference)[0]["image_path"]
      == reference["image_path"],
      kr.objects_with_keypoints(reference)[0])
check("visual prompt spec carries the image and boxes",
      kr.visual_prompt_specs(reference)[0]["image_path"].endswith("ref.png")
      and kr.visual_prompt_specs(reference)[0]["prompts"][0]["label"] == "eye",
      kr.visual_prompt_specs(reference))

# ------------------------------------------------------- DINOv2 transfer
from annotation_engine.services.dinov2 import DINOv2KeypointService

asset_dir = TMP / "assets"
asset_dir.mkdir()


def make_image(path, box):
    image = Image.new("RGB", (300, 300), (240, 240, 240))
    drawing = ImageDraw.Draw(image)
    drawing.rectangle(box, fill=(220, 40, 40))
    drawing.ellipse(
        (box[0] + 15, box[1] + 15, box[0] + 35, box[1] + 35),
        fill=(20, 20, 20),
    )
    image.save(path)


ref_path = asset_dir / "ref.png"
target_path = asset_dir / "target.png"
make_image(ref_path, (50, 50, 120, 120))
make_image(target_path, (160, 80, 230, 150))

dinov2 = DINOv2KeypointService(device="cpu")
matches = dinov2.match_in_object(
    str(target_path),
    [[160, 80], [230, 80], [230, 150], [160, 150]],
    [{
        "image_path": str(ref_path),
        "polygon": [[50, 50], [120, 50], [120, 120], [50, 120]],
        "keypoints": [{"label": "dot", "x": 75, "y": 75}],
    }],
    similarity_threshold=0.2,
    margin=4,
)
check("DINOv2 finds the reference keypoint", len(matches) == 1, matches)
if matches:
    match = matches[0]
    check("DINOv2 transfers the relative keypoint position",
          abs(match["x"] - 185) <= 6 and abs(match["y"] - 105) <= 6, match)
    check("DINOv2 keeps the keypoint label and score",
          match["label"] == "dot" and match["score"] > 0.9, match)

# Regression: the mask grid used to stay on the CPU while DINOv2 ran on CUDA,
# so every match raised "expected self and mask to be on the same device".
try:
    import torch
except ImportError:  # pragma: no cover - torch is a hard dependency here
    torch = None
if torch is not None and torch.cuda.is_available():
    gpu_dinov2 = DINOv2KeypointService(device="cuda:0")
    gpu_matches = gpu_dinov2.match_in_object(
        str(target_path),
        [[160, 80], [230, 80], [230, 150], [160, 150]],
        [{
            "image_path": str(ref_path),
            "polygon": [[50, 50], [120, 50], [120, 120], [50, 120]],
            "keypoints": [{"label": "dot", "x": 75, "y": 75}],
        }],
        similarity_threshold=0.2,
        margin=4,
    )
    check("DINOv2 transfers keypoints on CUDA", len(gpu_matches) == 1,
          gpu_matches)

# Regression: objects built by build_reference must satisfy match_in_object's
# contract (they need their own image_path).  This is the crash that made the
# DINOv2 and Both methods silently write nothing.
built_objects = kr.objects_with_keypoints(reference)
built_matches = dinov2.match_in_object(
    str(target_path),
    [[160, 80], [230, 80], [230, 150], [160, 150]],
    built_objects,
    similarity_threshold=0.0,
    margin=4,
)
check("build_reference objects feed match_in_object directly",
      isinstance(built_matches, list), built_matches)

# ------------------------------------------------------- pair matching
# One argmax per label puts both eyes on the same spot, because the two
# similarity maps are nearly identical.  The pair path keeps two peaks and
# labels each by the side of the object it falls in.
import math

import torch


def eye_grid(eyes, side=37, dim=4):
    """Patch tokens where every eye patch carries the same descriptor."""
    tokens = torch.zeros(side * side, dim)
    tokens[:, 1] = 1.0
    for x, y in eyes:
        patch_x = int(x / 300 * side)
        patch_y = int(y / 300 * side)
        tokens[patch_y * side + patch_x] = torch.tensor(
            [1.0, 0.0, 0.0, 0.0]
        )
    return tokens


def synthetic_matcher(grid):
    """A DINOv2 service whose patch tokens are supplied, not computed."""
    service = object.__new__(DINOv2KeypointService)
    service.processor = None
    service.device = torch.device("cpu")
    service.model_name = "synthetic"

    def patch_tokens(tensor):
        return grid, int(round(math.sqrt(grid.shape[0])))

    service._patch_tokens = patch_tokens
    return service


pair_image = asset_dir / "pair.png"
Image.new("RGB", (300, 300), (200, 200, 200)).save(pair_image)
pair_polygon = [[0, 0], [300, 0], [300, 300], [0, 300]]
pair_reference = {
    "image_path": str(pair_image),
    "polygon": pair_polygon,
    "keypoints": [
        {"label": "left_eye", "x": 110, "y": 130},
        {"label": "right_eye", "x": 190, "y": 130},
    ],
}
matcher = synthetic_matcher(eye_grid([(110, 130), (190, 130)]))

paired = matcher.match_in_object(
    str(pair_image), pair_polygon, [pair_reference],
    similarity_threshold=0.5, margin=0,
)
paired_by_label = {match["label"]: match for match in paired}
check("a mirrored pair yields one point per side",
      set(paired_by_label) == {"left_eye", "right_eye"}, paired)
check("the left label lands on the left peak",
      abs(paired_by_label["left_eye"]["x"] - 110) <= 20,
      paired_by_label.get("left_eye"))
check("the right label lands on the right peak",
      abs(paired_by_label["right_eye"]["x"] - 190) <= 20,
      paired_by_label.get("right_eye"))
check("a clean pair is not flagged as collapsed",
      not any(match.get("collapsed") for match in paired), paired)

legacy = matcher.match_in_object(
    str(pair_image), pair_polygon, [pair_reference],
    similarity_threshold=0.5, margin=0, pairs=[],
)
legacy_by_label = {match["label"]: match for match in legacy}
check("without pairing both labels pick the same eye",
      len(legacy_by_label) == 2
      and abs(legacy_by_label["left_eye"]["x"]
              - legacy_by_label["right_eye"]["x"]) < 1.0,
      legacy)


def draw_head(path, origin, scale, hide_right=False):
    """A face whose eyes are identical, so the model cannot use colour."""
    image = Image.new("RGB", (400, 400), (235, 235, 230))
    drawing = ImageDraw.Draw(image)
    ox, oy = origin
    s = scale
    drawing.ellipse((ox, oy, ox + 200 * s, oy + 240 * s),
                    fill=(226, 190, 160))
    drawing.ellipse((ox, oy, ox + 200 * s, oy + 100 * s),
                    fill=(60, 45, 35))
    eyes = [("person_left", 140)]
    if not hide_right:
        eyes.append(("person_right", 60))
    for _name, ex in eyes:
        cx, cy = ox + ex * s, oy + 120 * s
        drawing.ellipse((cx - 18 * s, cy - 12 * s,
                         cx + 18 * s, cy + 12 * s), fill=(70, 70, 70))
        drawing.ellipse((cx - 7 * s, cy - 7 * s,
                         cx + 7 * s, cy + 7 * s), fill=(15, 15, 15))
    drawing.line((ox + 100 * s, oy + 110 * s, ox + 100 * s, oy + 160 * s),
                 fill=(200, 160, 130), width=max(1, int(4 * s)))
    image.save(path)


face_ref = asset_dir / "face_ref.png"
face_tgt = asset_dir / "face_tgt.png"
draw_head(face_ref, (100, 80), 1.0)
draw_head(face_tgt, (40, 60), 0.7)
face_reference = {
    "image_path": str(face_ref),
    "polygon": [[100, 80], [300, 80], [300, 320], [100, 320]],
    "keypoints": [
        {"label": "left_eye", "x": 240, "y": 200},
        {"label": "right_eye", "x": 160, "y": 200},
    ],
}
face_matches = dinov2.match_in_object(
    str(face_tgt),
    [[40, 60], [180, 60], [180, 228], [40, 228]],
    [face_reference],
    similarity_threshold=0.3,
    margin=4,
)
face_by_label = {match["label"]: match for match in face_matches}
check("real DINOv2 finds both eyes of a mirrored pair",
      set(face_by_label) == {"left_eye", "right_eye"}, face_matches)
if set(face_by_label) == {"left_eye", "right_eye"}:
    # Target geometry: origin (40, 60), scale 0.7, eyes at x=140/60, y=120.
    check("the person's left eye lands on the image right",
          abs(face_by_label["left_eye"]["x"] - (40 + 140 * 0.7)) <= 8
          and abs(face_by_label["left_eye"]["y"] - (60 + 120 * 0.7)) <= 8,
          face_by_label["left_eye"])
    check("the person's right eye lands on the image left",
          abs(face_by_label["right_eye"]["x"] - (40 + 60 * 0.7)) <= 8,
          face_by_label["right_eye"])


# ------------------------------------------------------- visual prompts
# YOLO-E's visual prompt is box-based: a tight polygon prompt collapses
# detection confidence (measured 0.85 -> 0.15 on the kentut project), so the
# spec must carry the bounding box only.
def prompt_reference(shape_type):
    """A reference shaped like ``build_reference`` output."""
    points = (
        [[10, 10], [110, 10], [110, 110], [10, 110]]
        if shape_type == "polygon" else [[10, 10], [110, 110]]
    )
    obj = {
        "index": 0,
        "label": "eye",
        "shape": {
            "label": "eye", "shape_type": shape_type,
            "points": points, "group_id": 7,
        },
        "bbox": [10.0, 10.0, 110.0, 110.0],
        "polygon": [[10.0, 10.0], [110.0, 10.0], [110.0, 110.0], [10.0, 110.0]],
        "keypoints": [],
    }
    return {
        "image_id": 1,
        "image_path": str(asset_dir / "ref.png"),
        "filename": "ref.png",
        "objects": [obj],
        "orphan_keypoints": [],
    }


box_prompt = kr.visual_prompt_specs(prompt_reference("rectangle"))[0]["prompts"][0]
check("visual prompts carry only a box and a label",
      box_prompt == {"bbox": [10.0, 10.0, 110.0, 110.0], "label": "eye"},
      box_prompt)
polygon_prompt = kr.visual_prompt_specs(prompt_reference("polygon"))[0]["prompts"][0]
check("a polygon reference still yields a box prompt",
      polygon_prompt == box_prompt, polygon_prompt)

# A box-only reference is a valid visual example even without keypoints.
box_only_summary = kr.reference_summary(prompt_reference("rectangle"))
check("reference summary names a box-only reference",
      box_only_summary.startswith("Objects only")
      and "1 box" in box_only_summary, box_only_summary)

# ------------------------------------------------------- mirrored pairs
# DINOv2 cannot tell a left eye from a right one, so labels that differ only
# by a side token are matched as one class and split by the object's own axis.
check("left/right labels are recognised as a pair",
      kr.detect_keypoint_pairs(["left_eye", "right_eye"])
      == [("left_eye", "right_eye")],
      kr.detect_keypoint_pairs(["left_eye", "right_eye"]))
check("side tokens work in any position",
      kr.detect_keypoint_pairs(["eye_left", "eye_right"])
      == [("eye_left", "eye_right")]
      and kr.detect_keypoint_pairs(["eye_l", "eye_r"])
      == [("eye_l", "eye_r")],
      kr.detect_keypoint_pairs(["eye_left", "eye_right"]))
check("a lone side label is not a pair",
      kr.detect_keypoint_pairs(["left_ear", "pupil"]) == [],
      kr.detect_keypoint_pairs(["left_ear", "pupil"]))
check("several pairs are found independently",
      kr.detect_keypoint_pairs(
          ["left_eye", "right_eye", "left_pupil", "right_pupil"]
      ) == [("left_eye", "right_eye"), ("left_pupil", "right_pupil")],
      kr.detect_keypoint_pairs(
          ["left_eye", "right_eye", "left_pupil", "right_pupil"]
      ))

head_outline = [[100, 50], [160, 50], [170, 120], [160, 220],
                [100, 220], [90, 120]]
head_major, head_side = kr.object_axes(head_outline)
check("a head outline's major axis points down",
      head_major[1] > 0.9, head_major)
check("its side axis points right",
      head_side[0] > 0.9, head_side)
check("a square outline falls back to the image axes",
      kr.object_axes([[0, 0], [10, 0], [10, 10], [0, 10]])
      == ((0.0, 1.0), (1.0, 0.0)),
      kr.object_axes([[0, 0], [10, 0], [10, 10], [0, 10]]))

# ------------------------------------------------------- dialog
from annotation_engine.ui.dialogs import auto_annotate as aa

real_list = aa.keypoints_tab.list_yoloe_models
real_status = aa.keypoints_tab.yoloe_model_status
aa.keypoints_tab.list_yoloe_models = lambda: ["/tmp/fake-yoloe.pt"]
aa.keypoints_tab.yoloe_model_status = lambda path: {
    "path": Path(path), "present": True, "size": 1, "expected_size": 1,
}

candidate = dict(reference)
dialog = aa.AutoAnnotateDialog(
    None, project_id, [image_ids[0]], labels=["eye"],
    reference_candidates=candidates, initial_tab="keypoints",
    reference_image_id=image_ids[0],
)
check("Keypoints tab replaces the DINOv2 tab",
      [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())][-1]
      == "Keypoints"
      and dialog.tabs.currentWidget() is dialog.keypoints_tab)
check("reference is preselected in the keypoints tab",
      dialog.keypoint_reference_list.currentItem() is not None
      and dialog.keypoint_reference_list.currentItem().data(Qt.UserRole)
      == image_ids[0]
      and [int(c["image_id"]) for c in dialog._checkedKeypointReferences()]
      == [image_ids[0]],
      [int(c["image_id"]) for c in dialog._checkedKeypointReferences()])
check("reference summary is shown",
      "keypoint" in dialog.keypoint_reference_status.text(),
      dialog.keypoint_reference_status.text())

# The third option must not read as "use my references": it detects nothing.
existing_index = dialog.keypoint_localizer.findData("existing")
check("existing localizer is labelled as no-detection",
      existing_index >= 0
      and "no detection" in dialog.keypoint_localizer.itemText(
          existing_index).lower(),
      dialog.keypoint_localizer.itemText(existing_index))
dialog.keypoint_localizer.setCurrentIndex(existing_index)
check("existing localizer hint says it detects nothing",
      "does not detect" in dialog.keypoint_localizer_hint.text().lower(),
      dialog.keypoint_localizer_hint.text())

dialog.keypoint_localizer.setCurrentIndex(
    dialog.keypoint_localizer.findData("text")
)
dialog.keypoint_prompt.setText("eye")
check("text keypoint localizer needs a prompt and model",
      dialog.keypoint_btn.isEnabled())
dialog.keypoint_localizer.setCurrentIndex(
    dialog.keypoint_localizer.findData("visual")
)
check("visual keypoint localizer needs a reference object",
      dialog.keypoint_btn.isEnabled())

dialog.keypoint_method.setCurrentIndex(
    dialog.keypoint_method.findData("dinov2")
)
check("DINOv2 method needs reference keypoints",
      dialog.keypoint_btn.isEnabled())

payloads = []
dialog.runKeypoints.connect(payloads.append)
dialog.keypoint_scope.setCurrentIndex(
    dialog.keypoint_scope.findData(aa.YOLO_SCOPE_ALL)
)
dialog._emitRunKeypoints()
check("keypoint run emits one payload", len(payloads) == 1, payloads)
if payloads:
    payload = payloads[0]
    check("payload carries the pipeline options",
          payload["localizer"] == "visual"
          and payload["method"] == "dinov2"
          and payload["reference_image_id"] == image_ids[0]
          and payload["reference_image_ids"] == [image_ids[0]]
          and payload["centroid_label"] == "centroid"
          and payload["scope"] == aa.YOLO_SCOPE_ALL
          and "device" in payload, payload)

check("keypoint scope offers selected images",
      [dialog.keypoint_scope.itemData(i)
       for i in range(dialog.keypoint_scope.count())]
      == [aa.YOLO_SCOPE_CURRENT, aa.YOLO_SCOPE_SELECTED,
          aa.YOLO_SCOPE_ALL])
check("selected scope shows the selection count",
      "(1)" in dialog.keypoint_scope.itemText(1),
      dialog.keypoint_scope.itemText(1))
dialog.keypoint_scope.setCurrentIndex(
    dialog.keypoint_scope.findData(aa.YOLO_SCOPE_SELECTED)
)
payloads.clear()
dialog._emitRunKeypoints()
check("selected scope is carried in the payload",
      payloads and payloads[0]["scope"] == aa.YOLO_SCOPE_SELECTED
      and payloads[0]["image_ids"] == [image_ids[0]],
      payloads[0] if payloads else None)
dialog.keypoint_scope.setCurrentIndex(
    dialog.keypoint_scope.findData(aa.YOLO_SCOPE_ALL)
)

# ------------------------------------------------------- pair option in the UI
paired_candidate = {
    "image_id": 999,
    "image_path": "/tmp/paired.png",
    "filename": "paired.png",
    "width": 300,
    "height": 300,
    "state": "ready",
    "orphan_keypoints": [],
    "objects": [{
        "index": 0,
        "label": "head",
        "bbox": [0.0, 0.0, 300.0, 300.0],
        "polygon": [[0, 0], [300, 0], [300, 300], [0, 300]],
        "shape": {"label": "head", "shape_type": "polygon"},
        "keypoints": [
            {"label": "left_eye", "x": 110, "y": 130},
            {"label": "right_eye", "x": 190, "y": 130},
        ],
    }],
}
# A separate project id keeps these QSettings away from the shared keys.
pair_project_id = int(project_id) + 5000
QSettings().remove(f"auto_annotate/keypoint_pairs/{pair_project_id}")
QSettings().remove(f"auto_annotate/keypoint_references/{pair_project_id}")
pair_dialog = aa.AutoAnnotateDialog(
    None, pair_project_id, [image_ids[0]], labels=["head"],
    reference_candidates=[paired_candidate], initial_tab="keypoints",
    reference_image_id=999,
)
check("mirror-pair option is offered for left/right labels",
      not pair_dialog.keypoint_pair_row.isHidden()
      and pair_dialog.keypoint_pair_toggle.isChecked()
      and "left_eye" in pair_dialog.keypoint_pair_hint.text(),
      pair_dialog.keypoint_pair_hint.text())
pair_payloads = []
pair_dialog.runKeypoints.connect(pair_payloads.append)
pair_dialog.keypoint_localizer.setCurrentIndex(
    pair_dialog.keypoint_localizer.findData("text")
)
pair_dialog.keypoint_prompt.setText("head")
pair_dialog.keypoint_method.setCurrentIndex(
    pair_dialog.keypoint_method.findData("dinov2")
)
pair_dialog._emitRunKeypoints()
check("payload asks for side assignment",
      pair_payloads and pair_payloads[0]["pair_keypoints"] is True,
      pair_payloads)

# Turning it off is remembered for the project.
pair_dialog.keypoint_pair_toggle.setChecked(False)
pair_dialog._emitRunKeypoints()
check("turning pairing off is carried in the payload",
      pair_payloads[-1]["pair_keypoints"] is False, pair_payloads[-1])
pair_reopened = aa.AutoAnnotateDialog(
    None, pair_project_id, [image_ids[0]], labels=["head"],
    reference_candidates=[paired_candidate], initial_tab="keypoints",
    reference_image_id=999,
)
check("the pair toggle survives reopening",
      pair_reopened.keypoint_pair_toggle.isChecked() is False,
      pair_reopened.keypoint_pair_toggle.isChecked())
pair_dialog.keypoint_method.setCurrentIndex(
    pair_dialog.keypoint_method.findData("centroid")
)
check("pair option hides when DINOv2 is not used",
      pair_dialog.keypoint_pair_row.isHidden(),
      pair_dialog.keypoint_pair_row.isVisible())
pair_dialog.keypoint_method.setCurrentIndex(
    pair_dialog.keypoint_method.findData("dinov2")
)
check("pair option returns for DINOv2 matching",
      not pair_dialog.keypoint_pair_row.isHidden(),
      pair_dialog.keypoint_pair_row.isVisible())
pair_reopened.close()
pair_dialog.close()

# Ticking a second reference makes it a few-shot run.
second_item = next(
    dialog.keypoint_reference_list.item(i)
    for i in range(dialog.keypoint_reference_list.count())
    if int(dialog.keypoint_reference_list.item(i).data(Qt.UserRole))
    == image_ids[1]
)
second_item.setCheckState(Qt.Checked)
few_shot = []
dialog.runKeypoints.connect(few_shot.append)
dialog._emitRunKeypoints()
check("ticking several references emits them all",
      few_shot and sorted(few_shot[0]["reference_image_ids"])
      == sorted([image_ids[0], image_ids[1]]), few_shot)

# The few-shot selection must survive closing and reopening the dialog.
reopened_dialog = aa.AutoAnnotateDialog(
    None, project_id, [image_ids[0]], labels=["eye"],
    reference_candidates=candidates, initial_tab="keypoints",
)
check("ticked references survive reopening",
      sorted(int(c["image_id"])
             for c in reopened_dialog._checkedKeypointReferences())
      == sorted([image_ids[0], image_ids[1]]),
      [int(c["image_id"])
       for c in reopened_dialog._checkedKeypointReferences()])
reopened_dialog.close()
second_item.setCheckState(Qt.Unchecked)

dialog.setKeypointsRunning(True)
check("running disables the keypoint button",
      not dialog.keypoint_btn.isEnabled())
dialog.setKeypointsRunning(False)
check("finishing re-enables the keypoint button",
      dialog.keypoint_btn.isEnabled())

# A reference without keypoints cannot drive DINOv2 but can drive centroids.
dialog.keypoint_method.setCurrentIndex(
    dialog.keypoint_method.findData("centroid")
)
check("centroid method needs no reference keypoints",
      dialog.keypoint_btn.isEnabled())
dialog.close()
aa.keypoints_tab.list_yoloe_models = real_list
aa.keypoints_tab.yoloe_model_status = real_status

# ------------------------------------------------------- canvas rendering
# The database row is not enough: the point has to paint. Render the canvas
# with and without the generated point and require the pixels to differ.
from annotation_engine.ui.canvas import AnnotationCanvas

render_canvas = AnnotationCanvas()
render_canvas.resize(320, 240)
render_canvas.loadImage(str(base / "images" / "target.png"))

eye_object = shape("eye", [[20, 20], [120, 20], [120, 120], [20, 120]])
pupil_point = shape("pupil", [[70, 70]], "point")


def render_shapes(shapes):
    render_canvas.loadShapes(shapes)
    app.processEvents()
    return render_canvas.grab().toImage()


render_canvas.show()
app.processEvents()
without_point = render_shapes([eye_object])
with_point = render_shapes([eye_object, pupil_point])
changed = sum(
    1
    for y in range(with_point.height())
    for x in range(with_point.width())
    if with_point.pixelColor(x, y) != without_point.pixelColor(x, y)
)
check("generated keypoints paint on the canvas", changed > 20, changed)
render_canvas.close()

# ------------------------------------------------------- window integration
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
_messages = []


def _record(kind):
    def handler(parent, title, text, *a, **k):
        _messages.append((kind, text))
        return 0
    return handler


mw.QMessageBox.warning = staticmethod(_record("warning"))
mw.QMessageBox.critical = staticmethod(_record("critical"))
mw.QMessageBox.information = staticmethod(_record("info"))

dbm.save_annotation(image_ids[1], {
    "shapes": [
        shape("eye", [[20, 20], [120, 20], [120, 120], [20, 120]],
              group_id=None),
    ],
    "imagePath": "target.png",
    "imageWidth": 320,
    "imageHeight": 240,
})

window = mw.MainWindow()
window.current_project_id = project_id
# image_ids[1] already holds one eye object and is the open image.
window.loadImage(image_ids[1])
app.processEvents()

grid_refreshes = []
window._syncGridAnnotations = lambda: grid_refreshes.append(1)

near_dupe = [
    shape("person", [[100, 100], [200, 100], [200, 300], [100, 300]]),
    shape("person", [[104, 104], [200, 104], [200, 296], [104, 296]]),
    shape("person", [[400, 400], [500, 400], [500, 500], [400, 500]]),
]
check("near-duplicate detections collapse to one",
      len(mw.MainWindow._dedupeObjectShapes(near_dupe)) == 2,
      len(mw.MainWindow._dedupeObjectShapes(near_dupe)))

object_shape = shape("eye", [[0, 0], [10, 0], [10, 10], [0, 10]],
                     group_id=9)
point_shape = window._pointShape("pupil", 5, 5, 9)
window._applyKeypointResult({"results": {
    image_ids[0]: {"shapes": [object_shape, point_shape], "updates": []},
    image_ids[1]: {
        "shapes": [window._pointShape("pupil", 70, 70, 11)],
        "updates": [{
            "label": "eye",
            "bbox": [20.0, 20.0, 120.0, 120.0],
            "group_id": 11,
        }],
    },
}, "device": "cpu"})

canvas_shapes = window.canvas.getShapesData()
check("keypoints append to the current image undoably",
      len(canvas_shapes) == 2 and window.canvas.canUndo(), canvas_shapes)
check("keypoint shares the object group id",
      canvas_shapes[0]["group_id"] == 11
      and canvas_shapes[1]["shape_type"] == "point"
      and canvas_shapes[1]["group_id"] == 11, canvas_shapes)

other = dbm.get_annotation(image_ids[0])["data"]["shapes"]
check("other images are written directly",
      len(other) == 4 and other[2]["group_id"] == 9
      and other[3]["group_id"] == 9, other)
check("keypoint application refreshes the grid",
      len(grid_refreshes) == 1, grid_refreshes)
check("keypoint result reports the device",
      "cpu" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

# Re-applying the identical point must not duplicate it.
window._applyKeypointResult({"results": {
    image_ids[1]: {
        "shapes": [window._pointShape("pupil", 70, 70, 11)], "updates": [],
    },
}})
check("identical keypoints are not duplicated",
      len(window.canvas.getShapesData()) == 2,
      window.canvas.getShapesData())

# The real worker can localise from existing objects and add centroids.
job_types = []


def fake_run(job_type, worker, on_done, on_error, *, title):
    job_types.append(job_type)
    on_done(worker(progress_callback=lambda percent, message: None))
    return "test-job"


window._runBackgroundJob = fake_run
window.runKeypoints({
    "localizer": "existing",
    "method": "centroid",
    "centroid_label": "centre",
    "scope": "current",
    "device": "cpu",
})
check("existing-object centroid pipeline runs",
      job_types == ["dinov2_keypoint"], job_types)
centres = [
    shape for shape in window.canvas.getShapesData()
    if shape.get("label") == "centre"
]
check("centroid point is written and grouped",
      len(centres) == 1 and centres[0]["group_id"] is not None
      and centres[0]["shape_type"] == "point", centres)

# "Already-drawn objects" cannot invent objects.  With no annotated target it
# must explain and stop before starting a job, not scan every image.
window.loadImage(image_ids[2])
app.processEvents()
_messages.clear()
job_types.clear()
window.runKeypoints({
    "localizer": "existing",
    "method": "centroid",
    "scope": "current",
    "device": "cpu",
})
check("existing mode with no drawn objects warns and stops",
      not job_types and _messages
      and "already annotated" in _messages[-1][1].lower(),
      (job_types, _messages))

# The result text must say which pipeline ran, so "no shapes" is diagnosable.
summary = window._keypointSummary(
    {"localizer": "visual", "method": "both", "device": "cuda:0"}, 0, 0
)
check("summary names the localizer and method",
      "visual reference" in summary and "centroid + DINOv2" in summary,
      summary)

existing_diagnostics = window._keypointDiagnostics({
    "localizer": "existing", "method": "centroid", "task_count": 136,
    "objects_found": 0, "empty_images": list(range(136)),
})
check("diagnostics explain that existing mode detects nothing",
      "does not detect" in existing_diagnostics, existing_diagnostics)

match_diagnostics = window._keypointDiagnostics({
    "localizer": "visual", "method": "dinov2", "task_count": 136,
    "objects_found": 136, "empty_images": list(range(136)),
    "similarity": 0.35,
})
check("diagnostics distinguish objects found but no keypoint match",
      "Objects were found" in match_diagnostics
      and "0.35" in match_diagnostics, match_diagnostics)

collapsed_diagnostics = window._keypointDiagnostics({
    "localizer": "visual", "method": "dinov2", "task_count": 10,
    "objects_found": 10, "pair_collapsed": 3,
})
check("diagnostics explain a collapsed left/right pair",
      "same spot" in collapsed_diagnostics
      and "one point" in collapsed_diagnostics, collapsed_diagnostics)

# A run must leave the user looking at an image that actually changed.
window.loadImage(image_ids[2])
app.processEvents()
window._applyKeypointResult({
    "results": {
        image_ids[0]: {
            "shapes": [window._pointShape("pupil", 200, 200, 12)],
            "updates": [],
        },
    },
    "device": "cpu",
})
check("window opens an image that received keypoints",
      window.current_image_id == image_ids[0], window.current_image_id)

# A re-run shifts a mask by a few pixels; that is still the same object.
base_object = shape("eye", [[100, 100], [300, 100], [300, 300], [100, 300]])
shifted_object = shape(
    "eye", [[105, 103], [298, 105], [301, 297], [103, 299]]
)
check("a slightly shifted object outline is deduplicated",
      window._hasEquivalentObject([base_object], shifted_object),
      shifted_object["points"])

# ------------------------------------------------------- empty-project banner
window.current_project_id = project_id
window._project_images = dbm.get_project_images(project_id)
window._updateEmptyProjectBanner()
check("annotated projects hide the banner",
      window.empty_project_banner.isHidden())

empty_project = dbm.create_project("Empty", TMP / "projects")
empty_base = Path(dbm.get_project(empty_project)["base_path"])
(empty_base / "images").mkdir(parents=True, exist_ok=True)
empty_image = empty_base / "images" / "only.png"
pixmap = QPixmap(320, 240)
pixmap.fill(QColor("white"))
pixmap.save(str(empty_image))
empty_id = dbm.add_image(empty_project, "only.png", "images/only.png", 320, 240)

window._flushAutosave()
window.current_project_id = empty_project
window._project_images = dbm.get_project_images(empty_project)
window.loadImage(empty_id)
window._updateEmptyProjectBanner()
app.processEvents()
check("empty project shows the Auto Annotate banner",
      not window.empty_project_banner.isHidden())
window._dismissEmptyProjectBanner()
check("dismissing hides the banner",
      window.empty_project_banner.isHidden())

QSettings().remove(
    f"auto_annotate/empty_banner_dismissed/{empty_project}"
)

# Saving a reference image with Ctrl+S hands control back to the pipeline.
reopened = []
window.showAutoAnnotate = lambda *a, **k: reopened.append((a, k))
window._reference_return_image_id = empty_id
window.canvas.applyShapes([window._pointShape("pupil", 1, 1, 1)])
window.saveAnnotation(silent=False)
app.processEvents()
app.processEvents()
check("saving an annotated reference reopens Auto Annotate",
      reopened
      and reopened[-1][1].get("reference_image_id") == empty_id
      and reopened[-1][1].get("initial_tab") == "keypoints",
      reopened)

window.annotations_dirty = False
window.close()


print()
if failures:
    print(f"FAILED {len(failures)}: {failures}")
    sys.exit(1)
print("FINAL_KEYPOINT_OK")
