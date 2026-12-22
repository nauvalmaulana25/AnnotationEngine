"""
AnnotationEngine Desktop - YOLO-E Service

Open-vocabulary detection / segmentation backed by Ultralytics ``YOLOE``.
Mirrors ``YOLOService``'s shape (lazy import, cached model, device-aware, with
an out-of-memory fallback to CPU) but takes the class list at prediction time
instead of reading it from the checkpoint.

The first text prompt needs a MobileCLIP text encoder (~254 MB). It is fetched
into ``MODELS_DIR`` by ``model_manager`` rather than the process working
directory, and the encoder is cached on the model so later prompt changes do
not reload it.
"""
import logging
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from annotation_engine.services.device import (
    DEVICE_AUTO,
    DEVICE_CPU,
    describe_device,
    is_remote_device,
    resolve_device,
    ultralytics_device,
)
from annotation_engine.services.model_manager import (
    configure_ultralytics_weights_dir,
    ensure_yoloe_text_encoder,
    yoloe_text_variant,
)

ProgressCallback = Optional[Callable[[int, str], None]]

logger = logging.getLogger(__name__)

# Output styles offered by the dialog.
OUTPUT_POLYGON = "polygon"
OUTPUT_RECTANGLE = "rectangle"

# Segmentation masks with fewer than this many points are not drawable.
MIN_POLYGON_POINTS = 3


def _report(progress_callback: ProgressCallback, percent: int, message: str):
    if progress_callback is not None:
        progress_callback(percent, message)


def _numpy(tensor) -> np.ndarray:
    """Convert a torch tensor (or anything array-like) to a numpy array."""
    try:
        return tensor.cpu().numpy()
    except Exception:
        return np.asarray(tensor)


def _names_dict(names) -> Dict[int, str]:
    """Normalize Ultralytics ``names`` (dict or list) into ``{id: name}``."""
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return {}


def sanitize_prompts(prompts) -> List[str]:
    """Normalize a prompt list, dropping blanks and duplicates.

    Accepts either a sequence or a comma-separated string so callers that pass
    the raw line-edit text get the same behavior as the dialog.
    """
    if isinstance(prompts, str):
        prompts = prompts.split(",")
    cleaned: List[str] = []
    seen = set()
    for raw in prompts or []:
        text = str(raw).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    if not cleaned:
        raise ValueError("Enter at least one prompt (comma-separated).")
    return cleaned


class YOLOEService:
    """Ultralytics YOLO-E open-vocabulary segmentation."""

    def __init__(self, model_path: str, *, device: str = DEVICE_AUTO):
        if is_remote_device(device):
            raise ValueError(
                "Remote inference uses RemoteYOLOEService, not the local "
                "YOLO-E service."
            )
        self.model_path = str(model_path)
        self.device_preference = device
        self.device = resolve_device(device)
        self._model = None
        self._classes: List[str] = []

    @property
    def device_description(self) -> str:
        """Human-readable name of the device in use."""
        return describe_device(self.device)

    def _is_cuda(self) -> bool:
        return self.device.startswith("cuda")

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------
    def load(self, progress_callback: ProgressCallback = None) -> dict:
        """Load the YOLO-E checkpoint, returning ``{"task", "names"}``."""
        if self._model is not None:
            return self._describe(self._model)

        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                f"YOLO-E model not found at {self.model_path}. "
                "Download it from the YOLO-E tab first."
            )

        # Keep Ultralytics' own auto-downloaded assets (the text encoder) next
        # to the checkpoints instead of in the working directory.
        configure_ultralytics_weights_dir()

        _report(
            progress_callback, 0,
            f"Loading YOLO-E model on {self.device_description}",
        )
        from ultralytics import YOLOE

        self._model = YOLOE(str(Path(self.model_path).resolve()))
        try:
            self._model.model.to(self.device)
        except Exception as exc:  # a device that vanished mid-run
            logger.warning(
                "Could not move YOLO-E model to %s (%s); falling back to CPU",
                self.device, exc,
            )
            self.device = DEVICE_CPU
        _report(progress_callback, 100, "YOLO-E model loaded")
        return self._describe(self._model)

    def _describe(self, model) -> dict:
        names = _names_dict(getattr(model, "names", None))
        return {"task": "segment", "names": names}

    def text_encoder_variant(self) -> str:
        """Which MobileCLIP encoder this checkpoint expects."""
        inner = getattr(self._model, "model", None) if self._model else None
        return getattr(inner, "text_model", None) or yoloe_text_variant(
            self.model_path
        )

    def prepare(
        self, labels: Sequence[str], progress_callback: ProgressCallback = None
    ) -> dict:
        """Set the open-vocabulary classes for this model.

        The text encoder is loaded once and cached on the model, so changing
        prompts before a later run does not reload the ~254 MB encoder.
        """
        self.load(progress_callback)
        labels = sanitize_prompts(labels)
        variant = self.text_encoder_variant()

        encoder_path = ensure_yoloe_text_encoder(
            variant,
            progress_callback=lambda percent, message: _report(
                progress_callback, int(percent * 0.8),
                message or "Preparing YOLO-E text encoder",
            ),
        )

        _report(
            progress_callback, 85,
            f"Encoding {len(labels)} prompt(s)…",
        )
        # Build the encoder from its absolute path and attach it to the model.
        # ``get_text_pe(cache_clip_model=True)`` then reuses it, which both
        # avoids a second encoder load on the next run and cannot fall back to
        # downloading into the process working directory.
        self._cache_text_encoder(encoder_path, variant)
        embeddings = self._model.model.get_text_pe(
            labels, cache_clip_model=True
        )
        self._model.set_classes(labels, embeddings)
        self._classes = list(labels)
        _report(progress_callback, 100, f"Prompts ready: {', '.join(labels)}")
        return {"prompts": self._classes, "variant": variant}

    def prepare_visual(
        self,
        references: Sequence[dict],
        progress_callback: ProgressCallback = None,
    ) -> dict:
        """Set open-vocabulary classes from visual reference examples.

        Each reference is ``{"image_path": ..., "prompts": [{"bbox": [...],
        "label": "..."}]}``.  The object boxes are encoded by Ultralytics'
        SAVPE module into visual prompt embeddings, then installed as the
        model's class embeddings exactly like text prompts.

        Multiple references are averaged when they describe the same label
        set.  Mixed label sets fall back to the first reference with a warning,
        since averaging embeddings with different class rows would mix classes.
        """
        self.load(progress_callback)

        specs = []
        for reference in references or []:
            image_path = reference.get("image_path")
            prompts = []
            for prompt in reference.get("prompts") or []:
                bbox = prompt.get("bbox")
                label = str(prompt.get("label") or "object").strip() or "object"
                if not bbox or len(bbox) < 4:
                    continue
                prompts.append({
                    "bbox": [float(v) for v in bbox[:4]],
                    "label": label,
                })
            if image_path and prompts:
                labels: List[str] = []
                for prompt in prompts:
                    if prompt["label"] not in labels:
                        labels.append(prompt["label"])
                specs.append({
                    "image_path": str(image_path),
                    "prompts": prompts,
                    "labels": labels,
                })

        if not specs:
            raise ValueError(
                "The visual reference has no object boxes to use as prompts."
            )

        _report(
            progress_callback, 5,
            f"Encoding {len(specs)} visual reference(s)…",
        )
        for index, spec in enumerate(specs):
            _report(
                progress_callback,
                5 + int((index / max(len(specs), 1)) * 80),
                f"Visual reference {index + 1}/{len(specs)}",
            )
            spec["vpe"] = self._visual_embeddings(
                spec["image_path"], spec["prompts"], spec["labels"]
            )

        first_labels = specs[0]["labels"]
        compatible = all(
            set(spec["labels"]) == set(first_labels) for spec in specs
        )
        if len(specs) > 1 and compatible:
            import torch

            aligned = []
            for spec in specs:
                embeddings = torch.as_tensor(spec["vpe"])
                rows = {
                    label: embeddings[0, i, :]
                    for i, label in enumerate(spec["labels"])
                }
                aligned.append(
                    torch.stack([rows[label] for label in first_labels])
                    .unsqueeze(0)
                )
            vpe = torch.stack(aligned).mean(dim=0)
            self._classes = list(first_labels)
        else:
            if len(specs) > 1:
                logger.warning(
                    "Visual references use different labels; using the first "
                    "reference as the prompt source."
                )
            import torch

            vpe = torch.as_tensor(specs[0]["vpe"])
            self._classes = list(specs[0]["labels"])

        self._model.model.set_classes(self._classes, vpe)
        # A predictor created by an earlier high-level visual call would still
        # hold stale prompts; text/visual batches use the default predictor.
        self._model.predictor = None
        _report(
            progress_callback, 100,
            f"Visual prompts ready: {', '.join(self._classes)}",
        )
        return {"prompts": list(self._classes), "references": len(specs)}

    def _visual_embeddings(
        self, image_path: str, prompts: Sequence[dict], labels: Sequence[str]
    ):
        """Encode one reference image's object boxes into a VPE tensor.

        The prompt must be a bounding box, not an object-shaped mask.
        Ultralytics builds visual prompts from boxes only
        (``LoadVisualPrompt.__call__`` hardcodes ``masks=None`` and
        ``set_prompts`` documents "only supports bboxes as prompts"), and the
        SAVPE module aggregates features over the filled box.  A tight polygon
        prompt covers ~1% of the feature grid and collapses detection
        confidence from ~0.85 to ~0.15, which reads as "found nothing".
        """
        import torch
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        label_index = {label: index for index, label in enumerate(labels)}
        bboxes = []
        classes = []
        for prompt in prompts:
            bbox = prompt.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            bboxes.append([float(v) for v in bbox[:4]])
            classes.append(label_index.get(prompt.get("label"), 0))
        if not bboxes:
            raise ValueError("No valid visual prompt boxes.")

        inner = self._model.model
        inner.model[-1].nc = len(labels)
        inner.names = [f"object{i}" for i in range(len(labels))]

        imgsz = int(self._model.overrides.get("imgsz", 640) or 640)
        predictor = YOLOEVPSegPredictor(
            overrides={
                "task": "segment",
                "mode": "predict",
                "save": False,
                "verbose": False,
                "batch": 1,
                "device": ultralytics_device(self.device),
                "half": False,
                "imgsz": imgsz,
            },
            _callbacks=self._model.callbacks,
        )
        predictor.set_prompts({"bboxes": bboxes, "cls": classes})
        predictor.setup_model(model=inner)
        with torch.no_grad():
            vpe = predictor.get_vpe(str(image_path))

        if not isinstance(vpe, torch.Tensor) or vpe.ndim != 3:
            raise RuntimeError("YOLO-E did not return visual prompt embeddings.")
        if vpe.shape[1] != len(labels):
            raise ValueError(
                "The visual reference did not produce an embedding for every "
                "object label."
            )
        return vpe

    def _cache_text_encoder(self, encoder_path, variant: str) -> None:
        """Attach a MobileCLIP encoder to the model, reusing a loaded one."""
        inner = getattr(self._model, "model", None)
        if inner is None or getattr(inner, "clip_model", None) is not None:
            return
        if not str(variant).startswith("mobileclip"):
            # CLIP-backed variants use clip.load's own cache; let Ultralytics
            # build them.
            return
        from ultralytics.nn.text_model import MobileCLIPTS

        device = next(inner.parameters()).device
        inner.clip_model = MobileCLIPTS(
            device=device, weight=str(encoder_path)
        )

    def unload(self):
        """Drop the loaded model so the next run reloads it."""
        self._model = None
        self._classes = []

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(
        self,
        image_path: str,
        labels: Optional[Sequence[str]],
        conf: float,
        iou: float,
        output: str = OUTPUT_POLYGON,
        progress_callback: ProgressCallback = None,
    ) -> List[dict]:
        """Run YOLO-E on one image and return LabelMe shape dicts.

        ``labels`` may be omitted when :meth:`prepare` has already been called,
        which is the batch path: prompts are encoded once and every image then
        reuses the cached classes.
        """
        if labels is not None:
            self.prepare(labels, progress_callback)
        if self._model is None:
            raise RuntimeError("Call prepare() or load() before predict().")

        _report(
            progress_callback, 0,
            f"Running YOLO-E on {os.path.basename(image_path)}",
        )
        results = self._predict(image_path, conf, iou)
        if not results:
            _report(progress_callback, 100, "No detections")
            return []

        shapes = self._shapes_from_result(results[0], output)
        _report(progress_callback, 100, f"Found {len(shapes)} shape(s)")
        return shapes

    def _predict(self, image_path: str, conf: float, iou: float):
        """Run ``predict`` on the resolved device, falling back on OOM."""
        options = dict(
            source=str(image_path),
            conf=float(conf),
            iou=float(iou),
            verbose=False,
        )
        try:
            return self._model.predict(
                device=ultralytics_device(self.device), **options
            )
        except Exception as exc:
            if not self._is_cuda() or not self._is_out_of_memory(exc):
                raise
            logger.warning(
                "CUDA out of memory during YOLO-E; retrying on CPU: %s", exc
            )
            self._release_cuda()
            self.device = DEVICE_CPU
            return self._model.predict(device=DEVICE_CPU, **options)

    @staticmethod
    def _is_out_of_memory(exc: Exception) -> bool:
        if type(exc).__name__ in ("OutOfMemoryError", "CudaOutOfMemoryError"):
            return True
        return "out of memory" in str(exc).lower()

    def _release_cuda(self):
        try:
            self._model.model.to(DEVICE_CPU)
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Result conversion
    # ------------------------------------------------------------------
    def _label(self, cls_id: int) -> str:
        if 0 <= int(cls_id) < len(self._classes):
            return self._classes[int(cls_id)]
        names = _names_dict(
            getattr(self._model, "names", None) if self._model else None
        )
        return names.get(int(cls_id), str(cls_id))

    def _shapes_from_result(self, result, output: str) -> List[dict]:
        """Convert one Ultralytics result to LabelMe shapes."""
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        if output == OUTPUT_RECTANGLE:
            return self._rectangle_shapes(boxes)
        return self._polygon_shapes(result, boxes)

    def _rectangle_shapes(self, boxes) -> List[dict]:
        try:
            xyxy = _numpy(boxes.xyxy)
            classes = _numpy(boxes.cls)
        except Exception:
            return []

        shapes: List[dict] = []
        for i in range(len(xyxy)):
            cls_id = int(classes[i]) if i < len(classes) else -1
            x1, y1, x2, y2 = (float(v) for v in xyxy[i][:4])
            shapes.append({
                "label": self._label(cls_id),
                "points": [[x1, y1], [x2, y2]],
                "group_id": None,
                "description": "",
                "shape_type": "rectangle",
                "flags": {},
                "mask": None,
            })
        return shapes

    def _polygon_shapes(self, result, boxes) -> List[dict]:
        masks = getattr(result, "masks", None)
        polygons = getattr(masks, "xy", None) if masks is not None else None
        if not polygons:
            # A detection-only export has no masks; boxes are still useful.
            return self._rectangle_shapes(boxes)
        try:
            classes = _numpy(boxes.cls)
        except Exception:
            classes = np.array([])

        shapes: List[dict] = []
        for i, polygon in enumerate(polygons):
            cls_id = int(classes[i]) if i < len(classes) else -1
            points = [[float(p[0]), float(p[1])] for p in polygon]
            if len(points) < MIN_POLYGON_POINTS:
                continue
            shapes.append({
                "label": self._label(cls_id),
                "points": points,
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
                "mask": None,
            })
        return shapes
