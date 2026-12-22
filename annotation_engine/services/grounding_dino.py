"""
AnnotationEngine Desktop - Grounding DINO Service

Run ``IDEA-Research/grounding-dino-tiny`` locally via ``transformers``. The
model weights are fetched from the Hugging Face Hub (optionally with a stored
access token for authenticated downloads); inference itself always runs on the
selected local device.

A ``low_spec`` preset shrinks the processor input size and caps CPU threads so
weak or GPU-less machines can still run without exhausting memory or freezing
the UI. When ``low_spec`` is ``False`` the model's default resolution
(800/1333) is used.

On a CPU low-spec machine the model is exported once to a fixed square,
INT8-quantized ONNX graph and run through ONNX Runtime instead of PyTorch.
Any ONNX failure falls back to the PyTorch path.
"""
import gc
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

from annotation_engine import config
from annotation_engine.services import grounding_dino_onnx as _onnx
from annotation_engine.services.device import (
    DEVICE_AUTO,
    DEVICE_CPU,
    describe_device,
    is_remote_device,
    inference_threads,  # noqa: F401  re-exported for existing callers
    low_spec_thread_count,
    resolve_device,
)

# Hugging Face model backing the local path (public; no token required).
GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"

# Low-spec input resolution. The default model size is 800/1333; shrinking to
# 384/640 cuts the patch count roughly fourfold, which is the dominant cost on
# CPU. Boxes are still mapped back to the original image via ``target_sizes``.
LOW_SPEC_SIZE = {"shortest_edge": 384, "longest_edge": 640}

# ONNX copies live in MODELS_DIR under "<model>-onnx-<frame>".
ONNX_INPUT_SIZE = _onnx.ONNX_INPUT_SIZE
ONNX_MODEL_FILENAME = _onnx.ONNX_MODEL_FILENAME
ONNX_DIR_SUFFIX = _onnx.ONNX_DIR_SUFFIX
ONNX_MAX_TEXT_TOKENS = _onnx.ONNX_MAX_TEXT_TOKENS
# Rebuilding the ORT session costs ~0.8 s; only retune threads when at least
# this many images remain so the wider thread pool pays that cost back.
ONNX_RETUNE_MIN_REMAINING = 3

logger = logging.getLogger(__name__)


def grounding_dino_onnx_dir(model_id: str = GROUNDING_DINO_MODEL_ID) -> Path:
    """Return the on-disk cache location for an exported ONNX model."""
    name = Path(model_id).name or "grounding-dino"
    return Path(config.MODELS_DIR) / f"{name}{ONNX_DIR_SUFFIX}"


def _load_processor(model_id: str, token: Optional[str]):
    """Load the transformers processor (shared by PyTorch and ONNX paths)."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id, token=token)


def _load_torch_model(model_id: str, token: Optional[str]):
    """Load the PyTorch transformers model."""
    from transformers import AutoModelForZeroShotObjectDetection

    return AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id, token=token,
    )


def _export_onnx_model(model, destination_dir, progress_callback=None) -> Path:
    """Export ``model`` to a cached fixed-shape quantized ONNX file."""
    return _onnx.export_grounding_dino_onnx(
        model, destination_dir, progress_callback,
    )


def _create_onnx_session(model_path, threads: Optional[int] = None):
    """Create the CPU ONNX Runtime session with a thread cap."""
    return _onnx.create_onnx_session(
        model_path,
        threads=threads if threads is not None else low_spec_thread_count(),
    )


class LocalGroundingDINOService:
    """Grounding DINO object detection running locally via transformers/ONNX."""

    def __init__(self, model_id: str = GROUNDING_DINO_MODEL_ID,
                 device: str = DEVICE_AUTO,
                 token: Optional[str] = None,
                 low_spec: bool = False):
        if is_remote_device(device):
            raise ValueError(
                "Remote inference uses RemoteGroundingDINOService, not the "
                "local Grounding DINO service."
            )
        self.model_id = model_id
        self.device_preference = device
        self.token = token
        self.low_spec = low_spec
        self.device = resolve_device(device)
        self._size = LOW_SPEC_SIZE if low_spec else None
        self._processor = None
        self._model = None
        self._onnx_session = None
        self._onnx_model_path = None
        self._use_onnx = False
        self._onnx_disabled = False
        self._text_cache: Dict[str, Dict[str, object]] = {}
        self._threads: Optional[int] = None

    @property
    def device_description(self) -> str:
        return describe_device(self.device)

    def _should_use_onnx(self) -> bool:
        """ONNX Runtime is used only for the CPU low-spec path."""
        return bool(
            self.low_spec and self.device == DEVICE_CPU
            and not self._onnx_disabled
        )

    def _ensure_torch_model(self):
        """Load the PyTorch model on the resolved device if not loaded yet."""
        if self._model is not None:
            return self._model
        self._model = _load_torch_model(self.model_id, self.token)
        try:
            self._model.to(self.device)
        except Exception:  # a device that vanished mid-run
            self.device = DEVICE_CPU
            self._model.to(DEVICE_CPU)
        self._model.eval()
        return self._model

    def _load_onnx(self, progress_callback=None):
        """Load the cached ONNX model, exporting it once when absent.

        A cache that exists but cannot be loaded (truncated download, bad
        quantization output, ...) is discarded and rebuilt once. If ONNX
        Runtime itself is unavailable the cache is kept and the caller falls
        back to PyTorch.
        """
        onnx_dir = grounding_dino_onnx_dir(self.model_id)
        model_path = onnx_dir / ONNX_MODEL_FILENAME
        threads = (
            self._threads if self._threads is not None
            else low_spec_thread_count()
        )

        session = None
        if model_path.is_file():
            try:
                session = _create_onnx_session(model_path, threads=threads)
            except ImportError:
                # onnxruntime is missing/broken; a re-export cannot help.
                raise
            except Exception:
                logger.warning(
                    "Cached Grounding DINO ONNX model at %s could not be "
                    "loaded; rebuilding it", model_path, exc_info=True,
                )
                try:
                    model_path.unlink()
                except OSError:
                    logger.warning(
                        "Could not remove unusable ONNX cache %s",
                        model_path, exc_info=True,
                    )

        if session is None:
            if progress_callback:
                progress_callback(
                    10, "Loading Grounding DINO for one-time ONNX export"
                )
            model = self._ensure_torch_model()
            model_path = Path(
                _export_onnx_model(model, onnx_dir, progress_callback)
            )
            session = _create_onnx_session(model_path, threads=threads)

        if progress_callback:
            progress_callback(85, "Loading Grounding DINO (ONNX Runtime)")
        self._onnx_session = session
        self._onnx_model_path = str(model_path)
        self._use_onnx = True
        # Drop the PyTorch copy: the ONNX session is self-contained.
        self._model = None

    def load(self, progress_callback: Optional[Callable[[int, str], None]] = None):
        """Load the model, deferring the (slow) imports until first use."""
        if self._model is not None or self._onnx_session is not None:
            return
        if progress_callback:
            progress_callback(
                0, f"Loading {self.model_id} on {self.device_description}"
            )
        if self._processor is None:
            self._processor = _load_processor(self.model_id, self.token)

        if self._should_use_onnx():
            try:
                self._load_onnx(progress_callback)
                if progress_callback:
                    progress_callback(100, "Grounding DINO loaded (ONNX Runtime)")
                return
            except Exception:
                logger.warning(
                    "ONNX Runtime load failed for %s; falling back to PyTorch CPU",
                    self.model_id, exc_info=True,
                )
                self._onnx_session = None
                self._use_onnx = False
                self._onnx_disabled = True

        self._ensure_torch_model()
        self._use_onnx = False
        if progress_callback:
            progress_callback(100, "Grounding DINO loaded")

    def _text_features(self, text: str) -> Dict[str, object]:
        """Tokenize ``text`` once and reuse the tensors across images.

        The prompt list is constant for a run, so the text half of the
        processor is cached per prompt string; only the image half changes
        image to image.
        """
        cached = self._text_cache.get(text)
        if cached is not None:
            return cached
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError(
                "Grounding DINO processor has no tokenizer for text caching"
            )
        encoded = tokenizer(text, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")
        if attention_mask is None:
            import torch

            attention_mask = torch.ones_like(input_ids)
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is None:
            import torch

            token_type_ids = torch.zeros_like(input_ids)
        features = {
            "input_ids": input_ids,
            "token_type_ids": token_type_ids,
            "attention_mask": attention_mask,
        }
        self._text_cache[text] = features
        return features

    def _image_features(self, image, size=None) -> Dict[str, object]:
        """Run the image-processor half of the processor for one image."""
        image_processor = getattr(self._processor, "image_processor", None)
        if image_processor is None:
            raise RuntimeError(
                "Grounding DINO processor has no image_processor"
            )
        kwargs = {}
        if size is not None:
            kwargs["size"] = size
        return image_processor(image, return_tensors="pt", **kwargs)

    def _prepare_onnx_inputs(self, image, text: str):
        """Letterbox ``image`` into the fixed frame and build model inputs."""
        from PIL import Image

        frame = ONNX_INPUT_SIZE
        width, height = image.size
        scale = min(frame / max(width, 1), frame / max(height, 1))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        resized = image.resize((new_w, new_h), Image.BILINEAR)

        image_processor = getattr(self._processor, "image_processor", None)
        mean = getattr(image_processor, "image_mean", None) or (
            0.485, 0.456, 0.406,
        )
        pad_color = tuple(int(round(float(v) * 255)) for v in mean[:3])
        canvas = Image.new("RGB", (frame, frame), pad_color)
        canvas.paste(resized, (0, 0))

        inputs: Dict[str, object] = {}
        inputs.update(self._image_features(
            canvas, size={"height": frame, "width": frame},
        ))
        text_features = self._text_features(text)
        inputs.update(text_features)
        # Boxes are normalized to the padded frame; this target size maps them
        # through the content region back to original image pixels.
        target_size = (
            height * frame / new_h,
            width * frame / new_w,
        )
        return inputs, text_features["input_ids"], target_size

    def _run_onnx(self, image, text: str):
        """Run the ONNX session and return outputs, input ids, target size."""
        import torch

        inputs, input_ids, target_size = self._prepare_onnx_inputs(image, text)
        if input_ids.shape[1] > ONNX_MAX_TEXT_TOKENS:
            raise ValueError("Prompt is too long for the ONNX Grounding DINO graph")
        session = self._onnx_session
        feed = {}
        for spec in session.get_inputs():
            value = inputs[spec.name]
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            elif hasattr(value, "numpy"):
                value = value.numpy()
            feed[spec.name] = value
        logits, pred_boxes = session.run(None, feed)
        outputs = type("OnnxOutputs", (), {
            "logits": torch.from_numpy(logits),
            "pred_boxes": torch.from_numpy(pred_boxes),
        })()
        return outputs, input_ids, target_size

    def _fallback_to_torch(self, progress_callback=None):
        """Disable ONNX for this session and load the PyTorch model."""
        self._onnx_disabled = True
        self._use_onnx = False
        self._onnx_session = None
        self._model = None
        self.load(progress_callback)

    def _format_detections(self, results, folded: Dict[str, str],
                           ordered: List[str], progress_callback=None
                           ) -> List[Dict]:
        """Convert post-processed results into service detection dicts."""
        detections: List[Dict] = []
        if results:
            result = results[0]
            boxes = result.get("boxes")
            if boxes is not None and len(boxes) > 0:
                boxes = boxes.cpu().tolist()
                scores = result.get("scores")
                score_list = (
                    scores.cpu().tolist() if scores is not None
                    else [1.0] * len(boxes)
                )
                labels = list(
                    result.get("text_labels") or result.get("labels") or []
                )
                for i, box in enumerate(boxes):
                    score = score_list[i] if i < len(score_list) else 1.0
                    raw_label = labels[i] if i < len(labels) else ""
                    detections.append({
                        'label': self._resolve_label(raw_label, folded, ordered),
                        'score': float(score),
                        'box': [float(value) for value in box],
                    })

        if progress_callback:
            progress_callback(100, f"Found {len(detections)} objects")
        return detections

    def detect(
        self,
        image_path: str,
        prompts: List[str],
        threshold: float = 0.3,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> List[Dict]:
        """Detect ``prompts`` in one forward pass and return box entries.

        Every prompt is fed in a single text query (``"cat. dog."``) instead of
        one forward pass per prompt, so a multi-label run costs the same as a
        single-label one. Detections are mapped back to the original (cased)
        prompt via their ``text_labels``.
        """
        import torch
        from PIL import Image

        self.load(progress_callback)
        image = Image.open(image_path).convert("RGB")
        height, width = image.height, image.width

        folded = {
            p.strip().lower(): p.strip()
            for p in prompts if p and p.strip()
        }
        ordered = list(folded.values())
        if not ordered:
            if progress_callback:
                progress_callback(100, "No prompts supplied")
            return []

        if progress_callback:
            progress_callback(10, "Running Grounding DINO…")

        text = " ".join(f"{key}." for key in folded)
        if self._use_onnx and self._onnx_session is not None:
            try:
                outputs, input_ids, target_size = self._run_onnx(image, text)
                results = self._processor.post_process_grounded_object_detection(
                    outputs,
                    input_ids,
                    threshold=threshold,
                    text_threshold=0.25,
                    target_sizes=[target_size],
                )
                return self._format_detections(
                    results, folded, ordered, progress_callback,
                )
            except Exception:
                logger.warning(
                    "ONNX Runtime inference failed for %s; falling back to "
                    "PyTorch CPU", self.model_id, exc_info=True,
                )
                self._fallback_to_torch(progress_callback)

        inputs: Dict[str, object] = {}
        inputs.update(self._image_features(image, size=self._size))
        inputs.update(self._text_features(text))
        for key, value in list(inputs.items()):
            if hasattr(value, "to"):
                inputs[key] = value.to(self.device)

        with torch.inference_mode():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=threshold,
            text_threshold=0.25,
            target_sizes=[(height, width)],
        )
        return self._format_detections(
            results, folded, ordered, progress_callback,
        )

    @staticmethod
    def _resolve_label(raw_label: str, folded: Dict[str, str],
                       ordered: List[str]) -> str:
        """Map a Grounding DINO ``text_label`` back to a user prompt.

        Adjacent prompts can fuse into one label (e.g. ``"chair table"``); the
        first contained prompt wins so every detection still carries a single
        project label.
        """
        text = str(raw_label or "").strip()
        if not text:
            return ordered[0] if ordered else "object"
        low = text.lower()
        if low in folded:
            return folded[low]
        for prompt in ordered:
            if prompt.lower() in low:
                return prompt
        return text

    def set_threads(self, threads: int) -> bool:
        """Apply a CPU thread budget, rebuilding the ONNX session if needed.

        ORT fixes ``intra_op_num_threads`` at session creation, so changing it
        means swapping the session (an arena rebuild; the processor and model
        file stay). On the PyTorch path this updates torch's thread cap.
        Returns whether the budget changed.
        """
        threads = max(1, int(threads))
        if threads == self._threads:
            return False
        self._threads = threads
        if (self._use_onnx and self._onnx_session is not None
                and self._onnx_model_path):
            try:
                old_session = self._onnx_session
                self._onnx_session = None
                del old_session
                gc.collect()
                self._onnx_session = _create_onnx_session(
                    self._onnx_model_path, threads=threads,
                )
                return True
            except Exception:
                logger.warning(
                    "Could not rebuild Grounding DINO ONNX session with %d "
                    "threads; falling back to PyTorch CPU",
                    threads, exc_info=True,
                )
                self._onnx_session = None
                self._onnx_model_path = None
                self._fallback_to_torch()
                try:
                    import torch

                    torch.set_num_threads(threads)
                except Exception:
                    pass
                return True
        try:
            import torch

            torch.set_num_threads(threads)
        except Exception:
            pass
        return True

    def retune_threads(self, threads: int, remaining_images: int = 0) -> bool:
        """Apply a governor thread budget, skipping rebuilds on short tails.

        Rebuilding the ORT session costs ~0.8 s, so only do it when enough
        images remain for the wider thread pool to pay that back.
        """
        if threads == self._threads:
            return False
        if (self._use_onnx and self._onnx_session is not None
                and remaining_images <= ONNX_RETUNE_MIN_REMAINING):
            return False
        return self.set_threads(threads)

    def unload(self):
        """Release the model and any cached CUDA blocks."""
        self._model = None
        self._onnx_session = None
        self._onnx_model_path = None
        self._processor = None
        self._use_onnx = False
        self._onnx_disabled = False
        self._text_cache = {}
        self._threads = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
