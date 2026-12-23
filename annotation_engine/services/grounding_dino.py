"""
AnnotationEngine Desktop - Grounding DINO Service

Run ``IDEA-Research/grounding-dino-tiny`` locally via ``transformers``. The
model weights are fetched from the Hugging Face Hub (optionally with a stored
access token for authenticated downloads); inference itself always runs on the
selected local device. CPU inference is protected by the shared CPU thread
safeguard in :mod:`annotation_engine.services.device`.
"""
import gc
import logging
from typing import Callable, Dict, List, Optional

from annotation_engine.services.device import (
    DEVICE_AUTO,
    DEVICE_CPU,
    describe_device,
    is_remote_device,
    resolve_device,
)

# Hugging Face model backing the local path (public; no token required).
GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"

logger = logging.getLogger(__name__)


def _load_processor(model_id: str, token: Optional[str]):
    """Load the transformers processor."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id, token=token)


def _load_torch_model(model_id: str, token: Optional[str]):
    """Load the PyTorch transformers model."""
    from transformers import AutoModelForZeroShotObjectDetection

    return AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id, token=token,
    )


class LocalGroundingDINOService:
    """Grounding DINO object detection running locally via transformers."""

    def __init__(self, model_id: str = GROUNDING_DINO_MODEL_ID,
                 device: str = DEVICE_AUTO,
                 token: Optional[str] = None):
        if is_remote_device(device):
            raise ValueError(
                "Remote inference uses RemoteGroundingDINOService, not the "
                "local Grounding DINO service."
            )
        self.model_id = model_id
        self.device_preference = device
        self.token = token
        self.device = resolve_device(device)
        self._processor = None
        self._model = None
        self._text_cache: Dict[str, Dict[str, object]] = {}
        self._threads: Optional[int] = None

    @property
    def device_description(self) -> str:
        return describe_device(self.device)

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

    def load(self, progress_callback: Optional[Callable[[int, str], None]] = None):
        """Load the model, deferring the (slow) imports until first use."""
        if self._model is not None:
            return
        if progress_callback:
            progress_callback(
                0, f"Loading {self.model_id} on {self.device_description}"
            )
        if self._processor is None:
            self._processor = _load_processor(self.model_id, self.token)
        self._ensure_torch_model()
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

    def _image_features(self, image) -> Dict[str, object]:
        """Run the image-processor half of the processor for one image."""
        image_processor = getattr(self._processor, "image_processor", None)
        if image_processor is None:
            raise RuntimeError(
                "Grounding DINO processor has no image_processor"
            )
        return image_processor(image, return_tensors="pt")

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
        inputs: Dict[str, object] = {}
        inputs.update(self._image_features(image))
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
        """Apply a CPU thread budget for this session's torch calls."""
        threads = max(1, int(threads))
        if threads == self._threads:
            return False
        self._threads = threads
        try:
            import torch

            torch.set_num_threads(threads)
        except Exception:
            pass
        return True

    def unload(self):
        """Release the model and any cached CUDA blocks."""
        self._model = None
        self._processor = None
        self._text_cache = {}
        self._threads = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
