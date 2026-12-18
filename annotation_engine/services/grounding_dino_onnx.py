"""
AnnotationEngine Desktop - Grounding DINO ONNX Export/Loading

Exports ``IDEA-Research/grounding-dino-tiny`` (transformers) to ONNX Runtime
for the CPU low-spec path and runs the exported session. The ONNX graph uses a
fixed square letterboxed input: Grounding DINO converts feature-map shapes into
a data tensor, which ``torch.export`` freezes to the example size, so the
spatial dimensions cannot be dynamic. Text length stays dynamic.

The exported model is dynamically quantized to INT8 and cached in MODELS_DIR,
so the expensive one-time export is paid at most once.
"""
import logging
import os
import shutil
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Fixed square input frame for the ONNX graph. Callers aspect-preserving
# letterbox into this size and map boxes back to the original image. 448 cuts
# the vision backbone's pixel count ~23% versus 512 (the previous default).
ONNX_INPUT_SIZE = 448
ONNX_MODEL_FILENAME = "model_int8.onnx"
ONNX_DIR_SUFFIX = f"-onnx-{ONNX_INPUT_SIZE}"
# Grounding DINO's text tower is limited to 256 positions (and the model code
# guards against exactly 256), so longer prompts must use the PyTorch path.
ONNX_MAX_TEXT_TOKENS = 255
_ONNX_OPSET = 18

ProgressCallback = Optional[Callable[[int, str], None]]


def _transformers_shifts_prev(func) -> bool:
    """Whether the installed transformers shifts ``prev_special`` right by one.

    transformers 5.6 omits the shift; newer versions include it. The exported
    mask must match the runtime it was traced from or position IDs differ on
    delimiter tokens.
    """
    try:
        import inspect

        return "new_full" in inspect.getsource(func)
    except Exception:
        return True


def _phrase_masks_impl(input_ids, special_tokens, *, shift_prev: bool):
    import torch

    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    special = (
        input_ids.unsqueeze(-1) == special_tokens.reshape(1, 1, -1)
    ).any(dim=-1)
    indices = torch.arange(seq_len, device=device)
    row = indices.view(1, seq_len, 1)
    col = indices.view(1, 1, seq_len)
    is_special = special.unsqueeze(1)
    if shift_prev:
        prev_special = torch.where(is_special & (col < row), col, -1).amax(dim=2)
    else:
        prev_special = torch.where(is_special & (col <= row), col, -1).amax(dim=2)
    next_special = torch.where(
        is_special & (col >= row), col, seq_len
    ).amin(dim=2)
    valid_block = (
        (next_special != 0)
        & (next_special != seq_len - 1)
        & (next_special != seq_len)
    )
    attention_mask = (
        (next_special.unsqueeze(2) == next_special.unsqueeze(1))
        & valid_block.unsqueeze(1)
    )
    identity = (row == col).expand(batch_size, -1, -1)
    attention_mask = identity | attention_mask
    position_ids = indices.unsqueeze(0) - prev_special - 1
    position_ids = torch.where(
        valid_block, position_ids, torch.zeros_like(position_ids)
    )
    position_ids = torch.clamp(position_ids, min=0).to(torch.long)
    return attention_mask, position_ids


def phrase_masks(input_ids, *args, **kwargs):
    """ONNX-exportable replacement for transformers' phrase-mask builder.

    Handles both transformers call signatures: the older module-level
    ``generate_masks_with_special_tokens_and_transfer_map(input_ids)`` and the
    newer ``(input_ids, special_tokens)`` form. Uses masked min/max ops that
    export cleanly to ONNX instead of ``isin``/``cummax``/``cummin``.
    """
    import torch

    shift_prev = kwargs.pop("shift_prev", None)
    special_tokens = args[0] if args else kwargs.pop("special_tokens", None)
    if shift_prev is None:
        from transformers.models.grounding_dino import (
            modeling_grounding_dino as grounding_dino,
        )

        shift_prev = _transformers_shifts_prev(
            grounding_dino.generate_masks_with_special_tokens_and_transfer_map
        )
    if special_tokens is None:
        from transformers.models.grounding_dino import (
            modeling_grounding_dino as grounding_dino,
        )

        special_tokens = grounding_dino.SPECIAL_TOKENS
    if not isinstance(special_tokens, torch.Tensor):
        special_tokens = torch.tensor(special_tokens, dtype=input_ids.dtype)
    special_tokens = special_tokens.to(
        device=input_ids.device, dtype=input_ids.dtype,
    )
    return _phrase_masks_impl(
        input_ids, special_tokens, shift_prev=shift_prev,
    )


def _pid_is_alive(pid: int) -> bool:
    """Whether ``pid`` still names a running process (POSIX only)."""
    if os.name != "posix":
        # os.kill is unsafe on Windows and signal 0 has no portable meaning.
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _cleanup_stale_export_dirs(destination_dir) -> None:
    """Remove temp export dirs left behind by crashed exports.

    A live process keeps its own temp dir; only dirs whose owning PID is gone
    are deleted, so two concurrent exports can't clobber each other.
    """
    destination_dir = Path(destination_dir)
    for candidate in destination_dir.parent.glob(
            f"{destination_dir.name}.tmp-*"):
        try:
            pid = int(candidate.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if pid == os.getpid() or _pid_is_alive(pid):
            continue
        shutil.rmtree(candidate, ignore_errors=True)


def export_grounding_dino_onnx(
    model, destination_dir, progress_callback: ProgressCallback = None,
) -> Path:
    """Export ``model`` to a quantized fixed-shape ONNX file.

    The export is staged in a sibling temp dir and moved into place at the end
    so a failed export never leaves a partial cache behind. Returns the path to
    the quantized model. Raises on failure; callers fall back to PyTorch.
    """
    import torch
    import transformers.models.grounding_dino.modeling_grounding_dino as grounding_dino

    def report(percent: int, message: str):
        if progress_callback is not None:
            progress_callback(percent, message)

    os.environ.setdefault("TRANSFORMERS_DISABLE_TORCH_CHECK", "1")
    destination_dir = Path(destination_dir)
    destination_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = destination_dir.with_name(
        f"{destination_dir.name}.tmp-{os.getpid()}"
    )
    _cleanup_stale_export_dirs(destination_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    int8_path = temp_dir / ONNX_MODEL_FILENAME

    class Detector(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

        def forward(self, pixel_values, input_ids, token_type_ids,
                    attention_mask, pixel_mask):
            out = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                token_type_ids=token_type_ids,
                attention_mask=attention_mask,
                pixel_mask=pixel_mask,
            )
            return out.logits, out.pred_boxes

    tokens = 12
    ids = [101, 1000, 1012, 1001, 1012, 1002, 1012]
    ids += [1003] * (tokens - len(ids) - 1) + [102]
    example = (
        torch.zeros(1, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE),
        torch.tensor([ids], dtype=torch.long),
        torch.zeros(1, tokens, dtype=torch.long),
        torch.ones(1, tokens, dtype=torch.long),
        torch.ones(1, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE, dtype=torch.long),
    )

    original_masks = (
        grounding_dino.generate_masks_with_special_tokens_and_transfer_map
    )
    shift_prev = _transformers_shifts_prev(original_masks)

    def export_masks(input_ids, *args, **kwargs):
        return phrase_masks(
            input_ids, *args, shift_prev=shift_prev, **kwargs,
        )

    grounding_dino.generate_masks_with_special_tokens_and_transfer_map = (
        export_masks
    )
    try:
        report(20, "Exporting Grounding DINO to ONNX (one-time)…")
        detector = Detector(model.eval()).eval()
        seq = torch.export.Dim("sequence", min=4, max=ONNX_MAX_TEXT_TOKENS)
        dynamic_shapes = (None, {1: seq}, {1: seq}, {1: seq}, None)
        fp32_path = temp_dir / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(
                detector,
                example,
                str(fp32_path),
                input_names=[
                    "pixel_values", "input_ids", "token_type_ids",
                    "attention_mask", "pixel_mask",
                ],
                output_names=["logits", "pred_boxes"],
                opset_version=_ONNX_OPSET,
                dynamo=True,
                dynamic_shapes=dynamic_shapes,
                external_data=True,
                optimize=True,
            )
        report(70, "Quantizing Grounding DINO ONNX model…")
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8,
        )
        # Drop the large fp32 artifacts; only the quantized copy is kept.
        for leftover in temp_dir.glob("model.onnx*"):
            try:
                leftover.unlink()
            except OSError:
                pass
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    finally:
        grounding_dino.generate_masks_with_special_tokens_and_transfer_map = (
            original_masks
        )

    shutil.rmtree(destination_dir, ignore_errors=True)
    try:
        os.replace(temp_dir, destination_dir)
        return destination_dir / ONNX_MODEL_FILENAME
    except OSError:
        logger.warning(
            "Could not persist ONNX model to %s; using temporary copy",
            destination_dir, exc_info=True,
        )
        return int8_path


def create_onnx_session(model_path, threads: Optional[int] = None):
    """Create a CPU ONNX Runtime session for a Grounding DINO export."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
    # Suppress benign constant-folding warnings on session creation.
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
