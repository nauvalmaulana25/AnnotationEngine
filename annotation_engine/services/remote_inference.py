"""
AnnotationEngine Desktop - Remote Inference Transport

HTTP/HTTPS client and image-geometry helpers for the optional Remote GPU
worker (Google Colab or a private GPU server). Only compressed images and
JSON geometry leave this machine; the SQLite database, original files, and
resume state stay local.

This module owns the transport layer only. Per-model adapters build on
``RemoteInferenceClient`` and never create their own HTTP clients, so URL
validation, bearer authentication, timeouts, retries, error classification,
and response validation live in one place.

Retry policy: automatic retries cover only failures before a request can
have produced an effect (connection errors, connect/pool timeouts). A
completed POST is never retried implicitly; HTTP 429/502/503/504 are retried
only for idempotent GET/HEAD requests.
"""
import io
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import httpx
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

DEFAULT_CONNECT_TIMEOUT_S = 10.0
# Long read timeout: the first request of a session may wait while the worker
# cold-starts and loads model weights.
DEFAULT_READ_TIMEOUT_S = 120.0
DEFAULT_WRITE_TIMEOUT_S = 30.0
DEFAULT_POOL_TIMEOUT_S = 10.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_S = 0.5

SUPPORTED_API_VERSION = "1"

# Shared QSettings keys for the remote worker connection. The token is stored
# encrypted (see EncryptionManager), never as plaintext.
REMOTE_URL_SETTING_KEY = "auto_annotate/remote_url"
REMOTE_TOKEN_SETTING_KEY = "auto_annotate/remote_token_encrypted"

DEFAULT_MAX_IMAGE_SIDE = 1024
DEFAULT_JPEG_QUALITY = 85

MAX_ERROR_DETAIL_CHARS = 300

_IDEMPOTENT_METHODS = frozenset({"GET", "HEAD"})
_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
# Failures that happen before the request reaches the server, so replaying
# them cannot duplicate inference.
_RETRYABLE_TRANSPORT_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
)


class RemoteInferenceError(RuntimeError):
    """Base class for remote-worker failures."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class RemoteConfigError(RemoteInferenceError):
    """Remote URL, token, or client lifecycle is misconfigured."""


class RemoteAuthError(RemoteInferenceError):
    """The worker rejected the bearer token (401/403)."""


class RemoteConnectionError(RemoteInferenceError):
    """The worker could not be reached or timed out before responding."""


class RemoteResponseError(RemoteInferenceError):
    """The worker returned an unexpected, invalid, or error response."""


class RemoteImageError(RemoteInferenceError):
    """A local input image could not be decoded or encoded."""


def normalize_server_url(url: str) -> str:
    """Return a validated base URL without a trailing slash.

    A missing scheme defaults to ``https`` because a bare tunnel hostname is
    the common paste from Colab. Non-HTTP(S) schemes, embedded credentials,
    query strings, and fragments are rejected: the bearer token belongs in
    the Authorization header and endpoint paths are appended directly.
    """
    raw = (url or "").strip()
    if not raw:
        raise RemoteConfigError("Remote server URL is empty.")
    if "://" not in raw:
        raw = f"https://{raw}"
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise RemoteConfigError(
            f"Remote server URL must use http:// or https://, got {parts.scheme!r}."
        )
    if not parts.hostname:
        raise RemoteConfigError("Remote server URL has no host.")
    if parts.username is not None or parts.password is not None:
        raise RemoteConfigError(
            "Remote server URL must not embed credentials; use the API token field."
        )
    if parts.query or parts.fragment:
        raise RemoteConfigError(
            "Remote server URL must not include a query string or fragment."
        )
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, parts.netloc, path, "", ""))


@dataclass(frozen=True)
class RemoteConfig:
    """Connection settings for one remote worker session."""

    url: str
    token: str = field(default="", repr=False)
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_S
    read_timeout: float = DEFAULT_READ_TIMEOUT_S
    write_timeout: float = DEFAULT_WRITE_TIMEOUT_S
    pool_timeout: float = DEFAULT_POOL_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S


@dataclass(frozen=True)
class EncodedImage:
    """A locally prepared JPEG plus the coordinate spaces it bridges."""

    data: bytes
    filename: str
    orig_w: int
    orig_h: int
    sent_w: int
    sent_h: int


def prepare_image(
    image_path,
    *,
    max_side: int = DEFAULT_MAX_IMAGE_SIDE,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> EncodedImage:
    """EXIF-transpose, resize, and JPEG-encode an image for upload.

    Coordinates always start in the EXIF-transposed RGB orientation that the
    annotation canvas uses. ``orig_w``/``orig_h`` are that orientation's
    dimensions, and ``sent_w``/``sent_h`` are the exact JPEG dimensions the
    server sees.
    """
    if int(max_side) < 1:
        raise RemoteImageError("max_side must be at least 1 pixel.")
    if not 1 <= int(quality) <= 95:
        raise RemoteImageError("JPEG quality must be between 1 and 95.")

    try:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source)
            image = image.convert("RGB")
    except Exception as exc:
        raise RemoteImageError(
            f"Could not read image for remote inference: {exc}"
        ) from exc

    orig_w, orig_h = image.size
    if orig_w < 1 or orig_h < 1:
        raise RemoteImageError("Image has no pixels.")

    longest = max(orig_w, orig_h)
    scale = min(1.0, float(max_side) / float(longest))
    sent_w = max(1, int(round(orig_w * scale)))
    sent_h = max(1, int(round(orig_h * scale)))
    if (sent_w, sent_h) != (orig_w, orig_h):
        image = image.resize((sent_w, sent_h), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    try:
        image.save(buffer, format="JPEG", quality=int(quality))
    except Exception as exc:
        raise RemoteImageError(
            f"Could not encode image for remote inference: {exc}"
        ) from exc

    return EncodedImage(
        data=buffer.getvalue(),
        filename="image.jpg",
        orig_w=int(orig_w),
        orig_h=int(orig_h),
        sent_w=int(sent_w),
        sent_h=int(sent_h),
    )


def _clamp(value: float, high: float) -> float:
    return max(0.0, min(float(high), value))


def _scale_box(
    encoded: EncodedImage,
    box,
    source_w: int,
    source_h: int,
    target_w: int,
    target_h: int,
) -> Optional[List[float]]:
    if box is None or len(box) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(value) for value in box[:4])
    except (TypeError, ValueError):
        return None
    sx = float(target_w) / float(source_w)
    sy = float(target_h) / float(source_h)
    x1 = _clamp(x1 * sx, target_w)
    x2 = _clamp(x2 * sx, target_w)
    y1 = _clamp(y1 * sy, target_h)
    y2 = _clamp(y2 * sy, target_h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def box_to_sent(encoded: EncodedImage, box) -> Optional[List[float]]:
    """Scale an original-space box into the uploaded JPEG space.

    Returns ``None`` for malformed, reversed, or fully out-of-bounds boxes so
    callers can drop them instead of sending degenerate prompts.
    """
    return _scale_box(
        encoded, box,
        encoded.orig_w, encoded.orig_h,
        encoded.sent_w, encoded.sent_h,
    )


def box_to_original(encoded: EncodedImage, box) -> Optional[List[float]]:
    """Scale a worker-returned box back to original image coordinates."""
    return _scale_box(
        encoded, box,
        encoded.sent_w, encoded.sent_h,
        encoded.orig_w, encoded.orig_h,
    )


def _scale_points(
    points,
    sx: float,
    sy: float,
    target_w: int,
    target_h: int,
) -> Optional[List[List[float]]]:
    if points is None:
        return None
    scaled: List[List[float]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        try:
            x = float(point[0]) * sx
            y = float(point[1]) * sy
        except (TypeError, ValueError):
            return None
        scaled.append([_clamp(x, target_w), _clamp(y, target_h)])
    return scaled


def points_to_sent(encoded: EncodedImage, points) -> Optional[List[List[float]]]:
    """Scale original-space points into the uploaded JPEG space."""
    return _scale_points(
        points,
        encoded.sent_w / encoded.orig_w,
        encoded.sent_h / encoded.orig_h,
        encoded.sent_w,
        encoded.sent_h,
    )


def points_to_original(encoded: EncodedImage, points) -> Optional[List[List[float]]]:
    """Scale worker-returned points back to original coordinates and clamp."""
    return _scale_points(
        points,
        encoded.orig_w / encoded.sent_w,
        encoded.orig_h / encoded.sent_h,
        encoded.orig_w,
        encoded.orig_h,
    )


def validate_api_version(
    payload: Mapping, supported: str = SUPPORTED_API_VERSION,
) -> str:
    """Validate that a worker response speaks a supported API version."""
    version = payload.get("api_version") if isinstance(payload, Mapping) else None
    if version is None:
        raise RemoteResponseError(
            "Remote response is missing api_version."
        )
    text = str(version).strip()
    if text != str(supported):
        raise RemoteResponseError(
            f"Remote worker API version {text!r} is not supported "
            f"(expected {supported!r})."
        )
    return text


def validate_image_size(payload: Mapping, encoded: EncodedImage) -> Tuple[int, int]:
    """Validate the worker's ``image_size`` against the uploaded JPEG.

    Responses must declare the coordinate space they used. A mismatch means
    the worker processed a different size than the client encoded, which
    would corrupt every rescaled coordinate.
    """
    value = payload.get("image_size") if isinstance(payload, Mapping) else None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise RemoteResponseError(
            "Remote response is missing a valid image_size [w, h]."
        )
    try:
        width, height = int(value[0]), int(value[1])
    except (TypeError, ValueError) as exc:
        raise RemoteResponseError(
            f"Remote response has an invalid image_size: {value!r}"
        ) from exc
    if width <= 0 or height <= 0:
        raise RemoteResponseError(
            f"Remote response has an invalid image_size: {value!r}"
        )
    if (width, height) != (encoded.sent_w, encoded.sent_h):
        raise RemoteResponseError(
            "Remote image_size "
            f"{width}x{height} does not match uploaded "
            f"{encoded.sent_w}x{encoded.sent_h}."
        )
    return width, height


def form_value(value: Any) -> str:
    """Encode one multipart form field the way the worker API expects."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value)
    return str(value)


def _short_body(response: httpx.Response) -> str:
    try:
        text = response.text
    except Exception:
        return ""
    text = " ".join(text.split())
    if len(text) > MAX_ERROR_DETAIL_CHARS:
        text = text[:MAX_ERROR_DETAIL_CHARS] + "…"
    return text


def _error_for_status(response: httpx.Response) -> RemoteInferenceError:
    status = response.status_code
    detail = _short_body(response)
    suffix = f": {detail}" if detail else ""
    if status in (401, 403):
        return RemoteAuthError(
            f"Remote worker rejected authentication (HTTP {status}){suffix}",
            status_code=status,
        )
    if status == 404:
        return RemoteResponseError(
            f"Remote endpoint not found (HTTP 404){suffix}",
            status_code=status,
        )
    if status == 413:
        return RemoteResponseError(
            f"Remote worker rejected the upload as too large (HTTP 413){suffix}",
            status_code=status,
        )
    if status == 422:
        return RemoteResponseError(
            f"Remote worker rejected the request (HTTP 422){suffix}",
            status_code=status,
        )
    return RemoteResponseError(
        f"Remote worker returned HTTP {status}{suffix}",
        status_code=status,
    )


def _decode_json(response: httpx.Response) -> Dict:
    try:
        payload = response.json()
    except ValueError as exc:
        raise RemoteResponseError(
            f"Remote worker returned invalid JSON (HTTP {response.status_code}).",
            status_code=response.status_code,
        ) from exc
    if not isinstance(payload, dict):
        raise RemoteResponseError(
            "Remote worker returned a non-object JSON response.",
            status_code=response.status_code,
        )
    return payload


class RemoteInferenceClient:
    """Persistent HTTP transport shared by every remote service adapter.

    The client is deliberately explicit about its lifecycle: call ``close()``
    (or use it as a context manager) when the batch finishes so pooled
    connections and the bearer header do not outlive the job.
    """

    def __init__(
        self,
        config: RemoteConfig,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        if not isinstance(config, RemoteConfig):
            raise RemoteConfigError("RemoteInferenceClient requires a RemoteConfig.")
        self.config = config
        self._base_url = normalize_server_url(config.url)
        if config.max_retries < 0:
            raise RemoteConfigError("max_retries must not be negative.")
        for label, value in (
            ("connect_timeout", config.connect_timeout),
            ("read_timeout", config.read_timeout),
            ("write_timeout", config.write_timeout),
            ("pool_timeout", config.pool_timeout),
        ):
            if float(value) <= 0:
                raise RemoteConfigError(f"{label} must be greater than zero.")
        if float(config.retry_backoff_s) < 0:
            raise RemoteConfigError("retry_backoff_s must not be negative.")

        token = (config.token or "").strip()
        if "\r" in token or "\n" in token:
            raise RemoteConfigError("API token must not contain line breaks.")
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        timeout = httpx.Timeout(
            connect=float(config.connect_timeout),
            read=float(config.read_timeout),
            write=float(config.write_timeout),
            pool=float(config.pool_timeout),
        )
        # follow_redirects stays off: following a redirect could forward the
        # Authorization header to a different host.
        self._client: Optional[httpx.Client] = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
        )

    def __enter__(self) -> "RemoteInferenceClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Close pooled connections; safe to call more than once."""
        client = self._client
        self._client = None
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("Error closing remote HTTP client", exc_info=True)

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RemoteConfigError("Remote inference client is closed.")
        return self._client

    def _endpoint(self, path: str) -> str:
        clean = "/" + str(path or "").lstrip("/")
        return f"{self._base_url}{clean}"

    def request_json(
        self,
        method: str,
        path: str,
        *,
        data: Optional[Mapping] = None,
        files: Optional[Mapping] = None,
        expected: Tuple[int, ...] = (200,),
    ) -> Dict:
        """Send a request and return the validated JSON object body.

        Connection failures and connect/pool timeouts are retried up to
        ``max_retries`` times. Retryable HTTP statuses are retried only for
        GET/HEAD; an ambiguous completed POST is surfaced to the caller.
        """
        method = str(method or "GET").upper()
        client = self._require_client()
        attempts = max(0, int(self.config.max_retries)) + 1
        last_error: Optional[RemoteInferenceError] = None

        for attempt in range(attempts):
            try:
                response = client.request(
                    method,
                    self._endpoint(path),
                    data=data,
                    files=files,
                )
            except _RETRYABLE_TRANSPORT_ERRORS as exc:
                last_error = RemoteConnectionError(
                    f"Could not reach remote worker: {exc}"
                )
            except httpx.HTTPError as exc:
                # Read/write/protocol errors may occur after the server has
                # started work; never replay them automatically.
                raise RemoteConnectionError(
                    f"Remote worker request failed: {exc}"
                ) from exc
            else:
                if response.status_code in expected:
                    return _decode_json(response)
                status_error = _error_for_status(response)
                if (
                    response.status_code in _RETRYABLE_STATUS
                    and method in _IDEMPOTENT_METHODS
                ):
                    last_error = status_error
                else:
                    raise status_error

            if attempt + 1 < attempts:
                backoff = float(self.config.retry_backoff_s) * (attempt + 1)
                if backoff > 0:
                    time.sleep(backoff)

        assert last_error is not None
        raise last_error

    def health(self) -> Dict:
        """Call ``GET /health`` and verify the worker reports healthy."""
        payload = self.request_json("GET", "/health")
        status = payload.get("status")
        if status not in ("ok", "healthy"):
            raise RemoteResponseError(
                f"Remote worker health check failed: status={status!r}"
            )
        return payload

    def post_image(
        self,
        path: str,
        encoded: EncodedImage,
        fields: Optional[Mapping] = None,
    ) -> Dict:
        """Upload one prepared JPEG plus form fields to an inference endpoint."""
        if not isinstance(encoded, EncodedImage):
            raise RemoteConfigError("post_image requires an EncodedImage.")
        data = {
            key: form_value(value)
            for key, value in (fields or {}).items()
        }
        files = {
            "image": (encoded.filename, encoded.data, "image/jpeg"),
        }
        return self.request_json("POST", path, data=data, files=files)


class RemoteGroundingDINOService:
    """Grounding DINO adapter backed by the remote GPU worker.

    Mirrors ``LocalGroundingDINOService``'s ``detect``/``unload`` interface so
    the auto-annotate controller can swap adapters without local torch or
    ONNX imports. The adapter owns one persistent client for a batch and
    recreates it after ``unload()``.
    """

    endpoint = "/v1/grounding-dino/detect"
    model_id = "IDEA-Research/grounding-dino-tiny"

    def __init__(
        self,
        config: RemoteConfig,
        *,
        model_id: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
        max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ):
        self.config = config
        if model_id:
            self.model_id = model_id
        self.device_preference = "remote"
        self.device = "remote"
        self._transport = transport
        self._max_image_side = int(max_image_side)
        self._jpeg_quality = int(jpeg_quality)
        # Validate the URL/token/timeouts immediately so a misconfigured
        # adapter fails before a batch starts.
        self._client: Optional[RemoteInferenceClient] = (
            RemoteInferenceClient(config, transport=transport)
        )

    @property
    def device_description(self) -> str:
        return "Remote GPU (Colab / API)"

    def _require_client(self) -> RemoteInferenceClient:
        if self._client is None:
            self._client = RemoteInferenceClient(
                self.config, transport=self._transport,
            )
        return self._client

    def health(self) -> Dict:
        """Check worker health through the adapter's client."""
        return self._require_client().health()

    def unload(self) -> None:
        """Close the pooled HTTP client; detect() lazily recreates it."""
        client = self._client
        self._client = None
        if client is not None:
            client.close()

    @staticmethod
    def _resolve_label(
        raw_label: str, folded: Dict[str, str], ordered: List[str],
    ) -> str:
        """Map a worker label back to the user's original prompt casing."""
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

    def _parse_detections(
        self,
        payload: Mapping,
        encoded: EncodedImage,
        prompts: List[str],
    ) -> List[Dict]:
        raw = payload.get("detections")
        if not isinstance(raw, list):
            raise RemoteResponseError(
                "Remote Grounding DINO response is missing a detections list."
            )
        folded = {p.strip().lower(): p.strip() for p in prompts}
        ordered = list(folded.values())
        detections: List[Dict] = []
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise RemoteResponseError(
                    f"Remote detection {index} is not an object."
                )
            label = item.get("label")
            if not isinstance(label, str) or not label.strip():
                raise RemoteResponseError(
                    f"Remote detection {index} has an empty label."
                )
            raw_score = item.get("score")
            if isinstance(raw_score, bool) or raw_score is None:
                raise RemoteResponseError(
                    f"Remote detection {index} has an invalid score."
                )
            try:
                score = float(raw_score)
            except (TypeError, ValueError) as exc:
                raise RemoteResponseError(
                    f"Remote detection {index} has an invalid score."
                ) from exc
            if not math.isfinite(score):
                raise RemoteResponseError(
                    f"Remote detection {index} has a non-finite score."
                )
            score = max(0.0, min(1.0, score))
            box = box_to_original(encoded, item.get("box"))
            if box is None:
                # Degenerate or malformed boxes would corrupt the annotation;
                # drop them rather than writing unusable geometry.
                logger.debug(
                    "Dropping invalid remote detection box at index %d: %r",
                    index, item.get("box"),
                )
                continue
            detections.append({
                "label": self._resolve_label(label, folded, ordered),
                "score": score,
                "box": box,
            })
        return detections

    def detect(
        self,
        image_path: str,
        prompts: List[str],
        threshold: float = 0.3,
        progress_callback=None,
    ) -> List[Dict]:
        """Upload one JPEG and return detections in original coordinates."""
        folded = {
            p.strip().lower(): p.strip()
            for p in (prompts or []) if p and p.strip()
        }
        ordered = list(folded.values())
        if not ordered:
            if progress_callback:
                progress_callback(100, "No prompts supplied")
            return []

        try:
            threshold_value = float(threshold)
        except (TypeError, ValueError) as exc:
            raise RemoteConfigError("threshold must be a number.") from exc
        if not math.isfinite(threshold_value) or not 0.0 <= threshold_value <= 1.0:
            raise RemoteConfigError("threshold must be between 0.0 and 1.0.")

        if progress_callback:
            progress_callback(10, "Running Grounding DINO (remote)…")
        encoded = prepare_image(
            image_path,
            max_side=self._max_image_side,
            quality=self._jpeg_quality,
        )
        payload = self._require_client().post_image(
            self.endpoint,
            encoded,
            {"prompts": ordered, "threshold": threshold_value},
        )
        validate_api_version(payload)
        validate_image_size(payload, encoded)
        detections = self._parse_detections(payload, encoded, ordered)
        if progress_callback:
            progress_callback(100, f"Found {len(detections)} objects")
        return detections


def _polygon_area(points) -> float:
    """Absolute shoelace area of an ``[[x, y], ...]`` ring."""
    if not points or len(points) < 3:
        return 0.0
    area = 0.0
    count = len(points)
    for index in range(count):
        x1, y1 = points[index][0], points[index][1]
        x2, y2 = points[(index + 1) % count][0], points[(index + 1) % count][1]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _validate_score(value, label: str) -> Optional[float]:
    """Validate an optional numeric score, clamped into ``[0, 1]``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise RemoteResponseError(f"{label} is not a number.")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise RemoteResponseError(f"{label} is not a number.") from exc
    if not math.isfinite(score):
        raise RemoteResponseError(f"{label} is not finite.")
    return max(0.0, min(1.0, score))


def _validate_fraction(value, label: str) -> float:
    """Validate a client-supplied numeric parameter in ``[0, 1]``."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RemoteConfigError(f"{label} must be a number.") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise RemoteConfigError(f"{label} must be between 0.0 and 1.0.")
    return number


class RemoteMobileSAMService:
    """MobileSAM adapter backed by the remote GPU worker.

    Matches ``MobileSAMService``'s ``segment_labeled`` / ``segment_oriented`` /
    ``segment_polygons`` interface. Prompt boxes are scaled into the uploaded
    JPEG's coordinate space before sending; returned polygons and oriented
    corners are scaled back to the original image and clamped.
    """

    endpoint = "/v1/mobile-sam/segment"

    def __init__(
        self,
        config: RemoteConfig,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ):
        self.config = config
        self.device_preference = "remote"
        self.device = "remote"
        self.last_skipped: List[int] = []
        self.last_skipped_labels: List[str] = []
        self._transport = transport
        self._max_image_side = int(max_image_side)
        self._jpeg_quality = int(jpeg_quality)
        self._client: Optional[RemoteInferenceClient] = (
            RemoteInferenceClient(config, transport=transport)
        )

    @property
    def device_description(self) -> str:
        return "Remote GPU (Colab / API)"

    def _require_client(self) -> RemoteInferenceClient:
        if self._client is None:
            self._client = RemoteInferenceClient(
                self.config, transport=self._transport,
            )
        return self._client

    def health(self) -> Dict:
        return self._require_client().health()

    def unload(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            client.close()
        self.last_skipped = []
        self.last_skipped_labels = []

    def _parse_skipped(
        self,
        raw_skipped,
        valid_boxes: List[Tuple[int, List[float], str]],
        skipped_original: set,
    ) -> List[str]:
        if raw_skipped is None:
            return []
        if not isinstance(raw_skipped, list):
            raise RemoteResponseError(
                "Remote MobileSAM response has a non-list skipped field."
            )
        labels: List[str] = []
        for item in raw_skipped:
            if isinstance(item, Mapping):
                index = item.get("index")
                if isinstance(index, bool) or not isinstance(index, int):
                    raise RemoteResponseError(
                        "Remote MobileSAM skipped entry has an invalid index."
                    )
            elif isinstance(item, bool):
                raise RemoteResponseError(
                    "Remote MobileSAM skipped entry has an invalid index."
                )
            elif isinstance(item, int):
                index = item
            elif isinstance(item, str):
                # Tolerate label-only skip reports from older workers.
                labels.append(item)
                continue
            else:
                raise RemoteResponseError(
                    "Remote MobileSAM skipped entry has an invalid type."
                )
            if not 0 <= index < len(valid_boxes):
                raise RemoteResponseError(
                    f"Remote MobileSAM skipped index {index} is out of range."
                )
            original_index, _box, label = valid_boxes[index]
            skipped_original.add(original_index)
            labels.append(label or f"box {original_index}")
        return labels

    def _segment(
        self,
        image_path: str,
        boxes: List[List[float]],
        labels: List[str],
        progress_callback,
        min_score: float,
        mode: str,
    ) -> List[Tuple[int, str, List[List[float]]]]:
        self.last_skipped = []
        self.last_skipped_labels = []
        if not boxes:
            return []

        try:
            min_score_value = float(min_score)
        except (TypeError, ValueError) as exc:
            raise RemoteConfigError("min_score must be a number.") from exc
        if not math.isfinite(min_score_value):
            raise RemoteConfigError("min_score must be finite.")
        # Matches the local service: <= 0 keeps every mask.
        min_score_value = max(0.0, min_score_value)

        if progress_callback:
            progress_callback(10, "Running MobileSAM (remote)…")
        encoded = prepare_image(
            image_path,
            max_side=self._max_image_side,
            quality=self._jpeg_quality,
        )

        valid_boxes: List[Tuple[int, List[float], str]] = []
        skipped_original: set = set()
        skipped_labels: List[str] = []
        for index, box in enumerate(boxes):
            label = labels[index] if index < len(labels) else ""
            if not isinstance(label, str):
                label = str(label or "")
            sent = box_to_sent(encoded, box)
            if sent is None:
                skipped_original.add(index)
                skipped_labels.append(label or f"box {index}")
                continue
            valid_boxes.append((index, sent, label))

        if not valid_boxes:
            self.last_skipped = sorted(skipped_original)
            self.last_skipped_labels = skipped_labels
            if progress_callback:
                progress_callback(100, "No usable boxes")
            return []

        payload = self._require_client().post_image(
            self.endpoint,
            encoded,
            {
                "boxes": [box for _i, box, _l in valid_boxes],
                "labels": [label for _i, _b, label in valid_boxes],
                "min_score": min_score_value,
                "mode": mode,
            },
        )
        validate_api_version(payload)
        validate_image_size(payload, encoded)
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise RemoteResponseError(
                "Remote MobileSAM response is missing a results list."
            )

        skipped_labels.extend(self._parse_skipped(
            payload.get("skipped"), valid_boxes, skipped_original,
        ))

        seen_sent: set = set()
        parsed: List[Tuple[int, str, List[List[float]]]] = []
        for result_index, item in enumerate(raw_results):
            if not isinstance(item, Mapping):
                raise RemoteResponseError(
                    f"Remote MobileSAM result {result_index} is not an object."
                )
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise RemoteResponseError(
                    f"Remote MobileSAM result {result_index} has an "
                    "invalid index."
                )
            if not 0 <= index < len(valid_boxes):
                raise RemoteResponseError(
                    f"Remote MobileSAM result index {index} is out of range."
                )
            if index in seen_sent:
                raise RemoteResponseError(
                    f"Remote MobileSAM returned duplicate result index {index}."
                )
            seen_sent.add(index)

            original_index, _box, prompt_label = valid_boxes[index]
            raw_label = item.get("label")
            if raw_label is None or raw_label == "":
                label = prompt_label
            elif isinstance(raw_label, str):
                label = raw_label
            else:
                raise RemoteResponseError(
                    f"Remote MobileSAM result {result_index} has an "
                    "invalid label."
                )
            _validate_score(
                item.get("score"),
                f"Remote MobileSAM result {result_index} score",
            )

            points = points_to_original(encoded, item.get("points"))
            if points is None:
                skipped_original.add(original_index)
                skipped_labels.append(label or f"box {original_index}")
                continue
            if mode == "oriented":
                if len(points) != 4:
                    skipped_original.add(original_index)
                    skipped_labels.append(label or f"box {original_index}")
                    continue
                from annotation_engine.services.obb_refine import (
                    canonical_oriented_points,
                )
                points = canonical_oriented_points(points)
                if not points or _polygon_area(points) <= 0.0:
                    skipped_original.add(original_index)
                    skipped_labels.append(label or f"box {original_index}")
                    continue
            else:
                if len(points) < 3 or _polygon_area(points) <= 0.0:
                    skipped_original.add(original_index)
                    skipped_labels.append(label or f"box {original_index}")
                    continue
            parsed.append((original_index, label, points))

        # A box omitted without a result or a skipped entry still counts as
        # skipped, matching the local service's one-entry-per-prompt contract.
        covered = seen_sent | {
            index for index, (orig, _b, _l) in enumerate(valid_boxes)
            if orig in skipped_original
        }
        for sent_index, (original_index, _box, label) in enumerate(valid_boxes):
            if sent_index not in covered:
                skipped_original.add(original_index)
                skipped_labels.append(label or f"box {original_index}")

        parsed.sort(key=lambda row: row[0])
        self.last_skipped = sorted(skipped_original)
        self.last_skipped_labels = skipped_labels
        if progress_callback:
            progress_callback(100, f"Generated {len(parsed)} mask(s)")
        return parsed

    def segment_labeled(
        self,
        image_path: str,
        boxes: List[List[float]],
        labels: List[str],
        progress_callback=None,
        min_score: float = 0.0,
    ) -> List[Tuple[int, str, List[List[float]]]]:
        return self._segment(
            image_path, boxes, labels, progress_callback, min_score, "polygon",
        )

    def segment_oriented(
        self,
        image_path: str,
        boxes: List[List[float]],
        labels: List[str],
        progress_callback=None,
        min_score: float = 0.0,
    ) -> List[Tuple[int, str, List[List[float]]]]:
        return self._segment(
            image_path, boxes, labels, progress_callback, min_score, "oriented",
        )

    def segment_polygons(
        self,
        image_path: str,
        boxes: List[List[float]],
        progress_callback=None,
        min_score: float = 0.0,
    ) -> List[List[List[float]]]:
        entries = self._segment(
            image_path, boxes, [""] * len(boxes or []),
            progress_callback, min_score, "polygon",
        )
        return [points for _index, _label, points in entries]


class RemotePromptObbService:
    """Combined Grounding DINO -> MobileSAM -> OBB adapter.

    One upload per image to ``/v1/prompt-obb/detect`` replaces the two local
    service calls, returning already-converted shapes plus the fallback and
    dropped counters the controller reports.
    """

    endpoint = "/v1/prompt-obb/detect"

    def __init__(
        self,
        config: RemoteConfig,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ):
        self.config = config
        self.device_preference = "remote"
        self.device = "remote"
        self._transport = transport
        self._max_image_side = int(max_image_side)
        self._jpeg_quality = int(jpeg_quality)
        self._client: Optional[RemoteInferenceClient] = (
            RemoteInferenceClient(config, transport=transport)
        )

    @property
    def device_description(self) -> str:
        return "Remote GPU (Colab / API)"

    def _require_client(self) -> RemoteInferenceClient:
        if self._client is None:
            self._client = RemoteInferenceClient(
                self.config, transport=self._transport,
            )
        return self._client

    def health(self) -> Dict:
        return self._require_client().health()

    def unload(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            client.close()

    @staticmethod
    def _count(payload: Mapping, key: str) -> int:
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RemoteResponseError(
                f"Remote Prompt OBB response has an invalid {key}."
            )
        return value

    def _parse_shapes(self, payload: Mapping, encoded: EncodedImage) -> List[Dict]:
        from annotation_engine.services.obb_refine import (
            ORIENTED_SHAPE_TYPE,
            RECTANGLE_SHAPE_TYPE,
            canonical_oriented_points,
            fallback_rectangle_shape,
            oriented_shape,
        )

        raw = payload.get("shapes")
        if not isinstance(raw, list):
            raise RemoteResponseError(
                "Remote Prompt OBB response is missing a shapes list."
            )
        shapes: List[Dict] = []
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise RemoteResponseError(
                    f"Remote Prompt OBB shape {index} is not an object."
                )
            shape_type = item.get("shape_type")
            if shape_type not in (ORIENTED_SHAPE_TYPE, RECTANGLE_SHAPE_TYPE):
                raise RemoteResponseError(
                    f"Remote Prompt OBB shape {index} has an invalid "
                    f"shape_type: {shape_type!r}"
                )
            label = item.get("label")
            if label is None or label == "":
                label = "object"
            elif not isinstance(label, str):
                raise RemoteResponseError(
                    f"Remote Prompt OBB shape {index} has an invalid label."
                )

            points = points_to_original(encoded, item.get("points"))
            if points is None:
                logger.debug(
                    "Dropping malformed remote Prompt OBB shape %d: %r",
                    index, item.get("points"),
                )
                continue
            if shape_type == ORIENTED_SHAPE_TYPE:
                if len(points) != 4:
                    continue
                corners = canonical_oriented_points(points)
                if not corners or _polygon_area(corners) <= 0.0:
                    continue
                shapes.append(oriented_shape(label, corners))
            else:
                if len(points) != 2:
                    continue
                x1, y1 = points[0]
                x2, y2 = points[1]
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                shapes.append(fallback_rectangle_shape(
                    label, [x1, y1, x2, y2],
                ))
        return shapes

    def run(
        self,
        image_path: str,
        prompts: List[str],
        threshold: float = 0.3,
        min_mask_score: float = 0.0,
        fallback_box: bool = True,
        progress_callback=None,
    ) -> Dict:
        """Run the combined remote pipeline and return controller-shaped data."""
        ordered = [str(p).strip() for p in (prompts or []) if str(p).strip()]
        if not ordered:
            if progress_callback:
                progress_callback(100, "No prompts supplied")
            return {"shapes": [], "fallback_count": 0, "dropped_count": 0}

        threshold_value = _validate_fraction(threshold, "threshold")
        mask_score_value = _validate_fraction(min_mask_score, "min_mask_score")

        if progress_callback:
            progress_callback(10, "Running Prompt OBB (remote)…")
        encoded = prepare_image(
            image_path,
            max_side=self._max_image_side,
            quality=self._jpeg_quality,
        )
        payload = self._require_client().post_image(
            self.endpoint,
            encoded,
            {
                "prompts": ordered,
                "threshold": threshold_value,
                "min_mask_score": mask_score_value,
                "fallback_box": bool(fallback_box),
            },
        )
        validate_api_version(payload)
        validate_image_size(payload, encoded)
        shapes = self._parse_shapes(payload, encoded)
        fallback_count = self._count(payload, "fallback_count")
        dropped_count = self._count(payload, "dropped_count")
        if progress_callback:
            progress_callback(100, f"Found {len(shapes)} shape(s)")
        return {
            "shapes": shapes,
            "fallback_count": fallback_count,
            "dropped_count": dropped_count,
        }


class RemoteYOLOEService:
    """YOLO-E text-prompt adapter backed by the remote GPU worker.

    Mirrors ``YOLOEService``'s ``prepare`` / ``predict`` / ``unload`` surface
    for Phase 1 text prompting. Visual-reference mode is deliberately rejected
    until its session contract exists in Phase 2.
    """

    endpoint = "/v1/yoloe/predict"
    SUPPORTED_OUTPUTS = ("polygon", "rectangle")

    def __init__(
        self,
        config: RemoteConfig,
        model_path: Optional[str] = None,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ):
        self.config = config
        self.model_path = str(model_path or "")
        self.device_preference = "remote"
        self.device = "remote"
        self._transport = transport
        self._max_image_side = int(max_image_side)
        self._jpeg_quality = int(jpeg_quality)
        self._prompts: List[str] = []
        self._client: Optional[RemoteInferenceClient] = (
            RemoteInferenceClient(config, transport=transport)
        )

    @property
    def device_description(self) -> str:
        return "Remote GPU (Colab / API)"

    @property
    def model_name(self) -> str:
        return Path(self.model_path).name if self.model_path else ""

    def _require_client(self) -> RemoteInferenceClient:
        if self._client is None:
            self._client = RemoteInferenceClient(
                self.config, transport=self._transport,
            )
        return self._client

    def health(self) -> Dict:
        return self._require_client().health()

    def unload(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            client.close()
        self._prompts = []

    def _clean_prompts(self, prompts) -> List[str]:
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
            raise RemoteConfigError(
                "Enter at least one prompt (comma-separated)."
            )
        return cleaned

    def prepare(self, prompts, progress_callback=None) -> Dict:
        """Record the text prompts used by subsequent ``predict`` calls."""
        cleaned = self._clean_prompts(prompts)
        self._prompts = cleaned
        if progress_callback:
            progress_callback(
                100, f"Prompts ready: {', '.join(cleaned)}"
            )
        return {"prompts": list(cleaned)}

    def prepare_visual(self, references, progress_callback=None) -> Dict:
        raise RemoteConfigError(
            "YOLO-E visual reference is not supported in remote Phase 1; "
            "use text prompts or a local device."
        )

    @staticmethod
    def _score_value(value, label: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise RemoteConfigError(f"{label} must be a number.") from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise RemoteConfigError(
                f"{label} must be between 0.0 and 1.0."
            )
        return number

    def _parse_shapes(
        self, payload: Mapping, encoded: EncodedImage, output: str,
    ) -> List[Dict]:
        raw = payload.get("shapes")
        if not isinstance(raw, list):
            raise RemoteResponseError(
                "Remote YOLO-E response is missing a shapes list."
            )
        shapes: List[Dict] = []
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise RemoteResponseError(
                    f"Remote YOLO-E shape {index} is not an object."
                )
            shape_type = item.get("shape_type")
            if shape_type not in self.SUPPORTED_OUTPUTS:
                raise RemoteResponseError(
                    f"Remote YOLO-E shape {index} has an invalid "
                    f"shape_type: {shape_type!r}"
                )
            raw_label = item.get("label")
            if raw_label is None or raw_label == "":
                label = "object"
            elif isinstance(raw_label, str):
                label = raw_label
            else:
                raise RemoteResponseError(
                    f"Remote YOLO-E shape {index} has an invalid label."
                )
            points = points_to_original(encoded, item.get("points"))
            if points is None:
                logger.debug(
                    "Dropping malformed remote YOLO-E shape %d: %r",
                    index, item.get("points"),
                )
                continue
            if shape_type == "rectangle":
                if len(points) != 2:
                    continue
                x1, y1 = points[0]
                x2, y2 = points[1]
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                points = [[x1, y1], [x2, y2]]
            else:
                if len(points) < 3 or _polygon_area(points) <= 0.0:
                    continue
            shapes.append({
                "label": label,
                "points": points,
                "group_id": None,
                "description": "",
                "shape_type": shape_type,
                "flags": {},
                "mask": None,
            })
        return shapes

    def predict(
        self,
        image_path: str,
        labels=None,
        conf: float = 0.25,
        iou: float = 0.45,
        output: str = "polygon",
        progress_callback=None,
    ) -> List[Dict]:
        """Upload one JPEG and return LabelMe shape dicts in original space."""
        if labels is not None:
            self.prepare(labels, progress_callback)
        if not self._prompts:
            raise RemoteConfigError(
                "Call prepare() with text prompts before remote predict()."
            )
        if output not in self.SUPPORTED_OUTPUTS:
            raise RemoteConfigError(
                f"Unsupported YOLO-E output {output!r}; expected "
                "polygon or rectangle."
            )
        conf_value = self._score_value(conf, "conf")
        iou_value = self._score_value(iou, "iou")

        if progress_callback:
            progress_callback(10, "Running YOLO-E (remote)…")
        encoded = prepare_image(
            image_path,
            max_side=self._max_image_side,
            quality=self._jpeg_quality,
        )
        payload = self._require_client().post_image(
            self.endpoint,
            encoded,
            {
                "model_name": self.model_name,
                "prompts": list(self._prompts),
                "conf": conf_value,
                "iou": iou_value,
                "output": output,
            },
        )
        validate_api_version(payload)
        validate_image_size(payload, encoded)
        shapes = self._parse_shapes(payload, encoded, output)
        if progress_callback:
            progress_callback(100, f"Found {len(shapes)} shape(s)")
        return shapes
