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
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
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

# Controlled concurrency: one request in flight by default; values above 1
# are opt-in for benchmarking against a worker with matching concurrency.
DEFAULT_MAX_IN_FLIGHT = 1
MAX_IN_FLIGHT_LIMIT = 4

SUPPORTED_API_VERSION = "1"

# Shared QSettings keys for the remote worker connection. The token is stored
# encrypted (see EncryptionManager), never as plaintext.
REMOTE_URL_SETTING_KEY = "auto_annotate/remote_url"
REMOTE_TOKEN_SETTING_KEY = "auto_annotate/remote_token_encrypted"
# Advanced remote performance settings.
REMOTE_BATCH_SIZE_SETTING_KEY = "auto_annotate/remote_batch_size"
REMOTE_PREFETCH_SETTING_KEY = "auto_annotate/remote_prefetch"
REMOTE_MAX_IN_FLIGHT_SETTING_KEY = "auto_annotate/remote_max_in_flight"
REMOTE_FAST_SIZE_SETTING_KEY = "auto_annotate/remote_max_image_side"
REMOTE_FP16_SETTING_KEY = "auto_annotate/remote_use_amp"

DEFAULT_MAX_IMAGE_SIDE = 1024
DEFAULT_JPEG_QUALITY = 85
# Fast remote preset: smaller longest side and batch size for quick runs.
REMOTE_FAST_IMAGE_SIDE = 640
REMOTE_FAST_BATCH_SIZE = 2

MAX_ERROR_DETAIL_CHARS = 300

# Maximum number of items per batch request; matches the worker contract.
MAX_BATCH_SIZE = 4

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
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT
    # Optional performance hints (client-side adapters/controller).
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    batch_size: int = MAX_BATCH_SIZE
    prefetch: int = 2
    use_amp: bool = False


@dataclass(frozen=True)
class EncodedImage:
    """A locally prepared JPEG plus the coordinate spaces it bridges."""

    data: bytes
    filename: str
    orig_w: int
    orig_h: int
    sent_w: int
    sent_h: int
    # Time spent decoding/encoding this JPEG, in milliseconds. Kept on the
    # image so prefetched encodes can still be reported in per-image timing.
    encode_ms: float = 0.0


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

    encode_started = time.perf_counter()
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
        encode_ms=round((time.perf_counter() - encode_started) * 1000.0, 2),
    )


DEFAULT_MAX_PREFETCH = 2


class ImagePrefetcher:
    """Encode images ahead on a single background thread while requests run.

    One worker thread prepares images in order; the consumer pulls each
    encoded image just before its request, so at most ``max_prefetch``
    prepared JPEGs are buffered (plus the one currently being encoded). This
    overlaps local decode/resize/JPEG work with the remote round-trip without
    changing how many remote requests are in flight.

    Ordering is preserved: entries are consumed strictly in input order, and
    a per-image encode error is re-raised when that image's turn arrives.
    ``cancel()``/``close()`` stops encoding, drops buffered image bytes, and
    makes a waiting consumer raise ``InterruptedError``.
    """

    def __init__(
        self,
        image_paths: Iterable,
        *,
        max_side: int = DEFAULT_MAX_IMAGE_SIDE,
        quality: int = DEFAULT_JPEG_QUALITY,
        max_prefetch: int = DEFAULT_MAX_PREFETCH,
    ):
        self._paths = list(image_paths)
        self._max_side = int(max_side)
        self._quality = int(quality)
        self._max_prefetch = max(1, int(max_prefetch))
        self._queue: "queue.Queue[Tuple[int, Any]]" = queue.Queue(
            maxsize=self._max_prefetch,
        )
        self._cancel = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._produce,
            name="ae-remote-prefetch",
            daemon=True,
        )
        self._thread.start()

    def __len__(self) -> int:
        return len(self._paths)

    def _produce(self) -> None:
        for index, path in enumerate(self._paths):
            if self._cancel.is_set():
                return
            try:
                result: Any = prepare_image(
                    path, max_side=self._max_side, quality=self._quality,
                )
            except Exception as exc:
                result = exc
            # Put with a short timeout so cancellation is noticed promptly
            # even when the consumer has stopped draining the queue.
            while not self._cancel.is_set():
                try:
                    self._queue.put((index, result), timeout=0.05)
                    break
                except queue.Full:
                    continue
            if self._cancel.is_set():
                return

    def take(self) -> EncodedImage:
        """Return the next encoded image, raising on encode error/cancel."""
        if self._cancel.is_set():
            raise InterruptedError("Remote image prefetch was cancelled")
        while True:
            if self._cancel.is_set():
                raise InterruptedError("Remote image prefetch was cancelled")
            try:
                _index, result = self._queue.get(timeout=0.05)
            except queue.Empty:
                if not self._thread.is_alive():
                    if self._cancel.is_set():
                        raise InterruptedError(
                            "Remote image prefetch was cancelled"
                        )
                    raise StopIteration("No more prefetched images")
                continue
            if isinstance(result, BaseException):
                raise result
            return result

    def cancel(self) -> None:
        """Stop producing, discard buffered image bytes, wake consumers."""
        self._cancel.set()
        self._drain()

    def _drain(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        """Cancel, wait briefly for the encoder thread, release buffers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cancel.set()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._drain()

    def __enter__(self) -> "ImagePrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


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
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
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
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        scaled.append([_clamp(x * sx, target_w), _clamp(y * sy, target_h)])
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


def _round_ms(value) -> float:
    """Clamp a millisecond measurement to a finite, non-negative 2-decimal float."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return round(number, 2)


def _server_inference_ms(payload: Mapping) -> float:
    """Read the worker-reported inference time, defaulting to zero."""
    value = payload.get("inference_ms") if isinstance(payload, Mapping) else None
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return number


def _build_timing(
    *,
    encode_ms: float,
    http_ms: float,
    payload: Mapping,
    rescale_ms: float,
    total_ms: float,
) -> Dict[str, float]:
    """Assemble one image's remote timing breakdown (all values in ms).

    ``http_ms`` is the full client round-trip (upload + worker queue + server
    inference + download). ``transfer_ms`` is its non-inference remainder, so
    network/queue overhead is visible without pretending we can separate
    upload from download.
    """
    http_value = _round_ms(http_ms)
    server_value = _round_ms(_server_inference_ms(payload))
    transfer_value = _round_ms(max(0.0, http_value - server_value))
    return {
        "encode_ms": _round_ms(encode_ms),
        "http_ms": http_value,
        "server_inference_ms": server_value,
        "transfer_ms": transfer_value,
        "rescale_ms": _round_ms(rescale_ms),
        "total_ms": _round_ms(total_ms),
    }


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
        try:
            max_in_flight = int(config.max_in_flight)
        except (TypeError, ValueError) as exc:
            raise RemoteConfigError(
                "max_in_flight must be an integer."
            ) from exc
        if not 1 <= max_in_flight <= MAX_IN_FLIGHT_LIMIT:
            raise RemoteConfigError(
                f"max_in_flight must be between 1 and {MAX_IN_FLIGHT_LIMIT}."
            )
        try:
            batch_size = int(config.batch_size)
            prefetch = int(config.prefetch)
            max_side = int(config.max_image_side)
        except (TypeError, ValueError) as exc:
            raise RemoteConfigError(
                "batch_size, prefetch and max_image_side must be integers."
            ) from exc
        if not 1 <= batch_size <= MAX_BATCH_SIZE:
            raise RemoteConfigError(
                f"batch_size must be between 1 and {MAX_BATCH_SIZE}."
            )
        if not 0 <= prefetch <= 4:
            raise RemoteConfigError("prefetch must be between 0 and 4.")
        if not 256 <= max_side <= 2048:
            raise RemoteConfigError(
                "max_image_side must be between 256 and 2048."
            )
        self.max_in_flight = max_in_flight
        # Bounds simultaneous HTTP requests issued through this client (and
        # across adapters sharing it). Default 1 preserves sequential behavior.
        self._inflight = threading.BoundedSemaphore(max_in_flight)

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
        files: Optional[Any] = None,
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
                with self._inflight:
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

    def post_image_batch(
        self,
        path: str,
        items: List[Mapping],
        *,
        max_batch_size: int = MAX_BATCH_SIZE,
    ) -> Dict:
        """Upload several prepared JPEGs plus a per-item JSON manifest.

        ``items`` is a list of mappings with ``request_id``, ``encoded`` (an
        :class:`EncodedImage`) and an optional ``fields`` mapping. The worker
        receives repeated ``images`` file fields in the same order as the
        ``items`` JSON manifest. Client-side batch size and request-id rules
        are validated before any byte leaves the machine.
        """
        if not isinstance(items, (list, tuple)) or not items:
            raise RemoteConfigError("post_image_batch requires at least one item.")
        if len(items) > int(max_batch_size):
            raise RemoteConfigError(
                f"Batch contains {len(items)} items; the worker allows at "
                f"most {int(max_batch_size)}."
            )
        manifest: List[Dict] = []
        files: List[Tuple[str, Tuple[str, bytes, str]]] = []
        seen = set()
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise RemoteConfigError(f"Batch item {index} must be a mapping.")
            request_id = item.get("request_id")
            if not isinstance(request_id, str) or not request_id.strip():
                raise RemoteConfigError(
                    f"Batch item {index} requires a non-empty request_id."
                )
            request_id = request_id.strip()
            if request_id in seen:
                raise RemoteConfigError(
                    f"Duplicate batch request_id {request_id!r}."
                )
            seen.add(request_id)
            encoded = item.get("encoded")
            if not isinstance(encoded, EncodedImage):
                raise RemoteConfigError(
                    f"Batch item {request_id!r} requires an EncodedImage."
                )
            fields = item.get("fields") or {}
            if not isinstance(fields, Mapping):
                raise RemoteConfigError(
                    f"Batch item {request_id!r} fields must be a mapping."
                )
            entry = {"request_id": request_id}
            for key, value in fields.items():
                entry[str(key)] = value
            manifest.append(entry)
            files.append((
                "images",
                (encoded.filename, encoded.data, "image/jpeg"),
            ))
        data = {"items": json.dumps(manifest)}
        return self.request_json("POST", path, data=data, files=files)


def _validate_batch_request_ids(
    items, max_batch_size: int = MAX_BATCH_SIZE,
) -> List[Tuple[str, Mapping]]:
    """Validate the client-side item list and return ``(request_id, item)``."""
    if not isinstance(items, (list, tuple)) or not items:
        raise RemoteConfigError("Batch requires at least one item.")
    if len(items) > int(max_batch_size):
        raise RemoteConfigError(
            f"Batch contains {len(items)} items; the worker allows at "
            f"most {int(max_batch_size)}."
        )
    entries: List[Tuple[str, Mapping]] = []
    seen = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise RemoteConfigError(f"Batch item {index} must be a mapping.")
        request_id = item.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise RemoteConfigError(
                f"Batch item {index} requires a non-empty request_id."
            )
        request_id = request_id.strip()
        if request_id in seen:
            raise RemoteConfigError(
                f"Duplicate batch request_id {request_id!r}."
            )
        seen.add(request_id)
        entries.append((request_id, item))
    return entries


def _batch_item_image(item: Mapping, *, max_side: int, quality: int) -> EncodedImage:
    """Return an item's pre-encoded image or prepare it from ``image_path``."""
    encoded = item.get("encoded")
    if encoded is not None:
        if not isinstance(encoded, EncodedImage):
            raise RemoteConfigError("encoded must be an EncodedImage.")
        return encoded
    image_path = item.get("image_path")
    if not image_path:
        raise RemoteConfigError(
            "Batch item requires either encoded or image_path."
        )
    return prepare_image(image_path, max_side=max_side, quality=quality)


def _batch_item_error(request_id: str, code: str, message: str) -> Dict:
    return {
        "status": "error",
        "request_id": request_id,
        "error": {"code": str(code), "message": str(message)},
    }


def _worker_item_error(request_id: str, raw: Mapping) -> Dict:
    error = raw.get("error")
    if not isinstance(error, Mapping):
        return _batch_item_error(
            request_id, "invalid_response",
            "Remote item error is malformed.",
        )
    code = error.get("code")
    message = error.get("message")
    code = code.strip() if isinstance(code, str) and code.strip() else "remote_error"
    message = (
        message.strip() if isinstance(message, str) and message.strip()
        else "Remote item inference failed."
    )
    return _batch_item_error(request_id, code, message)


def _batch_result_map(payload: Mapping, requested_ids: set) -> Dict[str, Mapping]:
    """Validate the batch envelope and return results keyed by request_id."""
    validate_api_version(payload)
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise RemoteResponseError(
            "Remote batch response is missing a results list."
        )
    by_id: Dict[str, Mapping] = {}
    for index, item in enumerate(raw_results):
        if not isinstance(item, Mapping):
            raise RemoteResponseError(
                f"Remote batch result {index} is not an object."
            )
        request_id = item.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise RemoteResponseError(
                f"Remote batch result {index} has an invalid request_id."
            )
        request_id = request_id.strip()
        if request_id not in requested_ids:
            raise RemoteResponseError(
                f"Remote batch returned an unexpected request_id "
                f"{request_id!r}."
            )
        if request_id in by_id:
            raise RemoteResponseError(
                f"Remote batch returned duplicate request_id {request_id!r}."
            )
        by_id[request_id] = item
    return by_id


def _execute_remote_batch(
    client: "RemoteInferenceClient",
    endpoint: str,
    ordered_ids: List[str],
    prepared: List[Dict],
    convert,
    local_results: Optional[Mapping[str, Dict]] = None,
) -> Tuple[Dict[str, Dict], Dict[str, Dict], Dict]:
    """Upload a prepared batch and convert each ok item independently.

    Batch-level problems (auth, connection, malformed envelope, unexpected or
    duplicate request ids) raise. Item-level problems (worker item error,
    missing result, malformed item geometry/image_size) become per-item error
    results so the rest of the batch is still usable.

    ``convert(raw_item, prepared_entry)`` must return the payload-specific
    fields for an ``ok`` item and may raise :class:`RemoteResponseError` when
    the item's geometry is malformed.
    """
    results: Dict[str, Dict] = dict(local_results or {})
    timings: Dict[str, Dict] = {}
    aggregate = {
        "images": len(ordered_ids),
        "sent": len(prepared),
        "ok": 0,
        "failed": 0,
        "encode_ms": 0.0,
        "http_ms": 0.0,
        "batch_http_ms": 0.0,
        "server_inference_ms": 0.0,
        "transfer_ms": 0.0,
        "rescale_ms": 0.0,
        "total_ms": 0.0,
        "batch_inference_ms": 0.0,
    }
    for result in (local_results or {}).values():
        timing = result.get("timing")
        if result.get("status") == "ok":
            aggregate["ok"] += 1
        else:
            aggregate["failed"] += 1
        if isinstance(timing, Mapping):
            timings[str(result.get("request_id"))] = timing
            for field in ("encode_ms", "rescale_ms"):
                aggregate[field] += float(timing.get(field) or 0.0)

    if prepared:
        sent_at = time.perf_counter()
        payload = client.post_image_batch(endpoint, [
            {
                "request_id": entry["request_id"],
                "encoded": entry["encoded"],
                "fields": entry["fields"],
            }
            for entry in prepared
        ])
        http_at = time.perf_counter()
        http_ms = (http_at - sent_at) * 1000.0
        by_id = _batch_result_map(
            payload, {entry["request_id"] for entry in prepared},
        )
        aggregate["http_ms"] = _round_ms(http_ms)
        aggregate["batch_http_ms"] = _round_ms(http_ms)
        raw_batch_ms = payload.get("batch_inference_ms")
        if isinstance(raw_batch_ms, (int, float)) and not isinstance(
            raw_batch_ms, bool
        ) and math.isfinite(float(raw_batch_ms)) and float(raw_batch_ms) >= 0:
            aggregate["batch_inference_ms"] = _round_ms(raw_batch_ms)
        per_item_http_ms = http_ms / float(len(prepared))
        for entry in prepared:
            request_id = entry["request_id"]
            raw = by_id.get(request_id)
            if raw is None:
                results[request_id] = _batch_item_error(
                    request_id, "missing_result",
                    "Remote worker omitted this batch item.",
                )
                aggregate["failed"] += 1
                continue
            status = raw.get("status")
            if status == "error":
                results[request_id] = _worker_item_error(request_id, raw)
                aggregate["failed"] += 1
                continue
            if status != "ok":
                results[request_id] = _batch_item_error(
                    request_id, "invalid_response",
                    f"Unexpected remote item status {status!r}.",
                )
                aggregate["failed"] += 1
                continue
            item_started = time.perf_counter()
            try:
                if "api_version" in raw and str(
                    raw.get("api_version")
                ).strip() != SUPPORTED_API_VERSION:
                    raise RemoteResponseError(
                        f"Remote item API version {raw.get('api_version')!r} "
                        "is not supported."
                    )
                image_size = validate_image_size(raw, entry["encoded"])
                converted = convert(raw, entry)
                if not isinstance(converted, Mapping):
                    raise RemoteResponseError(
                        "Remote item converter returned a non-object result."
                    )
            except RemoteResponseError as exc:
                results[request_id] = _batch_item_error(
                    request_id, "invalid_response", str(exc),
                )
                aggregate["failed"] += 1
                continue
            rescale_ms = (time.perf_counter() - item_started) * 1000.0
            timing = _build_timing(
                encode_ms=float(entry["encoded"].encode_ms or 0.0),
                http_ms=per_item_http_ms,
                payload=raw,
                rescale_ms=rescale_ms,
                total_ms=(
                    float(entry["encoded"].encode_ms or 0.0)
                    + per_item_http_ms + rescale_ms
                ),
            )
            results[request_id] = {
                "status": "ok",
                "request_id": request_id,
                **dict(converted),
                "image_size": list(image_size),
                "inference_ms": _server_inference_ms(raw),
                "timing": timing,
            }
            timings[request_id] = timing
            aggregate["ok"] += 1
            for field in ("encode_ms", "server_inference_ms", "rescale_ms"):
                aggregate[field] += float(timing.get(field) or 0.0)

    aggregate["encode_ms"] = _round_ms(aggregate["encode_ms"])
    aggregate["server_inference_ms"] = _round_ms(
        aggregate["server_inference_ms"]
    )
    aggregate["rescale_ms"] = _round_ms(aggregate["rescale_ms"])
    aggregate["transfer_ms"] = _round_ms(max(
        0.0, aggregate["batch_http_ms"] - aggregate["server_inference_ms"],
    ))
    aggregate["total_ms"] = _round_ms(
        aggregate["batch_http_ms"] + aggregate["encode_ms"]
        + aggregate["rescale_ms"]
    )
    ordered_results = {
        request_id: results[request_id]
        for request_id in ordered_ids
        if request_id in results
    }
    ordered_timings = {
        request_id: timings[request_id]
        for request_id in ordered_ids
        if request_id in timings
    }
    return ordered_results, ordered_timings, aggregate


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
        max_image_side: Optional[int] = None,
        jpeg_quality: Optional[int] = None,
    ):
        self.config = config
        if model_id:
            self.model_id = model_id
        self.device_preference = "remote"
        self.device = "remote"
        self._transport = transport
        self._max_image_side = int(
            max_image_side if max_image_side is not None
            else config.max_image_side
        )
        self._jpeg_quality = int(
            jpeg_quality if jpeg_quality is not None else config.jpeg_quality
        )
        # Timing for the most recent detect() call; None before any call,
        # on failure, or after an early return that skipped the network.
        self.last_timing: Optional[Dict[str, float]] = None
        # Timing for the most recent detect_batch() call (aggregate + per item).
        self.last_batch_timing: Optional[Dict[str, float]] = None
        self.last_timings: Dict[str, Dict[str, float]] = {}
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
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}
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
        *,
        encoded: Optional[EncodedImage] = None,
    ) -> List[Dict]:
        """Upload one JPEG and return detections in original coordinates.

        ``encoded`` lets a caller supply an ``ImagePrefetcher`` result so the
        local encode overlaps the previous remote request.
        """
        self.last_timing = None
        started = time.perf_counter()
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
        if encoded is not None:
            if not isinstance(encoded, EncodedImage):
                raise RemoteConfigError("encoded must be an EncodedImage.")
            image = encoded
            encode_ms = float(encoded.encode_ms or 0.0)
            encoded_at = time.perf_counter()
        else:
            image = prepare_image(
                image_path,
                max_side=self._max_image_side,
                quality=self._jpeg_quality,
            )
            encode_ms = (time.perf_counter() - started) * 1000.0
            encoded_at = time.perf_counter()
        payload = self._require_client().post_image(
            self.endpoint,
            image,
            {
                "prompts": ordered,
                "threshold": threshold_value,
                "use_amp": bool(self.config.use_amp),
            },
        )
        http_at = time.perf_counter()
        http_ms = (http_at - encoded_at) * 1000.0
        validate_api_version(payload)
        validate_image_size(payload, image)
        detections = self._parse_detections(payload, image, ordered)
        parsed_at = time.perf_counter()
        rescale_ms = (parsed_at - http_at) * 1000.0
        self.last_timing = _build_timing(
            encode_ms=encode_ms,
            http_ms=http_ms,
            payload=payload,
            rescale_ms=rescale_ms,
            total_ms=encode_ms + http_ms + rescale_ms,
        )
        if progress_callback:
            progress_callback(100, f"Found {len(detections)} objects")
        return detections

    def detect_batch(
        self,
        items: List[Mapping],
        prompts: List[str],
        threshold: float = 0.3,
        progress_callback=None,
    ) -> Dict[str, Dict]:
        """Detect prompts in up to MAX_BATCH_SIZE images in one request.

        Each item needs ``request_id`` and either ``encoded`` (an
        ``EncodedImage``) or ``image_path``. Returns a dict keyed by
        ``request_id``: ok items carry ``detections``/``image_size``/
        ``inference_ms``/``timing``; failed items carry a structured
        ``error``. Authentication/configuration/batch-transport failures
        raise; local image and item-level failures are isolated per item.
        """
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}
        entries = _validate_batch_request_ids(items)
        folded = {
            p.strip().lower(): p.strip()
            for p in (prompts or []) if p and p.strip()
        }
        ordered_prompts = list(folded.values())
        if not ordered_prompts:
            if progress_callback:
                progress_callback(100, "No prompts supplied")
            self.last_batch_timing = {
                "images": len(entries), "sent": 0, "ok": 0, "failed": 0,
                "encode_ms": 0.0, "http_ms": 0.0, "batch_http_ms": 0.0,
                "server_inference_ms": 0.0, "transfer_ms": 0.0,
                "rescale_ms": 0.0, "total_ms": 0.0,
                "batch_inference_ms": 0.0,
            }
            return {}
        threshold_value = _validate_fraction(threshold, "threshold")
        if progress_callback:
            progress_callback(10, "Running Grounding DINO batch (remote)…")

        ordered_ids: List[str] = []
        prepared: List[Dict] = []
        local_results: Dict[str, Dict] = {}
        for request_id, item in entries:
            ordered_ids.append(request_id)
            try:
                image = _batch_item_image(
                    item, max_side=self._max_image_side,
                    quality=self._jpeg_quality,
                )
            except RemoteConfigError:
                raise
            except RemoteImageError as exc:
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_image", str(exc),
                )
                continue
            prepared.append({
                "request_id": request_id,
                "encoded": image,
                "encode_ms": float(image.encode_ms or 0.0),
                "fields": {
                    "prompts": ordered_prompts,
                    "threshold": threshold_value,
                    "use_amp": bool(self.config.use_amp),
                },
                "meta": {"prompts": ordered_prompts},
            })

        def convert(raw, entry):
            meta = entry["meta"]
            detections = self._parse_detections(
                raw, entry["encoded"], meta["prompts"],
            )
            return {"detections": detections}

        results, timings, aggregate = _execute_remote_batch(
            self._require_client(), self.endpoint + "-batch",
            ordered_ids, prepared, convert, local_results,
        )
        self.last_batch_timing = aggregate
        self.last_timings = timings
        if progress_callback:
            found = sum(
                len(r.get("detections") or [])
                for r in results.values() if r.get("status") == "ok"
            )
            progress_callback(100, f"Found {found} objects")
        return results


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
        max_image_side: Optional[int] = None,
        jpeg_quality: Optional[int] = None,
    ):
        self.config = config
        self.device_preference = "remote"
        self.device = "remote"
        self.last_skipped: List[int] = []
        self.last_skipped_labels: List[str] = []
        self.last_timing: Optional[Dict[str, float]] = None
        self.last_batch_timing: Optional[Dict[str, float]] = None
        self.last_timings: Dict[str, Dict[str, float]] = {}
        self._transport = transport
        self._max_image_side = int(
            max_image_side if max_image_side is not None
            else config.max_image_side
        )
        self._jpeg_quality = int(
            jpeg_quality if jpeg_quality is not None else config.jpeg_quality
        )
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
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}

    @staticmethod
    def _valid_boxes(image: EncodedImage, boxes, labels):
        valid_boxes: List[Tuple[int, List[float], str]] = []
        skipped_original: set = set()
        skipped_labels: List[str] = []
        for index, box in enumerate(boxes or []):
            label = labels[index] if index < len(labels or []) else ""
            if not isinstance(label, str):
                label = str(label or "")
            sent = box_to_sent(image, box)
            if sent is None:
                skipped_original.add(index)
                skipped_labels.append(label or f"box {index}")
                continue
            valid_boxes.append((index, sent, label))
        return valid_boxes, skipped_original, skipped_labels

    def _parse_segment_payload(
        self, payload, image, valid_boxes, skipped_original, skipped_labels,
        mode,
    ) -> List[Tuple[int, str, List[List[float]]]]:
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise RemoteResponseError(
                "Remote MobileSAM response is missing a results list."
            )

        skipped_labels.extend(self._parse_skipped(
            payload.get("skipped"), valid_boxes, skipped_original,
        ))

        valid_by_original = {
            original_index: (original_index, sent_box, label)
            for original_index, sent_box, label in valid_boxes
        }
        seen_original: set = set()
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
            # The worker reports indices in the caller's original prompt
            # coordinate space, not compacted after client-side skipping.
            if index not in valid_by_original:
                raise RemoteResponseError(
                    f"Remote MobileSAM result index {index} is out of range."
                )
            if index in seen_original:
                raise RemoteResponseError(
                    f"Remote MobileSAM returned duplicate result index {index}."
                )
            seen_original.add(index)

            original_index, _box, prompt_label = valid_by_original[index]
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

            points = points_to_original(image, item.get("points"))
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
        for original_index, _box, label in valid_boxes:
            if (original_index not in seen_original
                    and original_index not in skipped_original):
                skipped_original.add(original_index)
                skipped_labels.append(label or f"box {original_index}")

        parsed.sort(key=lambda row: row[0])
        return parsed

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
            valid_by_original = {
                original_index: (original_index, _box, label)
                for original_index, _box, label in valid_boxes
            }
            if index in skipped_original:
                # Already skipped locally before upload; avoid duplicating
                # its label in last_skipped_labels.
                continue
            if index not in valid_by_original:
                raise RemoteResponseError(
                    f"Remote MobileSAM skipped index {index} is out of range."
                )
            original_index, _box, label = valid_by_original[index]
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
        encoded: Optional[EncodedImage] = None,
    ) -> List[Tuple[int, str, List[List[float]]]]:
        self.last_skipped = []
        self.last_skipped_labels = []
        self.last_timing = None
        if not boxes:
            return []
        started = time.perf_counter()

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
        if encoded is not None:
            if not isinstance(encoded, EncodedImage):
                raise RemoteConfigError("encoded must be an EncodedImage.")
            image = encoded
            encode_ms = float(encoded.encode_ms or 0.0)
            encoded_at = time.perf_counter()
        else:
            image = prepare_image(
                image_path,
                max_side=self._max_image_side,
                quality=self._jpeg_quality,
            )
            encode_ms = (time.perf_counter() - started) * 1000.0
            encoded_at = time.perf_counter()

        valid_boxes, skipped_original, skipped_labels = self._valid_boxes(
            image, boxes, labels,
        )

        if not valid_boxes:
            self.last_skipped = sorted(skipped_original)
            self.last_skipped_labels = skipped_labels
            if progress_callback:
                progress_callback(100, "No usable boxes")
            return []

        payload = self._require_client().post_image(
            self.endpoint,
            image,
            {
                "boxes": [box for _i, box, _l in valid_boxes],
                "labels": [label for _i, _b, label in valid_boxes],
                "min_score": min_score_value,
                "mode": mode,
            },
        )
        http_at = time.perf_counter()
        http_ms = (http_at - encoded_at) * 1000.0
        validate_api_version(payload)
        validate_image_size(payload, image)
        parsed = self._parse_segment_payload(
            payload, image, valid_boxes, skipped_original, skipped_labels,
            mode,
        )
        self.last_skipped = sorted(skipped_original)
        self.last_skipped_labels = skipped_labels
        parsed_at = time.perf_counter()
        rescale_ms = (parsed_at - http_at) * 1000.0
        self.last_timing = _build_timing(
            encode_ms=encode_ms,
            http_ms=http_ms,
            payload=payload,
            rescale_ms=rescale_ms,
            total_ms=encode_ms + http_ms + rescale_ms,
        )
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
        *,
        encoded: Optional[EncodedImage] = None,
    ) -> List[Tuple[int, str, List[List[float]]]]:
        return self._segment(
            image_path, boxes, labels, progress_callback, min_score, "polygon",
            encoded=encoded,
        )

    def segment_oriented(
        self,
        image_path: str,
        boxes: List[List[float]],
        labels: List[str],
        progress_callback=None,
        min_score: float = 0.0,
        *,
        encoded: Optional[EncodedImage] = None,
    ) -> List[Tuple[int, str, List[List[float]]]]:
        return self._segment(
            image_path, boxes, labels, progress_callback, min_score, "oriented",
            encoded=encoded,
        )

    def segment_polygons(
        self,
        image_path: str,
        boxes: List[List[float]],
        progress_callback=None,
        min_score: float = 0.0,
        *,
        encoded: Optional[EncodedImage] = None,
    ) -> List[List[List[float]]]:
        entries = self._segment(
            image_path, boxes, [""] * len(boxes or []),
            progress_callback, min_score, "polygon",
            encoded=encoded,
        )
        return [points for _index, _label, points in entries]

    def _segment_batch(
        self,
        items: List[Mapping],
        mode: str,
        min_score: float = 0.0,
        progress_callback=None,
    ) -> Dict[str, Dict]:
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}
        entries = _validate_batch_request_ids(items)
        try:
            base_score = float(min_score)
        except (TypeError, ValueError) as exc:
            raise RemoteConfigError("min_score must be a number.") from exc
        if not math.isfinite(base_score):
            raise RemoteConfigError("min_score must be finite.")
        base_score = max(0.0, base_score)
        if progress_callback:
            progress_callback(10, "Running MobileSAM batch (remote)…")

        ordered_ids: List[str] = []
        prepared: List[Dict] = []
        local_results: Dict[str, Dict] = {}
        for request_id, item in entries:
            ordered_ids.append(request_id)
            try:
                image = _batch_item_image(
                    item, max_side=self._max_image_side,
                    quality=self._jpeg_quality,
                )
            except RemoteConfigError:
                raise
            except RemoteImageError as exc:
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_image", str(exc),
                )
                continue
            boxes = item.get("boxes", [])
            labels = item.get("labels", [])
            if not isinstance(boxes, (list, tuple)):
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_field", "boxes must be a list.",
                )
                continue
            if labels is None:
                labels = []
            if not isinstance(labels, (list, tuple)):
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_field", "labels must be a list.",
                )
                continue
            item_score = item.get("min_score", base_score)
            try:
                item_score_value = float(item_score)
            except (TypeError, ValueError):
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_field", "min_score must be a number.",
                )
                continue
            if not math.isfinite(item_score_value):
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_field", "min_score must be finite.",
                )
                continue
            item_score_value = max(0.0, item_score_value)
            valid_boxes, skipped_original, skipped_labels = self._valid_boxes(
                image, boxes, labels,
            )
            if not valid_boxes:
                encode_ms = float(image.encode_ms or 0.0)
                timing = _build_timing(
                    encode_ms=encode_ms, http_ms=0.0,
                    payload={"inference_ms": 0.0}, rescale_ms=0.0,
                    total_ms=encode_ms,
                )
                local_results[request_id] = {
                    "status": "ok",
                    "request_id": request_id,
                    "entries": [],
                    "skipped": sorted(skipped_original),
                    "skipped_labels": list(skipped_labels),
                    "image_size": [image.sent_w, image.sent_h],
                    "inference_ms": 0.0,
                    "timing": timing,
                }
                continue
            prepared.append({
                "request_id": request_id,
                "encoded": image,
                "encode_ms": float(image.encode_ms or 0.0),
                "fields": {
                    "boxes": [box for _i, box, _l in valid_boxes],
                    "labels": [label for _i, _b, label in valid_boxes],
                    "min_score": item_score_value,
                    "mode": mode,
                },
                "meta": {
                    "valid_boxes": valid_boxes,
                    "skipped_original": skipped_original,
                    "skipped_labels": skipped_labels,
                },
            })

        def convert(raw, entry):
            meta = entry["meta"]
            parsed = self._parse_segment_payload(
                raw, entry["encoded"], meta["valid_boxes"],
                meta["skipped_original"], meta["skipped_labels"], mode,
            )
            return {
                "entries": parsed,
                "skipped": sorted(meta["skipped_original"]),
                "skipped_labels": list(meta["skipped_labels"]),
            }

        results, timings, aggregate = _execute_remote_batch(
            self._require_client(), self.endpoint + "-batch",
            ordered_ids, prepared, convert, local_results,
        )
        self.last_batch_timing = aggregate
        self.last_timings = timings
        if progress_callback:
            masks = sum(
                len(r.get("entries") or [])
                for r in results.values() if r.get("status") == "ok"
            )
            progress_callback(100, f"Generated {masks} mask(s)")
        return results

    def segment_labeled_batch(
        self,
        items: List[Mapping],
        min_score: float = 0.0,
        progress_callback=None,
    ) -> Dict[str, Dict]:
        """Segment boxes in up to MAX_BATCH_SIZE images in one request.

        Each item needs ``request_id``, ``boxes`` and optionally ``labels``,
        ``min_score``, and either ``encoded`` or ``image_path``. Returns one
        result per request_id with ``entries``/``skipped``/``skipped_labels``/
        ``timing`` or a structured ``error``.
        """
        return self._segment_batch(
            items, "polygon", min_score=min_score,
            progress_callback=progress_callback,
        )

    def segment_oriented_batch(
        self,
        items: List[Mapping],
        min_score: float = 0.0,
        progress_callback=None,
    ) -> Dict[str, Dict]:
        """Batched oriented-box variant of :meth:`segment_labeled_batch`."""
        return self._segment_batch(
            items, "oriented", min_score=min_score,
            progress_callback=progress_callback,
        )

    def segment_polygons_batch(
        self,
        items: List[Mapping],
        min_score: float = 0.0,
        progress_callback=None,
    ) -> Dict[str, Dict]:
        """Batched polygon variant; ok results expose ``polygons``."""
        results = self._segment_batch(
            items, "polygon", min_score=min_score,
            progress_callback=progress_callback,
        )
        for result in results.values():
            if result.get("status") == "ok":
                result["polygons"] = [
                    points for _index, _label, points in result["entries"]
                ]
        return results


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
        max_image_side: Optional[int] = None,
        jpeg_quality: Optional[int] = None,
    ):
        self.config = config
        self.device_preference = "remote"
        self.device = "remote"
        self.last_timing: Optional[Dict[str, float]] = None
        self.last_batch_timing: Optional[Dict[str, float]] = None
        self.last_timings: Dict[str, Dict[str, float]] = {}
        self._transport = transport
        self._max_image_side = int(
            max_image_side if max_image_side is not None
            else config.max_image_side
        )
        self._jpeg_quality = int(
            jpeg_quality if jpeg_quality is not None else config.jpeg_quality
        )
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
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}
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
        *,
        encoded: Optional[EncodedImage] = None,
    ) -> Dict:
        """Run the combined remote pipeline and return controller-shaped data."""
        self.last_timing = None
        started = time.perf_counter()
        ordered = [str(p).strip() for p in (prompts or []) if str(p).strip()]
        if not ordered:
            if progress_callback:
                progress_callback(100, "No prompts supplied")
            return {"shapes": [], "fallback_count": 0, "dropped_count": 0}

        threshold_value = _validate_fraction(threshold, "threshold")
        mask_score_value = _validate_fraction(min_mask_score, "min_mask_score")

        if progress_callback:
            progress_callback(10, "Running Prompt OBB (remote)…")
        if encoded is not None:
            if not isinstance(encoded, EncodedImage):
                raise RemoteConfigError("encoded must be an EncodedImage.")
            image = encoded
            encode_ms = float(encoded.encode_ms or 0.0)
            encoded_at = time.perf_counter()
        else:
            image = prepare_image(
                image_path,
                max_side=self._max_image_side,
                quality=self._jpeg_quality,
            )
            encode_ms = (time.perf_counter() - started) * 1000.0
            encoded_at = time.perf_counter()
        payload = self._require_client().post_image(
            self.endpoint,
            image,
            {
                "prompts": ordered,
                "threshold": threshold_value,
                "min_mask_score": mask_score_value,
                "fallback_box": bool(fallback_box),
                "use_amp": bool(self.config.use_amp),
            },
        )
        http_at = time.perf_counter()
        http_ms = (http_at - encoded_at) * 1000.0
        validate_api_version(payload)
        validate_image_size(payload, image)
        shapes = self._parse_shapes(payload, image)
        fallback_count = self._count(payload, "fallback_count")
        dropped_count = self._count(payload, "dropped_count")
        parsed_at = time.perf_counter()
        rescale_ms = (parsed_at - http_at) * 1000.0
        self.last_timing = _build_timing(
            encode_ms=encode_ms,
            http_ms=http_ms,
            payload=payload,
            rescale_ms=rescale_ms,
            total_ms=encode_ms + http_ms + rescale_ms,
        )
        if progress_callback:
            progress_callback(100, f"Found {len(shapes)} shape(s)")
        return {
            "shapes": shapes,
            "fallback_count": fallback_count,
            "dropped_count": dropped_count,
        }

    def run_batch(
        self,
        items: List[Mapping],
        prompts: List[str],
        threshold: float = 0.3,
        min_mask_score: float = 0.0,
        fallback_box: bool = True,
        progress_callback=None,
    ) -> Dict[str, Dict]:
        """Run the combined pipeline for up to MAX_BATCH_SIZE images.

        Each item needs ``request_id`` and either ``encoded`` or
        ``image_path``. Prompts/threshold/mask score/fallback are shared.
        Returns per-request_id results with ``shapes``/``fallback_count``/
        ``dropped_count``/``timing`` or a structured ``error``.
        """
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}
        entries = _validate_batch_request_ids(items)
        ordered_prompts = [str(p).strip() for p in (prompts or []) if str(p).strip()]
        if not ordered_prompts:
            if progress_callback:
                progress_callback(100, "No prompts supplied")
            self.last_batch_timing = {
                "images": len(entries), "sent": 0, "ok": 0, "failed": 0,
                "encode_ms": 0.0, "http_ms": 0.0, "batch_http_ms": 0.0,
                "server_inference_ms": 0.0, "transfer_ms": 0.0,
                "rescale_ms": 0.0, "total_ms": 0.0,
                "batch_inference_ms": 0.0,
            }
            return {}
        threshold_value = _validate_fraction(threshold, "threshold")
        mask_score_value = _validate_fraction(
            min_mask_score, "min_mask_score",
        )
        if progress_callback:
            progress_callback(10, "Running Prompt OBB batch (remote)…")

        ordered_ids: List[str] = []
        prepared: List[Dict] = []
        local_results: Dict[str, Dict] = {}
        for request_id, item in entries:
            ordered_ids.append(request_id)
            try:
                image = _batch_item_image(
                    item, max_side=self._max_image_side,
                    quality=self._jpeg_quality,
                )
            except RemoteConfigError:
                raise
            except RemoteImageError as exc:
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_image", str(exc),
                )
                continue
            prepared.append({
                "request_id": request_id,
                "encoded": image,
                "encode_ms": float(image.encode_ms or 0.0),
                "fields": {
                    "prompts": ordered_prompts,
                    "threshold": threshold_value,
                    "use_amp": bool(self.config.use_amp),
                    "min_mask_score": mask_score_value,
                    "fallback_box": bool(fallback_box),
                },
            })

        def convert(raw, entry):
            shapes = self._parse_shapes(raw, entry["encoded"])
            return {
                "shapes": shapes,
                "fallback_count": self._count(raw, "fallback_count"),
                "dropped_count": self._count(raw, "dropped_count"),
            }

        results, timings, aggregate = _execute_remote_batch(
            self._require_client(), self.endpoint + "-batch",
            ordered_ids, prepared, convert, local_results,
        )
        self.last_batch_timing = aggregate
        self.last_timings = timings
        if progress_callback:
            found = sum(
                len(r.get("shapes") or [])
                for r in results.values() if r.get("status") == "ok"
            )
            progress_callback(100, f"Found {found} shape(s)")
        return results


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
        max_image_side: Optional[int] = None,
        jpeg_quality: Optional[int] = None,
    ):
        self.config = config
        self.model_path = str(model_path or "")
        self.device_preference = "remote"
        self.device = "remote"
        self._transport = transport
        self._max_image_side = int(
            max_image_side if max_image_side is not None
            else config.max_image_side
        )
        self._jpeg_quality = int(
            jpeg_quality if jpeg_quality is not None else config.jpeg_quality
        )
        self._prompts: List[str] = []
        self.last_timing: Optional[Dict[str, float]] = None
        self.last_batch_timing: Optional[Dict[str, float]] = None
        self.last_timings: Dict[str, Dict[str, float]] = {}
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
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}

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
        *,
        encoded: Optional[EncodedImage] = None,
    ) -> List[Dict]:
        """Upload one JPEG and return LabelMe shape dicts in original space."""
        self.last_timing = None
        started = time.perf_counter()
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
        if encoded is not None:
            if not isinstance(encoded, EncodedImage):
                raise RemoteConfigError("encoded must be an EncodedImage.")
            image = encoded
            encode_ms = float(encoded.encode_ms or 0.0)
            encoded_at = time.perf_counter()
        else:
            image = prepare_image(
                image_path,
                max_side=self._max_image_side,
                quality=self._jpeg_quality,
            )
            encode_ms = (time.perf_counter() - started) * 1000.0
            encoded_at = time.perf_counter()
        payload = self._require_client().post_image(
            self.endpoint,
            image,
            {
                "model_name": self.model_name,
                "prompts": list(self._prompts),
                "use_amp": bool(self.config.use_amp),
                "conf": conf_value,
                "iou": iou_value,
                "output": output,
            },
        )
        http_at = time.perf_counter()
        http_ms = (http_at - encoded_at) * 1000.0
        validate_api_version(payload)
        validate_image_size(payload, image)
        shapes = self._parse_shapes(payload, image, output)
        parsed_at = time.perf_counter()
        rescale_ms = (parsed_at - http_at) * 1000.0
        self.last_timing = _build_timing(
            encode_ms=encode_ms,
            http_ms=http_ms,
            payload=payload,
            rescale_ms=rescale_ms,
            total_ms=encode_ms + http_ms + rescale_ms,
        )
        if progress_callback:
            progress_callback(100, f"Found {len(shapes)} shape(s)")
        return shapes

    def predict_batch(
        self,
        items: List[Mapping],
        labels=None,
        conf: float = 0.25,
        iou: float = 0.45,
        output: str = "polygon",
        progress_callback=None,
    ) -> Dict[str, Dict]:
        """Predict YOLO-E text prompts for up to MAX_BATCH_SIZE images.

        Each item needs ``request_id`` and either ``encoded`` or
        ``image_path``. Prompts (via ``prepare`` or ``labels``), conf, iou and
        output are shared. Returns per-request_id results with
        ``shapes``/``timing`` or a structured ``error``.
        """
        self.last_timing = None
        self.last_batch_timing = None
        self.last_timings = {}
        if labels is not None:
            self.prepare(labels, progress_callback)
        if not self._prompts:
            raise RemoteConfigError(
                "Call prepare() with text prompts before remote "
                "predict_batch()."
            )
        if output not in self.SUPPORTED_OUTPUTS:
            raise RemoteConfigError(
                f"Unsupported YOLO-E output {output!r}; expected "
                "polygon or rectangle."
            )
        conf_value = self._score_value(conf, "conf")
        iou_value = self._score_value(iou, "iou")
        entries = _validate_batch_request_ids(items)
        if progress_callback:
            progress_callback(10, "Running YOLO-E batch (remote)…")

        ordered_ids: List[str] = []
        prepared: List[Dict] = []
        local_results: Dict[str, Dict] = {}
        for request_id, item in entries:
            ordered_ids.append(request_id)
            try:
                image = _batch_item_image(
                    item, max_side=self._max_image_side,
                    quality=self._jpeg_quality,
                )
            except RemoteConfigError:
                raise
            except RemoteImageError as exc:
                local_results[request_id] = _batch_item_error(
                    request_id, "invalid_image", str(exc),
                )
                continue
            prepared.append({
                "request_id": request_id,
                "encoded": image,
                "encode_ms": float(image.encode_ms or 0.0),
                "fields": {
                    "model_name": self.model_name,
                    "prompts": list(self._prompts),
                    "use_amp": bool(self.config.use_amp),
                    "conf": conf_value,
                    "iou": iou_value,
                    "output": output,
                },
            })

        def convert(raw, entry):
            return {"shapes": self._parse_shapes(raw, entry["encoded"], output)}

        results, timings, aggregate = _execute_remote_batch(
            self._require_client(), self.endpoint + "-batch",
            ordered_ids, prepared, convert, local_results,
        )
        self.last_batch_timing = aggregate
        self.last_timings = timings
        if progress_callback:
            found = sum(
                len(r.get("shapes") or [])
                for r in results.values() if r.get("status") == "ok"
            )
            progress_callback(100, f"Found {found} shape(s)")
        return results
