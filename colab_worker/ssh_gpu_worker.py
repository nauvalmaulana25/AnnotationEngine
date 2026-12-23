"""Standalone SSH-accessible GPU worker launcher for AnnotationEngine.

Run this script on a Linux GPU server and paste the printed URL and bearer
token into the desktop app's Remote GPU panel. It reuses the regular
``worker_server`` app, so every model endpoint and response format is identical
to the Colab/Kaggle worker.

    python colab_worker/ssh_gpu_worker.py

By default the worker listens on ``127.0.0.1`` only. Use an SSH local port
forward from the desktop to reach it securely.

Environment overrides:
    WORKER_TOKEN          use this token instead of the persisted token file
    WORKER_TOKEN_FILE     path of the persisted token file
    WORKER_MODELS_DIR     model cache directory
    WORKER_PORT           local Uvicorn port (default 8000)
    WORKER_DEVICE         torch device string (default cuda:0)
    WORKER_GPU_CONCURRENCY  GPU inference concurrency (default 1, max 4)
    WORKER_BIND           listen address: 127.0.0.1 (default) or 0.0.0.0
    WORKER_SSH_TARGET     SSH host/user@host printed in the tunnel command
    WORKER_SSH_LOCAL_PORT local forwarded port printed in the tunnel command
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import secrets
import shlex
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_PORT = 8000
DEFAULT_DEVICE = "cuda:0"
DEFAULT_BIND = "127.0.0.1"
DIRECT_BIND = "0.0.0.0"
DEFAULT_GPU_CONCURRENCY = 1
DEFAULT_SSH_LOCAL_PORT = 18000
DEFAULT_TOKEN_PATH = (
    Path.home() / ".config" / "annotation_engine" / "worker_token"
)
DEFAULT_MODELS_DIR = (
    Path.home() / ".cache" / "annotation_engine" / "models"
)


# --------------------------------------------------------------------------
# Token persistence
# --------------------------------------------------------------------------
def load_or_create_token(path: os.PathLike | str) -> Tuple[str, bool]:
    """Return ``(token, created)`` from a private server-side token file.

    A missing or empty file gets a fresh URL-safe bearer token written with
    mode ``0600``. Existing non-empty files are reused and their permissions
    are tightened to ``0600`` when possible, so restarts keep the same token.
    """
    token_path = Path(path).expanduser()
    if token_path.exists():
        try:
            raw = token_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(
                f"Could not read token file {token_path}: {exc}"
            ) from exc
        token = raw.strip()
        if token:
            if "\n" in token or "\r" in token:
                raise RuntimeError(
                    f"Token file {token_path} must contain a single token line."
                )
            try:
                token_path.chmod(0o600)
            except OSError:
                pass
            return token, False

    token = secrets.token_urlsafe(32)
    try:
        token_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Create directly with 0600 so the secret is never briefly world-readable.
        fd = os.open(
            str(token_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token + "\n")
        try:
            token_path.chmod(0o600)
        except OSError:
            pass
    except OSError as exc:
        raise RuntimeError(
            f"Could not write token file {token_path}: {exc}"
        ) from exc
    return token, True


def resolve_token(
    token_file: os.PathLike | str,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[str, bool, str]:
    """Resolve the bearer token from ``WORKER_TOKEN`` or the token file.

    Returns ``(token, created, source)``. An explicit ``WORKER_TOKEN`` wins
    and is never written to disk by this launcher.
    """
    source = os.environ if env is None else env
    env_token = str(source.get("WORKER_TOKEN") or "").strip()
    if env_token:
        if "\n" in env_token or "\r" in env_token:
            raise RuntimeError("WORKER_TOKEN must be a single line.")
        return env_token, False, "WORKER_TOKEN"
    token, created = load_or_create_token(token_file)
    return token, created, str(Path(token_file).expanduser())


# --------------------------------------------------------------------------
# CUDA detection
# --------------------------------------------------------------------------
def _cuda_index(device: str) -> int:
    text = str(device or "").strip()
    if not text.startswith("cuda"):
        return 0
    if ":" not in text:
        return 0
    try:
        return max(0, int(text.split(":", 1)[1]))
    except ValueError:
        return 0


def validate_port(port: int, label: str = "port") -> int:
    """Return ``port`` as an int when it is in the valid TCP range."""
    try:
        value = int(port)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer, got {port!r}") from exc
    if not 1 <= value <= 65535:
        raise ValueError(f"{label} out of range: {value}")
    return value


def normalize_bind_address(bind: str = DEFAULT_BIND) -> str:
    """Allow secure loopback or the explicit opt-in all-interfaces bind."""
    value = str(bind or DEFAULT_BIND).strip()
    if value == "localhost":
        value = DEFAULT_BIND
    if value not in (DEFAULT_BIND, DIRECT_BIND):
        raise ValueError(
            "Bind address must be 127.0.0.1 (SSH tunnel) or "
            f"{DIRECT_BIND} (explicit direct mode), got {bind!r}."
        )
    return value


def validate_device(device: str, gpu_info: Optional[Mapping[str, Any]]) -> None:
    """Validate the requested torch device against the detected CUDA state."""
    text = str(device or DEFAULT_DEVICE).strip()
    if text == "cpu":
        return
    if not (text == "cuda" or text.startswith("cuda:")):
        raise ValueError(
            f"Unsupported device {text!r}; use cuda:0 (or cuda:N) or cpu."
        )
    index = 0
    if ":" in text:
        raw_index = text.split(":", 1)[1]
        try:
            index = int(raw_index)
        except ValueError as exc:
            raise ValueError(
                f"Invalid CUDA device {text!r}; expected cuda:N."
            ) from exc
        if index < 0:
            raise ValueError(
                f"Invalid CUDA device {text!r}; index must be >= 0."
            )
    info = gpu_info or {}
    if not info.get("available"):
        raise RuntimeError(
            f"CUDA device {text} was requested, but CUDA is not available. "
            "Install a CUDA-enabled PyTorch build or pass --device cpu."
        )
    count = int(info.get("count") or 0)
    if index >= count:
        raise ValueError(
            f"CUDA device {text} was requested, but only {count} GPU(s) "
            "were detected."
        )


def detect_gpu(
    device: str = DEFAULT_DEVICE,
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Return a best-effort GPU summary without failing when CUDA is absent."""
    info: Dict[str, Any] = {
        "available": False,
        "count": 0,
        "index": _cuda_index(device),
        "name": "",
        "vram_gb": None,
    }
    if torch_module is None:
        try:
            import torch as torch_module  # noqa: WPS433 - lazy heavyweight import
        except Exception:
            return info
    try:
        if not bool(torch_module.cuda.is_available()):
            return info
    except Exception:
        return info

    try:
        count = int(torch_module.cuda.device_count())
    except Exception:
        count = 0
    info["count"] = max(0, count)
    info["available"] = count > 0
    if count <= 0:
        return info

    index = min(info["index"], count - 1)
    try:
        info["name"] = str(torch_module.cuda.get_device_name(index))
    except Exception:
        info["name"] = "CUDA GPU"
    try:
        props = torch_module.cuda.get_device_properties(index)
        info["vram_gb"] = float(props.total_memory) / (1024 ** 3)
    except Exception:
        info["vram_gb"] = None
    return info


# --------------------------------------------------------------------------
# Connection details
# --------------------------------------------------------------------------
def _usable_ipv4(value: str) -> Optional[str]:
    try:
        address = ipaddress.ip_address(str(value).strip())
    except ValueError:
        return None
    if address.version != 4:
        return None
    if address.is_loopback or address.is_unspecified:
        return None
    return str(address)


def detect_server_addresses(
    hostname: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the host's hostname and best-effort non-loopback IPv4 addresses."""
    host = str(hostname or socket.gethostname())
    found: List[str] = []
    try:
        for entry in socket.getaddrinfo(host, None, socket.AF_INET):
            raw_ip = entry[4][0]
            ip = _usable_ipv4(raw_ip)
            if ip and ip not in found:
                found.append(ip)
    except OSError:
        pass

    if not found:
        # UDP connect only selects the outgoing interface; it sends no packet.
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("8.8.8.8", 80))
                ip = _usable_ipv4(probe.getsockname()[0])
                if ip:
                    found.append(ip)
        except OSError:
            pass

    return {"hostname": host, "addresses": found}


def build_ssh_tunnel_command(
    port: int,
    ssh_target: str,
    local_port: int = DEFAULT_SSH_LOCAL_PORT,
) -> str:
    """Return the desktop-side SSH local port-forward command."""
    return shlex.join([
        "ssh",
        "-N",
        "-o",
        "ExitOnForwardFailure=yes",
        "-L",
        f"{int(local_port)}:127.0.0.1:{int(port)}",
        str(ssh_target),
    ])


def format_launch_banner(
    *,
    gpu_info: Mapping[str, Any],
    device: str,
    port: int,
    token: str,
    token_source: str,
    token_created: bool,
    server_info: Mapping[str, Any],
    ssh_target: str,
    ssh_local_port: int = DEFAULT_SSH_LOCAL_PORT,
    bind: str = DEFAULT_BIND,
) -> str:
    """Format the startup credentials block for the Remote GPU tab."""
    bind = normalize_bind_address(bind)
    direct = bind == DIRECT_BIND
    lines: List[str] = ["AnnotationEngine SSH GPU worker", ""]
    if gpu_info.get("available"):
        name = gpu_info.get("name") or "CUDA GPU"
        vram = gpu_info.get("vram_gb")
        vram_text = (
            f", {vram:.1f} GB VRAM"
            if isinstance(vram, (int, float))
            else ""
        )
        lines.append(f"GPU: {name}{vram_text}")
    else:
        lines.append("GPU: CUDA not available")
    lines.append(f"Device: {device}")

    if token_created:
        lines.append(f"Token saved to: {token_source}")
    else:
        lines.append(f"Token source: {token_source}")

    hostname = server_info.get("hostname") or ssh_target
    addresses = list(server_info.get("addresses") or [])
    lines.append("")
    lines.append("Detected server addresses:")
    lines.append(f"  Hostname: {hostname}")
    if addresses:
        lines.append(f"  LAN IPs: {', '.join(addresses)}")
    else:
        lines.append("  LAN IPs: (none detected)")
    listener_mode = "all interfaces - direct mode" if direct else "loopback only"
    lines.append(
        f"  Worker listener: http://{bind}:{int(port)} ({listener_mode})"
    )

    direct_urls: List[str] = []
    if direct:
        if addresses:
            direct_urls = [
                f"http://{address}:{int(port)}" for address in addresses
            ]
        else:
            direct_urls = [f"http://{hostname}:{int(port)}"]
        lines.append("")
        lines.append("Direct mode is enabled (explicit opt-in):")
        lines.append(
            "  Allow the port in the server firewall and keep the API token private."
        )
        for url in direct_urls:
            lines.append(f"  Direct URL: {url}")

    tunnel_command = build_ssh_tunnel_command(
        port, ssh_target, ssh_local_port,
    )
    lines.append("")
    lines.append("SSH tunnel (run on the desktop):")
    lines.append(f"  {tunnel_command}")
    lines.append("")
    lines.append("Remote GPU tab:")
    remote_url = (
        direct_urls[0]
        if direct
        else f"http://127.0.0.1:{int(ssh_local_port)}"
    )
    lines.append(f"  Server URL: {remote_url}")
    lines.append(f"  API Token: {token}")
    lines.append("")
    lines.append("Health endpoint:")
    lines.append(
        f"  {remote_url}/health (Authorization: Bearer <API Token>)"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Worker startup
# --------------------------------------------------------------------------
def _env_port(env: Mapping[str, str]) -> int:
    raw = str(env.get("WORKER_PORT") or "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(f"WORKER_PORT must be an integer, got {raw!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"WORKER_PORT out of range: {port}")
    return port


def _env_ssh_local_port(env: Mapping[str, str]) -> int:
    raw = str(env.get("WORKER_SSH_LOCAL_PORT") or "").strip()
    if not raw:
        return DEFAULT_SSH_LOCAL_PORT
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"WORKER_SSH_LOCAL_PORT must be an integer, got {raw!r}"
        ) from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"WORKER_SSH_LOCAL_PORT out of range: {port}")
    return port


def _env_concurrency(env: Mapping[str, str]) -> int:
    raw = str(env.get("WORKER_GPU_CONCURRENCY") or "").strip()
    if not raw:
        return DEFAULT_GPU_CONCURRENCY
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"WORKER_GPU_CONCURRENCY must be an integer, got {raw!r}"
        ) from exc
    return max(1, min(4, value))


def parse_args(
    argv: Optional[list[str]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> argparse.Namespace:
    source = os.environ if env is None else env
    parser = argparse.ArgumentParser(
        description=(
            "Run the AnnotationEngine remote GPU worker on a Linux GPU host."
        )
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_env_port(source),
        help="Local Uvicorn port (default: WORKER_PORT or 8000).",
    )
    parser.add_argument(
        "--bind",
        default=str(source.get("WORKER_BIND") or DEFAULT_BIND),
        help=(
            "Listen address: 127.0.0.1 for SSH tunneling (default) or "
            "0.0.0.0 for explicit direct mode."
        ),
    )
    parser.add_argument(
        "--device",
        default=str(source.get("WORKER_DEVICE") or DEFAULT_DEVICE),
        help="Torch device (default: WORKER_DEVICE or cuda:0).",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=Path(
            str(source.get("WORKER_TOKEN_FILE") or DEFAULT_TOKEN_PATH)
        ).expanduser(),
        help="Path of the persisted bearer token file.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(
            str(source.get("WORKER_MODELS_DIR") or DEFAULT_MODELS_DIR)
        ).expanduser(),
        help="Directory for cached model weights.",
    )
    parser.add_argument(
        "--ssh-target",
        default=str(
            source.get("WORKER_SSH_TARGET") or socket.gethostname()
        ).strip(),
        help=(
            "SSH host or user@host to print in the tunnel command "
            "(default: WORKER_SSH_TARGET or this hostname)."
        ),
    )
    parser.add_argument(
        "--ssh-local-port",
        type=int,
        default=_env_ssh_local_port(source),
        help="Local desktop port for the SSH tunnel (default: 18000).",
    )
    args = parser.parse_args(argv)
    try:
        args.port = validate_port(args.port, "--port")
        args.ssh_local_port = validate_port(
            args.ssh_local_port, "--ssh-local-port",
        )
        args.bind = normalize_bind_address(args.bind)
    except ValueError as exc:
        parser.error(str(exc))
    args.device = str(args.device or DEFAULT_DEVICE).strip() or DEFAULT_DEVICE
    if not str(args.ssh_target or "").strip():
        parser.error("--ssh-target must not be empty")
    args.ssh_target = str(args.ssh_target).strip()
    return args


def build_worker_app(
    *,
    token: str,
    device: str,
    models_dir: os.PathLike | str,
    gpu_concurrency: int,
    gpu_info: Optional[Mapping[str, Any]] = None,
    worker_module: Any = None,
):
    """Create the existing FastAPI worker app with explicit settings."""
    if worker_module is None:
        from colab_worker import worker_server as worker_module
    info = dict(gpu_info or {})
    settings = worker_module.WorkerSettings(
        token=token,
        models_dir=str(Path(models_dir).expanduser()),
        device=device,
        gpu_name=str(info.get("name") or ""),
        vram_gb=info.get("vram_gb"),
        gpu_concurrency=max(1, min(4, int(gpu_concurrency))),
    )
    return worker_module.create_app(settings)


def run_worker(
    *,
    token: str,
    device: str,
    port: int,
    models_dir: os.PathLike | str,
    gpu_concurrency: int,
    gpu_info: Optional[Mapping[str, Any]] = None,
    bind: str = DEFAULT_BIND,
    worker_module: Any = None,
    uvicorn_module: Any = None,
) -> None:
    """Build the app and serve it on the selected bind address."""
    port = validate_port(port, "port")
    bind = normalize_bind_address(bind)
    if gpu_info is not None:
        validate_device(device, gpu_info)

    # Keep worker_server's module-level app consistent with this launch too.
    os.environ["WORKER_TOKEN"] = token
    os.environ["WORKER_DEVICE"] = device
    os.environ["WORKER_MODELS_DIR"] = str(Path(models_dir).expanduser())
    os.environ["WORKER_GPU_CONCURRENCY"] = str(max(1, min(4, int(gpu_concurrency))))

    app = build_worker_app(
        token=token,
        device=device,
        models_dir=models_dir,
        gpu_concurrency=gpu_concurrency,
        gpu_info=gpu_info,
        worker_module=worker_module,
    )
    if uvicorn_module is None:
        import uvicorn as uvicorn_module
    uvicorn_module.run(app, host=bind, port=port)


def main(argv: Optional[list[str]] = None) -> int:
    try:
        args = parse_args(argv)
        gpu_info = detect_gpu(args.device)
        validate_device(args.device, gpu_info)
        token, created, token_source = resolve_token(args.token_file)
        server_info = detect_server_addresses()
        concurrency = _env_concurrency(os.environ)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_launch_banner(
        gpu_info=gpu_info,
        device=args.device,
        port=args.port,
        token=token,
        token_source=token_source,
        token_created=created,
        server_info=server_info,
        ssh_target=args.ssh_target,
        ssh_local_port=args.ssh_local_port,
        bind=args.bind,
    ), flush=True)

    try:
        run_worker(
            token=token,
            device=args.device,
            port=args.port,
            models_dir=args.models_dir,
            gpu_concurrency=concurrency,
            gpu_info=gpu_info,
            bind=args.bind,
        )
    except KeyboardInterrupt:
        # Uvicorn usually handles SIGINT itself, but direct interruption of
        # run_worker (or a startup interruption) should still exit cleanly.
        pass
    print("Worker stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
