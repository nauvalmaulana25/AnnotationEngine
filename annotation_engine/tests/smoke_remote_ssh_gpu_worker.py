"""Standalone SSH GPU worker launcher checks (Batch 1–5)."""
import io
import os
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from colab_worker import ssh_gpu_worker as launcher

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


# Importing the launcher must stay lightweight.
check("launcher import does not load torch", "torch" not in sys.modules,
      sorted(m for m in sys.modules if m.split(".")[0] == "torch"))

# --- token persistence -----------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    token_path = Path(tmp) / "nested" / "worker_token"
    token1, created1 = launcher.load_or_create_token(token_path)
    check("first run creates a token", created1 and len(token1) >= 32, token1)
    check("token file is private (0600)",
          stat.S_IMODE(token_path.stat().st_mode) == 0o600,
          oct(token_path.stat().st_mode))
    token2, created2 = launcher.load_or_create_token(token_path)
    check("second run reuses the persisted token",
          not created2 and token2 == token1, (token1, token2))
    token_path.chmod(0o644)
    launcher.load_or_create_token(token_path)
    check("existing token permissions are tightened",
          stat.S_IMODE(token_path.stat().st_mode) == 0o600,
          oct(token_path.stat().st_mode))

    token_path.write_text("\n", encoding="utf-8")
    token3, created3 = launcher.load_or_create_token(token_path)
    check("empty token file is regenerated",
          created3 and token3 and token3 != token1, token3)

    env_token, created4, source = launcher.resolve_token(
        token_path, env={"WORKER_TOKEN": "from-env"})
    check("WORKER_TOKEN overrides the file",
          env_token == "from-env" and not created4 and source == "WORKER_TOKEN",
          (env_token, created4, source))

    token_path.write_text("line-one\nline-two\n", encoding="utf-8")
    try:
        launcher.load_or_create_token(token_path)
    except RuntimeError:
        check("rejects multi-line token files", True)
    else:
        check("rejects multi-line token files", False)
    try:
        launcher.resolve_token(token_path, env={"WORKER_TOKEN": "a\nb"})
    except RuntimeError:
        check("rejects multi-line WORKER_TOKEN", True)
    else:
        check("rejects multi-line WORKER_TOKEN", False)

# --- CUDA detection --------------------------------------------------------
class FakeCuda:
    def __init__(self, available=True, count=1, name="NVIDIA GeForce RTX 5070"):
        self._available = available
        self._count = count
        self._name = name

    def is_available(self):
        return self._available

    def device_count(self):
        return self._count

    def get_device_name(self, index=0):
        return self._name

    def get_device_properties(self, index=0):
        return SimpleNamespace(total_memory=12 * (1024 ** 3))


fake_torch = SimpleNamespace(cuda=FakeCuda())
info = launcher.detect_gpu("cuda:0", torch_module=fake_torch)
check("detects the RTX 5070 and VRAM",
      info["available"] and info["name"] == "NVIDIA GeForce RTX 5070"
      and info["vram_gb"] == 12.0 and info["index"] == 0,
      info)
missing = launcher.detect_gpu("cuda:0", torch_module=SimpleNamespace(
    cuda=FakeCuda(available=False)))
check("handles unavailable CUDA", not missing["available"], missing)


class MultiCuda:
    def is_available(self):
        return True

    def device_count(self):
        return 2

    def get_device_name(self, index=0):
        return ["GPU Zero", "NVIDIA GeForce RTX 5070"][index]

    def get_device_properties(self, index=0):
        return SimpleNamespace(
            total_memory=(8 if index == 0 else 12) * (1024 ** 3)
        )


selected = launcher.detect_gpu(
    "cuda:1", torch_module=SimpleNamespace(cuda=MultiCuda()))
check("selects the requested CUDA index",
      selected["available"] and selected["index"] == 1
      and selected["count"] == 2
      and selected["name"] == "NVIDIA GeForce RTX 5070"
      and selected["vram_gb"] == 12.0,
      selected)

# --- bind/device validation ------------------------------------------------
check("default bind is loopback",
      launcher.normalize_bind_address("") == "127.0.0.1"
      and launcher.normalize_bind_address("localhost") == "127.0.0.1")
check("direct bind is explicit opt-in",
      launcher.normalize_bind_address("0.0.0.0") == "0.0.0.0")
try:
    launcher.normalize_bind_address("192.168.1.45")
except ValueError:
    check("rejects arbitrary bind addresses", True)
else:
    check("rejects arbitrary bind addresses", False)

launcher.validate_device("cuda:0", info)
launcher.validate_device("cpu", missing)
check("accepts CPU fallback when CUDA is unavailable", True)
try:
    launcher.validate_device("cuda:0", missing)
except RuntimeError:
    check("rejects cuda without CUDA", True)
else:
    check("rejects cuda without CUDA", False)
try:
    launcher.validate_device("cuda:1", info)
except ValueError:
    check("rejects a nonexistent CUDA index", True)
else:
    check("rejects a nonexistent CUDA index", False)
try:
    launcher.validate_device("cuda:abc", info)
except ValueError:
    check("rejects malformed CUDA device strings", True)
else:
    check("rejects malformed CUDA device strings", False)

# --- credential output / SSH tunnel ---------------------------------------
import socket

check("builds the SSH local-forward command",
      launcher.build_ssh_tunnel_command(8000, "office-server", 18000)
      == "ssh -N -o ExitOnForwardFailure=yes -L 18000:127.0.0.1:8000 office-server",
      launcher.build_ssh_tunnel_command(8000, "office-server", 18000))

fake_addrinfo = [
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.45", 0)),
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.45", 0)),
]
with mock.patch.object(socket, "getaddrinfo", return_value=fake_addrinfo):
    server_info = launcher.detect_server_addresses("office-gpu")
check("detects hostname and non-loopback LAN IP",
      server_info["hostname"] == "office-gpu"
      and server_info["addresses"] == ["192.168.1.45"],
      server_info)

banner = launcher.format_launch_banner(
    gpu_info=info,
    device="cuda:0",
    port=8000,
    token="secret-token",
    token_source="/tmp/worker_token",
    token_created=True,
    server_info=server_info,
    ssh_target="office-gpu",
    ssh_local_port=18000,
)
check("banner prints GPU, device, and detected addresses",
      "NVIDIA GeForce RTX 5070" in banner
      and "12.0 GB VRAM" in banner
      and "Device: cuda:0" in banner
      and "LAN IPs: 192.168.1.45" in banner,
      banner)
check("banner prints the SSH tunnel command",
      "ssh -N -o ExitOnForwardFailure=yes -L 18000:127.0.0.1:8000 office-gpu"
      in banner, banner)
check("banner prints Remote GPU tab fields",
      "Remote GPU tab:" in banner
      and "Server URL: http://127.0.0.1:18000" in banner
      and "API Token: secret-token" in banner, banner)
check("banner prints the authenticated health endpoint",
      "Health endpoint:" in banner
      and "http://127.0.0.1:18000/health (Authorization: Bearer <API Token>)"
      in banner, banner)
check("banner prints the token only in the API Token field",
      banner.count("secret-token") == 1, banner)

direct_banner = launcher.format_launch_banner(
    gpu_info=info,
    device="cuda:0",
    port=8000,
    token="secret-token",
    token_source="/tmp/worker_token",
    token_created=True,
    server_info=server_info,
    ssh_target="office-gpu",
    ssh_local_port=18000,
    bind="0.0.0.0",
)
check("direct banner shows all-interfaces listener and LAN URL",
      "http://0.0.0.0:8000 (all interfaces - direct mode)" in direct_banner
      and "Direct URL: http://192.168.1.45:8000" in direct_banner
      and "Server URL: http://192.168.1.45:8000" in direct_banner,
      direct_banner)
check("direct banner keeps the SSH tunnel command available",
      "ssh -N -o ExitOnForwardFailure=yes -L 18000:127.0.0.1:8000 office-gpu"
      in direct_banner, direct_banner)
check("direct banner prints the direct health endpoint",
      "http://192.168.1.45:8000/health" in direct_banner, direct_banner)

# --- arguments & worker startup -------------------------------------------
args = launcher.parse_args(
    [],
    env={
        "WORKER_PORT": "8123",
        "WORKER_DEVICE": "cuda:1",
        "WORKER_SSH_TARGET": "user@office-gpu",
        "WORKER_SSH_LOCAL_PORT": "18001",
    })
check("reads worker env defaults",
      args.port == 8123 and args.device == "cuda:1",
      (args.port, args.device))
check("reads SSH output env defaults",
      args.ssh_target == "user@office-gpu" and args.ssh_local_port == 18001,
      (args.ssh_target, args.ssh_local_port))
check("parse_args defaults to loopback bind", args.bind == "127.0.0.1", args.bind)
direct_args = launcher.parse_args(["--bind", "0.0.0.0"], env={})
check("parse_args accepts explicit direct bind", direct_args.bind == "0.0.0.0",
      direct_args.bind)
try:
    launcher.parse_args(["--bind", "10.0.0.5"], env={})
except SystemExit:
    check("parse_args rejects unsupported bind", True)
else:
    check("parse_args rejects unsupported bind", False)
try:
    launcher.parse_args(["--port", "70000"], env={})
except SystemExit:
    check("rejects out-of-range port", True)
else:
    check("rejects out-of-range port", False)
try:
    launcher.parse_args(["--port", "0"], env={})
except SystemExit:
    check("rejects zero port", True)
else:
    check("rejects zero port", False)
try:
    launcher.parse_args([], env={"WORKER_PORT": "not-a-port"})
except ValueError:
    check("rejects non-integer WORKER_PORT", True)
else:
    check("rejects non-integer WORKER_PORT", False)
try:
    launcher.parse_args([], env={"WORKER_SSH_LOCAL_PORT": "not-a-port"})
except ValueError:
    check("rejects non-integer WORKER_SSH_LOCAL_PORT", True)
else:
    check("rejects non-integer WORKER_SSH_LOCAL_PORT", False)
try:
    launcher.parse_args([], env={"WORKER_BIND": "10.0.0.5"})
except SystemExit:
    check("rejects unsupported WORKER_BIND", True)
else:
    check("rejects unsupported WORKER_BIND", False)
try:
    launcher._env_concurrency({"WORKER_GPU_CONCURRENCY": "bad"})
except ValueError:
    check("rejects invalid GPU concurrency", True)
else:
    check("rejects invalid GPU concurrency", False)
check("clamps GPU concurrency to the worker maximum",
      launcher._env_concurrency({"WORKER_GPU_CONCURRENCY": "99"}) == 4
      and launcher._env_concurrency({"WORKER_GPU_CONCURRENCY": "0"}) == 1,
      (launcher._env_concurrency({"WORKER_GPU_CONCURRENCY": "99"}),
       launcher._env_concurrency({"WORKER_GPU_CONCURRENCY": "0"})))

fake_worker = SimpleNamespace()
calls = []


def fake_create_app(settings):
    calls.append(settings)
    return "fake-app"


fake_worker.WorkerSettings = lambda **kwargs: SimpleNamespace(**kwargs)
fake_worker.create_app = fake_create_app
fake_uvicorn = SimpleNamespace(
    run=lambda app, **kwargs: calls.append((app, kwargs))
)
with tempfile.TemporaryDirectory() as tmp:
    launcher.run_worker(
        token="secret-token",
        device="cuda:0",
        port=8123,
        models_dir=tmp,
        gpu_concurrency=2,
        gpu_info=info,
        worker_module=fake_worker,
        uvicorn_module=fake_uvicorn,
    )
    settings = calls[0]
    check("builds worker settings with the selected GPU",
          settings.token == "secret-token"
          and settings.device == "cuda:0"
          and settings.models_dir == tmp
          and settings.gpu_name == info["name"]
          and settings.vram_gb == 12.0
          and settings.gpu_concurrency == 2,
          settings)
    check("worker binds to loopback",
          calls[1][0] == "fake-app"
          and calls[1][1]["host"] == "127.0.0.1"
          and calls[1][1]["port"] == 8123,
          calls[1])
    calls.clear()
    launcher.run_worker(
        token="secret-token",
        device="cuda:0",
        port=8124,
        models_dir=tmp,
        gpu_concurrency=1,
        gpu_info=info,
        bind="0.0.0.0",
        worker_module=fake_worker,
        uvicorn_module=fake_uvicorn,
    )
    check("direct mode passes 0.0.0.0 to uvicorn",
          calls[1][0] == "fake-app"
          and calls[1][1]["host"] == "0.0.0.0"
          and calls[1][1]["port"] == 8124,
          calls[1])
    try:
        launcher.run_worker(
            token="secret-token",
            device="cuda:0",
            port=8124,
            models_dir=tmp,
            gpu_concurrency=1,
            gpu_info=info,
            bind="10.0.0.5",
            worker_module=fake_worker,
            uvicorn_module=fake_uvicorn,
        )
    except ValueError:
        check("run_worker rejects unsupported bind", True)
    else:
        check("run_worker rejects unsupported bind", False)
    check("launcher exports worker environment",
          os.environ.get("WORKER_TOKEN") == "secret-token"
          and os.environ.get("WORKER_DEVICE") == "cuda:0"
          and os.environ.get("WORKER_MODELS_DIR") == tmp,
          {k: os.environ.get(k) for k in
           ("WORKER_TOKEN", "WORKER_DEVICE", "WORKER_MODELS_DIR")})

    # --- main prints a single credential block ----------------------------
    run_calls = []
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as main_tmp:
        token_path = Path(main_tmp) / "worker_token"
        env = {
            "WORKER_TOKEN_FILE": str(token_path),
            "WORKER_SSH_TARGET": "office-gpu",
            "WORKER_SSH_LOCAL_PORT": "18000",
        }
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(launcher, "detect_gpu", return_value=info), \
                mock.patch.object(
                    launcher, "detect_server_addresses",
                    return_value={"hostname": "office-gpu",
                                  "addresses": ["192.168.1.45"]},
                ), \
                mock.patch.object(
                    launcher, "run_worker",
                    side_effect=lambda **kw: run_calls.append(kw),
                ), \
                mock.patch("sys.stdout", out):
            rc = launcher.main([])
    printed = out.getvalue()
    check("main starts the worker and returns zero",
          rc == 0 and len(run_calls) == 1
          and run_calls[0]["port"] == 8000,
          (rc, run_calls))
    check("main prints tunnel command and Remote GPU fields",
          "ssh -N -o ExitOnForwardFailure=yes -L 18000:127.0.0.1:8000 office-gpu"
          in printed
          and "Remote GPU tab:" in printed
          and "Server URL: http://127.0.0.1:18000" in printed
          and "API Token:" in printed,
          printed)
    token_line = [line for line in printed.splitlines()
                  if line.strip().startswith("API Token:")]
    check("main prints the token exactly once",
          len(token_line) == 1
          and printed.count(token_line[0].split(":", 1)[1].strip()) == 1,
          printed)

    # Direct bind wiring and CUDA validation failure.
    direct_out = io.StringIO()
    run_calls.clear()
    with tempfile.TemporaryDirectory() as direct_tmp:
        env = {
            "WORKER_TOKEN": "direct-secret",
            "WORKER_SSH_TARGET": "office-gpu",
            "WORKER_SSH_LOCAL_PORT": "18000",
        }
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(launcher, "detect_gpu", return_value=info), \
                mock.patch.object(
                    launcher, "detect_server_addresses",
                    return_value={"hostname": "office-gpu",
                                  "addresses": ["192.168.1.45"]},
                ), \
                mock.patch.object(
                    launcher, "run_worker",
                    side_effect=lambda **kw: run_calls.append(kw),
                ), \
                mock.patch("sys.stdout", direct_out):
            rc = launcher.main(["--bind", "0.0.0.0"])
    direct_printed = direct_out.getvalue()
    check("main wires --bind into worker and banner",
          rc == 0 and run_calls and run_calls[0]["bind"] == "0.0.0.0"
          and "Server URL: http://192.168.1.45:8000" in direct_printed,
          (rc, run_calls, direct_printed))

    fail_out = io.StringIO()
    fail_err = io.StringIO()
    run_calls.clear()
    with tempfile.TemporaryDirectory() as fail_tmp:
        env = {
            "WORKER_TOKEN_FILE": str(Path(fail_tmp) / "token"),
            "WORKER_SSH_TARGET": "office-gpu",
        }
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(launcher, "detect_gpu", return_value=info), \
                mock.patch.object(
                    launcher, "run_worker",
                    side_effect=lambda **kw: run_calls.append(kw),
                ), \
                mock.patch("sys.stdout", fail_out), \
                mock.patch("sys.stderr", fail_err):
            rc = launcher.main(["--device", "cuda:1"])
    check("main refuses a nonexistent CUDA device before startup",
          rc == 2 and not run_calls
          and "only 1 GPU" in fail_err.getvalue()
          and "API Token" not in fail_out.getvalue(),
          (rc, run_calls, fail_err.getvalue()))

    # Ctrl+C during run_worker exits cleanly with code 0.
    interrupt_out = io.StringIO()
    with tempfile.TemporaryDirectory() as interrupt_tmp:
        env = {
            "WORKER_TOKEN_FILE": str(Path(interrupt_tmp) / "token"),
            "WORKER_SSH_TARGET": "office-gpu",
        }
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(launcher, "detect_gpu", return_value=info), \
                mock.patch.object(
                    launcher, "detect_server_addresses",
                    return_value={"hostname": "office-gpu", "addresses": []},
                ), \
                mock.patch.object(
                    launcher, "run_worker",
                    side_effect=KeyboardInterrupt,
                ), \
                mock.patch("sys.stdout", interrupt_out):
            rc = launcher.main([])
    check("Ctrl+C exits cleanly with a stopped message",
          rc == 0 and "Worker stopped." in interrupt_out.getvalue(),
          (rc, interrupt_out.getvalue()))

if failures:
    print(f"FAILED: {failures}")
    raise SystemExit(1)
print("FINAL_SSH_GPU_WORKER_OK")
