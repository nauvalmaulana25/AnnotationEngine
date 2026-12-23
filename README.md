# AnnotationEngine — SSH GPU Worker

`colab_worker/ssh_gpu_worker.py` runs the existing AnnotationEngine remote GPU
worker on a Linux GPU server. It reuses `colab_worker/worker_server.py`, so it
supports the same model endpoints and returns the same bounding boxes,
polygons, and oriented-rectangle coordinates as the Colab/Kaggle worker.

The server is stateless: uploaded images are processed in RAM, and the project
database, annotations, undo history, resume state, and exports stay on the
desktop.

## 1. Server setup

On the Linux GPU server, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart
```

Make sure PyTorch can see the GPU (the RTX 5070 needs a recent CUDA-enabled
PyTorch build):

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Start the worker:

```bash
python colab_worker/ssh_gpu_worker.py --device cuda:0 --port 8000
```

The first run creates a bearer token in
`~/.config/annotation_engine/worker_token` with mode `0600` and prints a
ready-to-copy block containing the GPU, device, token, detected server
addresses, SSH tunnel command, and Remote GPU tab fields. Later runs reuse the
same token. Stop the worker with `Ctrl+C`.

## 2. Desktop connection (default SSH tunnel mode)

The worker listens on `127.0.0.1` only by default. On the desktop, run the SSH
command printed by the server, or use:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 18000:127.0.0.1:8000 <user>@<office-server>
```

Keep that terminal open, then fill the **Remote GPU** tab in AnnotationEngine
with the URL and token printed by the worker:

```text
Server URL: http://127.0.0.1:18000
API Token:  <API_TOKEN printed by the server>
```

To check the tunnel and authenticated worker separately:

```bash
curl -H "Authorization: Bearer <API_TOKEN>" http://127.0.0.1:18000/health
```

## 3. Direct network mode (explicit opt-in)

Only use this when the desktop can reach the server directly over the office
network and the firewall allows the worker port:

```bash
python colab_worker/ssh_gpu_worker.py --bind 0.0.0.0 --device cuda:0 --port 8000
```

The banner prints the direct LAN URL, for example:

```text
Server URL: http://192.168.1.45:8000
API Token:  <API_TOKEN printed by the server>
```

Health check:

```bash
curl -H "Authorization: Bearer <API_TOKEN>" http://192.168.1.45:8000/health
```

Keep the bearer token private and restrict the port to trusted networks.

## Options and environment variables

| CLI option | Environment variable | Default | Purpose |
|---|---|---|---|
| `--port` | `WORKER_PORT` | `8000` | Worker port |
| `--bind` | `WORKER_BIND` | `127.0.0.1` | Listen address; use `0.0.0.0` only for explicit direct mode |
| `--device` | `WORKER_DEVICE` | `cuda:0` | CUDA device (`cuda:N`) or explicit `cpu` fallback |
| `--token-file` | `WORKER_TOKEN_FILE` | `~/.config/annotation_engine/worker_token` | Persisted token file |
| — | `WORKER_TOKEN` | — | Use this token instead of the file (not written by the launcher) |
| `--models-dir` | `WORKER_MODELS_DIR` | `~/.cache/annotation_engine/models` | Model weight cache |
| `--ssh-target` | `WORKER_SSH_TARGET` | server hostname | SSH host printed in the tunnel command |
| `--ssh-local-port` | `WORKER_SSH_LOCAL_PORT` | `18000` | Local desktop port in the tunnel command |
| — | `WORKER_GPU_CONCURRENCY` | `1` | GPU inference concurrency (clamped to `1–4`) |

The token is printed once in the startup banner and is never printed in normal
worker inference logs.
