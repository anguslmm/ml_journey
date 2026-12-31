"""Running workers on other machines over SSH.

The remote machine never needs to be reachable from here, and this computer never needs
to be reachable from it: SSH carries a reverse tunnel, so the worker on the far side
talks to this server at http://127.0.0.1:<port> as if it were local. The worker copies
the blocks it needs from the server and uploads what it makes.
"""

from __future__ import annotations

import json
import random
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .base import Backend, BackendInfo
from .local import CUDA_PEAKS, log_tail

# What a worker needs. Torch is installed separately: GPU machine images usually have it.
WORKER_DEPS = [
    "transformers>=4.46", "peft>=0.13", "tokenizers>=0.20", "datasets>=3.0", "safetensors>=0.4",
    "huggingface-hub>=0.26", "httpx>=0.27", "diffusers>=0.31", "pillow>=10", "accelerate>=1.0",
    "math-verify[antlr4_13_2]>=0.7",
]

PROBE = r"""
import json, os
out = {"python": True}
try:
    import torch
    out["torch"] = torch.__version__
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        out.update(device="cuda", name=p.name, memory_gb=p.total_memory / 1e9, count=torch.cuda.device_count(),
                   bf16=torch.cuda.is_bf16_supported())
    elif torch.backends.mps.is_available():
        out.update(device="mps", name="Apple silicon")
    else:
        out.update(device="cpu", name="CPU")
except Exception as e:
    out["torch"] = None
    out["error"] = str(e)
try:
    pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
    out["ram_gb"] = pages * size / 1e9
except Exception:
    pass
print("WORKBENCH_PROBE " + json.dumps(out))
"""


def bootstrap_script(run_id: str, server_url: str, python: str) -> str:
    """The shell script run on the remote machine to fetch the worker and start it."""
    py = shlex.quote(python)
    url = shlex.quote(server_url)
    deps = " ".join(shlex.quote(d) for d in WORKER_DEPS)
    return f"""set -e
DIR="$HOME/.workbench-remote"
mkdir -p "$DIR/cache"
cd "$DIR"
{py} -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1] + '/api/worker/package', 'code.tar')" {url}
rm -rf code && mkdir code && tar -xf code.tar -C code
{py} -m pip --version >/dev/null 2>&1 || {py} -m ensurepip --upgrade >/dev/null
if ! {py} -c "import torch" 2>/dev/null; then
  echo "Installing PyTorch (first run on this machine only)..."
  {py} -m pip install -q torch
fi
if ! {py} -c "import transformers, peft, httpx, safetensors, tokenizers, datasets, diffusers, PIL, math_verify" 2>/dev/null; then
  echo "Installing the worker's other packages (first run on this machine only)..."
  {py} -m pip install -q {deps}
fi
if command -v nvidia-smi >/dev/null 2>&1 && ! {py} -c "import vllm" 2>/dev/null; then
  echo "Installing vLLM for fast sampling (first run on this machine only; a few minutes)..."
  {py} -m pip install -q vllm || echo "vLLM didn't install; sampling will use transformers."
fi
cd code
exec {py} -m workbench.worker --run {shlex.quote(run_id)} --server {url} --remote --cache "$DIR/cache"
"""


class SSHBackend(Backend):
    """Any machine you can SSH into: a desktop with a GPU, a university cluster node, a cloud VM."""

    kind = "ssh"

    def __init__(self, backend_id: str, name: str, config: dict[str, Any], home: Path, save=None):
        self.id = backend_id
        self.name = name
        self.config = config
        self.home = home
        self.save = save or (lambda config: None)  # persists config changes, such as probe results
        self.procs: dict[str, subprocess.Popen] = {}

    # ---- connection ----

    def ssh_args(self, host: str | None = None, port: int | None = None, user: str | None = None) -> list[str]:
        c = self.config
        args = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
                "-p", str(port or c.get("port") or 22)]
        if c.get("key_path"):
            args += ["-i", str(Path(c["key_path"]).expanduser())]
        if c.get("known_hosts"):
            args += ["-o", f"UserKnownHostsFile={c['known_hosts']}"]
        target = host or c["host"]
        u = user or c.get("user")
        args.append(f"{u}@{target}" if u else target)
        return args

    def python(self) -> str:
        return self.config.get("python") or "python3"

    def probe(self) -> dict[str, Any]:
        cmd = self.ssh_args() + [f"{shlex.quote(self.python())} -"]
        try:
            r = subprocess.run(cmd, input=PROBE, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired as e:
            raise ConnectionError(f"Couldn't reach {self.config['host']}: no answer within a minute.") from e
        line = next((l for l in r.stdout.splitlines() if l.startswith("WORKBENCH_PROBE ")), None)
        if line is None:
            err = (r.stderr.strip().splitlines() or ["no output"])[-1]
            raise ConnectionError(f"Couldn't run Python on {self.config['host']}: {err}")
        return json.loads(line.split(" ", 1)[1])

    def test(self) -> BackendInfo:
        found = self.probe()
        self.config["probe"] = found
        self.config["probed_at"] = time.time()
        self.save(self.config)
        return self.info()

    def info(self) -> BackendInfo:
        p = self.config.get("probe") or {}
        notes = []
        device = p.get("device") or "cuda"
        name = p.get("name") or "Not checked yet"
        if not p:
            notes.append("Not checked yet. Use Test connection to see its GPU and memory.")
        elif not p.get("torch"):
            notes.append("PyTorch isn't installed there yet; the first run installs it.")
        if device == "cuda":
            memory = p.get("memory_gb") or 24.0
            peak = next((v for k, v in CUDA_PEAKS.items() if k in name), 50.0)
        elif device == "mps":
            memory = (p.get("ram_gb") or 16) * 0.7
            peak = 7.0
        else:
            memory = (p.get("ram_gb") or 16) * 0.7
            peak = 0.5
        caps = {"fp16"} | ({"bf16"} if p.get("bf16") else set())
        return BackendInfo(id=self.id, name=self.name, device=device, device_name=name, memory_gb=round(memory, 1),
                           peak_tflops=peak, capabilities=caps, notes=notes)

    def public_config(self) -> dict[str, Any]:
        return {k: v for k, v in self.config.items() if k in ("host", "user", "port", "key_path", "python", "probe")}

    # ---- running ----

    def launch(self, run_id: str, server_url: str) -> None:
        self.start_worker(run_id, server_url)

    def start_worker(self, run_id: str, server_url: str, host: str | None = None, port: int | None = None,
                     user: str | None = None, python: str | None = None) -> subprocess.Popen:
        local_port = urlparse(server_url).port or 80
        remote_port = random.randint(20000, 60000)
        remote_url = f"http://127.0.0.1:{remote_port}"
        log = open(self.home / "runs" / run_id / "worker.log", "ab")
        cmd = self.ssh_args(host, port, user)
        cmd[1:1] = ["-o", "ExitOnForwardFailure=yes", "-R", f"{remote_port}:127.0.0.1:{local_port}"]
        cmd.append("bash -s")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        assert proc.stdin is not None
        proc.stdin.write(bootstrap_script(run_id, remote_url, python or self.python()).encode())
        proc.stdin.close()
        self.procs[run_id] = proc
        return proc

    def cancel(self, run_id: str) -> None:
        proc = self.procs.get(run_id)
        if proc and proc.poll() is None:
            proc.terminate()

    def is_alive(self, run_id: str) -> bool:
        proc = self.procs.get(run_id)
        return proc is not None and proc.poll() is None

    def wait(self, run_id: str) -> tuple[int | None, str]:
        proc = self.procs.get(run_id)
        code = proc.wait() if proc else None
        return code, log_tail(self.home / "runs" / run_id / "worker.log")


def run_in_thread(fn, *args) -> threading.Thread:
    t = threading.Thread(target=fn, args=args, daemon=True)
    t.start()
    return t
