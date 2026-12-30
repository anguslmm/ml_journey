"""The worker: runs one step and reports to the control server over HTTP.

Every backend starts this same program. It only talks to the server through its API, so
the same code works on this computer, over SSH, or on a rented GPU.

    python -m workbench.worker --run run_abc123 --server http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import httpx

from .blocks import Block
from .steps import STEPS
from .steps.base import RunContext, StopRequested


def _block(d: dict[str, Any]) -> Block:
    return Block(id=d["id"], type=d["type"], name=d["name"], family=d.get("family"), attrs=d.get("attrs") or {},
                 source=d.get("source") or {}, path=d.get("path"), created_at=d.get("created_at"))


class Reporter:
    """Batches events and flushes them at least every second, and learns about stop requests."""

    def __init__(self, client: httpx.Client, run_id: str):
        self.client = client
        self.run_id = run_id
        self.buffer: list[dict] = []
        self.lock = threading.Lock()
        self.last_flush = time.time()
        self.stop = False

    def emit(self, kind: str, data: dict) -> None:
        with self.lock:
            self.buffer.append({"kind": kind, "data": data})
            due = kind in ("log", "stage", "sample", "info") or len(self.buffer) >= 50 or time.time() - self.last_flush > 1
        if due:
            self.flush()

    def flush(self) -> None:
        with self.lock:
            batch, self.buffer = self.buffer, []
            self.last_flush = time.time()
        if not batch:
            return
        r = self.client.post(f"/api/worker/runs/{self.run_id}/events", json={"events": batch})
        r.raise_for_status()
        self.stop = self.stop or bool(r.json().get("stop"))

    def should_stop(self) -> bool:
        if time.time() - self.last_flush > 2:
            self.flush()
            if not self.stop:
                self.stop = bool(self.client.get(f"/api/worker/runs/{self.run_id}/stop").json().get("stop"))
        return self.stop


def plain_error(e: BaseException) -> str:
    """A message a person can act on. The full traceback still goes to the run's log."""
    import torch

    if isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower():
        return "Ran out of memory. Try an adapter, a smaller batch or a shorter context."
    msg = str(e).strip() or type(e).__name__
    return msg if len(msg) < 600 else msg[:600] + "..."


def best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BlockFiles:
    """Gets block files where a step can read them.

    On the server's own computer, blocks are read in place. Elsewhere (remote=True) they are
    downloaded once into a cache, and blocks a run makes are written locally, then uploaded.
    """

    def __init__(self, client: httpx.Client, remote: bool, cache: Path):
        self.client = client
        self.remote = remote
        self.cache = cache
        self.outputs: list[Block] = []

    def localize(self, b: Block) -> Block:
        if not self.remote:
            return b
        dest = self.cache / "blocks" / b.id
        if not (dest / ".complete").exists():
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            tmp = dest.with_suffix(".tar")
            with self.client.stream("GET", f"/api/worker/blocks/{b.id}/archive", timeout=None) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
            with tarfile.open(tmp) as t:
                t.extractall(dest, filter="data")
            tmp.unlink()
            (dest / ".complete").touch()
        b.path = str(dest)
        return b

    def made(self, b: Block) -> Block:
        if self.remote:
            dest = self.cache / "out" / b.id
            dest.mkdir(parents=True, exist_ok=True)
            b.path = str(dest)
        self.outputs.append(b)
        return b

    def upload(self, on_progress) -> None:
        if not self.remote:
            return
        for b in self.outputs:
            on_progress(f"Uploading {b.name}.")
            tmp = Path(b.path).with_suffix(".tar")
            with tarfile.open(tmp, "w") as t:
                for f in sorted(Path(b.path).rglob("*")):
                    if f.is_file():
                        t.add(f, arcname=str(f.relative_to(b.path)))
            with open(tmp, "rb") as f:
                self.client.post(f"/api/worker/blocks/{b.id}/archive", content=f, timeout=None).raise_for_status()
            tmp.unlink()


def run(run_id: str, server: str, remote: bool = False, cache: Path | None = None) -> int:
    client = httpx.Client(base_url=server, timeout=60)
    files = BlockFiles(client, remote, cache or Path.home() / ".workbench-remote" / "cache")
    info = client.get(f"/api/worker/runs/{run_id}").raise_for_status().json()
    run_info, backend = info["run"], info["backend"]
    step = STEPS[run_info["step"]]
    reporter = Reporter(client, run_id)

    def set_status(status: str, error: str | None = None) -> None:
        reporter.flush()
        client.post(f"/api/worker/runs/{run_id}/status", json={"status": status, "error": error}).raise_for_status()

    def new_block(type: str, name: str, family: str | None = None, attrs: dict | None = None, source: dict | None = None) -> Block:
        body = {"type": type, "name": name, "family": family, "attrs": attrs or {}, "source": source}
        return files.made(_block(client.post(f"/api/worker/runs/{run_id}/blocks", json=body).raise_for_status().json()))

    def get_block(block_id: str) -> Block:
        return files.localize(_block(client.get(f"/api/worker/blocks/{block_id}").raise_for_status().json()))

    def update_block(block_id: str, attrs: dict, family: str | None = None) -> None:
        client.patch(f"/api/worker/blocks/{block_id}", json={"attrs": attrs, "family": family}).raise_for_status()

    set_status("running")
    if remote:
        reporter.emit("stage", {"name": "Copying inputs to this machine"})
    ctx = RunContext(
        run_id=run_id,
        inputs={slot: files.localize(_block(b)) for slot, b in info["inputs"].items()},
        settings=run_info["settings"],
        workdir="",
        emit=reporter.emit,
        new_block=new_block,
        should_stop=reporter.should_stop,
    )
    ctx.update_block = update_block
    ctx.get_block = get_block  # type: ignore[attr-defined]
    ctx.device = best_device()  # type: ignore[attr-defined]

    ctx.log(f"Running {step.label} on {backend['name']} ({ctx.device}).")
    try:
        step.run(ctx)
        files.upload(ctx.log)
    except StopRequested:
        ctx.log("Stopped.")
        set_status("cancelled")
        return 0
    except BaseException as e:  # report every failure, including KeyboardInterrupt from a terminate
        reporter.emit("log", {"message": traceback.format_exc(), "level": "debug"})
        set_status("failed", plain_error(e))
        return 1
    set_status("succeeded")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--remote", action="store_true", help="Copy blocks to and from the server")
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    sys.exit(run(args.run, args.server, args.remote, args.cache))


if __name__ == "__main__":
    main()
