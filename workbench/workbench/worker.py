"""The worker: runs one step and reports to the control server over HTTP.

Every backend starts this same program. It only talks to the server through its API, so
the same code works on this computer, over SSH, or on a rented GPU.

    python -m workbench.worker --run run_abc123 --server http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import traceback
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


def run(run_id: str, server: str) -> int:
    client = httpx.Client(base_url=server, timeout=60)
    info = client.get(f"/api/worker/runs/{run_id}").raise_for_status().json()
    run_info, backend = info["run"], info["backend"]
    step = STEPS[run_info["step"]]
    reporter = Reporter(client, run_id)

    def set_status(status: str, error: str | None = None) -> None:
        reporter.flush()
        client.post(f"/api/worker/runs/{run_id}/status", json={"status": status, "error": error}).raise_for_status()

    def new_block(type: str, name: str, family: str | None = None, attrs: dict | None = None, source: dict | None = None) -> Block:
        body = {"type": type, "name": name, "family": family, "attrs": attrs or {}, "source": source}
        return _block(client.post(f"/api/worker/runs/{run_id}/blocks", json=body).raise_for_status().json())

    def get_block(block_id: str) -> Block:
        return _block(client.get(f"/api/worker/blocks/{block_id}").raise_for_status().json())

    def update_block(block_id: str, attrs: dict) -> None:
        client.patch(f"/api/worker/blocks/{block_id}", json={"attrs": attrs}).raise_for_status()

    ctx = RunContext(
        run_id=run_id,
        inputs={slot: _block(b) for slot, b in info["inputs"].items()},
        settings=run_info["settings"],
        workdir="",
        emit=reporter.emit,
        new_block=new_block,
        should_stop=reporter.should_stop,
    )
    ctx.update_block = update_block
    ctx.get_block = get_block  # type: ignore[attr-defined]
    ctx.device = backend["device"]  # type: ignore[attr-defined]

    set_status("running")
    ctx.log(f"Running {step.label} on {backend['name']} ({backend['device_name']}).")
    try:
        step.run(ctx)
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
    args = parser.parse_args()
    sys.exit(run(args.run, args.server))


if __name__ == "__main__":
    main()
