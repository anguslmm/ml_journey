"""Starting, stopping and watching hosted models on this computer."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .blocks import Block
from .backends.local import log_tail


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Endpoints:
    def __init__(self, home: Path):
        self.home = home
        self.procs: dict[str, tuple[subprocess.Popen, int]] = {}

    def start(self, block: Block) -> None:
        if self.status(block)["state"] in ("running", "starting"):
            return
        port = free_port()
        log = open(self.log_path(block), "ab")
        env = {**os.environ, "WORKBENCH_HOME": str(self.home), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen([sys.executable, "-m", "workbench.serve_model", "--block", block.id, "--port", str(port)],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
        self.procs[block.id] = (proc, port)

    def log_path(self, block: Block) -> Path:
        if block.type == "endpoint":
            return Path(block.path) / "serve.log"
        folder = self.home / "inspect" / block.id
        folder.mkdir(parents=True, exist_ok=True)
        return folder / "serve.log"

    def stop(self, block_id: str) -> None:
        entry = self.procs.pop(block_id, None)
        if entry and entry[0].poll() is None:
            entry[0].terminate()
            try:
                entry[0].wait(10)
            except subprocess.TimeoutExpired:
                entry[0].kill()

    def stop_all(self) -> None:
        for block_id in list(self.procs):
            self.stop(block_id)

    def url(self, block_id: str) -> str | None:
        entry = self.procs.get(block_id)
        return f"http://127.0.0.1:{entry[1]}" if entry and entry[0].poll() is None else None

    def status(self, block: Block) -> dict[str, Any]:
        entry = self.procs.get(block.id)
        if entry is None:
            return {"state": "stopped", "url": None}
        proc, port = entry
        url = f"http://127.0.0.1:{port}"
        if proc.poll() is not None:
            tail = log_tail(self.log_path(block), 8)
            last = next((l for l in reversed(tail.splitlines()) if l.strip()), "")
            return {"state": "failed", "url": None, "error": last[:400] or f"Stopped with exit code {proc.returncode}."}
        try:
            ok = httpx.get(f"{url}/health", timeout=1).status_code == 200
        except httpx.HTTPError:
            ok = False
        return {"state": "running" if ok else "starting", "url": url, "port": port}

    def wait_ready(self, block: Block, timeout: float = 120) -> dict[str, Any]:
        end = time.time() + timeout
        while time.time() < end:
            st = self.status(block)
            if st["state"] in ("running", "failed", "stopped"):
                return st
            time.sleep(0.5)
        return self.status(block)


# ---------------- the request log ----------------


def _db(block: Block) -> sqlite3.Connection | None:
    path = Path(block.path) / "requests.db"
    if not path.exists():
        return None
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def requests(block: Block, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    db = _db(block)
    if db is None:
        return []
    rows = db.execute("select * from requests order by at desc limit ? offset ?", (limit, offset)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["messages"] = json.loads(d["messages"]) if d["messages"] else None
        out.append(d)
    return out


def stats(block: Block) -> dict[str, Any]:
    db = _db(block)
    empty = {"requests": 0, "errors": 0, "p50_ms": None, "p95_ms": None, "tokens_per_sec": None, "per_hour": [], "rated_good": 0}
    if db is None:
        return empty
    rows = db.execute("select at, latency_ms, completion_tokens, error, rating from requests").fetchall()
    if not rows:
        return empty
    lat = sorted(r["latency_ms"] for r in rows if r["latency_ms"] is not None and not r["error"])
    pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None  # noqa: E731
    tps = [r["completion_tokens"] / (r["latency_ms"] / 1000) for r in rows
           if r["completion_tokens"] and r["latency_ms"] and not r["error"]]
    now = time.time()
    per_hour = [0] * 24
    for r in rows:
        age = int((now - r["at"]) // 3600)
        if 0 <= age < 24:
            per_hour[23 - age] += 1
    return {"requests": len(rows), "errors": sum(1 for r in rows if r["error"]), "p50_ms": pct(0.5), "p95_ms": pct(0.95),
            "tokens_per_sec": sum(tps) / len(tps) if tps else None, "per_hour": per_hour,
            "rated_good": sum(1 for r in rows if (r["rating"] or 0) > 0)}


def rate(block: Block, request_id: str, rating: int) -> None:
    db = _db(block)
    if db is None:
        raise KeyError(request_id)
    db.execute("update requests set rating=? where id=?", (rating, request_id))
    db.commit()


def conversations(block: Block, only_good: bool) -> list[dict[str, Any]]:
    """Logged chats as training rows: the request's messages plus the reply."""
    db = _db(block)
    if db is None:
        return []
    q = "select messages, output, rating from requests where kind='chat' and output is not null and error is null"
    rows = []
    for r in db.execute(q).fetchall():
        if only_good and not (r["rating"] or 0) > 0:
            continue
        if (r["rating"] or 0) < 0:
            continue  # never train on replies someone marked bad
        msgs = json.loads(r["messages"])
        rows.append({"messages": msgs + [{"role": "assistant", "content": r["output"]}]})
    return rows
