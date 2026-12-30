"""Storage: block records, runs, run events and workspaces in SQLite, block files on disk.

Everything lives under one home folder (WORKBENCH_HOME, default ~/.workbench), so a
user's whole library can be backed up or moved by copying one directory.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .blocks import BLOCK_TYPES, Block

SCHEMA = """
create table if not exists blocks (
    id text primary key, type text not null, name text not null, family text,
    attrs text not null, source text not null, path text, created_at text not null
);
create table if not exists runs (
    id text primary key, step text not null, inputs text not null, settings text not null,
    backend text not null, status text not null, error text, outputs text not null,
    created_at text not null, started_at text, finished_at text
);
create table if not exists events (
    id integer primary key autoincrement, run_id text not null, kind text not null,
    data text not null, at text not null
);
create index if not exists events_run on events(run_id, id);
create table if not exists backends (
    id text primary key, kind text not null, name text not null, config text not null, created_at text not null
);
create table if not exists workspaces (
    id text primary key, name text not null, graph text not null, updated_at text not null
);
"""

RUN_STATES = ("queued", "running", "succeeded", "failed", "cancelled")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def default_home() -> Path:
    return Path(os.environ.get("WORKBENCH_HOME", Path.home() / ".workbench"))


class Store:
    def __init__(self, home: Path | None = None):
        self.home = Path(home or default_home())
        (self.home / "blocks").mkdir(parents=True, exist_ok=True)
        (self.home / "runs").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.home / "workbench.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    def _query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.db.execute(sql, args).fetchall()

    # ---- blocks ----

    def block_dir(self, block_id: str) -> Path:
        return self.home / "blocks" / block_id

    def new_block_dir(self) -> tuple[str, Path]:
        block_id = new_id("blk")
        path = self.block_dir(block_id)
        path.mkdir(parents=True)
        return block_id, path

    def add_block(
        self,
        type: str,
        name: str,
        family: str | None = None,
        attrs: dict[str, Any] | None = None,
        source: dict[str, Any] | None = None,
        block_id: str | None = None,
    ) -> Block:
        if type not in BLOCK_TYPES:
            raise ValueError(f"Unknown block type {type!r}")
        if block_id is None:
            block_id, path = self.new_block_dir()
        else:
            path = self.block_dir(block_id)
            path.mkdir(parents=True, exist_ok=True)
        block = Block(
            id=block_id,
            type=type,
            name=name,
            family=family,
            attrs=attrs or {},
            source=source or {"kind": "manual"},
            path=str(path),
            created_at=now(),
        )
        self._exec(
            "insert into blocks values (?,?,?,?,?,?,?,?)",
            (block.id, block.type, block.name, block.family, json.dumps(block.attrs),
             json.dumps(block.source), block.path, block.created_at),
        )
        return block

    def get_block(self, block_id: str) -> Block | None:
        rows = self._query("select * from blocks where id=?", (block_id,))
        return _row_block(rows[0]) if rows else None

    def list_blocks(self, type: str | None = None) -> list[Block]:
        if type:
            rows = self._query("select * from blocks where type=? order by created_at desc", (type,))
        else:
            rows = self._query("select * from blocks order by created_at desc")
        return [_row_block(r) for r in rows]

    def update_block(self, block_id: str, name: str | None = None, attrs: dict | None = None,
                     family: str | None = None) -> Block:
        block = self.get_block(block_id)
        if block is None:
            raise KeyError(block_id)
        if name is not None:
            self._exec("update blocks set name=? where id=?", (name, block_id))
        if family is not None:
            self._exec("update blocks set family=? where id=?", (family, block_id))
        if attrs is not None:
            merged = {**block.attrs, **attrs}
            self._exec("update blocks set attrs=? where id=?", (json.dumps(merged), block_id))
        return self.get_block(block_id)  # type: ignore[return-value]

    def delete_block(self, block_id: str) -> None:
        self._exec("delete from blocks where id=?", (block_id,))
        shutil.rmtree(self.block_dir(block_id), ignore_errors=True)

    # ---- runs ----

    def create_run(self, step: str, inputs: dict, settings: dict, backend: str) -> dict:
        run_id = new_id("run")
        (self.home / "runs" / run_id).mkdir(parents=True)
        self._exec(
            "insert into runs values (?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, step, json.dumps(inputs), json.dumps(settings), backend, "queued", None,
             json.dumps([]), now(), None, None),
        )
        return self.get_run(run_id)  # type: ignore[return-value]

    def run_dir(self, run_id: str) -> Path:
        return self.home / "runs" / run_id

    def get_run(self, run_id: str) -> dict | None:
        rows = self._query("select * from runs where id=?", (run_id,))
        return _row_run(rows[0]) if rows else None

    def list_runs(self, limit: int = 100) -> list[dict]:
        rows = self._query("select * from runs order by created_at desc limit ?", (limit,))
        return [_row_run(r) for r in rows]

    def set_run_status(self, run_id: str, status: str, error: str | None = None) -> None:
        if status not in RUN_STATES:
            raise ValueError(status)
        if status == "running":
            self._exec("update runs set status=?, started_at=? where id=?", (status, now(), run_id))
        elif status in ("succeeded", "failed", "cancelled"):
            self._exec(
                "update runs set status=?, error=?, finished_at=? where id=?",
                (status, error, now(), run_id),
            )
        else:
            self._exec("update runs set status=? where id=?", (status, run_id))

    def add_run_output(self, run_id: str, block_id: str) -> None:
        run = self.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        outputs = run["outputs"] + [block_id]
        self._exec("update runs set outputs=? where id=?", (json.dumps(outputs), run_id))

    # ---- events ----

    def add_event(self, run_id: str, kind: str, data: dict) -> int:
        cur = self._exec(
            "insert into events (run_id, kind, data, at) values (?,?,?,?)",
            (run_id, kind, json.dumps(data), now()),
        )
        return int(cur.lastrowid)

    def events(self, run_id: str, after: int = 0, kinds: tuple[str, ...] | None = None) -> list[dict]:
        rows = self._query("select * from events where run_id=? and id>? order by id", (run_id, after))
        out = [
            {"id": r["id"], "kind": r["kind"], "data": json.loads(r["data"]), "at": r["at"]}
            for r in rows
        ]
        if kinds:
            out = [e for e in out if e["kind"] in kinds]
        return out

    # ---- saved compute backends ----

    def save_backend(self, kind: str, name: str, config: dict, backend_id: str | None = None) -> dict:
        backend_id = backend_id or new_id("be")
        self._exec(
            "insert into backends values (?,?,?,?,?) on conflict(id) do update set "
            "name=excluded.name, config=excluded.config",
            (backend_id, kind, name, json.dumps(config), now()),
        )
        return self.get_backend(backend_id)  # type: ignore[return-value]

    def get_backend(self, backend_id: str) -> dict | None:
        rows = self._query("select * from backends where id=?", (backend_id,))
        if not rows:
            return None
        r = rows[0]
        return {"id": r["id"], "kind": r["kind"], "name": r["name"], "config": json.loads(r["config"])}

    def list_backends(self) -> list[dict]:
        rows = self._query("select id from backends order by created_at")
        return [self.get_backend(r["id"]) for r in rows]  # type: ignore[misc]

    def delete_backend(self, backend_id: str) -> None:
        self._exec("delete from backends where id=?", (backend_id,))

    # ---- workspaces ----

    def save_workspace(self, name: str, graph: dict, workspace_id: str | None = None) -> dict:
        workspace_id = workspace_id or new_id("ws")
        self._exec(
            "insert into workspaces values (?,?,?,?) on conflict(id) do update set "
            "name=excluded.name, graph=excluded.graph, updated_at=excluded.updated_at",
            (workspace_id, name, json.dumps(graph), now()),
        )
        return self.get_workspace(workspace_id)  # type: ignore[return-value]

    def get_workspace(self, workspace_id: str) -> dict | None:
        rows = self._query("select * from workspaces where id=?", (workspace_id,))
        if not rows:
            return None
        r = rows[0]
        return {"id": r["id"], "name": r["name"], "graph": json.loads(r["graph"]), "updated_at": r["updated_at"]}

    def list_workspaces(self) -> list[dict]:
        rows = self._query("select id, name, updated_at from workspaces order by updated_at desc")
        return [dict(r) for r in rows]

    def delete_workspace(self, workspace_id: str) -> None:
        self._exec("delete from workspaces where id=?", (workspace_id,))


def _row_block(r: sqlite3.Row) -> Block:
    return Block(
        id=r["id"], type=r["type"], name=r["name"], family=r["family"],
        attrs=json.loads(r["attrs"]), source=json.loads(r["source"]),
        path=r["path"], created_at=r["created_at"],
    )


def _row_run(r: sqlite3.Row) -> dict:
    return {
        "id": r["id"], "step": r["step"], "inputs": json.loads(r["inputs"]),
        "settings": json.loads(r["settings"]), "backend": r["backend"], "status": r["status"],
        "error": r["error"], "outputs": json.loads(r["outputs"]), "created_at": r["created_at"],
        "started_at": r["started_at"], "finished_at": r["finished_at"],
    }
