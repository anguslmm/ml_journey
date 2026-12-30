"""SQLite-backed Typed Artifact Registry, Lineage DAG, Run Store, Remote Workers, and Telemetry Store."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lathe.config import get_db_path
from lathe.schemas import ArtifactCategory, ArtifactRecord, MetricPoint, RunRecord


def _now() -> str:
    return datetime.now(UTC).isoformat()


class LatheRegistry:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    subtype TEXT NOT NULL,
                    modality TEXT NOT NULL DEFAULT 'llm',
                    format TEXT NOT NULL,
                    uri TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    parent_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    experiment TEXT NOT NULL DEFAULT 'default',
                    notes TEXT NOT NULL DEFAULT '',
                    starred INTEGER NOT NULL DEFAULT 0,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    operation TEXT NOT NULL,
                    status TEXT NOT NULL,
                    driver TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    output_artifact_id TEXT,
                    error TEXT,
                    diagnostics_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    train_loss REAL,
                    eval_loss REAL,
                    learning_rate REAL,
                    grad_norm REAL,
                    tokens_per_sec REAL,
                    memory_gb REAL,
                    sample_output TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_metrics_run_step ON metrics(run_id, step);

                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY,
                    model_artifact_id TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    ttft_ms REAL,
                    latency_ms REAL,
                    tokens_generated INTEGER,
                    flagged INTEGER NOT NULL DEFAULT 0,
                    flag_reason TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    driver TEXT NOT NULL,
                    gpu_name TEXT NOT NULL,
                    vram_gb REAL NOT NULL DEFAULT 16.0,
                    status TEXT NOT NULL DEFAULT 'idle',
                    current_run_id TEXT,
                    last_seen TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for existing .lathe/lathe.sqlite3 databases
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(runs)").fetchall()}
            if "experiment" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN experiment TEXT NOT NULL DEFAULT 'default'")
            if "notes" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN notes TEXT NOT NULL DEFAULT ''")
            if "starred" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN starred INTEGER NOT NULL DEFAULT 0")
            if "tags_json" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'")

    # ---------- Artifacts ----------
    def register_artifact(
        self,
        *,
        name: str,
        category: ArtifactCategory,
        subtype: str,
        format: str,
        uri: str,
        size_bytes: int = 0,
        modality: str = "llm",
        metadata: dict[str, Any] | None = None,
        parent_ids: list[str] | None = None,
        artifact_id: str | None = None,
    ) -> ArtifactRecord:
        aid = artifact_id or f"art_{uuid.uuid4().hex[:10]}"
        rec = ArtifactRecord(
            id=aid,
            name=name,
            category=category,
            subtype=subtype,
            modality=modality,
            format=format,
            uri=uri,
            size_bytes=size_bytes,
            metadata=metadata or {},
            parent_ids=parent_ids or [],
            created_at=_now(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO artifacts
                (id, name, category, subtype, modality, format, uri, size_bytes, metadata_json, parent_ids_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.name,
                    rec.category.value,
                    rec.subtype,
                    rec.modality,
                    rec.format,
                    rec.uri,
                    rec.size_bytes,
                    json.dumps(rec.metadata),
                    json.dumps(rec.parent_ids),
                    rec.created_at,
                ),
            )
        return rec

    def _row_to_artifact(self, row: sqlite3.Row) -> ArtifactRecord:
        return ArtifactRecord(
            id=row["id"],
            name=row["name"],
            category=ArtifactCategory(row["category"]),
            subtype=row["subtype"],
            modality=row["modality"],
            format=row["format"],
            uri=row["uri"],
            size_bytes=row["size_bytes"],
            metadata=json.loads(row["metadata_json"]),
            parent_ids=json.loads(row["parent_ids_json"]),
            created_at=row["created_at"],
        )

    def list_artifacts(self, category: str | None = None) -> list[ArtifactRecord]:
        with self._connect() as conn:
            if category and category != "all":
                rows = conn.execute(
                    "SELECT * FROM artifacts WHERE category = ? ORDER BY created_at DESC",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM artifacts ORDER BY created_at DESC").fetchall()
        return [self._row_to_artifact(r) for r in rows]

    def get_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
        return self._row_to_artifact(row) if row else None

    def delete_artifact(self, artifact_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM artifacts WHERE id = ?", (artifact_id,))
            return cur.rowcount > 0

    # ---------- Runs & Experiments ----------
    def create_run(
        self,
        *,
        name: str,
        operation: str,
        driver: str,
        spec: dict[str, Any],
        experiment: str = "default",
        notes: str = "",
        tags: list[str] | None = None,
        run_id: str | None = None,
        status: str = "queued",
    ) -> RunRecord:
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        now = _now()
        exp_clean = (experiment or "default").strip() or "default"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs
                (id, name, experiment, notes, starred, tags_json, operation, status, driver, spec_json, output_artifact_id, error, diagnostics_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, NULL, NULL, '[]', ?, ?)
                """,
                (rid, name, exp_clean, notes, json.dumps(tags or []), operation, status, driver, json.dumps(spec), now, now),
            )
        return self.get_run(rid)  # type: ignore

    def update_run_meta(
        self,
        run_id: str,
        *,
        experiment: str | None = None,
        notes: str | None = None,
        starred: bool | None = None,
        tags: list[str] | None = None,
    ) -> RunRecord | None:
        fields: list[str] = ["updated_at = ?"]
        vals: list[Any] = [_now()]
        if experiment is not None:
            fields.append("experiment = ?")
            vals.append(experiment.strip() or "default")
        if notes is not None:
            fields.append("notes = ?")
            vals.append(notes)
        if starred is not None:
            fields.append("starred = ?")
            vals.append(1 if starred else 0)
        if tags is not None:
            fields.append("tags_json = ?")
            vals.append(json.dumps(tags))
        vals.append(run_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE id = ?", vals)
        return self.get_run(run_id)

    def summarize_run(self, run: RunRecord) -> dict[str, Any]:
        metrics = self.get_metrics(run.id)
        t_losses = [m.train_loss for m in metrics if m.train_loss is not None]
        e_losses = [m.eval_loss for m in metrics if m.eval_loss is not None]
        tps_vals = [m.tokens_per_sec for m in metrics if m.tokens_per_sec is not None]
        mem_vals = [m.memory_gb for m in metrics if m.memory_gb is not None]
        best_eval = min(e_losses) if e_losses else None
        ppl = round(math.exp(min(best_eval, 20.0)), 2) if (best_eval is not None and best_eval >= 0 and run.operation in {"pretrain", "chat_sft", "finetune_lora"}) else None
        return {
            **run.model_dump(),
            "summary": {
                "steps": metrics[-1].step if metrics else 0,
                "latest_train_loss": t_losses[-1] if t_losses else None,
                "best_eval_loss": best_eval,
                "perplexity": ppl,
                "avg_tps": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else None,
                "peak_memory_gb": max(mem_vals) if mem_vals else None,
            },
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        runs = self.list_runs()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in runs:
            grouped.setdefault(r.experiment, []).append(self.summarize_run(r))
        out = []
        for exp_name, items in grouped.items():
            evals = [x["summary"]["best_eval_loss"] for x in items if x["summary"]["best_eval_loss"] is not None]
            trains = [x["summary"]["latest_train_loss"] for x in items if x["summary"]["latest_train_loss"] is not None]
            out.append(
                {
                    "name": exp_name,
                    "run_count": len(items),
                    "running_count": sum(1 for x in items if x["status"] in {"running", "queued", "queued_remote"}),
                    "best_eval_loss": min(evals) if evals else None,
                    "best_train_loss": min(trains) if trains else None,
                    "updated_at": items[0]["updated_at"],
                    "runs": items,
                }
            )
        return sorted(out, key=lambda e: e["updated_at"], reverse=True)

    def compare_runs(self, run_ids: list[str]) -> dict[str, Any]:
        selected: list[dict[str, Any]] = []
        all_params: dict[str, list[Any]] = {}
        for rid in run_ids:
            r = self.get_run(rid)
            if not r:
                continue
            item = self.summarize_run(r)
            item["metrics"] = [m.model_dump() for m in self.get_metrics(rid)]
            flat_cfg: dict[str, Any] = {
                "operation": r.operation,
                "driver": r.driver,
                **{f"in.{k}": v for k, v in r.spec.get("inputs", {}).items()},
                **{k: v for k, v in r.spec.get("hyperparams", {}).items() if not isinstance(v, (dict, list))},
            }
            item["flat_config"] = flat_cfg
            for k in flat_cfg:
                all_params.setdefault(k, [])
            selected.append(item)

        diff_keys: list[str] = []
        same_keys: list[str] = []
        for k in sorted(all_params.keys()):
            vals = [json.dumps(it["flat_config"].get(k), sort_keys=True) for it in selected]
            if len(set(vals)) > 1:
                diff_keys.append(k)
            else:
                same_keys.append(k)

        return {"runs": selected, "diff_keys": diff_keys, "same_keys": same_keys}

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        output_artifact_id: str | None = None,
        error: str | None = None,
        diagnostics: list[dict[str, Any]] | None = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        vals: list[Any] = [_now()]
        if status is not None:
            fields.append("status = ?")
            vals.append(status)
        if output_artifact_id is not None:
            fields.append("output_artifact_id = ?")
            vals.append(output_artifact_id)
        if error is not None:
            fields.append("error = ?")
            vals.append(error)
        if diagnostics is not None:
            fields.append("diagnostics_json = ?")
            vals.append(json.dumps(diagnostics))
        vals.append(run_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE id = ?", vals)

    def _row_to_run(self, row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"],
            name=row["name"],
            experiment=row["experiment"] if "experiment" in row.keys() else "default",
            notes=row["notes"] if "notes" in row.keys() else "",
            starred=bool(row["starred"]) if "starred" in row.keys() else False,
            tags=json.loads(row["tags_json"]) if "tags_json" in row.keys() else [],
            operation=row["operation"],
            status=row["status"],
            driver=row["driver"],
            spec=json.loads(row["spec_json"]),
            output_artifact_id=row["output_artifact_id"],
            error=row["error"],
            diagnostics=json.loads(row["diagnostics_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_runs(self) -> list[RunRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [self._row_to_run(r) for r in rows]

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row else None

    def claim_next_remote_run(self, driver: str, worker_id: str) -> RunRecord | None:
        """Atomically claim the oldest queued remote job matching a worker driver."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM runs
                WHERE status = 'queued_remote' AND (driver = ? OR ? = 'any')
                ORDER BY created_at ASC LIMIT 1
                """,
                (driver, driver),
            ).fetchone()
            if not row:
                return None
            now = _now()
            conn.execute(
                "UPDATE runs SET status = 'running', updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            conn.execute(
                "UPDATE workers SET status = 'busy', current_run_id = ?, last_seen = ? WHERE id = ?",
                (row["id"], now, worker_id),
            )
        return self.get_run(row["id"])

    # ---------- Metrics ----------
    def add_metric(self, point: MetricPoint) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics
                (run_id, step, train_loss, eval_loss, learning_rate, grad_norm, tokens_per_sec, memory_gb, sample_output, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    point.run_id,
                    point.step,
                    point.train_loss,
                    point.eval_loss,
                    point.learning_rate,
                    point.grad_norm,
                    point.tokens_per_sec,
                    point.memory_gb,
                    point.sample_output,
                    point.created_at,
                ),
            )

    def get_metrics(self, run_id: str) -> list[MetricPoint]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM metrics WHERE run_id = ? ORDER BY step ASC, id ASC",
                (run_id,),
            ).fetchall()
        return [
            MetricPoint(
                run_id=r["run_id"],
                step=r["step"],
                train_loss=r["train_loss"],
                eval_loss=r["eval_loss"],
                learning_rate=r["learning_rate"],
                grad_norm=r["grad_norm"],
                tokens_per_sec=r["tokens_per_sec"],
                memory_gb=r["memory_gb"],
                sample_output=r["sample_output"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ---------- Serving Traces ----------
    def add_trace(
        self,
        *,
        model_artifact_id: str,
        prompt: str,
        response: str,
        ttft_ms: float,
        latency_ms: float,
        tokens_generated: int,
    ) -> dict[str, Any]:
        tid = f"tr_{uuid.uuid4().hex[:8]}"
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traces
                (id, model_artifact_id, prompt, response, ttft_ms, latency_ms, tokens_generated, flagged, flag_reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
                """,
                (tid, model_artifact_id, prompt, response, ttft_ms, latency_ms, tokens_generated, now),
            )
        return {
            "id": tid,
            "model_artifact_id": model_artifact_id,
            "prompt": prompt,
            "response": response,
            "ttft_ms": ttft_ms,
            "latency_ms": latency_ms,
            "tokens_generated": tokens_generated,
            "flagged": False,
            "flag_reason": None,
            "created_at": now,
        }

    def list_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "model_artifact_id": r["model_artifact_id"],
                "prompt": r["prompt"],
                "response": r["response"],
                "ttft_ms": r["ttft_ms"],
                "latency_ms": r["latency_ms"],
                "tokens_generated": r["tokens_generated"],
                "flagged": bool(r["flagged"]),
                "flag_reason": r["flag_reason"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def flag_trace(self, trace_id: str, flagged: bool, reason: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE traces SET flagged = ?, flag_reason = ? WHERE id = ?",
                (1 if flagged else 0, reason, trace_id),
            )

    # ---------- Remote Compute Workers (Colab / Modal / SSH CUDA) ----------
    def register_worker(
        self,
        *,
        name: str,
        driver: str,
        gpu_name: str,
        vram_gb: float,
        worker_id: str | None = None,
    ) -> dict[str, Any]:
        wid = worker_id or f"wrk_{uuid.uuid4().hex[:8]}"
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workers
                (id, name, driver, gpu_name, vram_gb, status, current_run_id, last_seen, created_at)
                VALUES (?, ?, ?, ?, ?, 'idle', NULL, ?, ?)
                """,
                (wid, name, driver, gpu_name, vram_gb, now, now),
            )
        return self.get_worker(wid)  # type: ignore

    def heartbeat_worker(self, worker_id: str, status: str | None = None, current_run_id: str | None = None) -> None:
        now = _now()
        with self._connect() as conn:
            if status is not None:
                conn.execute(
                    "UPDATE workers SET last_seen = ?, status = ?, current_run_id = ? WHERE id = ?",
                    (now, status, current_run_id, worker_id),
                )
            else:
                conn.execute("UPDATE workers SET last_seen = ? WHERE id = ?", (now, worker_id))

    def get_worker(self, worker_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
        return dict(r) if r else None

    def list_workers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM workers ORDER BY last_seen DESC").fetchall()
        return [dict(r) for r in rows]
