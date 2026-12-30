"""The control server: block library, workspaces, run planning and launching, live progress.

It never trains anything itself. Runs execute in workers started by a backend, and the
workers report back through the /api/worker endpoints, the same way whether they run on
this computer or elsewhere.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .backends.base import Backend
from .backends.local import LocalBackend
from .blocks import BLOCK_TYPES, DATASET_FORMATS, Block
from .families import text
from .families.text_data import FormatError, preview, read_upload, write_dataset
from .steps import STEPS
from .store import Store

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


class PlanRequest(BaseModel):
    step: str
    inputs: dict[str, str] = Field(default_factory=dict)  # slot -> block id
    settings: dict[str, Any] = Field(default_factory=dict)
    backend: str = "local"


class ArchitectureRequest(BaseModel):
    name: str = "New architecture"
    layers: int = Field(8, ge=1, le=200)
    width: int = Field(512, ge=16, le=32768)
    heads: int = Field(8, ge=1, le=256)
    context: int = Field(512, ge=16, le=131072)
    ffn: int | None = Field(None, ge=16)


class BlockPatch(BaseModel):
    name: str | None = None


class WorkspaceBody(BaseModel):
    name: str
    graph: dict[str, Any]


class StatusBody(BaseModel):
    status: str
    error: str | None = None


class EventsBody(BaseModel):
    events: list[dict[str, Any]]


class NewBlockBody(BaseModel):
    type: str
    name: str
    family: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)
    source: dict[str, Any] | None = None


class AttrsBody(BaseModel):
    attrs: dict[str, Any]


def create_app(home: Path | None = None, server_url: str | None = None, backends: dict[str, Backend] | None = None) -> FastAPI:
    store = Store(home)
    backends = backends or {"local": LocalBackend(store.home)}
    stop_requests: set[str] = set()
    app = FastAPI(title="Workbench")
    app.state.store = store
    app.state.backends = backends
    app.state.server_url = server_url or os.environ.get("WORKBENCH_URL", "http://127.0.0.1:8765")

    def block_or_404(block_id: str) -> Block:
        block = store.get_block(block_id)
        if block is None:
            raise HTTPException(404, f"No block {block_id}")
        return block

    def backend_or_400(name: str) -> Backend:
        if name not in backends:
            raise HTTPException(400, f"Unknown backend {name!r}")
        return backends[name]

    def resolve(inputs: dict[str, str]) -> dict[str, Block]:
        return {slot: block_or_404(bid) for slot, bid in inputs.items() if bid}

    def make_plan(req: PlanRequest):
        step = STEPS.get(req.step)
        if step is None:
            raise HTTPException(404, f"No step {req.step!r}")
        inputs = resolve(req.inputs)
        return step, inputs, step.plan(inputs, req.settings, backend_or_400(req.backend).info())

    # ---- reference data ----

    @app.get("/api/meta")
    def meta():
        return {"block_types": BLOCK_TYPES, "dataset_formats": DATASET_FORMATS}

    @app.get("/api/backends")
    def list_backends():
        return [b.info().to_dict() for b in backends.values()]

    @app.get("/api/steps")
    def list_steps():
        return [s.describe() for s in STEPS.values()]

    @app.post("/api/steps/{kind}/describe")
    def describe_step(kind: str, inputs: dict[str, str]):
        step = STEPS.get(kind)
        if step is None:
            raise HTTPException(404, f"No step {kind!r}")
        return step.describe(resolve(inputs))

    @app.post("/api/plan")
    def plan(req: PlanRequest):
        _, _, p = make_plan(req)
        return p.to_dict()

    # ---- blocks ----

    @app.get("/api/blocks")
    def list_blocks(type: str | None = None):
        return [b.to_dict() for b in store.list_blocks(type)]

    @app.get("/api/blocks/{block_id}")
    def get_block(block_id: str):
        return block_or_404(block_id).to_dict()

    @app.patch("/api/blocks/{block_id}")
    def patch_block(block_id: str, body: BlockPatch):
        block_or_404(block_id)
        return store.update_block(block_id, name=body.name).to_dict()

    @app.delete("/api/blocks/{block_id}")
    def delete_block(block_id: str):
        block_or_404(block_id)
        store.delete_block(block_id)
        return {"ok": True}

    @app.get("/api/blocks/{block_id}/preview")
    def block_preview(block_id: str, n: int = 5):
        block = block_or_404(block_id)
        if block.type == "dataset":
            return {"rows": preview(Path(block.path), n)}
        if block.type == "report" and (Path(block.path) / "samples.json").exists():
            import json

            return {"samples": json.loads((Path(block.path) / "samples.json").read_text())}
        files = sorted(p.name for p in Path(block.path).iterdir()) if block.path else []
        return {"files": files}

    @app.get("/api/blocks/{block_id}/uses")
    def block_uses(block_id: str):
        """Every step slot this block could fill, with a plain reason when it can't."""
        block = block_or_404(block_id)
        out = []
        for step in STEPS.values():
            for slot in step.slots:
                if block.type not in slot.accepts:
                    continue
                reason = None
                if (block.family or "text") != "text":
                    reason = f"{step.label} for {block.family} models is coming in a later milestone."
                out.append({"step": step.kind, "label": step.label, "slot": slot.name, "slot_label": slot.label,
                            "summary": step.summary, "reason": reason})
        return out

    @app.get("/api/blocks/{block_id}/download")
    def download_block(block_id: str):
        block = block_or_404(block_id)
        folder = Path(block.path)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(folder.rglob("*")):
                if f.is_file() and ".cache" not in f.parts:
                    z.write(f, f.relative_to(folder))
        buf.seek(0)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in block.name)
        return StreamingResponse(buf, media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{safe}.zip"'})

    @app.post("/api/blocks/upload")
    async def upload_dataset(file: UploadFile = File(...), name: str = Form(""), format: str = Form("")):
        data = await file.read()
        try:
            rows = read_upload(file.filename or "data.txt", data)
            block_id, path = store.new_block_dir()
            attrs = write_dataset(path, rows, format or None)
        except FormatError as e:
            raise HTTPException(400, str(e)) from e
        except Exception as e:  # leave no half-made folders behind
            raise HTTPException(400, f"Couldn't read that file: {e}") from e
        block = store.add_block("dataset", name or Path(file.filename or "data").stem, "text", attrs,
                                {"kind": "upload", "filename": file.filename}, block_id=block_id)
        return block.to_dict()

    @app.post("/api/blocks/architecture")
    def new_architecture(req: ArchitectureRequest):
        if req.width % req.heads:
            raise HTTPException(400, "Width must divide evenly by the number of attention heads.")
        if (req.width // req.heads) % 2:
            raise HTTPException(400, "Width divided by heads must be an even number.")
        attrs = req.model_dump(exclude={"name"})
        attrs["ffn"] = req.ffn or text.default_ffn(req.width)
        return store.add_block("architecture", req.name, "text", attrs).to_dict()

    # ---- runs ----

    @app.post("/api/runs")
    def start_run(req: PlanRequest):
        step, inputs, p = make_plan(req)
        if not p.ok:
            raise HTTPException(400, {"message": "This step can't run yet.", "plan": p.to_dict()})
        run = store.create_run(step.kind, req.inputs, p.settings, req.backend)
        store.add_event(run["id"], "plan", p.to_dict())
        backend_or_400(req.backend).launch(run["id"], app.state.server_url)
        return store.get_run(run["id"])

    @app.get("/api/runs")
    def list_runs():
        return store.list_runs()

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"No run {run_id}")
        return run

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str, after: int = 0):
        return store.events(run_id, after)

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        run = get_run(run_id)
        if run["status"] in ("queued", "running"):
            stop_requests.add(run_id)
            store.add_event(run_id, "log", {"message": "Stop requested."})
        return {"ok": True}

    # ---- workspaces ----

    @app.get("/api/workspaces")
    def list_workspaces():
        return store.list_workspaces()

    @app.post("/api/workspaces")
    def create_workspace(body: WorkspaceBody):
        return store.save_workspace(body.name, body.graph)

    @app.get("/api/workspaces/{workspace_id}")
    def get_workspace(workspace_id: str):
        ws = store.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(404, "No such workspace")
        return ws

    @app.put("/api/workspaces/{workspace_id}")
    def save_workspace(workspace_id: str, body: WorkspaceBody):
        return store.save_workspace(body.name, body.graph, workspace_id)

    @app.delete("/api/workspaces/{workspace_id}")
    def delete_workspace(workspace_id: str):
        store.delete_workspace(workspace_id)
        return {"ok": True}

    # ---- worker callbacks ----

    @app.get("/api/worker/runs/{run_id}")
    def worker_run(run_id: str):
        run = get_run(run_id)
        blocks = {slot: block_or_404(bid).to_dict() for slot, bid in run["inputs"].items() if bid}
        return {"run": run, "inputs": blocks, "backend": backend_or_400(run["backend"]).info().to_dict()}

    @app.get("/api/worker/blocks/{block_id}")
    def worker_block(block_id: str):
        return block_or_404(block_id).to_dict()

    @app.post("/api/worker/runs/{run_id}/status")
    def worker_status(run_id: str, body: StatusBody):
        get_run(run_id)
        store.set_run_status(run_id, body.status, body.error)
        if body.status in ("failed", "cancelled"):
            # Outputs of a run that didn't finish are incomplete; don't leave them in the library.
            for block_id in store.get_run(run_id)["outputs"]:
                store.delete_block(block_id)
        if body.status in ("succeeded", "failed", "cancelled"):
            stop_requests.discard(run_id)
        store.add_event(run_id, "status", {"status": body.status, "error": body.error})
        return {"ok": True}

    @app.post("/api/worker/runs/{run_id}/events")
    def worker_events(run_id: str, body: EventsBody):
        for e in body.events:
            store.add_event(run_id, e.get("kind", "log"), e.get("data", {}))
        return {"stop": run_id in stop_requests}

    @app.get("/api/worker/runs/{run_id}/stop")
    def worker_stop(run_id: str):
        return {"stop": run_id in stop_requests}

    @app.post("/api/worker/runs/{run_id}/blocks")
    def worker_new_block(run_id: str, body: NewBlockBody):
        get_run(run_id)
        source = body.source or {"kind": "run", "run_id": run_id}
        source.setdefault("run_id", run_id)
        block = store.add_block(body.type, body.name, body.family, body.attrs, source)
        store.add_run_output(run_id, block.id)
        return block.to_dict()

    @app.patch("/api/worker/blocks/{block_id}")
    def worker_patch_block(block_id: str, body: AttrsBody):
        block_or_404(block_id)
        return store.update_block(block_id, attrs=body.attrs).to_dict()

    # ---- the web app ----

    if WEB_DIST.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            return FileResponse(WEB_DIST / "index.html")

    return app
