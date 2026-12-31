"""The control server: block library, workspaces, run planning and launching, live progress.

It never trains anything itself. Runs execute in workers started by a backend, and the
workers report back through the /api/worker endpoints, the same way whether they run on
this computer or elsewhere.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .backends.base import Backend
from .backends.local import LocalBackend
from .backends.remote import SSHBackend
from .backends.runpod import KNOWN_GPUS, RunPodAPI, RunPodBackend
from . import endpoints as eplog
from .blocks import BLOCK_TYPES, DATASET_FORMATS, Block
from .endpoints import Endpoints
from .families import text
from .families.text_data import FormatError, load_rows, preview, read_upload, write_dataset
from .steps import STEPS
from .store import Store

BLOCK_MANIFEST = "workbench-block.json"
WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
PACKAGE_DIR = Path(__file__).resolve().parent
BACKEND_KINDS = {"ssh": SSHBackend, "runpod": RunPodBackend}


class PlanRequest(BaseModel):
    step: str
    inputs: dict[str, str] = Field(default_factory=dict)  # slot -> block id
    settings: dict[str, Any] = Field(default_factory=dict)
    backend: str = "local"


class ArchitectureRequest(BaseModel):
    name: str = "New architecture"
    family: str = "text"
    # text
    layers: int = Field(8, ge=1, le=200)
    width: int = Field(512, ge=8, le=32768)
    heads: int = Field(8, ge=1, le=256)
    context: int = Field(512, ge=16, le=131072)
    ffn: int | None = Field(None, ge=16)
    kv_heads: int | None = Field(None, ge=1, le=256)
    tied: bool = True
    rope_theta: float = Field(10000.0, gt=0)
    vocab: int = Field(8192, ge=16, le=1_000_000)  # only for the estimate; the tokenizer decides
    # image
    resolution: int = Field(32, ge=8, le=1024)
    levels: int = Field(3, ge=1, le=7)
    layers_per_block: int = Field(2, ge=1, le=8)
    attention: bool = True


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
    family: str | None = None


class BackendBody(BaseModel):
    kind: str
    name: str
    config: dict[str, Any] = Field(default_factory=dict)


class KeyBody(BaseModel):
    api_key: str


class GraderBody(BaseModel):
    name: str = "My grader"
    code: str


class RatingBody(BaseModel):
    rating: int


class ToDatasetBody(BaseModel):
    name: str = ""
    only_good: bool = False


GRADER_EXAMPLE = '''def score(prompt, output, answer):
    """Return a number from 0 (wrong) to 1 (right)."""
    return 1.0 if answer.strip().lower() in output.lower() else 0.0
'''


def create_app(home: Path | None = None, server_url: str | None = None, backends: dict[str, Backend] | None = None) -> FastAPI:
    store = Store(home)
    backends = backends or {"local": LocalBackend(store.home)}
    stop_requests: set[str] = set()

    def report(run_id: str, message: str) -> None:
        store.add_event(run_id, "log", {"message": message})

    def fail(run_id: str, message: str) -> None:
        run = store.get_run(run_id)
        if run and run["status"] in ("queued", "running"):
            store.set_run_status(run_id, "failed", message)
            for block_id in run["outputs"]:
                store.delete_block(block_id)
            store.add_event(run_id, "status", {"status": "failed", "error": message})

    def wire(b: Backend) -> Backend:
        b.report = report
        b.fail = fail
        return b

    def make_backend(rec: dict) -> Backend:
        cls = BACKEND_KINDS[rec["kind"]]
        return wire(cls(rec["id"], rec["name"], rec["config"], store.home,
                        save=lambda config, rid=rec["id"], kind=rec["kind"], name=rec["name"]: store.save_backend(kind, name, config, rid)))

    for b in backends.values():
        wire(b)
    for rec in store.list_backends():
        if rec["kind"] in BACKEND_KINDS:
            backends[rec["id"]] = make_backend(rec)

    def watch(run_id: str, backend: Backend) -> None:
        """If a worker's process ends without reporting how the run went, say so on the run."""
        code, tail = backend.wait(run_id)
        run = store.get_run(run_id)
        if run and run["status"] in ("queued", "running"):
            last = next((l for l in reversed(tail.splitlines()) if l.strip()), "")
            if run_id in stop_requests:
                store.set_run_status(run_id, "cancelled")
                for block_id in run["outputs"]:
                    store.delete_block(block_id)
                store.add_event(run_id, "status", {"status": "cancelled", "error": None})
            else:
                fail(run_id, f"The worker stopped unexpectedly (exit code {code}). Last output: {last[:300]}" if last
                     else f"The worker stopped unexpectedly (exit code {code}).")
            if tail:
                report(run_id, tail)
        stop_requests.discard(run_id)

    hosted = Endpoints(store.home)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        hosted.stop_all()

    app = FastAPI(title="Workbench", lifespan=lifespan)
    app.state.store = store
    app.state.endpoints = hosted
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
        return {"block_types": BLOCK_TYPES, "dataset_formats": DATASET_FORMATS, "grader_example": GRADER_EXAMPLE}

    def backend_dict(b: Backend) -> dict:
        return {**b.info().to_dict(), "kind": b.kind or "local", "config": b.public_config()}

    @app.get("/api/backends")
    def list_backends():
        return [backend_dict(b) for b in backends.values()]

    @app.post("/api/backends")
    def add_backend(body: BackendBody):
        if body.kind not in BACKEND_KINDS:
            raise HTTPException(400, f"Unknown kind of compute {body.kind!r}.")
        if body.kind == "ssh" and not body.config.get("host"):
            raise HTTPException(400, "Enter the machine's address.")
        rec = store.save_backend(body.kind, body.name or body.config.get("host") or body.kind, body.config)
        backends[rec["id"]] = make_backend(rec)
        return backend_dict(backends[rec["id"]])

    @app.put("/api/backends/{backend_id}")
    def update_backend(backend_id: str, body: BackendBody):
        rec = store.get_backend(backend_id)
        if rec is None:
            raise HTTPException(404, "No such compute")
        config = {**rec["config"], **{k: v for k, v in body.config.items() if v not in (None, "")}}
        rec = store.save_backend(rec["kind"], body.name or rec["name"], config, backend_id)
        backends[backend_id] = make_backend(rec)
        return backend_dict(backends[backend_id])

    @app.delete("/api/backends/{backend_id}")
    def delete_backend(backend_id: str):
        if backend_id == "local":
            raise HTTPException(400, "This computer can't be removed.")
        store.delete_backend(backend_id)
        backends.pop(backend_id, None)
        return {"ok": True}

    @app.post("/api/backends/{backend_id}/test")
    def test_backend(backend_id: str):
        b = backend_or_400(backend_id)
        try:
            b.test()
        except Exception as e:
            raise HTTPException(400, str(e)) from e
        return backend_dict(b)

    @app.post("/api/runpod/gpus")
    def runpod_gpus(body: KeyBody):
        try:
            return RunPodAPI(body.api_key).gpu_types() or KNOWN_GPUS
        except Exception as e:
            raise HTTPException(400, str(e)) from e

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
        hosted.stop(block_id)
        store.delete_block(block_id)
        return {"ok": True}

    @app.get("/api/blocks/{block_id}/preview")
    def block_preview(block_id: str, n: int = 5):
        block = block_or_404(block_id)
        folder = Path(block.path)
        if block.family == "image" and block.type == "dataset":
            from .families import image

            return image.preview(block)
        if block.family == "multimodal" and block.type == "dataset":
            from .families import multimodal

            return multimodal.preview(block)
        if block.type == "dataset" and block.attrs.get("format") in ("traces", "steps", "labeled"):
            from .families.reasoning import trace_list

            return {"traces": trace_list(load_rows(folder))}
        if block.type == "dataset":
            return {"rows": preview(folder, n)}
        if block.type == "report" and block.attrs.get("kind") in ("rollback_sim", "pareto"):
            return {k: block.attrs[k] for k in ("simulation", "pareto") if k in block.attrs}
        if block.type == "detector":
            return {"results": block.attrs.get("results", {})}
        if block.type == "report" and (folder / "samples.json").exists():
            return {"samples": json.loads((folder / "samples.json").read_text())}
        if block.type == "report" and (folder / "metrics.json").exists():
            examples = json.loads((folder / "examples.json").read_text()) if (folder / "examples.json").exists() else []
            return {"metrics": json.loads((folder / "metrics.json").read_text()), "examples": examples[:200]}
        if block.type == "grader":
            return {"code": (folder / "grader.py").read_text()}
        if block.type == "sae":
            feats = json.loads((folder / "features.json").read_text())
            return {"features": [{**f, "examples": f["examples"][:1]} for f in feats]}
        files = sorted(p.name for p in Path(block.path).iterdir()) if block.path else []
        return {"files": files}

    @app.get("/api/blocks/{block_id}/trace/{index}")
    def block_trace(block_id: str, index: int):
        """One reasoning trace in full, cut into its steps, with any labels."""
        from .families.reasoning import trace_view

        block = block_or_404(block_id)
        rows = load_rows(Path(block.path))
        if not 0 <= index < len(rows):
            raise HTTPException(404, "No such trace.")
        return trace_view(rows[index])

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
                fam = block.family or "text"
                if block.family is not None and fam not in step.families:
                    reason = f"{step.label} works with {' and '.join(step.families)} models so far."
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
            # Lets Upload rebuild this exact block on another workbench.
            z.writestr(BLOCK_MANIFEST, json.dumps({"type": block.type, "name": block.name, "family": block.family,
                                                   "attrs": block.attrs, "source": block.source}))
        buf.seek(0)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in block.name)
        return StreamingResponse(buf, media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{safe}.zip"'})

    @app.post("/api/blocks/upload")
    async def upload_dataset(file: UploadFile = File(...), name: str = Form(""), format: str = Form("")):
        data = await file.read()
        from .families import image

        if data[:2] == b"PK":
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    if BLOCK_MANIFEST in z.namelist():
                        return restore_block(z, name)
            except zipfile.BadZipFile:
                pass
        try:
            pictures = image.is_image_zip(file.filename or "", data)
        except Exception as e:
            raise HTTPException(400, f"Couldn't open that zip: {e}") from e
        if pictures:
            from .families import multimodal

            block_id, path = store.new_block_dir()
            if multimodal.zip_has_conversations(data):
                try:
                    attrs = multimodal.write_dataset(path, multimodal.read_zip(data, path))
                except Exception as e:
                    shutil.rmtree(path, ignore_errors=True)
                    raise HTTPException(400, str(e)) from e
                return store.add_block("dataset", name or Path(file.filename or "pictures").stem, "multimodal", attrs,
                                       {"kind": "upload", "filename": file.filename}, block_id=block_id).to_dict()
            try:
                attrs = image.write_image_dataset(path, image.read_image_zip(data, path))
            except Exception as e:
                shutil.rmtree(path, ignore_errors=True)
                raise HTTPException(400, str(e)) from e
            return store.add_block("dataset", name or Path(file.filename or "images").stem, "image", attrs,
                                   {"kind": "upload", "filename": file.filename}, block_id=block_id).to_dict()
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

    def restore_block(z: zipfile.ZipFile, name: str) -> dict:
        """A block downloaded from a workbench, with its type, settings and files as they were."""
        meta = json.loads(z.read(BLOCK_MANIFEST))
        block_id, path = store.new_block_dir()
        root = path.resolve()
        try:
            for info in z.infolist():
                if info.is_dir() or info.filename == BLOCK_MANIFEST:
                    continue
                dest = (path / info.filename).resolve()
                if root not in dest.parents:
                    raise HTTPException(400, "That zip has files outside its own folder.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(info))
        except Exception:
            shutil.rmtree(path, ignore_errors=True)
            raise
        source = {**(meta.get("source") or {}), "uploaded": True}
        return store.add_block(meta["type"], name or meta["name"], meta.get("family"), meta.get("attrs") or {},
                               source, block_id=block_id).to_dict()

    @app.post("/api/blocks/grader")
    def new_grader(body: GraderBody):
        import ast

        try:
            tree = ast.parse(body.code)
        except SyntaxError as e:
            raise HTTPException(400, f"Line {e.lineno}: {e.msg}.") from e
        if not any(isinstance(n, ast.FunctionDef) and n.name == "score" for n in tree.body):
            raise HTTPException(400, "Define a function score(prompt, output, answer) that returns a number from 0 to 1.")
        block_id, path = store.new_block_dir()
        (path / "grader.py").write_text(body.code)
        return store.add_block("grader", body.name, None, {"lines": body.code.count("\n") + 1}, block_id=block_id).to_dict()

    @app.get("/api/blocks/{block_id}/features/{feature}")
    def sae_feature(block_id: str, feature: int):
        b = block_or_404(block_id)
        feats = json.loads((Path(b.path) / "features.json").read_text())
        found = next((f for f in feats if f["id"] == feature), None)
        if found is None:
            raise HTTPException(404, f"Feature {feature} never fired on the text it was trained on.")
        return found

    # ---- looking inside: a model loaded in its own process ----

    @app.post("/api/inspect/{block_id}/open")
    def inspect_open(block_id: str):
        b = block_or_404(block_id)
        if b.type not in ("weights", "adapter", "endpoint"):
            raise HTTPException(400, "Only models can be looked inside.")
        if b.family not in (None, "text"):
            raise HTTPException(400, "Looking inside works for text models so far.")
        hosted.start(b)
        return hosted.status(b)

    @app.get("/api/inspect/{block_id}")
    def inspect_status(block_id: str):
        b = block_or_404(block_id)
        st = hosted.status(b)
        if st["state"] == "running":
            try:
                st["info"] = httpx.get(f"{st['url']}/inspect/info", timeout=5).json()
            except httpx.HTTPError:
                pass
        st["saes"] = [x.to_dict() for x in store.list_blocks("sae") if x.attrs.get("model_id") == block_id]
        return st

    @app.post("/api/inspect/{block_id}/close")
    def inspect_close(block_id: str):
        b = block_or_404(block_id)
        if b.type != "endpoint":
            hosted.stop(b.id)
        return {"ok": True}

    @app.get("/api/reports/compare")
    def compare_reports(data_id: str):
        """Every evaluation on one dataset, best first, for comparing models."""
        reports = [b for b in store.list_blocks("report") if b.attrs.get("kind") == "eval" and b.attrs.get("data_id") == data_id]
        def key(b):
            m = b.attrs.get("metrics", {})
            return -m["score"] if "score" in m else m.get("loss", 1e9)
        return [b.to_dict() for b in sorted(reports, key=key)]

    # ---- endpoints ----

    def endpoint_or_404(block_id: str) -> Block:
        b = block_or_404(block_id)
        if b.type != "endpoint":
            raise HTTPException(400, f"{b.name} isn't an endpoint.")
        return b

    @app.get("/api/endpoints/{block_id}")
    def endpoint_status(block_id: str):
        b = endpoint_or_404(block_id)
        return {**hosted.status(b), "stats": eplog.stats(b)}

    @app.post("/api/endpoints/{block_id}/start")
    def endpoint_start(block_id: str):
        b = endpoint_or_404(block_id)
        if store.get_block(b.attrs.get("model_id", "")) is None:
            raise HTTPException(400, "This endpoint's model was deleted.")
        hosted.start(b)
        return hosted.status(b)

    @app.post("/api/endpoints/{block_id}/stop")
    def endpoint_stop(block_id: str):
        b = endpoint_or_404(block_id)
        hosted.stop(b.id)
        return hosted.status(b)

    @app.post("/api/endpoints/{block_id}/chat")
    def endpoint_chat(block_id: str, body: dict):
        b = endpoint_or_404(block_id)
        url = hosted.url(b.id)
        if url is None:
            raise HTTPException(400, "Start the endpoint first.")
        r = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=600)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail") or r.text
            except ValueError:
                detail = r.text
            raise HTTPException(r.status_code, str(detail)[:500])
        return r.json()

    @app.post("/api/endpoints/{block_id}/inspect/{what}")
    def endpoint_inspect(block_id: str, what: str, body: dict):
        b = block_or_404(block_id)
        url = hosted.url(b.id)
        if url is None:
            raise HTTPException(400, "The model isn't loaded. Open it again.")
        r = httpx.post(f"{url}/inspect/{what}", json=body, timeout=1200)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise HTTPException(r.status_code, str(detail)[:800])
        return r.json()

    @app.get("/api/endpoints/{block_id}/requests")
    def endpoint_requests(block_id: str, limit: int = 50, offset: int = 0):
        return eplog.requests(endpoint_or_404(block_id), limit, offset)

    @app.post("/api/endpoints/{block_id}/requests/{request_id}/rating")
    def endpoint_rate(block_id: str, request_id: str, body: RatingBody):
        eplog.rate(endpoint_or_404(block_id), request_id, max(-1, min(1, body.rating)))
        return {"ok": True}

    @app.post("/api/endpoints/{block_id}/to-dataset")
    def endpoint_to_dataset(block_id: str, body: ToDatasetBody):
        b = endpoint_or_404(block_id)
        rows = eplog.conversations(b, body.only_good)
        if not rows:
            raise HTTPException(400, "There are no conversations to use yet." if not body.only_good
                                else "No replies are marked good yet.")
        if b.family == "multimodal":
            from .families import multimodal

            seen = []
            for r in rows:
                pics = [p for m in r["messages"] for p in m.get("images", [])]
                if pics:
                    seen.append({"image": pics[0], "messages": [{"role": m["role"], "content": m["content"]} for m in r["messages"]]})
            if not seen:
                raise HTTPException(400, "None of these conversations has a picture to learn from.")
            new_id, path = store.new_block_dir()
            (path / "images").mkdir()
            for i, r in enumerate(seen):
                rel = f"images/{i:05d}.png"
                shutil.copy(Path(b.path) / r["image"], path / rel)
                r["image"] = rel
            attrs = multimodal.write_dataset(path, seen)
            return store.add_block("dataset", body.name or f"Conversations with {b.name}", "multimodal", attrs,
                                   {"kind": "run", "from_endpoint": b.id}, block_id=new_id).to_dict()
        for r in rows:
            r["messages"] = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        new_id, path = store.new_block_dir()
        attrs = write_dataset(path, rows, "chat")
        return store.add_block("dataset", body.name or f"Conversations with {b.name}", "text", attrs,
                               {"kind": "run", "from_endpoint": b.id}, block_id=new_id).to_dict()

    @app.get("/api/blocks/{block_id}/file")
    def block_file(block_id: str, path: str):
        """One file from inside a block, such as an image, never anything outside it."""
        b = block_or_404(block_id)
        root = Path(b.path).resolve()
        target = (root / path).resolve()
        if root not in target.parents or not target.is_file():
            raise HTTPException(404, "No such file in this block.")
        return FileResponse(target)

    @app.post("/api/architecture/describe")
    def describe_architecture(req: ArchitectureRequest):
        """Parameter count and any problem, for designing a shape before making it."""
        problem = architecture_problem(req)
        if problem:
            return {"ok": False, "problem": problem}
        if req.family == "image":
            from .families import image

            a = req.model_dump(include={"resolution", "width", "levels", "layers_per_block", "attention"})
            cfg = image.unet_config(a)
            return {"ok": True, "params": image.count_arch_params(a), "channels": cfg["block_out_channels"],
                    "blocks": cfg["down_block_types"]}
        a = req.model_dump(include={"layers", "width", "heads", "context", "ffn", "kv_heads", "tied"})
        a["ffn"] = req.ffn or text.default_ffn(req.width)
        out = text.shape_breakdown(a, req.vocab)
        # Memory: weights alone to run it; weights, gradients and Adam's two moments to train it, plus
        # the cache of keys and values that grows with context.
        kv = req.kv_heads or req.heads
        cache = 2 * req.layers * req.context * kv * (req.width // req.heads) * 2
        out["memory"] = {"run_gb": out["params"] * 2 / 1e9 + cache / 1e9, "train_gb": out["params"] * 16 / 1e9,
                         "cache_gb": cache / 1e9}
        return {"ok": True, **out}

    def architecture_problem(req: ArchitectureRequest) -> str | None:
        if req.family == "image":
            from .families import image

            return image.check_arch(req.model_dump())
        if req.family != "text":
            return f"No architectures for {req.family} models yet."
        if req.width % req.heads:
            return "Width must divide evenly by the number of attention heads."
        if (req.width // req.heads) % 2:
            return "Width divided by heads must be an even number."
        if req.kv_heads and req.heads % req.kv_heads:
            return "Attention heads must divide evenly by the key-value heads."
        return None

    @app.post("/api/blocks/architecture")
    def new_architecture(req: ArchitectureRequest):
        problem = architecture_problem(req)
        if problem:
            raise HTTPException(400, problem)
        if req.family == "image":
            attrs = req.model_dump(include={"resolution", "width", "levels", "layers_per_block", "attention"})
            from .families import image

            attrs["params"] = image.count_arch_params(attrs)
            return store.add_block("architecture", req.name, "image", attrs).to_dict()
        if req.width % req.heads:
            raise HTTPException(400, "Width must divide evenly by the number of attention heads.")
        if (req.width // req.heads) % 2:
            raise HTTPException(400, "Width divided by heads must be an even number.")
        attrs = req.model_dump(include={"layers", "width", "heads", "context", "ffn", "kv_heads", "tied", "rope_theta"})
        attrs["ffn"] = req.ffn or text.default_ffn(req.width)
        attrs["kv_heads"] = req.kv_heads or req.heads
        return store.add_block("architecture", req.name, "text", attrs).to_dict()

    # ---- runs ----

    @app.post("/api/runs")
    def start_run(req: PlanRequest):
        step, inputs, p = make_plan(req)
        if not p.ok:
            raise HTTPException(400, {"message": "This step can't run yet.", "plan": p.to_dict()})
        run = store.create_run(step.kind, req.inputs, p.settings, req.backend)
        store.add_event(run["id"], "plan", p.to_dict())
        backend = backend_or_400(req.backend)
        backend.launch(run["id"], app.state.server_url)
        threading.Thread(target=watch, args=(run["id"], backend), daemon=True).start()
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
            backend = backends.get(run["backend"])
            # A worker that hasn't started yet can't hear the request, so stop its setup directly.
            if backend is not None and run["status"] == "queued":
                backend.cancel(run_id)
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
        if body.status == "succeeded":
            for block_id in store.get_run(run_id)["outputs"]:
                made = store.get_block(block_id)
                if made and made.type == "endpoint":
                    hosted.start(made)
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

    @app.get("/api/worker/package")
    def worker_package():
        """The worker's code, for remote machines to fetch through their tunnel."""
        tmp = tempfile.NamedTemporaryFile(suffix=".tar", delete=False)
        with tarfile.open(fileobj=tmp, mode="w") as t:
            t.add(PACKAGE_DIR, arcname="workbench", filter=lambda ti: None if "__pycache__" in ti.name else ti)
        tmp.close()
        return FileResponse(tmp.name, media_type="application/x-tar", background=BackgroundTask(os.unlink, tmp.name))

    @app.get("/api/worker/blocks/{block_id}/archive")
    def block_archive(block_id: str):
        block = block_or_404(block_id)
        tmp = tempfile.NamedTemporaryFile(suffix=".tar", delete=False, dir=store.home)
        with tarfile.open(fileobj=tmp, mode="w") as t:
            folder = Path(block.path)
            for f in sorted(folder.rglob("*")):
                if f.is_file() and ".cache" not in f.parts:
                    t.add(f, arcname=str(f.relative_to(folder)))
        tmp.close()
        return FileResponse(tmp.name, media_type="application/x-tar", background=BackgroundTask(os.unlink, tmp.name))

    @app.post("/api/worker/blocks/{block_id}/archive")
    async def receive_block_archive(block_id: str, request: Request):
        block = block_or_404(block_id)
        tmp = tempfile.NamedTemporaryFile(suffix=".tar", delete=False, dir=store.home)
        try:
            async for chunk in request.stream():
                tmp.write(chunk)
            tmp.close()
            dest = Path(block.path)
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            with tarfile.open(tmp.name) as t:
                t.extractall(dest, filter="data")
        finally:
            os.unlink(tmp.name)
        return {"ok": True}

    @app.patch("/api/worker/blocks/{block_id}")
    def worker_patch_block(block_id: str, body: AttrsBody):
        block_or_404(block_id)
        return store.update_block(block_id, attrs=body.attrs, family=body.family).to_dict()

    # ---- the web app ----

    if WEB_DIST.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            return FileResponse(WEB_DIST / "index.html")

    return app
