"""FastAPI Control Plane: Full Lifecycle REST API, SSE Telemetry, Remote Workers, OpenAI Serving, and SPA."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from lathe.advisor import ADVISOR_CATALOG
from lathe.config import (
    get_artifacts_dir,
    get_runs_dir,
    get_worker_token,
    get_workspace_dir,
)
from lathe.datasets import (
    generate_seed_prompts,
    generate_synthetic_dataset,
    import_hf_dataset,
    ingest_preference_pairs,
    ingest_raw_corpus,
    ingest_rl_prompts,
    ingest_sft_chat,
    preview_dataset,
    seed_starter_artifacts,
    train_bpe_tokenizer,
)
from lathe.engines.evaluate import run_evaluation
from lathe.engines.export import export_weights_artifact
from lathe.engines.interp import run_logit_lens_and_attention
from lathe.engines.mlx_image import generate_image_trajectory
from lathe.engines.mlx_posttrain import merge_checkpoints
from lathe.engines.mlx_vlm import query_vlm_with_attribution
from lathe.engines.remote_worker import (
    generate_colab_notebook_cell,
    generate_modal_burst_script,
    zip_directory_bytes,
)
from lathe.engines.sae import (
    capture_layer_activations,
    run_live_steering,
    synthesize_steered_dpo_dataset,
)
from lathe.engines.serve import LocalModelServer
from lathe.hardware import detect_hardware, estimate_training_footprint
from lathe.modalities import list_modalities
from lathe.planner import build_lineage_graph, compatible_operations_for
from lathe.registry import LatheRegistry
from lathe.runner import JobRunner
from lathe.schemas import ArtifactCategory, JobSpec, TransformerArchConfig


class EstimateRequest(BaseModel):
    operation: str = "finetune_lora"
    param_count_millions: float = 1500.0
    method: str = "qlora"
    lora_rank: int = 16
    batch_size: int = 4
    seq_len: int = 512
    steps: int = 100
    backend_id: str = "local_mlx"


class CorpusCreateRequest(BaseModel):
    name: str
    text: str
    val_ratio: float = 0.1


class JsonlCreateRequest(BaseModel):
    name: str
    jsonl_text: str
    val_ratio: float = 0.1


class HFDatasetImportRequest(BaseModel):
    repo_id: str
    config_name: str = "default"
    split: str = "train"
    max_rows: int = 100
    target_subtype: str = "raw_corpus"
    text_column: str = "text"


class HFModelRegisterRequest(BaseModel):
    hf_repo: str
    param_count_millions: float = 3000.0
    quantized_bits: int = 4
    notes: str = ""


class TokenizerCreateRequest(BaseModel):
    name: str
    corpus_artifact_id: str
    vocab_size: int = 1024


class MergeWeightsRequest(BaseModel):
    artifact_a_id: str
    artifact_b_id: str
    name: str
    alpha: float = 0.5
    method: str = "slerp"


class InterpRequest(BaseModel):
    artifact_id: str
    prompt: str
    top_k: int = 5


class CaptureActivationsRequest(BaseModel):
    weights_artifact_id: str
    corpus_artifact_id: str
    layer_idx: int = 1
    max_tokens: int = 1200


class SteerRequest(BaseModel):
    weights_artifact_id: str
    sae_artifact_id: str
    prompt: str
    clamps: dict[str, float] = Field(default_factory=dict)
    max_new_tokens: int = 28


class SynthesizeDpoRequest(BaseModel):
    weights_artifact_id: str
    sae_artifact_id: str
    dataset_name: str = "steered-dpo-pairs"
    prompts: list[str]
    clamps: dict[str, float] = Field(default_factory=dict)


class VlmQueryRequest(BaseModel):
    artifact_id: str
    question: str = "What color and shape is this?"
    image_b64: str | None = None
    sample_index: int = 0


class ImageGenRequest(BaseModel):
    model: str  # dit_checkpoint artifact_id or name
    prompt: str = "red circle"
    num_steps: int = 16
    seed: int | None = None


class EvalRequest(BaseModel):
    weights_artifact_id: str
    corpus_artifact_id: str | None = None
    prompts: list[dict[str, Any]] = Field(default_factory=list)


class ExportRequest(BaseModel):
    artifact_id: str
    target_format: str = "safetensors"


class SyntheticDatasetRequest(BaseModel):
    name: str
    api_base_url: str = "http://127.0.0.1:8420/v1"
    api_key: str = ""
    model_name: str
    system_prompt: str = "You are a concise, accurate AI engineering assistant."
    seed_prompts: list[str]
    target_subtype: str = "sft_chat"


class GeneratePromptsRequest(BaseModel):
    api_base_url: str = "http://localhost:11434/v1"
    api_key: str = ""
    model_name: str = "qwen2.5:14b"
    topic: str
    count: int = 25


class RunMetaPatchRequest(BaseModel):
    experiment: str | None = None
    notes: str | None = None
    starred: bool | None = None
    tags: list[str] | None = None


class CompareRunsRequest(BaseModel):
    run_ids: list[str]


class SweepJobRequest(BaseModel):
    base_spec: JobSpec
    sweep_param: str
    sweep_values: list[Any]


class ArenaCompareRequest(BaseModel):
    model_a_id: str
    model_b_id: str
    prompts: list[str]
    use_chat_template: bool = True
    max_tokens: int = 64
    temperature: float = 0.4


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    use_chat_template: bool = False
    max_tokens: int = 80
    temperature: float = 0.6


class FlagTraceRequest(BaseModel):
    flagged: bool = True
    reason: str | None = None


class PromoteTracesRequest(BaseModel):
    dataset_name: str = "prod-traces-sft-v1"
    corrections: dict[str, str] = Field(default_factory=dict)


class WorkerRegisterRequest(BaseModel):
    name: str
    driver: str = "colab_worker"
    gpu_name: str = "NVIDIA T4"
    vram_gb: float = 16.0


class WorkerMetricRequest(BaseModel):
    step: int
    train_loss: float | None = None
    eval_loss: float | None = None
    learning_rate: float | None = None
    grad_norm: float | None = None
    tokens_per_sec: float | None = None
    memory_gb: float | None = None
    sample_output: str | None = None


class WorkerCompleteRequest(BaseModel):
    status: str = "completed"
    error: str | None = None


class ColabScriptRequest(BaseModel):
    server_url: str = "http://100.x.y.z:8420"
    worker_name: str = "colab-gpu"
    connection_mode: str = "tailscale_private"


class ModalScriptRequest(BaseModel):
    spec: JobSpec
    gpu: str = "H100"
    spend_cap_usd: float = 5.0


def create_app(workspace: Path | None = None) -> FastAPI:
    ws = workspace or get_workspace_dir()
    registry = LatheRegistry(ws / "lathe.sqlite3")
    seed_starter_artifacts(registry, workspace=ws)
    runner = JobRunner(registry, workspace=ws)
    model_server = LocalModelServer()
    worker_token = get_worker_token(ws)

    def require_worker_token(
        authorization: str | None = Header(default=None),
        x_lathe_token: str | None = Header(default=None),
    ) -> None:
        supplied = x_lathe_token
        if not supplied and authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if supplied != worker_token:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing worker bearer token (pass Authorization: Bearer <LATHE_WORKER_TOKEN>).",
            )

    app = FastAPI(title="Lathe Control Plane", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "workspace": str(ws), "version": "0.2.0"}

    @app.get("/api/hardware")
    def hardware() -> dict[str, Any]:
        hw = detect_hardware().to_dict()
        hw["connected_workers"] = registry.list_workers()
        return hw

    @app.get("/api/modalities")
    def modalities() -> list[dict[str, Any]]:
        return list_modalities()

    @app.post("/api/estimate")
    def estimate(req: EstimateRequest) -> dict[str, Any]:
        return estimate_training_footprint(
            operation=req.operation,
            param_count_millions=req.param_count_millions,
            method=req.method,
            lora_rank=req.lora_rank,
            batch_size=req.batch_size,
            seq_len=req.seq_len,
            steps=req.steps,
            backend_id=req.backend_id,
        )

    @app.get("/api/advisor")
    def advisor() -> dict[str, Any]:
        return ADVISOR_CATALOG

    # ---------- Artifacts & Dataset Studio ----------
    @app.get("/api/artifacts")
    def list_artifacts(category: str | None = None) -> list[dict[str, Any]]:
        arts = registry.list_artifacts(category=category)
        out = []
        for a in arts:
            d = a.model_dump()
            d["compatible_ops"] = compatible_operations_for(a)["valid"]
            out.append(d)
        return out

    @app.get("/api/artifacts/{artifact_id}/preview")
    def get_artifact_preview(artifact_id: str, limit: int = 5) -> dict[str, Any]:
        art = registry.get_artifact(artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return preview_dataset(art, limit=limit)

    @app.get("/api/artifacts/{artifact_id}/download", dependencies=[Depends(require_worker_token)])
    def download_artifact_zip(artifact_id: str) -> Response:
        art = registry.get_artifact(artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="Artifact not found")
        p = Path(art.uri)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Artifact path is remote or missing: {art.uri}")
        data = zip_directory_bytes(p)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{art.id}.zip"'},
        )

    @app.post("/api/artifacts/corpus")
    def create_corpus(req: CorpusCreateRequest) -> dict[str, Any]:
        try:
            art = ingest_raw_corpus(
                registry=registry, name=req.name, text=req.text, val_ratio=req.val_ratio, workspace=ws
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/artifacts/sft")
    def create_sft(req: JsonlCreateRequest) -> dict[str, Any]:
        try:
            records = [json.loads(line) for line in req.jsonl_text.splitlines() if line.strip()]
            art = ingest_sft_chat(
                registry=registry, name=req.name, records=records, val_ratio=req.val_ratio, workspace=ws
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/artifacts/preference-pairs")
    def create_preference_pairs(req: JsonlCreateRequest) -> dict[str, Any]:
        try:
            records = [json.loads(line) for line in req.jsonl_text.splitlines() if line.strip()]
            art = ingest_preference_pairs(registry=registry, name=req.name, records=records, workspace=ws)
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/artifacts/rl-prompts")
    def create_rl_prompts(req: JsonlCreateRequest) -> dict[str, Any]:
        try:
            records = [json.loads(line) for line in req.jsonl_text.splitlines() if line.strip()]
            art = ingest_rl_prompts(registry=registry, name=req.name, records=records, workspace=ws)
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/artifacts/hf-dataset")
    def pull_hf_dataset(req: HFDatasetImportRequest) -> dict[str, Any]:
        try:
            art = import_hf_dataset(
                registry=registry,
                repo_id=req.repo_id,
                config_name=req.config_name,
                split=req.split,
                max_rows=req.max_rows,
                target_subtype=req.target_subtype,
                text_column=req.text_column,
                workspace=ws,
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/datasets/synthetic")
    def create_synthetic_dataset(req: SyntheticDatasetRequest) -> dict[str, Any]:
        try:
            art = generate_synthetic_dataset(
                registry=registry,
                name=req.name,
                api_base_url=req.api_base_url,
                api_key=req.api_key,
                model_name=req.model_name,
                system_prompt=req.system_prompt,
                seed_prompts=req.seed_prompts,
                target_subtype=req.target_subtype,
                workspace=ws,
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/datasets/generate-prompts")
    def auto_generate_prompts(req: GeneratePromptsRequest) -> dict[str, Any]:
        try:
            prompts = generate_seed_prompts(
                api_base_url=req.api_base_url,
                api_key=req.api_key,
                model_name=req.model_name,
                topic=req.topic,
                count=max(1, min(req.count, 200)),
            )
            return {"prompts": prompts, "count": len(prompts)}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/artifacts/upload")
    async def upload_dataset_file(
        name: str = Form(...),
        subtype: str = Form("raw_corpus"),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        raw_bytes = await file.read()
        text = raw_bytes.decode("utf-8", errors="ignore")
        try:
            if subtype == "raw_corpus":
                art = ingest_raw_corpus(registry=registry, name=name, text=text, workspace=ws)
            elif subtype == "sft_chat":
                recs = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
                art = ingest_sft_chat(registry=registry, name=name, records=recs, workspace=ws)
            elif subtype == "preference_pairs":
                recs = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
                art = ingest_preference_pairs(registry=registry, name=name, records=recs, workspace=ws)
            elif subtype == "rl_prompts":
                recs = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
                art = ingest_rl_prompts(registry=registry, name=name, records=recs, workspace=ws)
            else:
                raise ValueError(f"Unsupported upload subtype: {subtype}")
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/artifacts/architecture")
    def create_architecture(cfg: TransformerArchConfig) -> dict[str, Any]:
        if cfg.d_model % cfg.n_heads != 0:
            raise HTTPException(status_code=400, detail="d_model must be divisible by n_heads")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise HTTPException(status_code=400, detail="n_heads must be divisible by n_kv_heads")
        arch_dir = get_artifacts_dir(ws) / f"arch_{cfg.name.replace(' ', '_').lower()}"
        arch_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = arch_dir / "architecture.json"
        meta = cfg.model_dump()
        meta["estimated_params"] = cfg.estimate_params()
        cfg_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        art = registry.register_artifact(
            name=cfg.name,
            category=ArtifactCategory.ARCHITECTURE,
            subtype="transformer_llm",
            format="Lathe Arch JSON (RMSNorm + RoPE + GQA + SwiGLU)",
            uri=str(arch_dir),
            size_bytes=cfg_file.stat().st_size,
            metadata=meta,
        )
        return art.model_dump()

    @app.post("/api/artifacts/hf-model")
    def register_hf_model(req: HFModelRegisterRequest) -> dict[str, Any]:
        art = registry.register_artifact(
            name=req.hf_repo,
            category=ArtifactCategory.WEIGHTS,
            subtype="hf_repo",
            format=f"Hugging Face / MLX ({req.quantized_bits}-bit)",
            uri=req.hf_repo,
            size_bytes=int(req.param_count_millions * 1_000_000 * (req.quantized_bits / 8.0)),
            metadata={
                "hf_repo": req.hf_repo,
                "param_count_millions": req.param_count_millions,
                "quantized_bits": req.quantized_bits,
                "notes": req.notes,
            },
        )
        return art.model_dump()

    @app.post("/api/artifacts/tokenizer")
    def create_tokenizer(req: TokenizerCreateRequest) -> dict[str, Any]:
        corpus = registry.get_artifact(req.corpus_artifact_id)
        if not corpus:
            raise HTTPException(status_code=404, detail="Corpus artifact not found")
        try:
            art = train_bpe_tokenizer(
                registry=registry,
                corpus_artifact=corpus,
                name=req.name,
                vocab_size=req.vocab_size,
                workspace=ws,
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/weights/merge")
    def merge_weights(req: MergeWeightsRequest) -> dict[str, Any]:
        art_a = registry.get_artifact(req.artifact_a_id)
        art_b = registry.get_artifact(req.artifact_b_id)
        if not art_a or not art_b:
            raise HTTPException(status_code=404, detail="Both checkpoint artifacts must exist")
        try:
            merged = merge_checkpoints(
                registry=registry,
                art_a=art_a,
                art_b=art_b,
                name=req.name,
                alpha=req.alpha,
                method=req.method,
                workspace=ws,
            )
            return merged.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.delete("/api/artifacts/{artifact_id}")
    def delete_artifact(artifact_id: str) -> dict[str, Any]:
        ok = registry.delete_artifact(artifact_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return {"deleted": artifact_id}

    # ---------- Lineage DAG ----------
    @app.get("/api/graph")
    def get_graph() -> dict[str, Any]:
        return build_lineage_graph(registry.list_artifacts())

    # ---------- Jobs, Sweeps, Experiments & Live SSE Runs ----------
    @app.post("/api/jobs")
    def launch_job(spec: JobSpec) -> dict[str, Any]:
        run = runner.submit(spec)
        return run.model_dump()

    @app.post("/api/jobs/sweep")
    def launch_sweep(req: SweepJobRequest) -> list[dict[str, Any]]:
        if not req.sweep_values:
            raise HTTPException(status_code=400, detail="Provide at least 1 sweep value.")
        specs: list[JobSpec] = []
        for idx, raw_val in enumerate(req.sweep_values[:12]):
            # Coerce numeric strings cleanly when sweeping numeric hyperparams
            val: Any = raw_val
            if isinstance(raw_val, str):
                s = raw_val.strip()
                try:
                    val = int(s) if s.isdigit() else float(s)
                except ValueError:
                    val = s
            hp = {**req.base_spec.hyperparams, req.sweep_param: val}
            spec_i = req.base_spec.model_copy(
                update={
                    "name": f"{req.base_spec.name}-{req.sweep_param}={val}",
                    "hyperparams": hp,
                }
            )
            specs.append(spec_i)
        runs = runner.submit_sweep(specs)
        return [r.model_dump() for r in runs]

    @app.post("/api/jobs/yaml")
    def render_yaml(spec: JobSpec) -> dict[str, str]:
        return {"yaml": spec.to_yaml()}

    @app.get("/api/experiments")
    def list_experiments() -> list[dict[str, Any]]:
        return registry.list_experiments()

    @app.post("/api/experiments/compare")
    def compare_experiments(req: CompareRunsRequest) -> dict[str, Any]:
        return registry.compare_runs(req.run_ids)

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return [registry.summarize_run(r) for r in registry.list_runs()]

    @app.patch("/api/runs/{run_id}")
    def patch_run(run_id: str, req: RunMetaPatchRequest) -> dict[str, Any]:
        updated = registry.update_run_meta(
            run_id, experiment=req.experiment, notes=req.notes, starred=req.starred, tags=req.tags
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Run not found")
        return registry.summarize_run(updated)

    @app.post("/api/arena/compare")
    def arena_compare(req: ArenaCompareRequest) -> dict[str, Any]:
        art_a = registry.get_artifact(req.model_a_id)
        art_b = registry.get_artifact(req.model_b_id)
        if not art_a or not art_b:
            raise HTTPException(status_code=404, detail="Both model checkpoints must exist.")
        rows = []
        for p in [x.strip() for x in req.prompts if x.strip()][:10]:
            msgs = [{"role": "user", "content": p}]
            res_a = model_server.generate(
                registry=registry,
                artifact=art_a,
                prompt=p,
                messages=msgs,
                use_chat_template=req.use_chat_template,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            res_b = model_server.generate(
                registry=registry,
                artifact=art_b,
                prompt=p,
                messages=msgs,
                use_chat_template=req.use_chat_template,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            rows.append(
                {
                    "prompt": p,
                    "a": {"text": res_a["text"], "ttft_ms": res_a["ttft_ms"], "tps": res_a["tokens_per_sec"]},
                    "b": {"text": res_b["text"], "ttft_ms": res_b["ttft_ms"], "tps": res_b["tokens_per_sec"]},
                }
            )
        return {"model_a": art_a.name, "model_b": art_b.name, "rows": rows}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = registry.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        metrics = [m.model_dump() for m in registry.get_metrics(run_id)]
        return {"run": run.model_dump(), "metrics": metrics}

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> dict[str, Any]:
        ok = runner.cancel(run_id)
        return {"cancelled_requested": ok}

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run(run_id: str) -> StreamingResponse:
        if not registry.get_run(run_id):
            raise HTTPException(status_code=404, detail="Run not found")
        return StreamingResponse(runner.subscribe(run_id), media_type="text/event-stream")

    # ---------- Remote Compute Workers (Tailscale-First / Colab / Modal / BYO CUDA) ----------
    @app.get("/api/workers/token")
    def get_token() -> dict[str, str]:
        return {"token": worker_token}

    @app.get("/api/workers")
    def list_workers() -> list[dict[str, Any]]:
        return registry.list_workers()

    @app.post("/api/workers/register", dependencies=[Depends(require_worker_token)])
    def register_worker(req: WorkerRegisterRequest) -> dict[str, Any]:
        return registry.register_worker(
            name=req.name, driver=req.driver, gpu_name=req.gpu_name, vram_gb=req.vram_gb
        )

    @app.post("/api/workers/{worker_id}/heartbeat", dependencies=[Depends(require_worker_token)])
    def worker_heartbeat(worker_id: str) -> dict[str, Any]:
        registry.heartbeat_worker(worker_id)
        return {"ok": True}

    @app.post("/api/workers/{worker_id}/poll", dependencies=[Depends(require_worker_token)])
    def worker_poll(worker_id: str) -> dict[str, Any]:
        w = registry.get_worker(worker_id)
        if not w:
            raise HTTPException(status_code=404, detail="Worker not registered")
        registry.heartbeat_worker(worker_id)
        run = registry.claim_next_remote_run(w["driver"], worker_id)
        if run:
            runner.publish_event(run.id, {"type": "status", "status": "running"})
        return {"run": run.model_dump() if run else None}

    @app.post("/api/workers/{worker_id}/runs/{run_id}/metrics", dependencies=[Depends(require_worker_token)])
    def worker_push_metric(worker_id: str, run_id: str, req: WorkerMetricRequest) -> dict[str, Any]:
        registry.heartbeat_worker(worker_id, status="busy", current_run_id=run_id)
        pt = runner.push_remote_metric(run_id, req.model_dump())
        return pt.model_dump()

    @app.post("/api/workers/{worker_id}/runs/{run_id}/upload-checkpoint", dependencies=[Depends(require_worker_token)])
    async def worker_upload_checkpoint(
        worker_id: str, run_id: str, file: UploadFile = File(...)
    ) -> dict[str, Any]:
        run = registry.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        raw = await file.read()
        ckpt_dir = get_runs_dir(ws) / run_id / "remote_checkpoint"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            zf.extractall(ckpt_dir)
        size_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
        parent_ids = [v for v in run.spec.get("inputs", {}).values() if isinstance(v, str) and v.startswith("art_")]
        art = registry.register_artifact(
            name=f"{run.name}-remote-ckpt",
            category=ArtifactCategory.WEIGHTS,
            subtype="lora_adapter" if "lora" in run.operation else "base_checkpoint",
            format="Safetensors (Synced from Remote Worker)",
            uri=str(ckpt_dir),
            size_bytes=size_bytes,
            parent_ids=parent_ids,
            metadata={"run_id": run_id, "worker_id": worker_id},
        )
        registry.update_run(run_id, output_artifact_id=art.id)
        return art.model_dump()

    @app.post("/api/workers/{worker_id}/runs/{run_id}/complete", dependencies=[Depends(require_worker_token)])
    def worker_complete_run(worker_id: str, run_id: str, req: WorkerCompleteRequest) -> dict[str, Any]:
        registry.heartbeat_worker(worker_id, status="idle", current_run_id=None)
        registry.update_run(run_id, status=req.status, error=req.error)
        run = registry.get_run(run_id)
        runner.publish_event(
            run_id,
            {
                "type": "done",
                "status": req.status,
                "output_artifact_id": run.output_artifact_id if run else None,
                "error": req.error,
            },
        )
        return {"ok": True, "status": req.status}

    @app.post("/api/workers/colab-script")
    def colab_script(req: ColabScriptRequest) -> dict[str, str]:
        return {
            "script": generate_colab_notebook_cell(
                server_url=req.server_url,
                worker_name=req.worker_name,
                worker_token=worker_token,
                connection_mode=req.connection_mode,
            )
        }

    @app.post("/api/workers/modal-script")
    def modal_script(req: ModalScriptRequest) -> dict[str, str]:
        return {
            "script": generate_modal_burst_script(
                req.spec.model_dump(), gpu=req.gpu, spend_cap_usd=req.spend_cap_usd
            )
        }

    # ---------- Interpretability Lab (Logit Lens, SAE, Live Steering, VLM Attribution) ----------
    @app.post("/api/interp/logit-lens")
    def interp_logit_lens(req: InterpRequest) -> dict[str, Any]:
        art = registry.get_artifact(req.artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="Weights artifact not found")
        try:
            return run_logit_lens_and_attention(art, req.prompt, top_k=req.top_k)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/interp/capture-activations")
    def interp_capture_activations(req: CaptureActivationsRequest) -> dict[str, Any]:
        w_art = registry.get_artifact(req.weights_artifact_id)
        c_art = registry.get_artifact(req.corpus_artifact_id)
        if not w_art or not c_art:
            raise HTTPException(status_code=404, detail="Weights and corpus artifacts must exist")
        try:
            art = capture_layer_activations(
                registry=registry,
                weights_artifact=w_art,
                corpus_artifact=c_art,
                layer_idx=req.layer_idx,
                max_tokens=req.max_tokens,
                workspace=ws,
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/interp/steer")
    def interp_steer(req: SteerRequest) -> dict[str, Any]:
        w_art = registry.get_artifact(req.weights_artifact_id)
        sae_art = registry.get_artifact(req.sae_artifact_id)
        if not w_art or not sae_art:
            raise HTTPException(status_code=404, detail="Weights and SAE artifacts must exist")
        try:
            clamps = {int(k): float(v) for k, v in req.clamps.items()}
            return run_live_steering(
                weights_artifact=w_art,
                sae_artifact=sae_art,
                prompt=req.prompt,
                clamps=clamps,
                max_new_tokens=req.max_new_tokens,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/interp/synthesize-dpo")
    def interp_synthesize_dpo(req: SynthesizeDpoRequest) -> dict[str, Any]:
        w_art = registry.get_artifact(req.weights_artifact_id)
        sae_art = registry.get_artifact(req.sae_artifact_id)
        if not w_art or not sae_art:
            raise HTTPException(status_code=404, detail="Weights and SAE artifacts must exist")
        try:
            clamps = {int(k): float(v) for k, v in req.clamps.items()}
            art = synthesize_steered_dpo_dataset(
                registry=registry,
                weights_artifact=w_art,
                sae_artifact=sae_art,
                dataset_name=req.dataset_name,
                prompts=req.prompts,
                clamps=clamps,
                workspace=ws,
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/interp/vlm-attribution")
    def interp_vlm(req: VlmQueryRequest) -> dict[str, Any]:
        art = registry.get_artifact(req.artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="VLM artifact not found")
        try:
            return query_vlm_with_attribution(
                Path(art.uri),
                question=req.question,
                image_b64=req.image_b64,
                sample_index=req.sample_index,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    # ---------- Evaluation & Export ----------
    @app.post("/api/evaluate")
    def evaluate_model(req: EvalRequest) -> dict[str, Any]:
        w_art = registry.get_artifact(req.weights_artifact_id)
        if not w_art:
            raise HTTPException(status_code=404, detail="Weights artifact not found")
        c_art = registry.get_artifact(req.corpus_artifact_id) if req.corpus_artifact_id else None
        try:
            art = run_evaluation(
                registry=registry,
                weights_artifact=w_art,
                prompts=req.prompts or [{"prompt": "Machine learning models", "expect_contains": ""}],
                corpus_artifact=c_art,
                workspace=ws,
            )
            return art.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/export")
    def export_model(req: ExportRequest) -> dict[str, Any]:
        art = registry.get_artifact(req.artifact_id)
        if not art:
            raise HTTPException(status_code=404, detail="Artifact not found")
        try:
            return export_weights_artifact(
                registry=registry, artifact=art, target_format=req.target_format, workspace=ws
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    # ---------- OpenAI-Compatible Serving (LLM + Image Gen) + Trace Flywheel ----------
    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
        art = registry.get_artifact(req.model)
        if not art:
            matches = [a for a in registry.list_artifacts("Weights") if a.name == req.model]
            art = matches[0] if matches else None
        if not art:
            raise HTTPException(status_code=404, detail=f"Model artifact '{req.model}' not found")

        msgs_dicts = [m.model_dump() for m in req.messages]
        prompt = [m["content"] for m in msgs_dicts if m["role"] == "user"][-1] if any(m["role"] == "user" for m in msgs_dicts) else msgs_dicts[-1]["content"]
        try:
            res = model_server.generate(
                registry=registry,
                artifact=art,
                prompt=prompt,
                messages=msgs_dicts,
                use_chat_template=req.use_chat_template or len(msgs_dicts) > 1,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

        return {
            "id": res["trace"]["id"],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": art.name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res["text"]},
                    "finish_reason": "stop",
                }
            ],
            "lathe_telemetry": {
                "ttft_ms": res["ttft_ms"],
                "latency_ms": res["latency_ms"],
                "tokens_generated": res["tokens_generated"],
                "tokens_per_sec": res["tokens_per_sec"],
                "trace_id": res["trace"]["id"],
            },
        }

    @app.post("/v1/images/generations")
    def image_generations(req: ImageGenRequest) -> dict[str, Any]:
        art = registry.get_artifact(req.model)
        if not art:
            matches = [a for a in registry.list_artifacts("Weights") if a.name == req.model]
            art = matches[0] if matches else None
        if not art:
            raise HTTPException(status_code=404, detail=f"Image model artifact '{req.model}' not found")
        try:
            out = generate_image_trajectory(
                Path(art.uri), prompt_or_class=req.prompt, num_steps=req.num_steps, seed=req.seed
            )
            return {
                "created": int(time.time()),
                "data": [{"b64_json": out["image_b64"]}],
                "lathe_trajectory": out["trajectory"],
                "matched_class": out["matched_class"],
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/api/traces")
    def list_traces(limit: int = 50) -> list[dict[str, Any]]:
        return registry.list_traces(limit=limit)

    @app.post("/api/traces/{trace_id}/flag")
    def flag_trace(trace_id: str, req: FlagTraceRequest) -> dict[str, Any]:
        registry.flag_trace(trace_id, req.flagged, req.reason)
        return {"trace_id": trace_id, "flagged": req.flagged, "reason": req.reason}

    @app.post("/api/traces/promote-to-dataset")
    def promote_traces(req: PromoteTracesRequest) -> dict[str, Any]:
        traces = [t for t in registry.list_traces(limit=200) if t["flagged"]]
        if not traces:
            raise HTTPException(status_code=400, detail="No flagged traces found. Flag at least one trace first.")
        records = [
            {"prompt": t["prompt"], "completion": req.corrections.get(t["id"], t["response"])} for t in traces
        ]
        parent_ids = list({t["model_artifact_id"] for t in traces})
        art = ingest_sft_chat(
            registry=registry, name=req.dataset_name, records=records, workspace=ws, parent_ids=parent_ids
        )
        return art.model_dump()

    # ---------- Serve Built React SPA ----------
    dist_dir = Path(__file__).resolve().parent.parent / "web" / "dist"
    if dist_dir.exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app
