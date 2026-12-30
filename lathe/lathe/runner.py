"""Background Job Orchestrator supporting Local MLX (all modalities) and Remote Workers with live SSE."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from lathe.advisor import diagnose_metrics
from lathe.config import get_runs_dir
from lathe.datasets import train_bpe_tokenizer
from lathe.engines.evaluate import run_evaluation
from lathe.engines.mlx_finetune import run_mlx_finetune
from lathe.engines.mlx_image import run_mlx_image_train
from lathe.engines.mlx_posttrain import run_mlx_dpo, run_mlx_grpo
from lathe.engines.mlx_pretrain import run_mlx_chat_sft, run_mlx_pretrain
from lathe.engines.mlx_vlm import run_mlx_vlm_train
from lathe.engines.sae import capture_layer_activations, run_mlx_sae_train
from lathe.registry import LatheRegistry
from lathe.schemas import (
    ArtifactCategory,
    JobSpec,
    MetricPoint,
    RunRecord,
    TransformerArchConfig,
)

REMOTE_DRIVERS = {"colab_worker", "cuda_worker", "modal_worker"}


class JobRunner:
    def __init__(self, registry: LatheRegistry, workspace: Path | None = None):
        self.registry = registry
        self.workspace = workspace
        self._cancel_flags: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}
        self._lock = threading.Lock()

    def publish_event(self, run_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(run_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception:
                pass

    def push_remote_metric(self, run_id: str, payload: dict[str, Any]) -> MetricPoint:
        """Ingest a metric pushed from a remote Colab/CUDA worker into SQLite + live SSE."""
        point = MetricPoint(run_id=run_id, **payload)
        self.registry.add_metric(point)
        self.publish_event(run_id, {"type": "metric", "data": point.model_dump()})
        diags = diagnose_metrics(self.registry.get_metrics(run_id))
        if diags:
            self.registry.update_run(run_id, diagnostics=diags)
            self.publish_event(run_id, {"type": "diagnostics", "data": diags})
        return point

    async def subscribe(self, run_id: str) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(run_id, []).append((loop, q))
        try:
            run = self.registry.get_run(run_id)
            if run:
                yield f"data: {json.dumps({'type': 'run', 'data': run.model_dump()})}\n\n"
            for m in self.registry.get_metrics(run_id):
                yield f"data: {json.dumps({'type': 'metric', 'data': m.model_dump()})}\n\n"
            if run and run.status in {"completed", "failed", "cancelled"}:
                yield f"data: {json.dumps({'type': 'done', 'status': run.status})}\n\n"
                return

            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                    if ev.get("type") == "done":
                        break
                except TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            with self._lock:
                if run_id in self._subscribers:
                    self._subscribers[run_id] = [
                        pair for pair in self._subscribers[run_id] if pair[1] is not q
                    ]

    def cancel(self, run_id: str) -> bool:
        ev = self._cancel_flags.get(run_id)
        if ev:
            ev.set()
            return True
        run = self.registry.get_run(run_id)
        if run and run.status == "queued_remote":
            self.registry.update_run(run_id, status="cancelled")
            self.publish_event(run_id, {"type": "done", "status": "cancelled"})
            return True
        return False

    def submit(self, spec: JobSpec) -> RunRecord:
        driver = str(spec.compute.get("driver", "local_mlx"))
        if driver in REMOTE_DRIVERS:
            run = self.registry.create_run(
                name=spec.name,
                experiment=spec.experiment,
                notes=spec.notes,
                operation=spec.operation,
                driver=driver,
                spec=spec.model_dump(),
                status="queued_remote",
            )
            run_dir = get_runs_dir(self.workspace) / run.id
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "lathe.yaml").write_text(spec.to_yaml(), encoding="utf-8")
            return run

        run = self.registry.create_run(
            name=spec.name,
            experiment=spec.experiment,
            notes=spec.notes,
            operation=spec.operation,
            driver=driver,
            spec=spec.model_dump(),
        )
        cancel_ev = threading.Event()
        self._cancel_flags[run.id] = cancel_ev
        t = threading.Thread(target=self._execute, args=(run.id, spec, cancel_ev), daemon=True)
        t.start()
        return run

    def submit_sweep(self, specs: list[JobSpec]) -> list[RunRecord]:
        """Queue a mini-sweep of runs in the same experiment and run local ones sequentially (Metal-safe)."""
        if not specs:
            return []
        driver = str(specs[0].compute.get("driver", "local_mlx"))
        if driver in REMOTE_DRIVERS:
            return [self.submit(s) for s in specs]

        created: list[tuple[RunRecord, JobSpec, threading.Event]] = []
        for s in specs:
            run = self.registry.create_run(
                name=s.name,
                experiment=s.experiment,
                notes=s.notes,
                operation=s.operation,
                driver=driver,
                spec=s.model_dump(),
                status="queued",
            )
            ev = threading.Event()
            self._cancel_flags[run.id] = ev
            created.append((run, s, ev))

        def _run_seq() -> None:
            for run, s, ev in created:
                if ev.is_set():
                    self.registry.update_run(run.id, status="cancelled")
                    self.publish_event(run.id, {"type": "done", "status": "cancelled"})
                    continue
                self._execute(run.id, s, ev)

        threading.Thread(target=_run_seq, daemon=True).start()
        return [r for r, _, _ in created]

    def execute_sync(self, spec: JobSpec) -> RunRecord:
        """Run a job synchronously (used by CLI `lathe run` and tests)."""
        driver = str(spec.compute.get("driver", "local_mlx"))
        run = self.registry.create_run(
            name=spec.name,
            experiment=spec.experiment,
            notes=spec.notes,
            operation=spec.operation,
            driver=driver,
            spec=spec.model_dump(),
        )
        cancel_ev = threading.Event()
        self._cancel_flags[run.id] = cancel_ev
        self._execute(run.id, spec, cancel_ev)
        return self.registry.get_run(run.id)  # type: ignore

    def _execute(self, run_id: str, spec: JobSpec, cancel_ev: threading.Event) -> None:
        self.registry.update_run(run_id, status="running")
        self.publish_event(run_id, {"type": "status", "status": "running"})
        run_dir = get_runs_dir(self.workspace) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "lathe.yaml").write_text(spec.to_yaml(), encoding="utf-8")

        def handle_metric(m: dict[str, Any]) -> None:
            point = MetricPoint(run_id=run_id, **m)
            self.registry.add_metric(point)
            self.publish_event(run_id, {"type": "metric", "data": point.model_dump()})
            all_metrics = self.registry.get_metrics(run_id)
            diags = diagnose_metrics(all_metrics)
            if diags:
                self.registry.update_run(run_id, diagnostics=diags)
                self.publish_event(run_id, {"type": "diagnostics", "data": diags})

        try:
            op = spec.operation
            hp = spec.hyperparams
            output_art_id: str | None = None

            if op == "pretrain":
                arch_art = self.registry.get_artifact(spec.inputs["architecture"])
                corpus_art = self.registry.get_artifact(spec.inputs["dataset"])
                tok_art = self.registry.get_artifact(spec.inputs["tokenizer"])
                if not arch_art or not corpus_art or not tok_art:
                    raise ValueError("Pretrain requires valid architecture, dataset, and tokenizer artifact IDs.")

                arch_cfg = TransformerArchConfig.model_validate(
                    {**arch_art.metadata, **hp.get("arch_override", {})}
                )
                res = run_mlx_pretrain(
                    arch_cfg=arch_cfg,
                    corpus_dir=Path(corpus_art.uri),
                    tokenizer_dir=Path(tok_art.uri),
                    out_dir=run_dir,
                    steps=int(hp.get("steps", 60)),
                    batch_size=int(hp.get("batch_size", 8)),
                    seq_len=int(hp.get("seq_len", arch_cfg.max_seq_len)),
                    learning_rate=float(hp.get("learning_rate", 8e-4)),
                    optimizer_name=str(hp.get("optimizer", "adamw")),
                    eval_every=int(hp.get("eval_every", 15)),
                    sample_prompt=str(hp.get("sample_prompt", "Machine learning models")),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                best_dir = Path(res["best_checkpoint"])
                size_bytes = sum(p.stat().st_size for p in best_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-weights",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="base_checkpoint",
                    format="Safetensors + MLX",
                    uri=str(best_dir),
                    size_bytes=size_bytes,
                    parent_ids=[arch_art.id, corpus_art.id, tok_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "chat_sft":
                base_art = self.registry.get_artifact(spec.inputs["base_weights"])
                ds_art = self.registry.get_artifact(spec.inputs["dataset"])
                if not base_art or not ds_art:
                    raise ValueError("chat_sft requires valid base_weights and sft_chat dataset artifact IDs.")
                res = run_mlx_chat_sft(
                    base_checkpoint_dir=Path(base_art.uri),
                    sft_dataset_dir=Path(ds_art.uri),
                    out_dir=run_dir,
                    steps=int(hp.get("steps", 40)),
                    learning_rate=float(hp.get("learning_rate", 2e-4)),
                    optimizer_name=str(hp.get("optimizer", "adamw")),
                    eval_every=int(hp.get("eval_every", 10)),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                ckpt_dir = Path(res["checkpoint_dir"])
                size_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-chat",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="base_checkpoint",
                    format="Safetensors + MLX (Chat SFT)",
                    uri=str(ckpt_dir),
                    size_bytes=size_bytes,
                    parent_ids=[base_art.id, ds_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "finetune_lora":
                base_art = self.registry.get_artifact(spec.inputs["base_weights"])
                ds_art = self.registry.get_artifact(spec.inputs["dataset"])
                if not base_art or not ds_art:
                    raise ValueError("Fine-tuning requires valid base_weights and dataset artifact IDs.")
                res = run_mlx_finetune(
                    model_repo_or_path=base_art.uri,
                    dataset_dir=Path(ds_art.uri),
                    out_dir=run_dir,
                    steps=int(hp.get("steps", 60)),
                    batch_size=int(hp.get("batch_size", 2)),
                    learning_rate=float(hp.get("learning_rate", 2e-4)),
                    lora_rank=int(hp.get("lora_rank", 16)),
                    num_layers=int(hp.get("num_layers", 8)),
                    eval_every=int(hp.get("eval_every", 20)),
                    max_seq_length=int(hp.get("max_seq_length", 512)),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                adapter_dir = Path(res["adapter_path"])
                size_bytes = sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-lora",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="lora_adapter",
                    format="Safetensors / MLX LoRA",
                    uri=str(adapter_dir),
                    size_bytes=size_bytes,
                    parent_ids=[base_art.id, ds_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "dpo_align":
                base_art = self.registry.get_artifact(spec.inputs["base_weights"])
                ds_art = self.registry.get_artifact(spec.inputs["dataset"])
                if not base_art or not ds_art:
                    raise ValueError("DPO requires valid base_weights and preference_pairs dataset IDs.")
                res = run_mlx_dpo(
                    base_checkpoint_dir=Path(base_art.uri),
                    pairs_dataset_dir=Path(ds_art.uri),
                    out_dir=run_dir,
                    steps=int(hp.get("steps", 24)),
                    beta=float(hp.get("beta", 0.15)),
                    learning_rate=float(hp.get("learning_rate", 1e-4)),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                ckpt_dir = Path(res["checkpoint_dir"])
                size_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-dpo",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="base_checkpoint",
                    format="Safetensors + MLX (DPO Aligned)",
                    uri=str(ckpt_dir),
                    size_bytes=size_bytes,
                    parent_ids=[base_art.id, ds_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "grpo_rlvr":
                base_art = self.registry.get_artifact(spec.inputs["base_weights"])
                ds_art = self.registry.get_artifact(spec.inputs["dataset"])
                if not base_art or not ds_art:
                    raise ValueError("GRPO requires valid base_weights and rl_prompts dataset IDs.")
                res = run_mlx_grpo(
                    base_checkpoint_dir=Path(base_art.uri),
                    rl_dataset_dir=Path(ds_art.uri),
                    out_dir=run_dir,
                    steps=int(hp.get("steps", 20)),
                    group_size=int(hp.get("group_size", 4)),
                    kl_beta=float(hp.get("kl_beta", 0.04)),
                    learning_rate=float(hp.get("learning_rate", 1e-4)),
                    max_new_tokens=int(hp.get("max_new_tokens", 16)),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                ckpt_dir = Path(res["checkpoint_dir"])
                size_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-grpo",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="base_checkpoint",
                    format="Safetensors + MLX (GRPO RLVR)",
                    uri=str(ckpt_dir),
                    size_bytes=size_bytes,
                    parent_ids=[base_art.id, ds_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "train_sae":
                act_id = spec.inputs.get("activations")
                act_art = self.registry.get_artifact(act_id) if act_id else None
                if act_art is None:
                    # Auto-capture activations if user passed weights + dataset directly!
                    w_art = self.registry.get_artifact(spec.inputs["base_weights"])
                    d_art = self.registry.get_artifact(spec.inputs["dataset"])
                    if not w_art or not d_art:
                        raise ValueError("train_sae requires activations artifact OR base_weights + dataset.")
                    act_art = capture_layer_activations(
                        registry=self.registry,
                        weights_artifact=w_art,
                        corpus_artifact=d_art,
                        layer_idx=int(hp.get("layer_idx", 1)),
                        workspace=self.workspace,
                    )
                res = run_mlx_sae_train(
                    registry=self.registry,
                    activation_artifact=act_art,
                    out_dir=run_dir,
                    expansion_factor=int(hp.get("expansion_factor", 4)),
                    l1_coeff=float(hp.get("l1_coeff", 0.05)),
                    steps=int(hp.get("steps", 60)),
                    learning_rate=float(hp.get("learning_rate", 2e-3)),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                sae_dir = Path(res["sae_dir"])
                size_bytes = sum(p.stat().st_size for p in sae_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-sae",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="sae_weights",
                    format="Safetensors + SAE Config",
                    uri=str(sae_dir),
                    size_bytes=size_bytes,
                    parent_ids=[act_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "train_image_dit":
                ds_art = self.registry.get_artifact(spec.inputs["dataset"])
                if not ds_art:
                    raise ValueError("train_image_dit requires a valid image_caption dataset artifact ID.")
                res = run_mlx_image_train(
                    dataset_dir=Path(ds_art.uri),
                    out_dir=run_dir,
                    steps=int(hp.get("steps", 80)),
                    batch_size=int(hp.get("batch_size", 16)),
                    learning_rate=float(hp.get("learning_rate", 2e-3)),
                    hidden_dim=int(hp.get("hidden_dim", 384)),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                ckpt_dir = Path(res["checkpoint_dir"])
                size_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-dit",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="dit_checkpoint",
                    modality="image_gen",
                    format="Safetensors + MLX Flow-Matching",
                    uri=str(ckpt_dir),
                    size_bytes=size_bytes,
                    parent_ids=[ds_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "train_vlm":
                ds_art = self.registry.get_artifact(spec.inputs["dataset"])
                if not ds_art:
                    raise ValueError("train_vlm requires a valid multimodal_vlm dataset artifact ID.")
                res = run_mlx_vlm_train(
                    dataset_dir=Path(ds_art.uri),
                    out_dir=run_dir,
                    steps=int(hp.get("steps", 60)),
                    batch_size=int(hp.get("batch_size", 16)),
                    learning_rate=float(hp.get("learning_rate", 3e-3)),
                    on_metric=handle_metric,
                    should_cancel=cancel_ev.is_set,
                )
                ckpt_dir = Path(res["checkpoint_dir"])
                size_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
                art = self.registry.register_artifact(
                    name=f"{spec.name}-vlm",
                    category=ArtifactCategory.WEIGHTS,
                    subtype="vlm_checkpoint",
                    modality="multimodal",
                    format="Safetensors + MLX TinyVLM",
                    uri=str(ckpt_dir),
                    size_bytes=size_bytes,
                    parent_ids=[ds_art.id],
                    metadata={**res, "run_id": run_id},
                )
                output_art_id = art.id

            elif op == "train_tokenizer":
                corpus_art = self.registry.get_artifact(spec.inputs["dataset"])
                if not corpus_art:
                    raise ValueError("train_tokenizer requires a valid dataset artifact ID.")
                tok_art = train_bpe_tokenizer(
                    registry=self.registry,
                    corpus_artifact=corpus_art,
                    name=spec.name,
                    vocab_size=int(hp.get("vocab_size", 1024)),
                    workspace=self.workspace,
                )
                output_art_id = tok_art.id

            elif op == "evaluate":
                w_art = self.registry.get_artifact(spec.inputs["weights"])
                c_art = self.registry.get_artifact(spec.inputs["dataset"]) if spec.inputs.get("dataset") else None
                if not w_art:
                    raise ValueError("evaluate requires a valid weights artifact ID.")
                prompts = hp.get("prompts", [{"prompt": "Machine learning models", "expect_contains": ""}])
                ev_art = run_evaluation(
                    registry=self.registry,
                    weights_artifact=w_art,
                    prompts=prompts,
                    corpus_artifact=c_art,
                    workspace=self.workspace,
                )
                output_art_id = ev_art.id
            else:
                raise ValueError(f"Unsupported operation: {op}")

            final_status = "cancelled" if cancel_ev.is_set() else "completed"
            all_metrics = self.registry.get_metrics(run_id)
            diags = diagnose_metrics(all_metrics)
            self.registry.update_run(
                run_id, status=final_status, output_artifact_id=output_art_id, diagnostics=diags
            )
            self.publish_event(
                run_id,
                {"type": "done", "status": final_status, "output_artifact_id": output_art_id, "diagnostics": diags},
            )
        except Exception as exc:
            self.registry.update_run(run_id, status="failed", error=str(exc))
            self.publish_event(run_id, {"type": "done", "status": "failed", "error": str(exc)})
        finally:
            self._cancel_flags.pop(run_id, None)
