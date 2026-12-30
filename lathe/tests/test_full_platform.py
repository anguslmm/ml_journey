"""Comprehensive real end-to-end tests across ALL Lathe capabilities:
1. Unusual LLM research path: Pretrain -> Activation Capture -> Real SAE -> Live Steering -> Steered DPO -> GRPO/RLVR -> SLERP Merge
2. Image Generation modality: Real MLX Flow-Matching training -> /v1/images/generations + Denoising Trajectory
3. Multimodal VLM modality: Real MLX TinyVLM training -> Cross-Modal 4x4 Patch Attribution
4. Remote Worker Protocol (Colab/CUDA): Queue -> Register -> Poll -> Artifact Zip Download -> Metric Push -> Checkpoint Upload -> Complete
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from lathe.datasets import seed_starter_artifacts
from lathe.engines.mlx_posttrain import merge_checkpoints
from lathe.engines.sae import (
    capture_layer_activations,
    run_live_steering,
    synthesize_steered_dpo_dataset,
)
from lathe.registry import LatheRegistry
from lathe.runner import JobRunner
from lathe.schemas import JobSpec
from lathe.server import create_app


def test_unusual_llm_research_loop_pretrain_sae_steer_dpo_grpo_merge(tmp_path: Path) -> None:
    reg = LatheRegistry(tmp_path / "lathe.sqlite3")
    seed_starter_artifacts(reg, workspace=tmp_path)
    arts = reg.list_artifacts()

    arch = next(a for a in arts if a.category.value == "Architecture")
    corpus = next(a for a in arts if a.subtype == "raw_corpus")
    tok = next(a for a in arts if a.category.value == "Tokenizer")
    rl_ds = next(a for a in arts if a.subtype == "rl_prompts")

    runner = JobRunner(reg, workspace=tmp_path)

    # 1. Pretrain small MLX Transformer
    pt_run = runner.execute_sync(
        JobSpec(
            operation="pretrain",
            name="base-tiny",
            inputs={"architecture": arch.id, "dataset": corpus.id, "tokenizer": tok.id},
            hyperparams={
                "steps": 10,
                "batch_size": 4,
                "seq_len": 32,
                "learning_rate": 1e-3,
                "eval_every": 5,
                "arch_override": {
                    "d_model": 64,
                    "n_layers": 2,
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "d_ff": 128,
                    "max_seq_len": 64,
                },
            },
        )
    )
    assert pt_run.status == "completed", pt_run.error
    base_weights = reg.get_artifact(pt_run.output_artifact_id)  # type: ignore
    assert base_weights is not None

    # 2. Capture real Layer-1 residual stream activations
    acts_art = capture_layer_activations(
        registry=reg,
        weights_artifact=base_weights,
        corpus_artifact=corpus,
        layer_idx=1,
        max_tokens=200,
        workspace=tmp_path,
    )
    assert acts_art.metadata["d_model"] == 64

    # 3. Train real MLX Sparse Autoencoder (SAE)
    sae_run = runner.execute_sync(
        JobSpec(
            operation="train_sae",
            name="layer1-sae",
            inputs={"activations": acts_art.id},
            hyperparams={"expansion_factor": 2, "l1_coeff": 0.05, "steps": 20},
        )
    )
    assert sae_run.status == "completed", sae_run.error
    sae_art = reg.get_artifact(sae_run.output_artifact_id)  # type: ignore
    assert sae_art is not None
    assert len(sae_art.metadata["features"]) > 0
    first_fid = sae_art.metadata["features"][0]["feature_id"]

    # 4. Run real Live Activation Steering
    steer_res = run_live_steering(
        weights_artifact=base_weights,
        sae_artifact=sae_art,
        prompt="Machine learning models",
        clamps={first_fid: 2.5},
        max_new_tokens=12,
    )
    assert isinstance(steer_res["baseline_output"], str)
    assert isinstance(steer_res["steered_output"], str)

    # 5. Synthesize Steered DPO Preference Pairs dataset (chosen=steered, rejected=baseline)
    dpo_ds = synthesize_steered_dpo_dataset(
        registry=reg,
        weights_artifact=base_weights,
        sae_artifact=sae_art,
        dataset_name="steered-dpo-test",
        prompts=["Machine learning models", "A transformer processes"],
        clamps={first_fid: 2.5},
        workspace=tmp_path,
    )
    assert dpo_ds.subtype == "preference_pairs"

    # 6. Run real MLX DPO Alignment on the synthesized preference pairs
    dpo_run = runner.execute_sync(
        JobSpec(
            operation="dpo_align",
            name="steered-dpo-run",
            inputs={"base_weights": base_weights.id, "dataset": dpo_ds.id},
            hyperparams={"steps": 6, "beta": 0.15, "learning_rate": 1e-4},
        )
    )
    assert dpo_run.status == "completed", dpo_run.error
    dpo_weights = reg.get_artifact(dpo_run.output_artifact_id)  # type: ignore
    assert dpo_weights is not None

    # 7. Run real MLX GRPO / RLVR with verifiable rewards
    grpo_run = runner.execute_sync(
        JobSpec(
            operation="grpo_rlvr",
            name="verifiable-grpo",
            inputs={"base_weights": base_weights.id, "dataset": rl_ds.id},
            hyperparams={"steps": 4, "group_size": 2, "kl_beta": 0.04, "max_new_tokens": 8},
        )
    )
    assert grpo_run.status == "completed", grpo_run.error

    # 8. Merge Base + DPO checkpoints via real SLERP interpolation
    merged = merge_checkpoints(
        registry=reg,
        art_a=base_weights,
        art_b=dpo_weights,
        name="base-dpo-slerp",
        alpha=0.5,
        method="slerp",
        workspace=tmp_path,
    )
    assert (Path(merged.uri) / "model.safetensors").exists()
    assert set(merged.parent_ids) == {base_weights.id, dpo_weights.id}


def test_image_flow_matching_and_vlm_modalities(tmp_path: Path) -> None:
    app = create_app(workspace=tmp_path)
    client = TestClient(app)

    mods = client.get("/api/modalities").json()
    assert {m["id"] for m in mods} == {"llm", "image_gen", "multimodal"}

    arts = client.get("/api/artifacts").json()
    img_ds = next(a for a in arts if a["subtype"] == "image_caption")
    vlm_ds = next(a for a in arts if a["subtype"] == "multimodal_vlm")

    # Train real MLX Image Flow-Matching generator synchronously via runner
    reg = LatheRegistry(tmp_path / "lathe.sqlite3")
    runner = JobRunner(reg, workspace=tmp_path)
    img_run = runner.execute_sync(
        JobSpec(
            operation="train_image_dit",
            name="icons-flow",
            inputs={"dataset": img_ds["id"]},
            hyperparams={"steps": 15, "batch_size": 8, "hidden_dim": 128},
        )
    )
    assert img_run.status == "completed", img_run.error
    assert img_run.output_artifact_id is not None

    # Serve via OpenAI-compatible /v1/images/generations and verify denoising trajectory
    gen_resp = client.post(
        "/v1/images/generations",
        json={"model": img_run.output_artifact_id, "prompt": "red circle", "num_steps": 8, "seed": 1},
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen_body = gen_resp.json()
    assert len(gen_body["data"][0]["b64_json"]) > 100
    assert len(gen_body["lathe_trajectory"]) == 5

    # Train real MLX Multimodal VLM
    vlm_run = runner.execute_sync(
        JobSpec(
            operation="train_vlm",
            name="shapes-vlm",
            inputs={"dataset": vlm_ds["id"]},
            hyperparams={"steps": 20, "batch_size": 16},
        )
    )
    assert vlm_run.status == "completed", vlm_run.error
    assert vlm_run.output_artifact_id is not None

    # Query VLM + verify 4x4 cross-modal patch attribution heatmap
    vlm_resp = client.post(
        "/api/interp/vlm-attribution",
        json={"artifact_id": vlm_run.output_artifact_id, "question": "What color and shape is this?", "sample_index": 0},
    )
    assert vlm_resp.status_code == 200, vlm_resp.text
    vlm_body = vlm_resp.json()
    assert vlm_body["grid_size"] == 4
    assert len(vlm_body["patch_attribution_grid"]) == 4
    assert vlm_body["answer"] in {"red circle", "blue square", "green triangle", "gold cross", "red", "blue", "green", "gold", "circle", "square", "triangle", "cross"}


def test_remote_colab_worker_protocol_and_file_upload(tmp_path: Path) -> None:
    app = create_app(workspace=tmp_path)
    client = TestClient(app)

    # 1. File upload endpoint
    up = client.post(
        "/api/artifacts/upload",
        data={"name": "uploaded-corpus", "subtype": "raw_corpus"},
        files={"file": ("notes.txt", b"Line one about ML.\nLine two about GPUs.\nLine three about MLX.\n", "text/plain")},
    )
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]

    # 2. Enqueue remote Colab job
    job = client.post(
        "/api/jobs",
        json={
            "operation": "finetune_lora",
            "name": "colab-lora-test",
            "inputs": {"dataset": ds_id},
            "hyperparams": {"steps": 10},
            "compute": {"driver": "colab_worker"},
        },
    )
    assert job.status_code == 200
    run_id = job.json()["id"]
    assert job.json()["status"] == "queued_remote"

    # 3. Verify unauthenticated worker call is rejected (401), then authenticate with Bearer token
    unauth = client.post(
        "/api/workers/register",
        json={"name": "unauth", "driver": "colab_worker", "gpu_name": "NVIDIA L4", "vram_gb": 24.0},
    )
    assert unauth.status_code == 401

    tok = client.get("/api/workers/token").json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}

    wrk = client.post(
        "/api/workers/register",
        headers=headers,
        json={"name": "colab-l4", "driver": "colab_worker", "gpu_name": "NVIDIA L4", "vram_gb": 24.0},
    ).json()
    wid = wrk["id"]

    poll = client.post(f"/api/workers/{wid}/poll", headers=headers).json()
    assert poll["run"] is not None
    assert poll["run"]["id"] == run_id

    # 4. Worker downloads dataset zip (authenticated)
    dl = client.get(f"/api/artifacts/{ds_id}/download", headers=headers)
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        assert "train.txt" in zf.namelist()

    # 5. Worker streams live metrics back
    m_resp = client.post(
        f"/api/workers/{wid}/runs/{run_id}/metrics",
        headers=headers,
        json={"step": 5, "train_loss": 1.23, "memory_gb": 12.4},
    )
    assert m_resp.status_code == 200

    # 6. Worker uploads trained checkpoint zip and completes run
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("adapter_config.json", '{"r": 16}')
        zf.writestr("adapters.safetensors", b"SIMULATED_BYTESTREAM_FOR_PROTOCOL_TEST")
    up_ckpt = client.post(
        f"/api/workers/{wid}/runs/{run_id}/upload-checkpoint",
        headers=headers,
        files={"file": ("checkpoint.zip", zbuf.getvalue(), "application/zip")},
    )
    assert up_ckpt.status_code == 200, up_ckpt.text
    assert up_ckpt.json()["category"] == "Weights"

    comp = client.post(f"/api/workers/{wid}/runs/{run_id}/complete", headers=headers, json={"status": "completed"})
    assert comp.status_code == 200

    run_state = client.get(f"/api/runs/{run_id}").json()
    assert run_state["run"]["status"] == "completed"
    assert len(run_state["metrics"]) == 1
    assert run_state["run"]["output_artifact_id"] is not None

    # 7. Verify Tailscale-first Colab & Modal script generators
    c_script = client.post(
        "/api/workers/colab-script",
        json={"server_url": "http://100.64.0.1:8420", "connection_mode": "tailscale_private"},
    ).json()
    assert "tailscaled" in c_script["script"]
    assert tok in c_script["script"]
    m_script = client.post(
        "/api/workers/modal-script",
        json={"spec": {"operation": "finetune_lora", "name": "m1"}, "gpu": "H100", "spend_cap_usd": 5.0},
    ).json()
    assert 'gpu="H100"' in m_script["script"]


def test_nanochat_variants_muon_chat_sft_and_moe(tmp_path: Path) -> None:
    app = create_app(workspace=tmp_path)
    client = TestClient(app)

    reg = LatheRegistry(tmp_path / "lathe.sqlite3")
    arts = reg.list_artifacts()
    nc_arch = next(a for a in arts if a.name == "nanochat-d6-mini")
    corpus = next(a for a in arts if a.subtype == "raw_corpus")
    sft_ds = next(a for a in arts if a.subtype == "sft_chat")
    tok = next(a for a in arts if a.category.value == "Tokenizer")
    runner = JobRunner(reg, workspace=tmp_path)

    # 1. Pretrain Nanochat variant (param-free RMSNorm + QK-Norm + ReLU² + untied) with Muon + AdamW!
    pt_run = runner.execute_sync(
        JobSpec(
            operation="pretrain",
            name="nanochat-muon-test",
            inputs={"architecture": nc_arch.id, "dataset": corpus.id, "tokenizer": tok.id},
            hyperparams={
                "steps": 8,
                "batch_size": 4,
                "seq_len": 32,
                "learning_rate": 8e-4,
                "optimizer": "muon",
                "eval_every": 4,
                "arch_override": {
                    "d_model": 64,
                    "n_layers": 2,
                    "n_heads": 4,
                    "n_kv_heads": 4,
                    "d_ff": 256,
                    "max_seq_len": 64,
                },
            },
        )
    )
    assert pt_run.status == "completed", pt_run.error
    pt_metrics = reg.get_metrics(pt_run.id)
    assert pt_metrics[-1].train_loss is not None and pt_metrics[0].train_loss is not None
    assert pt_metrics[-1].train_loss < pt_metrics[0].train_loss
    base_id = pt_run.output_artifact_id
    assert base_id is not None

    # 2. Native Chat SFT on that exact pretrained checkpoint (Nanochat Stage 2!)
    sft_run = runner.execute_sync(
        JobSpec(
            operation="chat_sft",
            name="nanochat-stage2",
            inputs={"base_weights": base_id, "dataset": sft_ds.id},
            hyperparams={"steps": 6, "learning_rate": 3e-4, "optimizer": "adamw", "eval_every": 3},
        )
    )
    assert sft_run.status == "completed", sft_run.error
    chat_id = sft_run.output_artifact_id
    assert chat_id is not None

    # 3. Multi-turn chat via /v1/chat/completions
    chat_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": chat_id,
            "use_chat_template": True,
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "Classify HTTP 502"},
            ],
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    assert "content" in chat_resp.json()["choices"][0]["message"]

    # 4. Sparse MoE + Sliding-Window Attention real MLX training check
    moe_arch = client.post(
        "/api/artifacts/architecture",
        json={
            "name": "tiny-moe-sw",
            "vocab_size": 512,
            "d_model": 64,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "d_ff": 128,
            "max_seq_len": 64,
            "norm_type": "layernorm",
            "qk_norm": True,
            "mlp_type": "moe",
            "n_experts": 4,
            "moe_top_k": 2,
            "sliding_window": 16,
        },
    ).json()
    moe_run = runner.execute_sync(
        JobSpec(
            operation="pretrain",
            name="moe-smoke",
            inputs={"architecture": moe_arch["id"], "dataset": corpus.id, "tokenizer": tok.id},
            hyperparams={"steps": 4, "batch_size": 2, "seq_len": 32, "eval_every": 4},
        )
    )
    assert moe_run.status == "completed", moe_run.error


def test_experiments_autodiff_sweep_and_arena(tmp_path: Path) -> None:
    app = create_app(workspace=tmp_path)
    client = TestClient(app)

    reg = LatheRegistry(tmp_path / "lathe.sqlite3")
    arts = reg.list_artifacts()
    nc_arch = next(a for a in arts if a.name == "nanochat-d6-mini")
    corpus = next(a for a in arts if a.subtype == "raw_corpus")
    tok = next(a for a in arts if a.category.value == "Tokenizer")
    runner = JobRunner(reg, workspace=tmp_path)

    # Run two experiments in the same group differing ONLY in optimizer + learning_rate
    r1 = runner.execute_sync(
        JobSpec(
            operation="pretrain",
            name="opt-adamw",
            experiment="muon-vs-adamw",
            notes="baseline adamw",
            inputs={"architecture": nc_arch.id, "dataset": corpus.id, "tokenizer": tok.id},
            hyperparams={
                "steps": 4,
                "batch_size": 2,
                "seq_len": 32,
                "learning_rate": 5e-4,
                "optimizer": "adamw",
                "eval_every": 4,
                "arch_override": {"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 4, "d_ff": 128, "max_seq_len": 64},
            },
        )
    )
    r2 = runner.execute_sync(
        JobSpec(
            operation="pretrain",
            name="opt-muon",
            experiment="muon-vs-adamw",
            notes="muon test",
            inputs={"architecture": nc_arch.id, "dataset": corpus.id, "tokenizer": tok.id},
            hyperparams={
                "steps": 4,
                "batch_size": 2,
                "seq_len": 32,
                "learning_rate": 1e-3,
                "optimizer": "muon",
                "eval_every": 4,
                "arch_override": {"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 4, "d_ff": 128, "max_seq_len": 64},
            },
        )
    )
    assert r1.status == "completed" and r2.status == "completed"

    # 1. Experiment grouping & star/note patch
    patched = client.patch(f"/api/runs/{r2.id}", json={"starred": True, "notes": "winner!"}).json()
    assert patched["starred"] is True and patched["notes"] == "winner!"

    exps = client.get("/api/experiments").json()
    grp = next(e for e in exps if e["name"] == "muon-vs-adamw")
    assert grp["run_count"] == 2

    # 2. Auto-diff identifies ONLY the knobs that changed (learning_rate & optimizer)
    cmp = client.post("/api/experiments/compare", json={"run_ids": [r1.id, r2.id]}).json()
    assert "learning_rate" in cmp["diff_keys"]
    assert "optimizer" in cmp["diff_keys"]
    assert "steps" in cmp["same_keys"]

    # 3. Side-by-side Checkpoint Arena (Model A vs Model B)
    arena = client.post(
        "/api/arena/compare",
        json={
            "model_a_id": r1.output_artifact_id,
            "model_b_id": r2.output_artifact_id,
            "prompts": ["Machine learning models"],
            "use_chat_template": False,
            "max_tokens": 8,
        },
    )
    assert arena.status_code == 200, arena.text
    assert len(arena.json()["rows"]) == 1
    assert "text" in arena.json()["rows"][0]["a"] and "text" in arena.json()["rows"][0]["b"]

    # 4. Sweep API queues multiple remote runs in one shot
    sw = client.post(
        "/api/jobs/sweep",
        json={
            "base_spec": {
                "operation": "pretrain",
                "name": "lr-sweep",
                "experiment": "sweep-exp",
                "inputs": {},
                "hyperparams": {"steps": 10},
                "compute": {"driver": "colab_worker"},
            },
            "sweep_param": "learning_rate",
            "sweep_values": ["1e-4", "3e-4", "1e-3"],
        },
    )
    assert sw.status_code == 200
    assert len(sw.json()) == 3
    assert [x["spec"]["hyperparams"]["learning_rate"] for x in sw.json()] == [1e-4, 3e-4, 1e-3]
