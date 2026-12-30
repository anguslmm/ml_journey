"""Real MLX Mechanistic Interpretability: Activation Capture, Sparse Autoencoder (SAE) Training,
Feature Discovery, Live Activation Steering, and Steered-to-DPO Preference Synthesis."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten

from lathe.config import get_artifacts_dir
from lathe.datasets import ingest_preference_pairs
from lathe.engines.mlx_pretrain import LatheTransformer, load_lathe_checkpoint
from lathe.registry import LatheRegistry
from lathe.schemas import ArtifactCategory, ArtifactRecord


class SparseAutoencoder(nn.Module):
    """Overcomplete L1 Sparse Autoencoder operating on a Transformer layer's residual stream."""

    def __init__(self, d_model: int, d_sae: int):
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        scale = (2.0 / d_model) ** 0.5
        self.W_enc = mx.random.normal((d_model, d_sae)) * scale
        self.b_enc = mx.zeros((d_sae,))
        W_dec_init = mx.random.normal((d_sae, d_model)) * scale
        norms = mx.sqrt(mx.sum(W_dec_init * W_dec_init, axis=-1, keepdims=True) + 1e-8)
        self.W_dec = W_dec_init / norms
        self.b_dec = mx.zeros((d_model,))

    def encode(self, x: mx.array) -> mx.array:
        return nn.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f: mx.array) -> mx.array:
        return f @ self.W_dec + self.b_dec

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        f = self.encode(x)
        x_hat = self.decode(f)
        return x_hat, f

    def normalize_decoder(self) -> None:
        norms = mx.sqrt(mx.sum(self.W_dec * self.W_dec, axis=-1, keepdims=True) + 1e-8)
        self.W_dec = self.W_dec / norms


def capture_layer_activations(
    *,
    registry: LatheRegistry,
    weights_artifact: ArtifactRecord,
    corpus_artifact: ArtifactRecord,
    layer_idx: int = 1,
    max_tokens: int = 1500,
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Run real text through a LatheTransformer checkpoint and save layer residual activations."""
    ckpt_dir = Path(weights_artifact.uri)
    model, cfg, tokenizer = load_lathe_checkpoint(ckpt_dir)
    clamped_layer = max(1, min(layer_idx, cfg.n_layers))

    corpus_txt_path = Path(corpus_artifact.uri) / "train.txt"
    if not corpus_txt_path.exists():
        # Fallback for SFT jsonl
        sft_path = Path(corpus_artifact.uri) / "train.jsonl"
        text = sft_path.read_text(encoding="utf-8") if sft_path.exists() else "Machine learning models learn patterns."
    else:
        text = corpus_txt_path.read_text(encoding="utf-8")

    ids = tokenizer.encode(text).ids[:max_tokens]
    if len(ids) < 8:
        ids = (ids * 8)[:32]

    all_acts: list[np.ndarray] = []
    all_toks: list[str] = []
    all_ctx: list[str] = []

    chunk = cfg.max_seq_len
    for start in range(0, len(ids), chunk):
        seg = ids[start : start + chunk]
        if len(seg) < 2:
            continue
        x = mx.array([seg], dtype=mx.int32)
        res = model.forward_with_intermediates(x)
        h = res["layer_hiddens"][clamped_layer][0]  # [T, d_model]
        mx.eval(h)
        all_acts.append(np.array(h.tolist(), dtype=np.float32))
        for j, tid in enumerate(seg):
            all_toks.append(tokenizer.decode([tid]))
            ctx_ids = seg[max(0, j - 4) : min(len(seg), j + 4)]
            all_ctx.append(tokenizer.decode(ctx_ids))

    acts_mat = np.concatenate(all_acts, axis=0)
    out_dir = get_artifacts_dir(workspace) / f"acts_{weights_artifact.id}_L{clamped_layer}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "activations.npy", acts_mat)
    meta = {
        "weights_artifact_id": weights_artifact.id,
        "layer_idx": clamped_layer,
        "num_tokens": int(acts_mat.shape[0]),
        "d_model": int(acts_mat.shape[1]),
        "tokens": all_toks,
        "contexts": all_ctx,
    }
    (out_dir / "tokens_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    size_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())

    return registry.register_artifact(
        name=f"acts-{weights_artifact.name}-L{clamped_layer}",
        category=ArtifactCategory.ANALYSIS,
        subtype="activation_cache",
        format="NumPy Float32 + JSON",
        uri=str(out_dir),
        size_bytes=size_bytes,
        parent_ids=[weights_artifact.id, corpus_artifact.id],
        metadata={
            "weights_artifact_id": weights_artifact.id,
            "layer_idx": clamped_layer,
            "num_tokens": int(acts_mat.shape[0]),
            "d_model": int(acts_mat.shape[1]),
        },
    )


def run_mlx_sae_train(
    *,
    registry: LatheRegistry,
    activation_artifact: ArtifactRecord,
    out_dir: Path,
    expansion_factor: int = 4,
    l1_coeff: float = 0.05,
    steps: int = 60,
    batch_size: int = 64,
    learning_rate: float = 2e-3,
    on_metric: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Train a real L1 Sparse Autoencoder in MLX and build a feature dashboard manifest."""
    act_dir = Path(activation_artifact.uri)
    acts_np = np.load(act_dir / "activations.npy")
    tok_meta = json.loads((act_dir / "tokens_meta.json").read_text(encoding="utf-8"))

    n_samples, d_model = acts_np.shape
    d_sae = d_model * expansion_factor
    acts_mx = mx.array(acts_np)

    sae = SparseAutoencoder(d_model, d_sae)
    mx.eval(sae.parameters())
    optimizer = optim.AdamW(learning_rate=learning_rate)

    def loss_fn(m: SparseAutoencoder, batch: mx.array):
        x_hat, f = m(batch)
        recon = mx.mean((x_hat - batch) ** 2)
        sparsity = mx.mean(mx.abs(f))
        return recon + l1_coeff * sparsity

    loss_and_grad = nn.value_and_grad(sae, loss_fn)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if should_cancel and should_cancel():
            break
        idx = np.random.randint(0, n_samples, size=min(batch_size, n_samples))
        batch = mx.array(acts_np[idx])
        loss, grads = loss_and_grad(sae, batch)
        optimizer.update(sae, grads)
        sae.normalize_decoder()
        mx.eval(sae.parameters(), optimizer.state, loss)

        if step == 1 or step % max(5, steps // 10) == 0 or step == steps:
            x_hat_all, f_all = sae(acts_mx)
            recon_val = float(mx.mean((x_hat_all - acts_mx) ** 2).item())
            l0_val = float(mx.mean(mx.sum(f_all > 0.05, axis=-1)).item())
            dead_frac = float(mx.mean(mx.max(f_all, axis=0) <= 1e-4).item()) * 100.0
            if on_metric:
                on_metric(
                    {
                        "step": step,
                        "train_loss": round(float(loss.item()), 4),
                        "eval_loss": round(recon_val, 4),
                        "learning_rate": learning_rate,
                        "grad_norm": round(l0_val, 2),  # Logged L0 active features/token
                        "tokens_per_sec": round(n_samples / max(time.perf_counter() - t0, 0.01), 1),
                        "memory_gb": round(mx.get_peak_memory() / (1024**3), 3) if hasattr(mx, "get_peak_memory") else 0.0,
                        "sample_output": f"L0={l0_val:.1f} active features/tok | Recon MSE={recon_val:.4f} | Dead={dead_frac:.1f}%",
                    }
                )

    # Extract top features + top activating token contexts for the UI Feature Explorer
    _, f_full = sae(acts_mx)
    mx.eval(f_full)
    f_np = np.array(f_full.tolist(), dtype=np.float32)  # [N, d_sae]
    feature_max = f_np.max(axis=0)
    top_feature_ids = np.argsort(-feature_max)[:24].tolist()

    tokens_list = tok_meta["tokens"]
    contexts_list = tok_meta["contexts"]
    features_catalog = []
    for fid in top_feature_ids:
        vals = f_np[:, fid]
        if float(vals.max()) <= 1e-4:
            continue
        top_pos = np.argsort(-vals)[:4].tolist()
        examples = [
            {
                "token": tokens_list[p],
                "context": contexts_list[p],
                "activation": round(float(vals[p]), 3),
            }
            for p in top_pos
            if float(vals[p]) > 0
        ]
        # Auto-label from top activating tokens
        top_tok_label = " / ".join(dict.fromkeys(e["token"].strip() or "␣" for e in examples[:3]))
        features_catalog.append(
            {
                "feature_id": int(fid),
                "label": f"F#{fid}: {top_tok_label}",
                "max_activation": round(float(vals.max()), 3),
                "fire_rate_pct": round(float((vals > 0.05).mean() * 100.0), 1),
                "top_examples": examples,
            }
        )

    sae_dir = out_dir / "sae_weights"
    sae_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(sae_dir / "sae.safetensors"), dict(tree_flatten(sae.parameters())))
    sae_cfg = {
        "d_model": d_model,
        "d_sae": d_sae,
        "layer_idx": tok_meta["layer_idx"],
        "weights_artifact_id": tok_meta["weights_artifact_id"],
        "l1_coeff": l1_coeff,
        "features": features_catalog,
    }
    (sae_dir / "sae_config.json").write_text(json.dumps(sae_cfg, indent=2), encoding="utf-8")

    return {
        "sae_dir": str(sae_dir),
        "d_model": d_model,
        "d_sae": d_sae,
        "layer_idx": tok_meta["layer_idx"],
        "weights_artifact_id": tok_meta["weights_artifact_id"],
        "num_active_features": len(features_catalog),
        "features": features_catalog,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _generate_with_steering(
    model: LatheTransformer,
    tokenizer,
    prompt: str,
    layer_idx: int,
    steering_vec: mx.array | None,
    max_new_tokens: int = 28,
    temperature: float = 0.5,
) -> str:
    ids = tokenizer.encode(prompt).ids or [1]
    max_seq = model.cfg.max_seq_len
    gen: list[int] = []
    for _ in range(max_new_tokens):
        x = mx.array([ids[-max_seq:]], dtype=mx.int32)
        h = model.embed_tokens(x)
        for i, layer in enumerate(model.layers):
            h, _ = layer(h, return_attn=False)
            if steering_vec is not None and (i + 1) == layer_idx:
                h = h + steering_vec
        logits = model.project_to_vocab(h)[0, -1, :]
        if temperature <= 0.05:
            nxt = int(mx.argmax(logits).item())
        else:
            probs = mx.softmax(logits / temperature)
            nxt = int(mx.random.categorical(mx.log(probs + 1e-9)).item())
        ids.append(nxt)
        gen.append(nxt)
    return tokenizer.decode(gen)


def run_live_steering(
    *,
    weights_artifact: ArtifactRecord,
    sae_artifact: ArtifactRecord,
    prompt: str,
    clamps: dict[int, float],  # {feature_id: alpha}
    max_new_tokens: int = 28,
) -> dict[str, Any]:
    """Run real side-by-side Baseline vs. SAE-Steered generation on a Lathe MLX checkpoint."""
    model, _, tokenizer = load_lathe_checkpoint(Path(weights_artifact.uri))
    sae_dir = Path(sae_artifact.uri)
    sae_cfg = json.loads((sae_dir / "sae_config.json").read_text(encoding="utf-8"))
    sae_weights = mx.load(str(sae_dir / "sae.safetensors"))
    W_dec = sae_weights["W_dec"]  # [d_sae, d_model]
    layer_idx = int(sae_cfg["layer_idx"])

    steering_vec = mx.zeros((W_dec.shape[1],))
    active_clamps = []
    for fid, alpha in clamps.items():
        if abs(alpha) > 1e-4 and 0 <= int(fid) < W_dec.shape[0]:
            steering_vec = steering_vec + float(alpha) * W_dec[int(fid)]
            active_clamps.append({"feature_id": int(fid), "alpha": float(alpha)})
    mx.eval(steering_vec)

    mx.random.seed(42)
    baseline = _generate_with_steering(
        model, tokenizer, prompt, layer_idx, None, max_new_tokens=max_new_tokens, temperature=0.35
    )
    mx.random.seed(42)
    steered = _generate_with_steering(
        model,
        tokenizer,
        prompt,
        layer_idx,
        steering_vec if active_clamps else None,
        max_new_tokens=max_new_tokens,
        temperature=0.35,
    )
    return {
        "prompt": prompt,
        "layer_idx": layer_idx,
        "active_clamps": active_clamps,
        "baseline_output": baseline,
        "steered_output": steered,
    }


def synthesize_steered_dpo_dataset(
    *,
    registry: LatheRegistry,
    weights_artifact: ArtifactRecord,
    sae_artifact: ArtifactRecord,
    dataset_name: str,
    prompts: list[str],
    clamps: dict[int, float],
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Unusual Research Path: Synthesize real preference_pairs (chosen=steered, rejected=baseline) for DPO."""
    records = []
    for p in prompts:
        res = run_live_steering(
            weights_artifact=weights_artifact,
            sae_artifact=sae_artifact,
            prompt=p,
            clamps=clamps,
            max_new_tokens=24,
        )
        records.append(
            {
                "prompt": p,
                "chosen": res["steered_output"],
                "rejected": res["baseline_output"],
            }
        )
    return ingest_preference_pairs(
        registry=registry,
        name=dataset_name,
        records=records,
        workspace=workspace,
        parent_ids=[weights_artifact.id, sae_artifact.id],
    )
