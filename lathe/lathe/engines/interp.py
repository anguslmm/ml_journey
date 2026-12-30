"""Real Mechanistic Interpretability Engine: Logit Lens & Attention Head Inspector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx

from lathe.engines.mlx_pretrain import load_lathe_checkpoint
from lathe.schemas import ArtifactRecord


def _top_k_predictions(logits_1d: mx.array, decode_fn, k: int = 5) -> list[dict[str, Any]]:
    probs = mx.softmax(logits_1d)
    mx.eval(probs)
    # Sort indices descending via argsort on negative probs
    order = mx.argsort(-probs)[:k]
    mx.eval(order)
    top_ids = [int(i) for i in order.tolist()]
    top_probs = [float(probs[i].item()) for i in top_ids]
    out = []
    for tid, p in zip(top_ids, top_probs):
        tok_str = decode_fn([tid])
        out.append({"token_id": tid, "token": tok_str, "prob": round(p * 100.0, 2)})
    return out


def run_logit_lens_and_attention(
    artifact: ArtifactRecord,
    prompt: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run real Logit Lens + Attention extraction on a Lathe MLX checkpoint or mlx-lm repo."""
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    ckpt_path = Path(artifact.uri)

    # Path 1: Lathe pretrained MLX Transformer (model.safetensors + config.json + tokenizer.json)
    if ckpt_path.exists() and (ckpt_path / "config.json").exists() and (ckpt_path / "model.safetensors").exists():
        model, cfg, tokenizer = load_lathe_checkpoint(ckpt_path)
        enc = tokenizer.encode(prompt)
        ids = enc.ids[: cfg.max_seq_len]
        if not ids:
            raise ValueError("Tokenizer produced zero tokens for prompt.")
        token_labels = [tokenizer.decode([tid]) for tid in ids]

        x = mx.array([ids], dtype=mx.int32)
        res = model.forward_with_intermediates(x)
        hiddens = res["layer_hiddens"]  # len = n_layers + 1 (embed + each block)
        attns = res["layer_attns"]  # list of [1, n_heads, T, T]

        # Build Logit Lens per token position across every layer
        # layer_hiddens[0] is raw embedding, layer_hiddens[1..L] are transformer block outputs
        per_token: list[dict[str, Any]] = []
        for pos, tok_str in enumerate(token_labels):
            layers_out = []
            for layer_idx, h in enumerate(hiddens):
                logits_pos = model.project_to_vocab(h[0, pos : pos + 1, :])[0]
                preds = _top_k_predictions(logits_pos, tokenizer.decode, k=top_k)
                layers_out.append(
                    {
                        "layer": "Embed" if layer_idx == 0 else f"Layer {layer_idx}",
                        "layer_idx": layer_idx,
                        "top_predictions": preds,
                    }
                )
            per_token.append({"pos": pos, "token": tok_str, "token_id": ids[pos], "layers": layers_out})

        # Extract attention matrices (average + per-head for each layer)
        attention_maps: list[dict[str, Any]] = []
        for l_idx, a in enumerate(attns):
            mx.eval(a)
            arr = a[0]  # [n_heads, T, T]
            heads_list = []
            for h_idx in range(arr.shape[0]):
                mat = [[round(float(v), 3) for v in row] for row in arr[h_idx].tolist()]
                heads_list.append({"head": h_idx, "matrix": mat})
            attention_maps.append({"layer": f"Layer {l_idx + 1}", "heads": heads_list})

        return {
            "artifact_id": artifact.id,
            "artifact_name": artifact.name,
            "engine": "lathe_mlx_transformer",
            "prompt": prompt,
            "tokens": token_labels,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "logit_lens": per_token,
            "attention_maps": attention_maps,
        }

    # Path 2: Hugging Face / mlx-lm base model (with optional LoRA adapter)
    import mlx_lm

    adapter_path = None
    model_ref = artifact.uri
    if artifact.subtype == "lora_adapter":
        adapter_path = artifact.uri
        model_ref = artifact.metadata.get("base_model", artifact.uri)

    model, tokenizer = mlx_lm.load(model_ref, adapter_path=adapter_path)
    ids = tokenizer.encode(prompt)[:128]
    token_labels = [tokenizer.decode([tid]) for tid in ids]
    x = mx.array([ids], dtype=mx.int32)

    inner = getattr(model, "model", model)
    embed = getattr(inner, "embed_tokens", None)
    layers = getattr(inner, "layers", None)
    norm = getattr(inner, "norm", None)
    lm_head = getattr(model, "lm_head", None)

    if embed is None or layers is None or norm is None:
        raise RuntimeError(f"Model architecture for {model_ref} does not expose standard embed_tokens/layers/norm.")

    h = embed(x)
    # Sample up to 8 evenly spaced layers if model is deep (keeps UI snappy)
    total_layers = len(layers)
    sample_indices = sorted(set([0, total_layers - 1] + [int(round(i * (total_layers - 1) / 6)) for i in range(7)]))
    captured: list[tuple[str, mx.array]] = [("Embed", h)]

    for idx, layer in enumerate(layers):
        h = layer(h, mask="causal", cache=None)
        if idx in sample_indices:
            captured.append((f"Layer {idx + 1}", h))

    def _project(vec: mx.array) -> mx.array:
        vn = norm(vec)
        if lm_head is not None:
            return lm_head(vn)
        return embed.as_linear(vn)

    per_token = []
    for pos, tok_str in enumerate(token_labels):
        layers_out = []
        for l_idx, (l_name, h_mat) in enumerate(captured):
            logits_pos = _project(h_mat[0, pos : pos + 1, :])[0]
            preds = _top_k_predictions(logits_pos, tokenizer.decode, k=top_k)
            layers_out.append({"layer": l_name, "layer_idx": l_idx, "top_predictions": preds})
        per_token.append({"pos": pos, "token": tok_str, "token_id": ids[pos], "layers": layers_out})

    return {
        "artifact_id": artifact.id,
        "artifact_name": artifact.name,
        "engine": "mlx_lm_logit_lens",
        "prompt": prompt,
        "tokens": token_labels,
        "n_layers": total_layers,
        "n_heads": 0,
        "logit_lens": per_token,
        "attention_maps": [],
    }
