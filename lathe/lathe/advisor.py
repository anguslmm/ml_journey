"""3-Layer Plain-English Inline Advisor and Automated Training Diagnostics."""

from __future__ import annotations

from typing import Any

from lathe.schemas import MetricPoint

ADVISOR_CATALOG: dict[str, dict[str, str]] = {
    "qlora": {
        "title": "QLoRA (4-bit Quantized LoRA)",
        "summary": "Compresses the frozen base model to 4-bit and trains small adapter matrices (~0.5–1% of params).",
        "detail": "Cuts memory usage by ~65% compared to 16-bit LoRA with minimal quality drop. Ideal for fine-tuning 1B–8B models locally on your 32 GB Apple M2 Max.",
        "when_to_change": "Switch to 16-bit LoRA if you have plenty of spare Metal memory and want slightly faster gradient steps; use Full Fine-Tune only on large cloud datasets.",
        "code_hint": "mlx_lm.lora --model <repo> --train --batch-size 4 --num-layers 16",
    },
    "lora": {
        "title": "LoRA (16-bit Low-Rank Adaptation)",
        "summary": "Freezes base weights in fp16/bf16 and learns low-rank update matrices A and B.",
        "detail": "Updates ΔW = B·A where rank r << d_model. Avoids catastrophic forgetting and produces tiny 20–100 MB adapter files you can merge or swap anytime.",
        "when_to_change": "Drop to QLoRA 4-bit if your model + activations exceed 24 GB usable Metal memory.",
        "code_hint": "mlx_lm.lora --model <repo> --train --num-layers 16 --learning-rate 2e-4",
    },
    "pretrain": {
        "title": "Pretraining from Scratch (Causal LM)",
        "summary": "Initializes random weights from an Architecture blueprint and predicts the next token across a raw text corpus.",
        "detail": "Uses a modern Llama-style Transformer (RMSNorm, Rotary Position Embeddings, Grouped-Query Attention, SwiGLU) trained natively in Apple MLX with AdamW + cosine decay.",
        "when_to_change": "Use 2M–50M params on your M2 Max for fast architecture & scaling experiments (seconds to minutes). Dispatch to a Colab GPU worker for larger runs.",
        "code_hint": "LatheTransformer(d_model, n_layers, n_heads, n_kv_heads, d_ff)",
    },
    "dpo": {
        "title": "DPO (Direct Preference Optimization)",
        "summary": "Teaches the model to prefer 'chosen' completions over 'rejected' completions without a separate reward model.",
        "detail": "Compares the policy model's log-probability margin against a frozen reference copy, weighted by beta (β). Higher β stays closer to the reference model; lower β changes behavior faster.",
        "when_to_change": "Use β = 0.1–0.2 by default. Lower learning rate (~5e-5 to 2e-4) than pretraining so the model doesn't collapse into repetitive text.",
        "code_hint": "loss = -log_sigmoid(beta * ((logp_w - ref_w) - (logp_l - ref_l)))",
    },
    "grpo": {
        "title": "GRPO / RLVR (Verifiable Reward RL)",
        "summary": "Generates multiple candidate rollouts per prompt, checks each with a deterministic verifier, and reinforces winners.",
        "detail": "Group Relative Policy Optimization avoids a value critic network by normalizing rewards within each prompt's rollout group: A_i = (r_i - mean(r)) / std(r). Works great for JSON validity, math, and code.",
        "when_to_change": "Increase group_size (e.g. 4 → 8) if reward signal is noisy; keep kl_beta > 0.02 so the model does not drift into gibberish.",
        "code_hint": "adv = (rewards - mean(rewards)) / (std(rewards) + 1e-6); loss = -(adv * logp).mean() + kl_beta * kl",
    },
    "sae": {
        "title": "Sparse Autoencoder (SAE)",
        "summary": "Decomposes dense neural activations into a wider dictionary of sparse, human-interpretable features.",
        "detail": "Trains an overcomplete encoder/decoder (e.g. 4x–8x expansion) with an L1 sparsity penalty so only a handful of features fire per token (low L0), untangling superposition.",
        "when_to_change": "Raise l1_coeff if L0 (active features per token) is too dense; lower l1_coeff if reconstruction loss is high or too many features go dead.",
        "code_hint": "f = relu((x - b_dec) @ W_enc + b_enc); x_hat = f @ W_dec + b_dec; loss = mse(x_hat, x) + l1 * f.abs().mean()",
    },
    "steering": {
        "title": "Activation Steering vs. Fine-Tuning",
        "summary": "Adds a scaled SAE feature vector directly into a layer's residual stream during generation.",
        "detail": "Lets you causally test whether a discovered feature controls tone, format, or concepts in milliseconds at zero training cost. Once validated, synthesize steered preference pairs and run DPO to make the behavior permanent!",
        "when_to_change": "Start with alpha between +1.0 and +3.0. Very large alphas (>6.0) overwhelm the residual stream and cause repetition.",
        "code_hint": "h_layer = h_layer + alpha * sae.W_dec[feature_idx]",
    },
    "image_dit": {
        "title": "Image Flow-Matching (Rectified Flow)",
        "summary": "Learns a velocity field that smoothly transports Gaussian noise into conditioned images along straight paths.",
        "detail": "Unlike classic multi-hundred-step DDPM, Flow-Matching predicts v = x_data - x_noise at random t ∈ [0, 1] and generates crisp images in just 12–20 Euler ODE steps.",
        "when_to_change": "Great locally for 16×16–32×32 research/icon experiments on M2 Max; use the Colab GPU Worker with Diffusers for full 1024×1024 Flux/SDXL LoRAs.",
        "code_hint": "x_t = (1 - t) * noise + t * img; target_v = img - noise; loss = mse(model(x_t, t, cond), target_v)",
    },
    "vlm": {
        "title": "Multimodal Vision-Language Model (VLM)",
        "summary": "Splits an image into visual patches, projects them into the language model's token embedding space, and answers questions.",
        "detail": "Because visual patch tokens sit right beside text tokens in the Transformer sequence, attention heads directly reveal which image regions drove the model's answer (Cross-Modal Patch Attribution).",
        "when_to_change": "Use smaller patch sizes (e.g. 4×4 on 16×16 images) for sharper spatial attribution.",
        "code_hint": "tokens = concat([vision_projector(patches), text_embeddings], axis=1)",
    },
    "merge": {
        "title": "Weight Merging (Linear / SLERP)",
        "summary": "Combines two checkpoints sharing the same architecture into a single model without extra training.",
        "detail": "Spherical Linear Interpolation (SLERP) preserves weight norm magnitude better than naive averaging, often combining specialized capabilities from two separate fine-tunes.",
        "when_to_change": "Use alpha=0.5 for equal blend, or 0.2/0.8 to bias toward one parent checkpoint.",
        "code_hint": "w_merged = (1 - alpha) * w_a + alpha * w_b  # or SLERP along hypersphere",
    },
    "lora_rank": {
        "title": "LoRA Rank (r)",
        "summary": "Controls how much new capacity each adapter layer can store.",
        "detail": "Rank 8–16 works best for style, JSON schemas, and task specialization with low overfitting risk. Rank 32–64 adds capacity for dense domain facts.",
        "when_to_change": "Lower r if eval loss rises early (overfitting); raise r if training loss plateaus too high.",
        "code_hint": "lora_parameters={'rank': r, 'alpha': r * 2, 'dropout': 0.05}",
    },
    "learning_rate": {
        "title": "Learning Rate (LR)",
        "summary": "Step size taken along the gradient on every optimizer update.",
        "detail": "Too high causes loss spikes or NaN divergence; too low wastes steps barely moving. Good defaults: 1e-4 to 3e-4 for LoRA, 5e-4 to 1e-3 for small from-scratch transformers.",
        "when_to_change": "Cut LR in half immediately if gradient norm spikes above 5.0 or loss oscillates.",
        "code_hint": "optim.AdamW(learning_rate=cosine_decay(lr, warmup_steps))",
    },
    "gqa": {
        "title": "Grouped-Query Attention (n_kv_heads)",
        "summary": "Shares Key/Value heads across groups of Query heads.",
        "detail": "When n_kv_heads < n_heads (e.g. 4 KV heads for 8 Q heads), KV-cache memory shrinks proportionally during inference with almost zero quality loss.",
        "when_to_change": "Set n_kv_heads == n_heads for classic Multi-Head Attention (MHA), or 1 for Multi-Query Attention (MQA).",
        "code_hint": "kv_heads = n_kv_heads; repeats = n_heads // n_kv_heads",
    },
    "logit_lens": {
        "title": "Logit Lens (Mechanistic Interpretability)",
        "summary": "Applies the final layer norm + unembedding matrix directly to every intermediate layer's hidden state.",
        "detail": "Reveals which exact layer shifts the model's prediction toward the right answer—helpful for debugging factual recall, grokking, and syntax vs. semantics.",
        "when_to_change": "Pair with attention weights and SAE steering to confirm causal circuits.",
        "code_hint": "logits_l = lm_head(final_norm(hidden_state_l))",
    },
}


def diagnose_metrics(metrics: list[MetricPoint]) -> list[dict[str, Any]]:
    """Analyze real training metrics and emit plain-English diagnostic alerts."""
    alerts: list[dict[str, Any]] = []
    if len(metrics) < 3:
        return alerts

    eval_points = [m for m in metrics if m.eval_loss is not None]
    if len(eval_points) >= 3:
        best = min(eval_points, key=lambda m: m.eval_loss or 999.0)
        latest = eval_points[-1]
        if (
            best.step < latest.step
            and best.eval_loss is not None
            and latest.eval_loss is not None
            and latest.eval_loss > best.eval_loss * 1.06
        ):
            alerts.append(
                {
                    "severity": "warning",
                    "code": "overfitting",
                    "title": f"Likely overfitting after Step {best.step}",
                    "message": (
                        f"Eval loss bottomed at {best.eval_loss:.3f} (Step {best.step}) and climbed to "
                        f"{latest.eval_loss:.3f} (Step {latest.step}) while train loss kept dropping. "
                        f"Consider using Checkpoint {best.step}, lowering LoRA rank, or adding more data."
                    ),
                    "recommended_step": best.step,
                }
            )

    train_losses = [m for m in metrics if m.train_loss is not None]
    if len(train_losses) >= 4:
        recent = train_losses[-1]
        prev = train_losses[-2]
        if (
            recent.train_loss is not None
            and prev.train_loss is not None
            and recent.train_loss > prev.train_loss * 1.6
            and recent.train_loss > 1.0
        ):
            alerts.append(
                {
                    "severity": "error",
                    "code": "loss_spike",
                    "title": f"Loss spike detected at Step {recent.step}",
                    "message": (
                        f"Train loss jumped from {prev.train_loss:.3f} to {recent.train_loss:.3f}. "
                        "Try cutting learning rate by 2x or enabling tighter gradient clipping."
                    ),
                }
            )

    grad_spikes = [m for m in metrics if m.grad_norm is not None and m.grad_norm > 8.0]
    if grad_spikes:
        worst = max(grad_spikes, key=lambda m: m.grad_norm or 0.0)
        alerts.append(
            {
                "severity": "warning",
                "code": "grad_norm_high",
                "title": f"High gradient norm ({worst.grad_norm:.2f}) at Step {worst.step}",
                "message": "Large gradients indicate aggressive updates. Consider adding warmup steps or lowering LR.",
            }
        )

    return alerts
