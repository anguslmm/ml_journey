"""Real Apple Silicon MLX Transformer Pretraining & Native Chat-SFT Engine.

Supports authentic modern architectural variants:
- Norm: Learnable RMSNorm | Parameter-free RMSNorm (Nanochat) | LayerNorm
- Attention: MHA / GQA / MQA + RoPE + optional QK-Norm (Nanochat/Gemma/Qwen3) + optional Sliding Window
- MLP: SwiGLU (Llama/Qwen) | ReLU² (Nanochat) | GELU (GPT-2) | Top-K Sparse MoE
- Optimizers: AdamW | Muon + AdamW Hybrid (Newton-Schulz orthogonalized updates on 2D hidden weights!)
- Training modes: Pretrain from scratch AND Native Chat SFT (assistant-only loss masking!)
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from tokenizers import Tokenizer

from lathe.schemas import TransformerArchConfig

CHAT_USER_TAG = "<|user|>\n"
CHAT_ASST_TAG = "\n<|assistant|>\n"
CHAT_END_TAG = "\n<|end|>\n"


class NoParamRMSNorm(nn.Module):
    """Parameter-free RMSNorm as used in Karpathy's nanochat."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)


def _make_norm(d_model: int, norm_type: str) -> nn.Module:
    if norm_type == "rmsnorm_nofit":
        return NoParamRMSNorm()
    if norm_type == "layernorm":
        return nn.LayerNorm(d_model)
    return nn.RMSNorm(d_model)


def _causal_mask(T: int, sliding_window: int | None, dtype: Any) -> mx.array:
    mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(dtype)
    if sliding_window is not None and sliding_window > 0 and T > sliding_window:
        # Mask positions where key is more than sliding_window steps behind query
        rows = mx.arange(T)[:, None]
        cols = mx.arange(T)[None, :]
        too_far = (rows - cols) >= sliding_window
        mask = mx.where(too_far, mx.array(-1e9, dtype=dtype), mask)
    return mask


class GQAWithCache(nn.Module):
    """Grouped-Query / Multi-Head / Multi-Query Attention with RoPE, optional QK-Norm, and optional Sliding Window."""

    def __init__(self, cfg: TransformerArchConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.repeats = self.n_heads // self.n_kv_heads
        self.scale = self.head_dim**-0.5
        self.qk_norm = cfg.qk_norm
        self.sliding_window = cfg.sliding_window

        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)
        self.q_norm = NoParamRMSNorm() if cfg.qk_norm else None
        self.k_norm = NoParamRMSNorm() if cfg.qk_norm else None

    def __call__(self, x: mx.array, return_attn: bool = False) -> tuple[mx.array, mx.array | None]:
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self.rope(q)
        k = self.rope(k)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.repeats > 1:
            k = mx.repeat(k, self.repeats, axis=1)
            v = mx.repeat(v, self.repeats, axis=1)

        mask = _causal_mask(T, self.sliding_window, q.dtype)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale + mask
        attn = mx.softmax(scores, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, -1)
        return self.o_proj(out), (attn if return_attn else None)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: TransformerArchConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class ReLUSquaredMLP(nn.Module):
    """Nanochat-style ReLU² MLP: sparse, fast, 2 matrices instead of 3."""

    def __init__(self, cfg: TransformerArchConfig):
        super().__init__()
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.up_proj(x))
        return self.down_proj(h * h)


class GELUMLP(nn.Module):
    """Classic GPT-2 GELU MLP."""

    def __init__(self, cfg: TransformerArchConfig):
        super().__init__()
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.gelu(self.up_proj(x)))


class SparseMoEMLP(nn.Module):
    """Real Top-K Sparse Mixture-of-Experts MLP with learned router gating."""

    def __init__(self, cfg: TransformerArchConfig):
        super().__init__()
        self.n_experts = max(2, cfg.n_experts)
        self.top_k = max(1, min(cfg.moe_top_k, self.n_experts))
        self.router = nn.Linear(cfg.d_model, self.n_experts, bias=False)
        self.experts = [ReLUSquaredMLP(cfg) for _ in range(self.n_experts)]

    def __call__(self, x: mx.array) -> mx.array:
        # Router logits [B, T, E] -> keep top-k experts per token
        logits = self.router(x)
        probs = mx.softmax(logits, axis=-1)
        # Mask out non-top-k entries cleanly (differentiable straight-through gating)
        sorted_probs = mx.sort(probs, axis=-1)
        thresh = sorted_probs[..., -self.top_k : -self.top_k + 1]
        masked = mx.where(probs >= thresh, probs, mx.zeros_like(probs))
        weights = masked / (mx.sum(masked, axis=-1, keepdims=True) + 1e-8)

        out = mx.zeros_like(x)
        for i, expert in enumerate(self.experts):
            out = out + weights[..., i : i + 1] * expert(x)
        return out


def _make_mlp(cfg: TransformerArchConfig) -> nn.Module:
    if cfg.mlp_type == "relu_sq":
        return ReLUSquaredMLP(cfg)
    if cfg.mlp_type == "gelu":
        return GELUMLP(cfg)
    if cfg.mlp_type == "moe":
        return SparseMoEMLP(cfg)
    return SwiGLUMLP(cfg)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerArchConfig):
        super().__init__()
        self.attn_norm = _make_norm(cfg.d_model, cfg.norm_type)
        self.attn = GQAWithCache(cfg)
        self.mlp_norm = _make_norm(cfg.d_model, cfg.norm_type)
        self.mlp = _make_mlp(cfg)

    def __call__(self, x: mx.array, return_attn: bool = False) -> tuple[mx.array, mx.array | None]:
        h, attn = self.attn(self.attn_norm(x), return_attn=return_attn)
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x, attn


class LatheTransformer(nn.Module):
    """Real decoder-only Transformer implemented in Apple MLX with native interpretability hooks."""

    def __init__(self, cfg: TransformerArchConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_norm = NoParamRMSNorm() if cfg.norm_type == "rmsnorm_nofit" else None
        self.layers = [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        self.norm = _make_norm(cfg.d_model, cfg.norm_type)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def project_to_vocab(self, h: mx.array) -> mx.array:
        h_norm = self.norm(h)
        if self.lm_head is not None:
            return self.lm_head(h_norm)
        return self.embed_tokens.as_linear(h_norm)

    def __call__(self, input_ids: mx.array) -> mx.array:
        h = self.embed_tokens(input_ids)
        if self.embed_norm is not None:
            h = self.embed_norm(h)
        for layer in self.layers:
            h, _ = layer(h, return_attn=False)
        return self.project_to_vocab(h)

    def forward_with_intermediates(self, input_ids: mx.array) -> dict[str, Any]:
        """Run forward pass capturing residual stream after each layer + attention matrices."""
        h = self.embed_tokens(input_ids)
        if self.embed_norm is not None:
            h = self.embed_norm(h)
        layer_hiddens: list[mx.array] = [h]
        layer_attns: list[mx.array] = []
        for layer in self.layers:
            h, attn = layer(h, return_attn=True)
            layer_hiddens.append(h)
            if attn is not None:
                layer_attns.append(attn)
        logits = self.project_to_vocab(h)
        return {
            "logits": logits,
            "layer_hiddens": layer_hiddens,
            "layer_attns": layer_attns,
        }


# ---------- Muon + AdamW Hybrid Optimizer (Nanochat Recipe) ----------
def _newton_schulz_5(G: mx.array, steps: int = 5) -> mx.array:
    """5-step Newton-Schulz iteration orthogonalizing a 2D gradient momentum matrix (Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(mx.float32)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (mx.sqrt(mx.sum(X * X)) + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.astype(G.dtype)


class MuonAdamWHybrid:
    """Authentic Nanochat hybrid optimizer: Muon for 2D hidden matrices, AdamW for embeddings/1D params."""

    def __init__(self, learning_rate: float = 1e-3, muon_lr_mult: float = 5.0, momentum: float = 0.95):
        self.learning_rate = learning_rate
        self.muon_lr_mult = muon_lr_mult
        self.momentum = momentum
        self._adam = optim.AdamW(learning_rate=learning_rate, weight_decay=0.01)
        self._muon_buf: dict[str, mx.array] = {}

    @property
    def state(self) -> Any:
        return {"adam": self._adam.state, "muon": self._muon_buf}

    def update(self, model: nn.Module, grads: Any) -> None:
        self._adam.learning_rate = self.learning_rate
        flat_params = dict(tree_flatten(model.parameters()))
        flat_grads = dict(tree_flatten(grads))

        adam_grads_flat: list[tuple[str, mx.array]] = []
        updated_params: list[tuple[str, mx.array]] = []

        for k, g in flat_grads.items():
            p = flat_params[k]
            is_hidden_2d = (
                p.ndim == 2
                and "embed_tokens" not in k
                and "lm_head" not in k
                and "router" not in k
            )
            if is_hidden_2d:
                buf = self._muon_buf.get(k)
                buf = g if buf is None else (self.momentum * buf + g)
                self._muon_buf[k] = buf
                # Nesterov momentum + Newton-Schulz orthogonalization
                nesterov = g + self.momentum * buf
                orth = _newton_schulz_5(nesterov, steps=5)
                scale = max(1.0, p.shape[0] / max(p.shape[1], 1)) ** 0.5
                lr_m = self.learning_rate * self.muon_lr_mult
                updated_params.append((k, p - lr_m * scale * orth))
            else:
                adam_grads_flat.append((k, g))

        if adam_grads_flat:
            self._adam.update(model, tree_unflatten(adam_grads_flat))
        if updated_params:
            model.update(tree_unflatten(updated_params))


def save_lathe_checkpoint(
    model: LatheTransformer,
    cfg: TransformerArchConfig,
    tokenizer_json_path: Path,
    out_dir: Path,
) -> Path:
    """Save weights as standard Safetensors + config.json + tokenizer.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    flat_weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out_dir / "model.safetensors"), flat_weights)

    config_payload = cfg.model_dump()
    config_payload["model_type"] = "lathe_transformer"
    (out_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    if tokenizer_json_path.exists():
        (out_dir / "tokenizer.json").write_text(
            tokenizer_json_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
    return out_dir


def load_lathe_checkpoint(ckpt_dir: Path) -> tuple[LatheTransformer, TransformerArchConfig, Tokenizer]:
    cfg_raw = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg = TransformerArchConfig.model_validate(cfg_raw)
    model = LatheTransformer(cfg)
    weights = mx.load(str(ckpt_dir / "model.safetensors"))
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    tokenizer = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    return model, cfg, tokenizer


def format_chat_messages(messages: list[dict[str, str]]) -> str:
    """Format multi-turn conversation using Lathe/nanochat chat markers."""
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            parts.append(f"<|system|>\n{content}\n")
        elif role == "assistant":
            parts.append(f"{CHAT_ASST_TAG}{content}{CHAT_END_TAG}")
        else:
            parts.append(f"{CHAT_USER_TAG}{content}")
    return "".join(parts) + CHAT_ASST_TAG


def generate_text_lathe(
    model: LatheTransformer,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.7,
    stop_strings: list[str] | None = None,
) -> tuple[str, float, int]:
    """Generate tokens greedily or with temperature sampling from a LatheTransformer."""
    t0 = time.perf_counter()
    ids = tokenizer.encode(prompt).ids or [1]
    max_seq = model.cfg.max_seq_len
    generated: list[int] = []
    ttft_ms = 0.0

    for i in range(max_new_tokens):
        ctx = ids[-max_seq:]
        x = mx.array([ctx], dtype=mx.int32)
        logits = model(x)[0, -1, :]
        if temperature <= 0.05:
            next_tok = int(mx.argmax(logits).item())
        else:
            probs = mx.softmax(logits / temperature)
            next_tok = int(mx.random.categorical(mx.log(probs + 1e-9)).item())
        if i == 0:
            ttft_ms = (time.perf_counter() - t0) * 1000.0
        ids.append(next_tok)
        generated.append(next_tok)

        if stop_strings:
            cur_text = tokenizer.decode(generated)
            for st in stop_strings:
                if st in cur_text:
                    trimmed = cur_text.split(st, 1)[0]
                    return trimmed.strip(), round(ttft_ms, 1), len(generated)

    text = tokenizer.decode(generated)
    return text, round(ttft_ms, 1), len(generated)


def _sample_batch(tokens: list[int], batch_size: int, seq_len: int) -> tuple[mx.array, mx.array]:
    max_start = max(1, len(tokens) - seq_len - 1)
    xs = []
    ys = []
    for _ in range(batch_size):
        s = random.randint(0, max_start - 1) if max_start > 1 else 0
        chunk = tokens[s : s + seq_len + 1]
        if len(chunk) < seq_len + 1:
            chunk = chunk + [0] * (seq_len + 1 - len(chunk))
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return mx.array(xs, dtype=mx.int32), mx.array(ys, dtype=mx.int32)


def run_mlx_pretrain(
    *,
    arch_cfg: TransformerArchConfig,
    corpus_dir: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    steps: int = 80,
    batch_size: int = 8,
    seq_len: int | None = None,
    learning_rate: float = 8e-4,
    optimizer_name: str = "adamw",  # adamw | muon
    eval_every: int = 20,
    sample_prompt: str = "Machine learning models",
    on_metric: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute real MLX pretraining from scratch (AdamW or Muon+AdamW) and persist Safetensors."""
    tok_path = tokenizer_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))

    actual_vocab = tokenizer.get_vocab_size()
    cfg = arch_cfg.model_copy(update={"vocab_size": actual_vocab})
    effective_seq_len = min(seq_len or cfg.max_seq_len, cfg.max_seq_len)

    train_text = (corpus_dir / "train.txt").read_text(encoding="utf-8")
    val_text = (corpus_dir / "val.txt").read_text(encoding="utf-8")
    train_tokens = tokenizer.encode(train_text).ids
    val_tokens = tokenizer.encode(val_text).ids
    if len(train_tokens) < effective_seq_len + 2:
        repeats = ((effective_seq_len + 2) // max(len(train_tokens), 1)) + 2
        train_tokens = train_tokens * repeats
    if len(val_tokens) < effective_seq_len + 2:
        repeats = ((effective_seq_len + 2) // max(len(val_tokens), 1)) + 2
        val_tokens = val_tokens * repeats

    model = LatheTransformer(cfg)
    mx.eval(model.parameters())
    param_count = sum(v.size for _, v in tree_flatten(model.parameters()))

    optimizer: Any = (
        MuonAdamWHybrid(learning_rate=learning_rate)
        if optimizer_name == "muon"
        else optim.AdamW(learning_rate=learning_rate, weight_decay=0.01)
    )

    def loss_fn(m: LatheTransformer, x: mx.array, y: mx.array) -> mx.array:
        logits = m(x)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    warmup_steps = max(5, steps // 10)
    best_eval_loss = float("inf")
    best_step = 0
    best_dir = out_dir / "best_checkpoint"

    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        if should_cancel and should_cancel():
            break

        if step <= warmup_steps:
            lr_now = learning_rate * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_now = learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        optimizer.learning_rate = lr_now

        step_t0 = time.perf_counter()
        x, y = _sample_batch(train_tokens, batch_size, effective_seq_len)
        loss, grads = loss_and_grad_fn(model, x, y)

        grads, total_norm = optim.clip_grad_norm(grads, max_norm=1.0)
        grad_norm = float(total_norm.item())

        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)

        dt = max(time.perf_counter() - step_t0, 1e-4)
        toks_per_sec = round((batch_size * effective_seq_len) / dt, 1)

        mem_gb = 0.0
        try:
            if hasattr(mx, "get_peak_memory"):
                mem_gb = round(mx.get_peak_memory() / (1024**3), 3)
        except Exception:
            pass

        eval_loss_val: float | None = None
        sample_out: str | None = None

        if step == 1 or step % eval_every == 0 or step == steps:
            eval_losses = []
            for _ in range(3):
                vx, vy = _sample_batch(val_tokens, batch_size, effective_seq_len)
                vl = loss_fn(model, vx, vy)
                mx.eval(vl)
                eval_losses.append(float(vl.item()))
            eval_loss_val = round(sum(eval_losses) / len(eval_losses), 4)

            gen_txt, _, _ = generate_text_lathe(
                model, tokenizer, sample_prompt, max_new_tokens=24, temperature=0.6
            )
            sample_out = f"{sample_prompt}{gen_txt}"

            if eval_loss_val < best_eval_loss:
                best_eval_loss = eval_loss_val
                best_step = step
                save_lathe_checkpoint(model, cfg, tok_path, best_dir)

        if on_metric:
            on_metric(
                {
                    "step": step,
                    "train_loss": round(float(loss.item()), 4),
                    "eval_loss": eval_loss_val,
                    "learning_rate": round(lr_now, 6),
                    "grad_norm": round(grad_norm, 3),
                    "tokens_per_sec": toks_per_sec,
                    "memory_gb": mem_gb,
                    "sample_output": sample_out,
                }
            )

    final_dir = out_dir / "final_checkpoint"
    save_lathe_checkpoint(model, cfg, tok_path, final_dir)

    return {
        "final_checkpoint": str(final_dir),
        "best_checkpoint": str(best_dir if best_dir.exists() else final_dir),
        "best_step": best_step or steps,
        "best_eval_loss": round(best_eval_loss, 4) if best_eval_loss < 1e9 else None,
        "param_count": param_count,
        "optimizer": optimizer_name,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "config": cfg.model_dump(),
    }


def _extract_chat_pair(rec: dict[str, Any]) -> tuple[str, str]:
    if "messages" in rec and isinstance(rec["messages"], list):
        msgs = rec["messages"]
        user_msgs = [m["content"] for m in msgs if m.get("role") == "user"]
        asst_msgs = [m["content"] for m in msgs if m.get("role") == "assistant"]
        if user_msgs and asst_msgs:
            return str(user_msgs[-1]), str(asst_msgs[-1])
    if "prompt" in rec and "completion" in rec:
        return str(rec["prompt"]), str(rec["completion"])
    txt = str(rec.get("text", ""))
    return "Continue:", txt


def run_mlx_chat_sft(
    *,
    base_checkpoint_dir: Path,
    sft_dataset_dir: Path,
    out_dir: Path,
    steps: int = 40,
    learning_rate: float = 2e-4,
    optimizer_name: str = "adamw",
    eval_every: int = 10,
    on_metric: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Native Chat SFT on a LatheTransformer checkpoint with assistant-only loss masking (Nanochat Stage 2)."""
    model, cfg, tokenizer = load_lathe_checkpoint(base_checkpoint_dir)

    train_path = sft_dataset_dir / "train.jsonl"
    val_path = sft_dataset_dir / "valid.jsonl"
    train_raw = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_raw = (
        [json.loads(ln) for ln in val_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if val_path.exists()
        else train_raw[:2]
    )
    if not train_raw:
        raise ValueError("SFT dataset train.jsonl is empty.")

    def _encode_pair(user_txt: str, asst_txt: str) -> tuple[list[int], list[int], list[float], str]:
        prefix = f"{CHAT_USER_TAG}{user_txt}{CHAT_ASST_TAG}"
        target = f"{asst_txt}{CHAT_END_TAG}"
        p_ids = tokenizer.encode(prefix).ids or [1]
        t_ids = tokenizer.encode(target).ids or [1]
        full = (p_ids + t_ids)[: cfg.max_seq_len + 1]
        if len(full) < 2:
            full = [1, 1]
        x = full[:-1]
        y = full[1:]
        # Loss mask = 1 ONLY for assistant target tokens!
        asst_start = max(0, len(p_ids) - 1)
        mask = [1.0 if i >= asst_start else 0.0 for i in range(len(y))]
        if sum(mask) == 0:
            mask[-1] = 1.0
        return x, y, mask, prefix

    train_enc = [_encode_pair(*_extract_chat_pair(r)) for r in train_raw]
    val_enc = [_encode_pair(*_extract_chat_pair(r)) for r in val_raw]

    optimizer: Any = (
        MuonAdamWHybrid(learning_rate=learning_rate)
        if optimizer_name == "muon"
        else optim.AdamW(learning_rate=learning_rate, weight_decay=0.01)
    )

    def masked_loss(m: LatheTransformer, x: mx.array, y: mx.array, mask: mx.array) -> mx.array:
        logits = m(x)
        per_tok = nn.losses.cross_entropy(logits, y, reduction="none")
        return mx.sum(per_tok * mask) / (mx.sum(mask) + 1e-6)

    loss_and_grad = nn.value_and_grad(model, masked_loss)
    t0 = time.perf_counter()
    best_eval = float("inf")
    best_dir = out_dir / "chat_sft_checkpoint"

    for step in range(1, steps + 1):
        if should_cancel and should_cancel():
            break
        x_ids, y_ids, m_vals, _ = train_enc[(step - 1) % len(train_enc)]
        step_t0 = time.perf_counter()
        x_arr = mx.array([x_ids], dtype=mx.int32)
        y_arr = mx.array([y_ids], dtype=mx.int32)
        m_arr = mx.array([m_vals], dtype=mx.float32)

        loss, grads = loss_and_grad(model, x_arr, y_arr, m_arr)
        grads, total_norm = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)

        dt = max(time.perf_counter() - step_t0, 1e-4)
        eval_loss_val: float | None = None
        sample_out: str | None = None

        if step == 1 or step % eval_every == 0 or step == steps:
            v_losses = []
            for vx, vy, vm, _ in val_enc[:4]:
                vl = masked_loss(
                    model,
                    mx.array([vx], dtype=mx.int32),
                    mx.array([vy], dtype=mx.int32),
                    mx.array([vm], dtype=mx.float32),
                )
                mx.eval(vl)
                v_losses.append(float(vl.item()))
            eval_loss_val = round(sum(v_losses) / max(len(v_losses), 1), 4)
            sample_prefix = val_enc[0][3]
            reply, _, _ = generate_text_lathe(
                model,
                tokenizer,
                sample_prefix,
                max_new_tokens=28,
                temperature=0.4,
                stop_strings=["<|end|>", "<|user|>"],
            )
            sample_out = f"User: {_extract_chat_pair(val_raw[0])[0]}\nAssistant: {reply}"
            if eval_loss_val < best_eval:
                best_eval = eval_loss_val
                save_lathe_checkpoint(model, cfg, base_checkpoint_dir / "tokenizer.json", best_dir)

        if on_metric:
            on_metric(
                {
                    "step": step,
                    "train_loss": round(float(loss.item()), 4),
                    "eval_loss": eval_loss_val,
                    "learning_rate": learning_rate,
                    "grad_norm": round(float(total_norm.item()), 3),
                    "tokens_per_sec": round(len(x_ids) / dt, 1),
                    "memory_gb": round(mx.get_peak_memory() / (1024**3), 3) if hasattr(mx, "get_peak_memory") else 0.0,
                    "sample_output": sample_out,
                }
            )

    if not best_dir.exists():
        save_lathe_checkpoint(model, cfg, base_checkpoint_dir / "tokenizer.json", best_dir)

    return {
        "checkpoint_dir": str(best_dir),
        "best_eval_loss": round(best_eval, 4) if best_eval < 1e9 else None,
        "optimizer": optimizer_name,
        "chat_template": "lathe_chat_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": cfg.model_dump(),
    }
