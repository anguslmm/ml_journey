"""The text model family: architectures, estimates, training and generation.

Models are standard Hugging Face causal language models, so anything trained here loads
with transformers.AutoModelForCausalLM anywhere. Torch is imported inside functions so
the server can use the size and cost formulas without loading it.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Iterator

from ..blocks import Block
from .text_data import load_rows

IGNORE = -100  # label value that the loss skips

# ---------- architectures ----------

ARCH_DEFAULTS = {"layers": 8, "width": 512, "heads": 8, "context": 512, "ffn": None, "vocab_size": None}


def arch_config(attrs: dict[str, Any], vocab_size: int, special: dict[str, int] | None = None):
    """A Llama-style decoder: the most common open architecture, supported everywhere."""
    from transformers import LlamaConfig

    width = int(attrs["width"])
    heads = int(attrs["heads"])
    kv = int(attrs.get("kv_heads") or heads)
    if width % heads:
        raise ValueError("Width must divide evenly by the number of attention heads.")
    if heads % kv:
        raise ValueError("Attention heads must divide evenly by the key-value heads.")
    return LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=width,
        intermediate_size=int(attrs.get("ffn") or default_ffn(width)),
        num_hidden_layers=int(attrs["layers"]),
        num_attention_heads=heads,
        num_key_value_heads=kv,
        max_position_embeddings=int(attrs["context"]),
        tie_word_embeddings=bool(attrs.get("tied", True)),
        rope_theta=float(attrs.get("rope_theta") or 10000.0),
        **(special or {}),
    )


def default_ffn(width: int) -> int:
    # Llama's gated MLP uses about 8/3 of the width, rounded up to a multiple of 64.
    return int(math.ceil(width * 8 / 3 / 64) * 64)


def count_params(layers: int, width: int, vocab: int, ffn: int | None = None, tied: bool = True) -> int:
    ffn = ffn or default_ffn(width)
    per_layer = 4 * width * width + 3 * width * ffn + 2 * width
    embed = vocab * width * (1 if tied else 2)
    return layers * per_layer + embed + width


def shape_breakdown(a: dict[str, Any], vocab: int = 8192) -> dict[str, Any]:
    """Where a Llama-style model's parameters go, part by part."""
    d, L, heads = int(a["width"]), int(a["layers"]), int(a["heads"])
    kv = int(a.get("kv_heads") or heads)
    f = int(a.get("ffn") or default_ffn(d))
    head_dim = d // heads
    attn = d * d + 2 * d * kv * head_dim + d * d  # query, key, value, output
    mlp = 3 * d * f  # gate, up, down
    norms = 2 * d
    embed = vocab * d
    tied = a.get("tied", True)
    parts = {"embedding": embed, "attention": attn * L, "feed_forward": mlp * L, "norms": norms * L + d,
             "output": 0 if tied else embed}
    return {"params": sum(parts.values()), "parts": parts, "per_layer": attn + mlp + norms, "head_dim": head_dim,
            "ffn": f, "vocab": vocab}


def shape_of(block: Block) -> dict[str, Any]:
    """Layers, width, ffn and vocab for a weights or architecture block, as far as known."""
    a = block.attrs
    return {
        "layers": a.get("layers"),
        "width": a.get("width"),
        "ffn": a.get("ffn") or (default_ffn(a["width"]) if a.get("width") else None),
        "vocab": a.get("vocab_size"),
        "context": a.get("context"),
        "heads": a.get("heads"),
    }


# ---------- estimates ----------


def lora_params(shape: dict[str, Any], rank: int) -> int:
    """Adapters on every attention and MLP matrix: rank * (in + out) each."""
    d, f, n = shape.get("width"), shape.get("ffn"), shape.get("layers")
    if not (d and f and n):
        return 0
    attn = 4 * rank * (d + d)
    mlp = 3 * rank * (d + f)
    return n * (attn + mlp)


def training_memory_gb(
    params: int, trainable: int, shape: dict[str, Any], batch: int, context: int, weight_bytes: int
) -> float:
    """Rough peak memory: weights, gradients and Adam state for trainable weights, activations.

    Activation memory uses the common rule of about 34 bytes per token per layer per unit of
    width at 16-bit, doubled for 32-bit, plus attention scores. It is deliberately simple.
    """
    d = shape.get("width") or 768
    layers = shape.get("layers") or 12
    heads = shape.get("heads") or max(1, d // 64)
    act_scale = weight_bytes / 2
    activations = (34 * batch * context * d * layers + 5 * heads * context * context * batch * layers) * act_scale
    weights = params * weight_bytes
    optimizer = trainable * (4 + 4 + 8)  # fp32 gradient, master copy and two Adam moments
    return (weights + optimizer + activations) * 1.15 / 1e9  # plus ~15% for framework overhead


def training_seconds(params: int, tokens: int, peak_tflops: float, device: str, lora: bool) -> float:
    flops = (4 if lora else 6) * params * tokens  # forward + backward; LoRA skips weight gradients
    util = {"cuda": 0.3, "mps": 0.2, "cpu": 0.5}.get(device, 0.2)
    return flops / (peak_tflops * 1e12 * util)


# ---------- data to tokens ----------


def render_chat(tok, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    """Token ids and labels for a conversation, training only on assistant replies."""
    if getattr(tok, "chat_template", None):
        ids, labels = _render_with_template(tok, messages)
        if ids is not None:
            return ids, labels
    return _render_plain(tok, messages)


def chat_ids(tok, messages, add_generation_prompt: bool = False) -> list[int]:
    """Token ids for a conversation under the tokenizer's chat template.

    transformers 5 returns a BatchEncoding from apply_chat_template(tokenize=True), and
    older versions return a plain list, so accept either.
    """
    out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], list):  # batched form
        out = out[0]
    return list(out)


def _render_with_template(tok, messages):
    prev: list[int] = []
    labels: list[int] = []
    for i, m in enumerate(messages):
        upto = chat_ids(tok, messages[: i + 1])
        if upto[: len(prev)] != prev:
            return None, None  # this template isn't prefix-stable; use the simple format
        if m["role"] == "assistant":
            head = chat_ids(tok, messages[:i], add_generation_prompt=True) if i else []
            if head[: len(prev)] != prev or upto[: len(head)] != head:
                return None, None
            labels += [IGNORE] * (len(head) - len(prev)) + upto[len(head):]
        else:
            labels += [IGNORE] * (len(upto) - len(prev))
        prev = upto
    return prev, labels


def _render_plain(tok, messages):
    ids: list[int] = []
    labels: list[int] = []
    for m in messages:
        head = tok.encode(f"{m['role'].capitalize()}: ", add_special_tokens=False)
        body = tok.encode(m["content"] + "\n", add_special_tokens=False)
        if m["role"] == "assistant":
            body = body + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
            ids += head + body
            labels += [IGNORE] * len(head) + body
        else:
            ids += head + body
            labels += [IGNORE] * (len(head) + len(body))
    return ids, labels


def plain_prompt(tok, messages: list[dict[str, str]]) -> str:
    """The text to feed a model when asking it to reply, matching how it was trained."""
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages) + "Assistant: "


def row_text(row: dict[str, Any]) -> str:
    if "text" in row:
        return row["text"]
    if "messages" in row:
        return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in row["messages"])
    raise ValueError("Row has no text.")


def pack_tokens(tok, rows: list[dict[str, Any]], context: int) -> list[list[int]]:
    """Join every row with end-of-text markers and cut into equal chunks: standard pretraining."""
    eos = tok.eos_token_id
    stream: list[int] = []
    for row in rows:
        stream += tok.encode(row_text(row), add_special_tokens=False)
        if eos is not None:
            stream.append(eos)
    return [stream[i : i + context] for i in range(0, len(stream) - context + 1, context)]


def chat_examples(tok, rows: list[dict[str, Any]], context: int) -> list[tuple[list[int], list[int]]]:
    out = []
    for row in rows:
        ids, labels = render_chat(tok, row["messages"])
        ids, labels = ids[:context], labels[:context]
        if any(l != IGNORE for l in labels):
            out.append((ids, labels))
    return out


def batches(examples: list, batch_size: int, seed: int, pad_id: int) -> Iterator[tuple[Any, Any, Any]]:
    """Endless shuffled batches. Each example is a token list, or (ids, labels)."""
    import torch

    rng = random.Random(seed)
    order = list(range(len(examples)))
    while True:
        rng.shuffle(order)
        for i in range(0, len(order) - batch_size + 1, batch_size):
            chunk = [examples[j] for j in order[i : i + batch_size]]
            pairs = [(e, e) if isinstance(e, list) else e for e in chunk]
            width = max(len(ids) for ids, _ in pairs)
            ids = torch.full((len(pairs), width), pad_id, dtype=torch.long)
            labels = torch.full((len(pairs), width), IGNORE, dtype=torch.long)
            mask = torch.zeros((len(pairs), width), dtype=torch.long)
            for r, (a, b) in enumerate(pairs):
                ids[r, : len(a)] = torch.tensor(a)
                labels[r, : len(b)] = torch.tensor(b)
                mask[r, : len(a)] = 1
            yield ids, labels, mask


# ---------- loading models ----------


def pick_device(name: str):
    import torch

    return torch.device(name)


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(block: Block, store_get, device, tokenizer_block: Block | None = None, trainable: bool = True,
               attn: str | None = None):
    """Returns (model, tokenizer) for a weights, adapter or architecture block."""
    import torch
    from transformers import AutoModelForCausalLM

    if block.type == "architecture":
        if tokenizer_block is None:
            raise ValueError("Pretraining from scratch needs a tokenizer.")
        tok = load_tokenizer(tokenizer_block.path)
        special = {k: v for k, v in {
            "bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id, "pad_token_id": tok.pad_token_id,
        }.items() if v is not None}
        config = arch_config(block.attrs, vocab_size=len(tok), special=special)
        if attn:
            config._attn_implementation = attn
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config)
        return model.to(device), tok
    if block.type == "adapter":
        from peft import PeftModel

        base = store_get(block.attrs["base_id"])
        model, tok = load_model(base, store_get, device, trainable=False, attn=attn)
        model = PeftModel.from_pretrained(model, block.path, is_trainable=trainable)
        return model, tok
    tok = load_tokenizer(block.path)
    kwargs = {"attn_implementation": attn} if attn else {}
    model = AutoModelForCausalLM.from_pretrained(block.path, dtype=torch.float32, **kwargs)
    return model.to(device), tok


def model_attrs(model, tok) -> dict[str, Any]:
    c = model.config
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "layers": getattr(c, "num_hidden_layers", None),
        "width": getattr(c, "hidden_size", None),
        "heads": getattr(c, "num_attention_heads", None),
        "ffn": getattr(c, "intermediate_size", None),
        "vocab_size": getattr(c, "vocab_size", None),
        "context": getattr(c, "max_position_embeddings", None),
        "model_type": getattr(c, "model_type", None),
        "chat_template": bool(getattr(tok, "chat_template", None)),
    }


# ---------- generation ----------


def generate(model, tok, prompts: list[str], device, max_new_tokens: int = 64, temperature: float = 0.8, seed: int = 0) -> list[str]:
    import torch

    model.eval()
    torch.manual_seed(seed)
    outs = []
    with torch.no_grad():
        for p in prompts:
            enc = tok(p, return_tensors="pt", add_special_tokens=False).to(device)
            if enc["input_ids"].shape[1] == 0 and tok.bos_token_id is not None:
                enc = {"input_ids": torch.tensor([[tok.bos_token_id]], device=device)}
                enc["attention_mask"] = torch.ones_like(enc["input_ids"])
            ids = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                temperature=max(temperature, 1e-5), top_p=0.95, pad_token_id=tok.pad_token_id,
            )
            outs.append(tok.decode(ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs


# ---------- training ----------


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Linear warm-up, then cosine decay to a tenth of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def split_rows(rows: list, fraction: float, seed: int) -> tuple[list, list]:
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_eval = max(1, int(len(rows) * fraction)) if len(rows) > 1 and fraction > 0 else 0
    held = set(idx[:n_eval])
    return [r for i, r in enumerate(rows) if i not in held], [r for i, r in enumerate(rows) if i in held]


def train(ctx, device_name: str, store_get) -> None:
    """Train starting weights on a dataset. Pretraining and fine-tuning both run through here."""
    import torch

    from ..steps.base import StopRequested

    s = ctx.settings
    start: Block = ctx.inputs["weights"]
    data: Block = ctx.inputs["data"]
    device = pick_device(device_name)
    torch.manual_seed(int(s["seed"]))

    ctx.stage("Loading the model")
    model, tok = load_model(start, store_get, device, ctx.inputs.get("tokenizer"))
    lora = s["method"] == "lora"
    if lora:
        from peft import LoraConfig, get_peft_model

        if hasattr(model, "peft_config"):
            raise ValueError("This model already has an adapter. Merge it first, then add a new one.")
        cfg = LoraConfig(
            r=int(s["lora_rank"]), lora_alpha=2 * int(s["lora_rank"]), lora_dropout=0.0,
            target_modules="all-linear", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False

    ctx.stage("Preparing the data")
    rows = load_rows(Path(data.path))
    train_rows, eval_rows = split_rows(rows, float(s["eval_fraction"]), int(s["seed"]))
    context = int(s["context"])
    if s["objective"] == "next":
        train_ex, eval_ex = pack_tokens(tok, train_rows, context), pack_tokens(tok, eval_rows, context)
        if not train_ex:
            raise ValueError(f"There isn't enough text to fill even one {context}-token chunk. Use more data or a shorter context.")
    else:
        train_ex, eval_ex = chat_examples(tok, train_rows, context), chat_examples(tok, eval_rows, context)
        if not train_ex:
            raise ValueError("None of the conversations has an assistant reply to learn from.")
    batch = min(int(s["batch_size"]), len(train_ex))
    per_epoch = max(1, len(train_ex) // batch)
    total = max(1, math.ceil(float(s["epochs"]) * per_epoch))
    if int(s.get("max_steps") or 0) > 0:
        total = min(total, int(s["max_steps"]))
    warmup = max(1, int(total * 0.05))
    ctx.log(f"{len(train_ex):,} training examples, {len(eval_ex):,} held back. {total:,} steps of {batch}.")

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": float(s["weight_decay"])}, {"params": no_decay, "weight_decay": 0.0}],
        lr=float(s["learning_rate"]), betas=(0.9, 0.95),
    )
    trainable = sum(p.numel() for p in params)
    total_params = sum(p.numel() for p in model.parameters())
    ctx.emit("info", {"trainable": trainable, "params": total_params, "steps": total, "examples": len(train_ex)})

    prompts = [p for p in s.get("sample_prompts") or [] if p is not None]
    sample_every = int(s["sample_every"])
    eval_every = int(s["eval_every"])
    it = batches(train_ex, batch, int(s["seed"]), tok.pad_token_id or 0)
    tokens_seen = 0
    t0 = time.time()
    last = t0

    def evaluate() -> float | None:
        if not eval_ex:
            return None
        model.eval()
        losses = []
        with torch.no_grad():
            ev = batches(eval_ex, min(batch, len(eval_ex)), 0, tok.pad_token_id or 0)
            for _ in range(min(20, max(1, len(eval_ex) // max(1, min(batch, len(eval_ex)))))):
                ids, labels, mask = (x.to(device) for x in next(ev))
                losses.append(model(input_ids=ids, attention_mask=mask, labels=labels).loss.item())
        model.train()
        return sum(losses) / len(losses)

    def sample(step: int) -> None:
        if not prompts:
            return
        texts = [plain_prompt(tok, [{"role": "user", "content": p}]) if s["objective"] == "sup" else p for p in prompts]
        outs = generate(model, tok, texts, device, max_new_tokens=int(s["sample_tokens"]), seed=step)
        ctx.emit("sample", {"step": step, "samples": [{"prompt": p, "output": o} for p, o in zip(prompts, outs)]})
        model.train()

    first = evaluate()
    ctx.emit("metric", {"step": 0, "eval_loss": first})
    sample(0)
    ctx.stage("Training")
    for step in range(1, total + 1):
        if ctx.should_stop():
            raise StopRequested()
        lr = lr_at(step - 1, total, float(s["learning_rate"]), warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        ids, labels, mask = (x.to(device) for x in next(it))
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Loss became {loss.item()} at step {step}. The learning rate is probably too high."
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens_seen += int(mask.sum())
        nowt = time.time()
        point: dict[str, Any] = {"step": step, "loss": loss.item(), "lr": lr, "grad_norm": grad_norm, "tokens": tokens_seen}
        if step % eval_every == 0 or step == total:
            point["eval_loss"] = evaluate()
        if step % 5 == 0 or step == total or nowt - last > 2:
            elapsed = nowt - t0
            point["tokens_per_sec"] = tokens_seen / elapsed if elapsed else None
            point["eta_sec"] = elapsed / step * (total - step)
            last = nowt
        ctx.emit("metric", point)
        if sample_every and (step % sample_every == 0 or step == total):
            sample(step)

    ctx.stage("Saving")
    name = s.get("output_name") or ""
    if lora:
        base = start if start.type == "weights" else None
        out = ctx.new_block(
            "adapter", name or f"{start.name} adapter", "text",
            {"base_id": base.id if base else None, "base_name": start.name, "rank": int(s["lora_rank"]),
             "trainable": trainable, "objective": s["objective"]},
        )
        model.save_pretrained(out.path)
        tok.save_pretrained(out.path)
    else:
        out = ctx.new_block("weights", name or f"{start.name}, trained", "text", {})
        model.save_pretrained(out.path, safe_serialization=True)
        tok.save_pretrained(out.path)
        ctx.update_block(out.id, model_attrs(model, tok))
    ctx.log(f"Saved {out.name}.")


def train_tokenizer(ctx) -> None:
    """Learn byte-level BPE word pieces from a text dataset, saved in the standard format."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    s = ctx.settings
    rows = load_rows(Path(ctx.inputs["data"].path))
    ctx.stage("Learning word pieces")
    special = ["<|endoftext|>", "<|pad|>"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(s["vocab_size"]), special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    tk.train_from_iterator((row_text(r) for r in rows), trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, eos_token="<|endoftext|>", bos_token="<|endoftext|>", pad_token="<|pad|>",
    )
    out = ctx.new_block(
        "tokenizer", s.get("output_name") or f"{ctx.inputs['data'].name} tokenizer", "text",
        {"vocab_size": len(fast), "trained_on": ctx.inputs["data"].name},
    )
    fast.save_pretrained(out.path)
    sample = row_text(rows[0])[:120]
    # Byte-level pieces mark a leading space with Ġ and a new line with Ċ; show those plainly.
    pieces = [p.replace("Ġ", "␣").replace("Ċ", "↵") for p in fast.tokenize(sample)]
    ctx.emit("sample", {"step": 0, "samples": [{"prompt": sample, "output": " | ".join(pieces[:40])}]})
    ctx.log(f"Learned {len(fast):,} pieces.")
    if len(fast) < int(s["vocab_size"]) * 0.9:
        ctx.log(f"You asked for {int(s['vocab_size']):,}, but this text only had {len(fast):,} pieces worth "
                "learning: every common combination is already covered.")
