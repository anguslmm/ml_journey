"""Looking inside a loaded model: logit lens, attention, activation patching and SAE features.

These run in the model's serving process (serve_model.py), which already holds the model in
memory, so each question costs one or a few forward passes. Works for Llama-style models
(model.model.layers) and GPT-2 style models (model.transformer.h).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from fastapi import HTTPException
from pydantic import BaseModel

MAX_TOKENS = 64  # attention and patching grids grow with the square of this


# ---------------- finding the parts of a model ----------------


def unwrap(model):
    """The underlying transformers model, even when an adapter is attached (its layers stay active)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def parts(model) -> dict[str, Any]:
    m = unwrap(model)
    for inner_name, layers_name, norm_name in (("model", "layers", "norm"), ("transformer", "h", "ln_f"),
                                               ("gpt_neox", "layers", "final_layer_norm")):
        inner = getattr(m, inner_name, None)
        if inner is not None and hasattr(inner, layers_name):
            return {"layers": list(getattr(inner, layers_name)), "norm": getattr(inner, norm_name, None),
                    "head": m.get_output_embeddings()}
    raise ValueError("This kind of model isn't supported by the inspection tools yet (only Llama-style and GPT-2 style).")


def _out(output):
    return output[0] if isinstance(output, tuple) else output


def _replace(output, new):
    return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new


class Capture:
    """Records each layer's output (the residual stream after that layer)."""

    def __init__(self, layers):
        self.acts: list[torch.Tensor | None] = [None] * len(layers)
        self.handles = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(layers)]

    def _hook(self, i):
        def hook(_module, _inputs, output):
            self.acts[i] = _out(output).detach()
        return hook

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def encode(tok, text: str, device, limit: int = MAX_TOKENS) -> torch.Tensor:
    ids = tok.encode(text, add_special_tokens=False)
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    if len(ids) > limit:
        raise ValueError(f"That's {len(ids)} tokens; these tools take up to {limit}. Try a shorter text.")
    return torch.tensor([ids], device=device)


def pieces(tok, ids) -> list[str]:
    return [tok.decode([i]) for i in ids]


# ---------------- the tools ----------------


@torch.no_grad()
def logit_lens(model, tok, device, text: str, top_k: int = 5) -> dict[str, Any]:
    """What the model would predict if it stopped after each layer."""
    p = parts(model)
    ids = encode(tok, text, device)
    with Capture(p["layers"]) as cap:
        model(input_ids=ids)
    grid = []
    for act in cap.acts:
        h = p["norm"](act) if p["norm"] is not None else act
        probs = torch.softmax(p["head"](h)[0].float(), -1)
        top = probs.topk(top_k, -1)
        grid.append([
            [{"token": tok.decode([int(t)]), "p": round(float(v), 4)} for v, t in zip(top.values[pos], top.indices[pos])]
            for pos in range(ids.shape[1])
        ])
    return {"tokens": pieces(tok, ids[0].tolist()), "layers": grid}


@torch.no_grad()
def attention(model, tok, device, text: str, layer: int | None = None) -> dict[str, Any]:
    """Who each token looks at, for every head of one layer, plus a summary of every head."""
    ids = encode(tok, text, device)
    out = model(input_ids=ids, output_attentions=True)
    atts = out.attentions
    if not atts or atts[0] is None:
        raise ValueError("This model didn't report its attention. It needs to be loaded with eager attention.")
    n_layers, n_heads, T = len(atts), atts[0].shape[1], ids.shape[1]
    layer = n_layers - 1 if layer is None else max(0, min(n_layers - 1, layer))
    # A head's habit: how much it looks at the previous token, at the first token, and at itself.
    summary = []
    for a in atts:
        a = a[0].float()  # heads, T, T
        prev = a.diagonal(offset=-1, dim1=1, dim2=2).mean(-1) if T > 1 else torch.zeros(n_heads)
        first = a[:, 1:, 0].mean(-1) if T > 1 else a[:, :, 0].mean(-1)
        own = a.diagonal(dim1=1, dim2=2).mean(-1)
        summary.append([{"prev": round(float(prev[h]), 3), "first": round(float(first[h]), 3),
                         "self": round(float(own[h]), 3)} for h in range(n_heads)])
    heads = [[[round(float(x), 3) for x in row] for row in atts[layer][0, h].float().tolist()] for h in range(n_heads)]
    return {"tokens": pieces(tok, ids[0].tolist()), "layer": layer, "layers": n_layers, "heads": heads, "summary": summary}


def _first_token(tok, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"'{text}' has no tokens.")
    return ids[0]


@torch.no_grad()
def patch(model, tok, device, clean: str, corrupt: str, answer: str = "", wrong: str = "") -> dict[str, Any]:
    """Activation patching: copy one layer's activation at one position from the clean run into
    the corrupt run, and measure how much of the clean answer comes back."""
    p = parts(model)
    layers = p["layers"]
    c_ids, x_ids = encode(tok, clean, device), encode(tok, corrupt, device)
    if c_ids.shape != x_ids.shape:
        raise ValueError(f"The two prompts must have the same number of tokens so positions line up "
                         f"(clean has {c_ids.shape[1]}, corrupted has {x_ids.shape[1]}). Change only a word or two.")
    with Capture(layers) as cap:
        c_logits = model(input_ids=c_ids).logits[0, -1]
    clean_acts = cap.acts
    x_logits = model(input_ids=x_ids).logits[0, -1]
    a = _first_token(tok, answer) if answer.strip() else int(c_logits.argmax())
    b = _first_token(tok, wrong) if wrong.strip() else int(x_logits.argmax())
    if a == b:
        raise ValueError("Both prompts lead to the same answer, so there is nothing to recover. "
                         "Pick prompts whose answers differ, or type the two answers.")
    diff = lambda logits: float(logits[a] - logits[b])  # noqa: E731
    d_clean, d_corrupt = diff(c_logits), diff(x_logits)
    T = c_ids.shape[1]
    grid = []
    for li, layer in enumerate(layers):
        # One batch per layer: copy k patches position k.
        def hook(_m, _i, output, li=li):
            h = _out(output).clone()
            for k in range(T):
                h[k, k] = clean_acts[li][0, k]
            return _replace(output, h)

        handle = layer.register_forward_hook(hook)
        try:
            logits = model(input_ids=x_ids.repeat(T, 1)).logits[:, -1]
        finally:
            handle.remove()
        span = d_clean - d_corrupt
        grid.append([round((diff(logits[k]) - d_corrupt) / span, 3) if abs(span) > 1e-6 else 0.0 for k in range(T)])
    return {"tokens": pieces(tok, c_ids[0].tolist()), "corrupt_tokens": pieces(tok, x_ids[0].tolist()),
            "answer": tok.decode([a]), "wrong": tok.decode([b]), "clean_diff": round(d_clean, 3),
            "corrupt_diff": round(d_corrupt, 3), "grid": grid}


# ---------------- sparse autoencoders ----------------


class SAE(torch.nn.Module):
    def __init__(self, d_model: int, d_sae: int):
        super().__init__()
        self.W_enc = torch.nn.Parameter(torch.empty(d_model, d_sae))
        self.b_enc = torch.nn.Parameter(torch.zeros(d_sae))
        self.W_dec = torch.nn.Parameter(torch.empty(d_sae, d_model))
        self.b_dec = torch.nn.Parameter(torch.zeros(d_model))
        torch.nn.init.kaiming_uniform_(self.W_dec)
        with torch.no_grad():
            self.W_dec /= self.W_dec.norm(dim=1, keepdim=True)
            self.W_enc.copy_(self.W_dec.T)

    def encode(self, x):
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def forward(self, x):
        f = self.encode(x)
        return f @ self.W_dec + self.b_dec, f


def load_sae(block) -> tuple[SAE, dict[str, Any]]:
    from safetensors.torch import load_file

    cfg = json.loads((Path(block.path) / "config.json").read_text())
    sae = SAE(cfg["d_model"], cfg["d_sae"])
    sae.load_state_dict(load_file(str(Path(block.path) / "sae.safetensors")))
    return sae.eval(), cfg


@torch.no_grad()
def sae_features(model, tok, device, sae_block, text: str, top_k: int = 5) -> dict[str, Any]:
    sae, cfg = load_sae(sae_block)
    sae = sae.to(device)
    layers = parts(model)["layers"]
    ids = encode(tok, text, device, limit=256)
    with Capture(layers) as cap:
        model(input_ids=ids)
    f = sae.encode(cap.acts[cfg["layer"]][0].float() * cfg["scale"])
    out = []
    for pos in range(ids.shape[1]):
        top = f[pos].topk(top_k)
        out.append([{"feature": int(i), "act": round(float(v), 3)} for v, i in zip(top.values, top.indices) if v > 0])
    return {"tokens": pieces(tok, ids[0].tolist()), "features": out}


# ---------------- routes in the serving process ----------------


class TextBody(BaseModel):
    text: str
    layer: int | None = None
    top_k: int = 5


class PatchBody(BaseModel):
    clean: str
    corrupt: str
    answer: str = ""
    wrong: str = ""


class SAEBody(BaseModel):
    sae_id: str
    text: str


def add_inspect_routes(app) -> None:
    def guard(fn, *args, **kwargs):
        try:
            with app.state.lock:
                return fn(app.state.model, app.state.tok, app.state.device, *args, **kwargs)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/inspect/info")
    def info():
        p = parts(app.state.model)
        return {"layers": len(p["layers"]), "model": app.state.model_block.name}

    @app.post("/inspect/lens")
    def lens(body: TextBody):
        return guard(logit_lens, body.text, max(1, min(10, body.top_k)))

    @app.post("/inspect/attention")
    def attn(body: TextBody):
        return guard(attention, body.text, body.layer)

    @app.post("/inspect/patch")
    def patching(body: PatchBody):
        return guard(patch, body.clean, body.corrupt, body.answer, body.wrong)

    @app.post("/inspect/sae")
    def sae(body: SAEBody):
        block = app.state.store.get_block(body.sae_id)
        if block is None or block.type != "sae":
            raise HTTPException(404, "No such feature dictionary.")
        return guard(sae_features, block, body.text)
