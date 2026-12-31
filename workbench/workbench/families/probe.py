"""Reading a model's internal state at each reasoning step, training small detectors on it, and using them live.

Words used here:
- activations: the model's internal vectors (the residual stream) after a layer, at one token.
- detector (or probe): a small model that reads activations and outputs a risk score for a step.
- rollback: throw away the last step from the model's memory (its KV cache) and generate it again.
"""

from __future__ import annotations

import bisect
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import reasoning as R

LOGIT_FEATURES = ["entropy_mean", "entropy_max", "logprob_mean", "logprob_min", "step_tokens", "entropy_change"]


def think_offset(response: str) -> int:
    """Where the thinking (as split_thinking returns it) starts inside the response."""
    i = response.find("<think>")
    if i < 0:
        return 0
    i += len("<think>")
    while i < len(response) and response[i] == "\n":
        i += 1
    return i


def layer_ids(spec: str, n_layers: int) -> list[int]:
    """'25,50,75,95' as percentages of depth, or 'L3,L10' as exact layers (counted from 0)."""
    out = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        if part.upper().startswith("L"):
            out.append(int(part[1:]))
        else:
            out.append(min(n_layers - 1, max(0, round(float(part) / 100 * n_layers) - 1)))
    out = sorted(set(out))
    if not out or any(i < 0 or i >= n_layers for i in out):
        raise ValueError(f"Layers must be between 0 and {n_layers - 1}.")
    return out


# ---------------- recording ----------------


def _step_logit_features(ent: np.ndarray, lp: np.ndarray, lo: int, hi: int, prev_ent: float | None) -> list[float]:
    e, l = ent[lo:hi], lp[lo:hi]
    if len(e) == 0:
        e = l = np.zeros(1)
    em = float(e.mean())
    return [em, float(e.max()), float(l.mean()), float(l.min()), float(hi - lo), em - (prev_ent if prev_ent is not None else em)]


def record(model, tok, device, rows: list[dict], layers: list[int], on_progress=None, should_stop=None):
    """Activations at the end of every step, plus per-step confidence features. Returns (acts [N, L, d], meta rows)."""
    from ..inspect import _out, parts

    P = parts(model)
    blocks = [P["layers"][i] for i in layers]
    acts, meta = [], []
    grab: dict[str, Any] = {}

    def hook(i):
        def fn(_m, _inp, output):
            h = _out(output)[0]
            grab[i] = h[grab["positions"].to(h.device)].detach().to("cpu", torch.float16)
        return fn

    def norm_hook(_m, _inp, output):
        grab["final"] = _out(output)[0].detach()

    handles = [b.register_forward_hook(hook(i)) for i, b in enumerate(blocks)]
    if P["norm"] is not None:
        handles.append(P["norm"].register_forward_hook(norm_hook))
    try:
        for ri, r in enumerate(rows):
            if should_stop and should_stop():
                from ..steps.base import StopRequested
                raise StopRequested()
            if not r.get("steps"):
                continue
            full = r["prompt"] + r["response"]
            enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
            ids, ends = enc["input_ids"], [e for _, e in enc["offset_mapping"]]
            n_prompt = bisect.bisect_right(ends, len(r["prompt"]))
            base = len(r["prompt"]) + think_offset(r["response"])
            positions = []
            for st in r["steps"]:
                pos = max(n_prompt, bisect.bisect_right(ends, base + st["end"]) - 1)
                positions.append(min(pos, len(ids) - 1))
            grab["positions"] = torch.tensor(positions)
            with torch.no_grad():
                x = torch.tensor([ids], device=device)
                model(input_ids=x, use_cache=False, logits_to_keep=1) if _accepts_keep(model) else model(input_ids=x, use_cache=False)
                # Confidence features from the final layer, a chunk at a time so long traces fit in memory.
                ent = np.zeros(len(ids))
                lp = np.zeros(len(ids))
                final = grab.get("final")
                if final is not None:
                    head = P["head"]
                    for a in range(n_prompt - 1, len(ids) - 1, 1024):
                        b = min(a + 1024, len(ids) - 1)
                        logits = head(final[a:b]).float()
                        logp = torch.log_softmax(logits, -1)
                        ent[a + 1:b + 1] = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
                        nxt = torch.tensor(ids[a + 1:b + 1], device=logp.device)
                        lp[a + 1:b + 1] = logp.gather(1, nxt[:, None])[:, 0].cpu().numpy()
            stack = torch.stack([grab[i] for i in range(len(blocks))], 1)  # [steps, L, d]
            acts.append(stack)
            prev, prev_ent = n_prompt, None
            lab = r.get("labels") or {}
            checks = lab.get("checks", {})
            for k, pos in enumerate(positions):
                f = _step_logit_features(ent, lp, prev + 1, pos + 1, prev_ent)
                prev_ent = f[0]
                kn = checks.get(str(k + 1))
                kp = checks.get(str(k))
                meta.append({"row": ri, "problem_id": r["problem_id"], "sample": r.get("sample", 0), "step": k,
                             "n_steps": len(positions), "token_pos": pos - n_prompt, "trace_tokens": r["tokens"],
                             "trace_correct": bool(r["correct"]), **dict(zip(LOGIT_FEATURES, f)),
                             "p": kn[0] / kn[1] if kn and kn[1] else None, "n": kn[1] if kn else 0,
                             "p_prev": kp[0] / kp[1] if kp and kp[1] else None,
                             "p0": lab.get("p0"), "bucket": lab.get("bucket"), "first_bad": lab.get("first_bad"),
                             "labelled": bool(lab.get("labelled"))})
                prev = pos
            if on_progress:
                on_progress(ri + 1, len(rows))
    finally:
        for h in handles:
            h.remove()
    if not acts:
        raise ValueError("None of these traces have steps to record.")
    return torch.cat(acts, 0), meta


def _accepts_keep(model) -> bool:
    import inspect

    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


# ---------------- features and targets ----------------


def featurize(kind: str, acts: np.ndarray, meta: list[dict], layer: int | None) -> np.ndarray:
    """Inputs for a detector. acts is [N, L, d]; layer None means all recorded layers."""
    if kind == "length":
        return np.array([[m["step"], math.log1p(m["token_pos"])] for m in meta], dtype=np.float32)
    if kind == "logits":
        return np.array([[m[f] for f in LOGIT_FEATURES] for m in meta], dtype=np.float32)
    h = acts[:, layer, :] if layer is not None else acts.reshape(len(acts), -1)
    h = h.astype(np.float32)
    if kind == "hidden":
        return h
    if kind == "transition":
        prev = np.zeros_like(h)
        for i, m in enumerate(meta):
            if m["step"] > 0 and i > 0 and meta[i - 1]["row"] == m["row"]:
                prev[i] = h[i - 1]
        return np.concatenate([h, h - prev], 1)
    if kind == "hidden+logits":
        return np.concatenate([h, featurize("logits", acts, meta, layer)], 1)
    raise ValueError(f"Unknown features {kind!r}.")


def targets(target: str, meta: list[dict], viable: float, doomed: float) -> tuple[np.ndarray, np.ndarray]:
    """(which steps to use, target per used step). Targets are 1 for "risky"."""
    use = np.zeros(len(meta), bool)
    y = np.zeros(len(meta), np.float32)
    for i, m in enumerate(meta):
        if target == "trace_fails":
            use[i], y[i] = True, float(not m["trace_correct"])
        elif target == "first_bad":
            if m["bucket"] == "derailment" and m["first_bad"] is not None and m["step"] + 1 <= m["first_bad"]:
                use[i], y[i] = True, float(m["step"] + 1 == m["first_bad"])
            elif m["bucket"] == "right":
                use[i], y[i] = True, 0.0
        elif target == "value":
            if m["p"] is not None:
                use[i], y[i] = True, 1.0 - m["p"]  # risk = chance that carrying on from here fails
    return use, y


def split_problems(meta: list[dict], heldout: float, seed: int) -> set:
    """Problems kept out of training, so detectors are judged on problems they never saw."""
    probs = sorted({m["problem_id"] for m in meta}, key=str)
    random.Random(seed).shuffle(probs)
    return set(probs[: max(1, round(len(probs) * heldout))])


# ---------------- detectors ----------------


class Detector(torch.nn.Module):
    def __init__(self, d_in: int, kind: str, hidden: int = 256):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", torch.zeros(d_in))
        self.register_buffer("std", torch.ones(d_in))
        self.net = torch.nn.Linear(d_in, 1) if kind == "linear" else torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)[..., 0]


def fit(x: np.ndarray, y: np.ndarray, kind: str, weight_decay: float, epochs: int = 200, seed: int = 0) -> Detector:
    torch.manual_seed(seed)
    X, Y = torch.tensor(x), torch.tensor(y)
    det = Detector(X.shape[1], kind)
    det.mean.copy_(X.mean(0))
    det.std.copy_(X.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(det.parameters(), lr=1e-2 if kind == "linear" else 1e-3, weight_decay=weight_decay)
    pos = float(Y.mean().clamp(1e-3, 1 - 1e-3))
    # Rare positives (one bad step per trace) get more weight so the detector doesn't just say "fine" everywhere.
    w = torch.where(Y > 0.5, 0.5 / pos, 0.5 / (1 - pos)) if set(np.unique(y)) <= {0.0, 1.0} else torch.ones_like(Y)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for b in range(0, n, 4096):
            idx = perm[b:b + 4096]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(det(X[idx]), Y[idx], reduction="none") * w[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return det.eval()


def scores(det: Detector, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(det(torch.tensor(x))).numpy()


# ---------------- measuring detectors ----------------


def auroc(s: np.ndarray, y: np.ndarray) -> float | None:
    """Chance a random risky step scores above a random fine one (0.5 is guessing, 1 is perfect)."""
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable"), kind="stable") + 1.0
    # average ranks for ties
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="stable")
    sorted_v = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    del ranks
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stratified_auroc(s: np.ndarray, y: np.ndarray, length: np.ndarray, bins: int = 5) -> float | None:
    """AUROC within groups of steps at similar positions, so "later steps are riskier" can't carry it."""
    edges = np.quantile(length, np.linspace(0, 1, bins + 1)[1:-1]) if len(length) else []
    group = np.digitize(length, edges)
    total, weight = 0.0, 0.0
    for g in np.unique(group):
        m = group == g
        a = auroc(s[m], y[m])
        if a is not None:
            w = min((y[m] > 0.5).sum(), (y[m] <= 0.5).sum())
            total += a * w
            weight += w
    return total / weight if weight else None


def calibration_error(s: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s >= a) & (s < b) if b < 1 else (s >= a)
        if m.any():
            err += m.mean() * abs(s[m].mean() - y[m].mean())
    return float(err)


def bootstrap(fn, groups: np.ndarray, n: int = 200, seed: int = 0) -> tuple[float, float] | None:
    """95% interval for fn(mask), resampling whole problems."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_of = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq))
        idx = np.concatenate([idx_of[g] for g in pick])
        v = fn(idx)
        if v is not None:
            vals.append(v)
    if len(vals) < n // 2:
        return None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def localization(s: np.ndarray, meta: list[dict], rows_mask: np.ndarray) -> dict[str, float] | None:
    """On derailed traces: is the highest-scoring step the one that went wrong? Top-1 and top-2."""
    by: dict[int, list[int]] = {}
    for i, m in enumerate(meta):
        if rows_mask[i] and m["bucket"] == "derailment" and m["first_bad"]:
            by.setdefault(m["row"], []).append(i)
    if not by:
        return None
    t1 = t2 = 0
    steps = []
    for idx in by.values():
        order = sorted(idx, key=lambda i: -s[i])
        bad = meta[idx[0]]["first_bad"] - 1
        t1 += meta[order[0]]["step"] == bad
        t2 += bad in [meta[i]["step"] for i in order[:2]]
        steps.append(len(idx))
    return {"top1": t1 / len(by), "top2": t2 / len(by), "traces": len(by), "chance_top1": float(np.mean([1 / n for n in steps]))}


def evaluate(s: np.ndarray, y: np.ndarray, meta: list[dict], use: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    m = use & test
    yy, ss = (y[m] > 0.5).astype(float), s[m]
    groups = np.array([str(meta[i]["problem_id"]) for i in np.where(m)[0]])
    length = np.array([meta[i]["token_pos"] for i in np.where(m)[0]], float)
    out: dict[str, Any] = {"steps": int(m.sum()), "risky": int(yy.sum())}
    out["auroc"] = auroc(ss, yy)
    out["auroc_ci"] = bootstrap(lambda idx: auroc(ss[idx], yy[idx]), groups)
    out["auroc_by_position"] = stratified_auroc(ss, yy, length)
    out["calibration_error"] = calibration_error(ss, y[m]) if out["auroc"] is not None else None
    out["localization"] = localization(s, meta, test)
    return out


# ---------------- simulating rollback ----------------


def simulate(meta: list[dict], step_scores: dict[str, np.ndarray], test: np.ndarray, rates: list[float],
             seed: int = 0) -> dict[str, Any]:
    """Estimate accuracy if each policy rolled back one step where it first fired, using measured success rates.

    For a trace that fires at step t, the estimate is the measured chance of success when restarting after step t-1;
    if that step wasn't measured, the nearest earlier measured step is used (which rolls back further).
    """
    rows: dict[int, list[int]] = {}
    for i, m in enumerate(meta):
        if test[i] and m["labelled"] or (test[i] and m["trace_correct"]):
            rows.setdefault(m["row"], []).append(i)
    traces = list(rows.values())
    if not traces:
        return {"traces": 0}
    rng = np.random.default_rng(seed)

    def restart_p(idx: list[int], t: int) -> tuple[float, int]:
        """Measured success when restarting after step t (0 = from the problem). Returns (p, tokens thrown away)."""
        best = None
        for i in idx:
            m = meta[i]
            if m["step"] + 1 <= t and m["p"] is not None:
                best = i if best is None or meta[best]["step"] < m["step"] else best
        if best is None:
            first = meta[idx[0]]
            return first["p0"] if first["p0"] is not None else float(first["trace_correct"]), first["trace_tokens"]
        return meta[best]["p"], meta[best]["trace_tokens"] - meta[best]["token_pos"]

    base_acc = np.array([float(meta[idx[0]]["trace_correct"]) for idx in traces])
    problems = np.array([str(meta[idx[0]]["problem_id"]) for idx in traces])
    mean_tokens = float(np.mean([meta[idx[0]]["trace_tokens"] for idx in traces]))
    results: dict[str, Any] = {"traces": len(traces), "baseline_accuracy": float(base_acc.mean()),
                               "mean_tokens": mean_tokens, "policies": {}}
    policies = dict(step_scores)
    policies["random"] = None
    for name, sc in policies.items():
        rows_out = []
        for rate in rates:
            fired_acc, extra = np.array(base_acc), np.zeros(len(traces))
            if sc is None:
                for j, idx in enumerate(traces):
                    if rng.random() < rate:
                        t = int(rng.integers(1, len(idx) + 1))
                        p, thrown = restart_p(idx, t - 1)
                        fired_acc[j], extra[j] = p, thrown
            else:
                peak = np.array([sc[idx].max() for idx in traces])
                tau = np.quantile(peak, 1 - rate) if rate < 1 else -np.inf
                for j, idx in enumerate(traces):
                    over = [i for i in idx if sc[i] > tau]
                    if over:
                        t = meta[over[0]]["step"] + 1
                        p, thrown = restart_p(idx, t - 1)
                        fired_acc[j], extra[j] = p, thrown
            gain = fired_acc - base_acc
            ci = bootstrap(lambda k: float(gain[k].mean()), problems, seed=seed)
            rows_out.append({"rate": rate, "accuracy": float(fired_acc.mean()), "gain": float(gain.mean()), "gain_ci": ci,
                             "extra_tokens": float(extra.mean())})
        results["policies"][name] = rows_out
    return results


# ---------------- generating with rollback ----------------


class Guide:
    """Generates one trace a step at a time; at each step end a trigger decides whether to throw the step away."""

    def __init__(self, model, tok, device, det_bundle: dict | None, trigger: str, threshold: float, random_rate: float,
                 length_tokens: int, retry: str, ban_tokens: int, repel_strength: float, repel_tokens: int,
                 max_retries: int, max_rollbacks: int, min_tokens: int, method: str, seed: int):
        from ..inspect import _out, _replace, parts

        self.m, self.tok, self.device = model, tok, device
        self.det = det_bundle
        self.trigger, self.threshold, self.random_rate, self.length_tokens = trigger, threshold, random_rate, length_tokens
        self.retry, self.ban_tokens, self.repel_strength, self.repel_tokens = retry, ban_tokens, repel_strength, repel_tokens
        self.max_retries, self.max_rollbacks, self.min_tokens, self.method = max_retries, max_rollbacks, min_tokens, method
        self.rng = random.Random(seed)
        P = parts(model)
        self.layers = det_bundle["config"]["layers"] if det_bundle else []
        self.grab: dict[int, torch.Tensor] = {}
        self.repel: dict[str, Any] = {"u": None, "left": 0}
        repel_layer = self.layers[-1] if self.layers else len(P["layers"]) * 2 // 3
        self.handles = []
        for j, li in enumerate(self.layers):
            def cap(_m, _i, out, j=j):
                self.grab[j] = _out(out)[0, -1].detach().float()
            self.handles.append(P["layers"][li].register_forward_hook(cap))

        def push(_m, _i, out):
            u = self.repel["u"]
            if u is None or self.repel["left"] <= 0:
                return None
            h = _out(out)
            uu = u.to(h.dtype)
            h = h - self.repel_strength * (h @ uu)[..., None] / (uu @ uu) * uu
            return _replace(out, h)
        self.handles.append(P["layers"][repel_layer].register_forward_hook(push))
        self.repel_layer_index = self.layers.index(repel_layer) if repel_layer in self.layers else None

    def close(self):
        for h in self.handles:
            h.remove()

    def _score(self, feats: dict[str, Any]) -> float:
        if self.trigger == "random":
            return 1.0 if self.rng.random() < self.random_rate else 0.0
        if self.trigger == "length":
            return 1.0 if feats["token_pos"] >= self.length_tokens and not feats.get("length_fired") else 0.0
        cfg = self.det["config"]
        h_all = np.stack(feats["hidden_all"])[None]  # [1, L, d]
        meta = [{**feats["logit"], "step": feats["step"], "token_pos": feats["token_pos"], "row": 0}]
        if cfg["features"] == "transition":
            prev = feats.get("prev_all")
            h_prev = np.stack(prev)[None] if prev is not None else np.zeros_like(h_all)
            pair = np.concatenate([h_prev, h_all])
            meta = [{**meta[0], "step": max(0, feats["step"] - 1)}, meta[0]]
            x = featurize("transition", pair, meta, cfg["layer"])[1:]
        else:
            x = featurize(cfg["features"], h_all, meta, cfg["layer"])
        return float(scores(self.det["model"], x)[0])

    def run(self, prompt: str, max_tokens: int, temperature: float, top_p: float, top_k: int) -> dict[str, Any]:
        from transformers import DynamicCache

        tok, m, dev = self.tok, self.m, self.device
        eos = {tok.eos_token_id} | set(_listify(getattr(m.generation_config, "eos_token_id", None)))
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        n_prompt = ids.shape[1]
        cache = DynamicCache()
        with torch.no_grad():
            logits = m(input_ids=ids, past_key_values=cache, use_cache=True).logits[0, -1].float()
        gen: list[int] = []
        prev_hidden: list[torch.Tensor] = []  # hidden state at the previous token
        total, step_start, step_idx, retries, rollbacks = 0, 0, 0, 0, 0
        ent: list[float] = []
        lp: list[float] = []
        prev_ent, prev_all, length_fired = None, None, False
        banned: dict[int, int] = {}
        events = []
        thinking = True
        while total < max_tokens:
            pos_in_step = len(gen) - step_start
            lg = logits.clone()
            if pos_in_step in banned:
                lg[banned[pos_in_step]] = -float("inf")
            logp = torch.log_softmax(lg, -1)
            p = logp.exp()
            ent.append(float(-(p * torch.nan_to_num(logp, neginf=0.0)).sum()))
            nxt = _sample(lg, temperature, top_p, top_k)
            lp.append(float(logp[nxt]))
            gen.append(nxt)
            total += 1
            if self.repel["left"] > 0:
                self.repel["left"] -= 1
            if nxt in eos:
                break
            prev_hidden = [self.grab[j].clone() for j in range(len(self.layers))] if self.layers else []
            with torch.no_grad():
                logits = m(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True).logits[0, -1].float()
            if not thinking:
                continue
            text = tok.decode(gen[step_start:], skip_special_tokens=False)
            if "</think>" in text:
                thinking = False
                continue
            if not text.endswith("\n\n") and "\n\n" not in tok.decode([nxt]):
                continue
            n_step = len(gen) - step_start
            if self.method == "merged" and n_step < self.min_tokens:
                continue
            # A step just ended. The step's last real token is the one before the blank line.
            feats = {"step": step_idx, "token_pos": len(gen) - 1,
                     "hidden_all": [h.cpu().numpy() for h in prev_hidden],
                     "hidden": prev_hidden[0].cpu().numpy() if prev_hidden else None,
                     "prev_all": prev_all, "length_fired": length_fired,
                     "logit": dict(zip(LOGIT_FEATURES, _step_logit_features(np.array(ent), np.array(lp), step_start,
                                                                            len(gen), prev_ent)))}
            score = self._score(feats)
            fire = score > self.threshold if self.trigger == "detector" else score > 0.5
            events.append({"step": step_idx, "tokens": n_step, "score": round(score, 4), "rolled_back": False})
            if fire and retries < self.max_retries and rollbacks < self.max_rollbacks:
                events[-1]["rolled_back"] = True
                if self.trigger == "length":
                    length_fired = True
                failed = gen[step_start:]
                gen = gen[:step_start]
                ent, lp = ent[:step_start], lp[:step_start]
                keep = n_prompt + len(gen)
                drop = cache.get_seq_length() - (keep - 1)
                if drop > 0:
                    cache.crop(-drop)  # erase the failed step (and the last kept token, re-read below for its logits)
                last = (gen[-1] if gen else int(ids[0, -1]))
                with torch.no_grad():
                    logits = m(input_ids=torch.tensor([[last]], device=dev), past_key_values=cache, use_cache=True).logits[0, -1].float()
                banned = {i: t for i, t in enumerate(failed[: self.ban_tokens])} if self.retry in ("ban", "ban+repel") else {}
                if self.retry in ("repel", "ban+repel") and prev_hidden:
                    li = self.repel_layer_index if self.repel_layer_index is not None else len(prev_hidden) - 1
                    self.repel["u"] = prev_hidden[li].to(dev)
                    self.repel["left"] = self.repel_tokens
                retries += 1
                rollbacks += 1
                continue
            # keep the step
            prev_ent = feats["logit"]["entropy_mean"]
            prev_all = feats["hidden_all"]
            step_start, step_idx, retries, banned = len(gen), step_idx + 1, 0, {}
            self.repel["left"] = 0
        response = tok.decode(gen, skip_special_tokens=True)
        return {"response": response, "tokens": len(gen), "tokens_total": total, "rollbacks": rollbacks,
                "finished": bool(gen) and gen[-1] in eos, "events": events}


def _listify(x):
    return [] if x is None else (x if isinstance(x, list) else [x])


def _sample(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    lg = logits / temperature
    if top_k and top_k > 0:
        kth = torch.topk(lg, min(top_k, lg.shape[-1])).values[-1]
        lg = torch.where(lg < kth, torch.full_like(lg, -float("inf")), lg)
    probs = torch.softmax(lg, -1)
    if top_p < 1:
        sp, si = torch.sort(probs, descending=True)
        keep = torch.cumsum(sp, 0) - sp < top_p
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask[si[keep]] = True
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1))


def save_detector(path: Path, models: dict[str, Detector], config: dict) -> None:
    torch.save({name: {"kind": d.kind, "d_in": d.mean.shape[0], "state": d.state_dict()} for name, d in models.items()},
               path / "detector.pt")
    (path / "config.json").write_text(json.dumps(config, indent=2))


def load_detector(path: Path) -> dict[str, Any]:
    raw = torch.load(Path(path) / "detector.pt", weights_only=False)
    models = {}
    for name, v in raw.items():
        d = Detector(v["d_in"], v["kind"])
        d.load_state_dict(v["state"])
        models[name] = d.eval()
    return {"models": models, "config": json.loads((Path(path) / "config.json").read_text())}
