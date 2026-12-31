"""Reasoning traces: sampling them, checking answers, cutting them into steps, and continuing from a step.

Words used here:
- trace: everything a model writes for one problem, its reasoning and then its answer.
- thinking: the reasoning part, before </think> for models that think out loud.
- step: one chunk of the thinking. Steps are what we check, label and roll back.
- prefix: the problem plus the thinking up to the end of some step; the model can be asked to continue from it.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any

INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


# ---------------- answers ----------------


def boxed(text: str) -> str | None:
    """The contents of the last \\boxed{...}, or None."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return text[j + 1:]


def reference(answer: str) -> str:
    """A reference answer: the boxed part of a worked solution, or the answer itself."""
    return boxed(answer) or answer.strip()


def split_thinking(text: str) -> tuple[str, str | None]:
    """(thinking, final part). Final is None if the model never closed its thinking."""
    if "</think>" in text:
        think, final = text.split("</think>", 1)
        return think.replace("<think>", "").strip("\n"), final.strip()
    if "<think>" in text:
        return text.replace("<think>", "").strip("\n"), None
    return text, text  # a model that doesn't think out loud: the whole reply is both


def _num(s: str) -> float | None:
    found = re.findall(r"-?\d[\d,]*\.?\d*", s)
    try:
        return float(found[-1].replace(",", "")) if found else None
    except ValueError:
        return None


def check(response: str, gold: str, how: str = "math") -> bool:
    """Is the final answer right? "math" treats 1/2, 0.5 and \\frac{1}{2} as equal."""
    _, final = split_thinking(response)
    if final is None:
        return False  # ran out of room while still thinking
    gold = reference(gold)
    if how == "math":
        from math_verify import parse, verify

        try:
            return bool(verify(parse(f"${gold}$"), parse(final)))
        except Exception:
            return False
    said = boxed(final) or final
    if how == "number":
        return _num(gold) is not None and _num(said) == _num(gold)
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s.]", "", s.lower())).strip()
    if how == "exact":
        return norm(said) == norm(gold)
    return norm(gold) in norm(final)  # "contains"


def majority(answers: list[str | None]) -> str | None:
    """The most common final answer, comparing them as math. Ties go to the earliest."""
    from math_verify import parse, verify

    groups: list[tuple[Any, int, str]] = []
    for a in answers:
        if a is None:
            continue
        try:
            p = parse(f"${a}$")
        except Exception:
            continue
        for i, (q, n, raw) in enumerate(groups):
            try:
                same = verify(q, p)
            except Exception:
                same = False
            if same:
                groups[i] = (q, n + 1, raw)
                break
        else:
            groups.append((p, 1, a))
    return max(groups, key=lambda g: g[1])[2] if groups else None


def final_answer(response: str) -> str | None:
    _, final = split_thinking(response)
    return boxed(final) if final else None


# ---------------- steps ----------------

TURNS = re.compile(r"(wait|hmm|alternatively|actually|hold on|but wait|let me (check|verify|double[- ]check|re-?examine)"
                   r"|however|no,|oh|on second thought|let's (check|verify))\b", re.I)
METHODS = ["merged", "paragraphs", "at_turns"]


def _paragraph_ends(think: str) -> list[int]:
    """Character offsets where each paragraph ends (just before a blank line, or the end)."""
    ends = [m.start() for m in re.finditer(r"\n\s*\n", think)]
    ends = [e for e in ends if think[:e].strip()]
    if think.strip():
        ends.append(len(think.rstrip()))
    out = []
    for e in ends:  # drop duplicates and empty paragraphs
        if not out or think[out[-1]:e].strip():
            out.append(e)
    return out


def step_ends(think: str, method: str, min_tokens: int, count) -> list[int]:
    """Where each step ends, as character offsets into the thinking. The last step ends at the end."""
    paras = _paragraph_ends(think)
    if not paras:
        return []
    if method == "paragraphs":
        return paras
    if method == "at_turns":
        ends, start = [], 0
        for i, e in enumerate(paras):
            nxt = think[e:paras[i + 1]].strip() if i + 1 < len(paras) else ""
            if i + 1 == len(paras) or TURNS.match(nxt):
                ends.append(e)
        return ends
    # merged: join paragraphs until each step has at least min_tokens tokens
    ends, start = [], 0
    for e in paras:
        if count(think[start:e]) >= min_tokens:
            ends.append(e)
            start = e
    if not ends or ends[-1] != paras[-1]:
        if ends and count(think[ends[-1]:paras[-1]]) < min_tokens // 2:
            ends[-1] = paras[-1]
        else:
            ends.append(paras[-1])
    return ends


def compare_methods(thinkings: list[str], count, min_tokens: int) -> dict[str, dict[str, float]]:
    """How each way of cutting steps behaves on these traces."""
    def q(xs, f):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(f * len(xs)))] if xs else 0

    out = {}
    options = [("paragraphs", "paragraphs", 0), ("at_turns", "at_turns", 0)] + \
              [(f"merged_{m}", "merged", m) for m in sorted({64, 128, 256, min_tokens})]
    for name, method, m in options:
        per, lens = [], []
        for t in thinkings:
            ends = step_ends(t, method, m, count)
            per.append(len(ends))
            prev = 0
            for e in ends:
                lens.append(count(t[prev:e]))
                prev = e
        out[name] = {"steps_median": statistics.median(per) if per else 0, "steps_p90": q(per, 0.9),
                     "tokens_median": statistics.median(lens) if lens else 0, "tokens_p10": q(lens, 0.1),
                     "tokens_p90": q(lens, 0.9), "tiny": sum(x < 20 for x in lens) / max(1, len(lens))}
    return out


# ---------------- sampling ----------------


@dataclass
class Sample:
    text: str
    tokens: int
    finished: bool


class Sampler:
    """Generates many continuations at once, with vLLM on an NVIDIA GPU when it's installed, else transformers."""

    def __init__(self, block, get_block, device: str, engine: str = "auto", max_len: int = 16384, seed: int = 0):
        import torch

        from . import text

        self.block, self.device, self.seed = block, device, seed
        self.engine = engine
        if engine == "auto":
            self.engine = "transformers"
            if device.startswith("cuda") and block.type == "weights":
                try:
                    import vllm  # noqa: F401
                    self.engine = "vllm"
                except ImportError:
                    pass
        if self.engine == "vllm":
            from transformers import AutoTokenizer
            from vllm import LLM

            self.tok = AutoTokenizer.from_pretrained(block.path)
            self.llm = LLM(block.path, dtype="bfloat16", max_model_len=max_len + 4096, seed=seed,
                           enable_prefix_caching=True, gpu_memory_utilization=0.85)
        else:
            self.model, self.tok = text.load_model(block, get_block, torch.device(device), trainable=False)
            self.model.eval()
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token

    def prompt(self, problem: str, thinking: bool = True) -> str:
        msgs = [{"role": "user", "content": problem + INSTRUCTION}]
        try:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
        except (TypeError, ValueError):
            try:
                return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            except Exception:
                return f"Problem: {problem}{INSTRUCTION}\nSolution:"

    def count(self, s: str) -> int:
        return len(self.tok(s, add_special_tokens=False)["input_ids"])

    def sample(self, prompts: list[str], n: int, max_tokens: int, temperature: float = 0.6, top_p: float = 0.95,
               top_k: int = 20, batch_size: int = 8, should_stop=None, on_progress=None) -> list[list[Sample]]:
        """n continuations of each prompt (a prompt may end mid-thinking; the model carries on from there)."""
        if not prompts:
            return []
        if self.engine == "vllm":
            from vllm import SamplingParams

            self.seed += 1
            params = SamplingParams(n=n, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k if top_k > 0 else -1,
                                    seed=self.seed)
            outs = self.llm.generate(prompts, params, use_tqdm=False)
            return [[Sample(c.text, len(c.token_ids), c.finish_reason == "stop") for c in o.outputs] for o in outs]
        import torch

        jobs = [(i, p) for i, p in enumerate(prompts) for _ in range(n)]
        results: list[list[Sample]] = [[] for _ in prompts]
        eos: set[int] = set()
        for x in (self.tok.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            eos.update(x if isinstance(x, (list, tuple)) else [] if x is None else [x])
        for b in range(0, len(jobs), batch_size):
            if should_stop and should_stop():
                from ..steps.base import StopRequested
                raise StopRequested()
            chunk = jobs[b:b + batch_size]
            enc = self.tok([p for _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            self.seed += 1
            torch.manual_seed(self.seed)
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                          temperature=max(temperature, 1e-5), top_p=top_p, top_k=top_k or None,
                                          pad_token_id=self.tok.pad_token_id)
            for (i, _), row in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
                ids = row.tolist()
                cut = next((k for k, t in enumerate(ids) if t in eos), None)
                finished = cut is not None
                ids = ids[:cut] if finished else ids
                ids = [t for t in ids if t != self.tok.pad_token_id or t in eos]
                results[i].append(Sample(self.tok.decode(ids, skip_special_tokens=True), len(ids), finished))
            if on_progress:
                on_progress(min(b + batch_size, len(jobs)), len(jobs))
        return results


def prefix_prompt(prompt: str, response: str, think_end: int) -> str:
    """The prompt plus the thinking up to a character offset, ready for the model to continue."""
    has_tag = response.lstrip().startswith("<think>")
    think, _ = split_thinking(response)
    body = think[:think_end]
    if has_tag:
        return prompt + "<think>\n" + body
    return prompt + body


def continue_text(prefix_response: str, continuation: str) -> str:
    """A full response made of a prefix of thinking and a continuation, for checking the answer."""
    return prefix_response + continuation


# ---------------- viewing ----------------


def trace_list(rows: list[dict]) -> list[dict]:
    """A short line per trace, for browsing."""
    out = []
    for i, r in enumerate(rows):
        lab = r.get("labels") or {}
        out.append({"index": i, "problem": r["problem"][:160], "correct": r["correct"], "tokens": r.get("tokens_total", r["tokens"]),
                    "finished": r.get("finished", True), "steps": len(r.get("steps") or []), "bucket": lab.get("bucket"),
                    "p0": lab.get("p0"), "rollbacks": r.get("rollbacks"), "sample": r.get("sample", 0)})
    return out


def trace_view(r: dict) -> dict:
    """A trace in full, split into its steps, with the success rate measured after each step where there is one."""
    think, final = split_thinking(r["response"])
    lab = r.get("labels") or {}
    checks = lab.get("checks", {})
    steps, prev = [], 0
    for k, st in enumerate(r.get("steps") or []):
        kn = checks.get(str(k + 1))
        steps.append({"text": think[prev:st["end"]].strip("\n"), "tokens": st["tokens"],
                      "p": kn[0] / kn[1] if kn and kn[1] else None, "n": kn[1] if kn else 0,
                      "first_bad": lab.get("first_bad") == k + 1})
        prev = st["end"]
    if not steps:
        steps = [{"text": think, "tokens": r["tokens"], "p": None, "n": 0, "first_bad": False}]
    k0 = checks.get("0")
    return {"problem": r["problem"], "answer": r["answer"], "correct": r["correct"], "tokens": r["tokens"],
            "tokens_total": r.get("tokens_total"), "finished": r.get("finished", True), "final": final,
            "given": final_answer(r["response"]), "steps": steps, "bucket": lab.get("bucket"),
            "p0": k0[0] / k0[1] if k0 and k0[1] else None, "p0_n": k0[1] if k0 else 0, "events": r.get("events")}
