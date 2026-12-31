"""Steps for studying reasoning: solve problems, cut traces into steps, and find where failed traces went wrong."""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

from ..blocks import Block
from ..families import reasoning as R
from ..families.text_data import load_rows
from .base import Choice, Estimate, Issue, RunContext, Setting, Slot, Step, StopRequested

CHECKERS = [Choice("math", "Math", "Compares answers as mathematics, so 1/2, 0.5 and \\frac{1}{2} all match."),
            Choice("number", "Last number", "Compares the last number in the boxed answer."),
            Choice("exact", "Exact text", "The boxed answer must match the reference exactly, ignoring case and spaces."),
            Choice("contains", "Contains", "The reference appears anywhere in the answer.")]


def sampling_settings(max_tokens: int = 8192) -> list[Setting]:
    return [
        Setting("max_tokens", "Longest trace", "int", max_tokens,
                "Most tokens the model may write per attempt. Reasoning models often need thousands; an attempt that "
                "runs out of room counts as wrong.", min=16, max=131072),
        Setting("temperature", "Temperature", "float", 0.6, "How random sampling is. Reasoning models are usually run at "
                "about 0.6; 0 always picks the most likely token.", min=0, max=2, advanced=True),
        Setting("top_p", "Top-p", "float", 0.95, "Only sample from the most likely tokens that together make up this "
                "much probability.", min=0.01, max=1, advanced=True),
        Setting("top_k", "Top-k", "int", 20, "Only sample from this many most likely tokens. 0 means no limit.",
                min=0, max=100000, advanced=True),
        Setting("batch_size", "Attempts at once", "int", 8, "How many attempts run together. More is faster but uses "
                "more memory. Ignored with vLLM, which decides for itself.", min=1, max=1024, advanced=True),
        Setting("engine", "Generation engine", "choice", "auto", "",
                [Choice("auto", "Automatic", "vLLM on an NVIDIA GPU when it's installed, else transformers."),
                 Choice("vllm", "vLLM", "Much faster for many attempts. NVIDIA GPUs only."),
                 Choice("transformers", "transformers", "Works everywhere, including Macs.")], advanced=True),
        Setting("seed", "Seed", "int", 0, "", min=0, max=2**31 - 1, advanced=True),
    ]


def sample_kwargs(s: dict[str, Any]) -> dict[str, Any]:
    return {"max_tokens": int(s["max_tokens"]), "temperature": float(s["temperature"]), "top_p": float(s["top_p"]),
            "top_k": int(s["top_k"]), "batch_size": int(s["batch_size"])}


def problems_from(block: Block) -> list[dict[str, Any]]:
    """Questions and reference answers from a dataset of question and answer pairs."""
    out = []
    for i, r in enumerate(load_rows(Path(block.path))):
        msgs = r.get("messages") or []
        user = next((m["content"] for m in msgs if m["role"] == "user"), None)
        ans = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), None)
        if user and ans:
            out.append({"problem_id": i, "problem": user, "answer": R.reference(ans)})
    return out


def engine_issue(s, backend) -> list[Issue]:
    if s.get("engine") == "vllm" and not (backend.device or "").startswith("cuda"):
        return [Issue("error", "vLLM needs an NVIDIA GPU. Choose transformers or a machine with an NVIDIA GPU.", "engine")]
    return []


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path / "data.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def is_traces(b: Block) -> bool:
    return b.type == "dataset" and b.attrs.get("format") in ("traces", "steps", "labeled")


def tokens_estimate(n_attempts: int, max_tokens: int, backend) -> Estimate:
    toks = n_attempts * max_tokens // 2
    e = Estimate(tokens=toks)
    rate = 2500 if (backend.device or "").startswith("cuda") else 25  # tokens a second, roughly
    e.seconds = toks / rate
    if backend.price_per_hour:
        e.cost = round(backend.price_per_hour * (e.seconds + 600) / 3600, 2)
    e.assumptions.append("Assumes traces use about half the length limit, and roughly 2,500 tokens a second with vLLM "
                         "on a GPU or 25 a second with transformers.")
    return e


# ---------------- Solve problems ----------------


class Solve(Step):
    kind = "solve"
    label = "Solve problems"
    summary = "Have a model work through problems with known answers, keeping its full reasoning, and check each answer."
    slots = [Slot("model", "Model", ["weights", "adapter"], "The model that solves."),
             Slot("problems", "Problems", ["dataset"], "Questions with reference answers.")]
    makes = ["dataset"]

    def settings(self, inputs):
        return [
            Setting("samples", "Attempts per problem", "int", 1, "Several attempts let you measure majority voting and how "
                    "often a problem is solvable at all.", min=1, max=1024),
            Setting("max_problems", "Problems to use", "int", 0, "0 means all of them.", min=0, max=10_000_000),
            Setting("checker", "How to check answers", "choice", "math", "", CHECKERS),
            Setting("thinking", "Think out loud", "bool", True, "For models with a thinking mode (like Qwen3), turn it on."),
            *sampling_settings(),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        p = inputs["problems"]
        issues = engine_issue(settings, backend)
        if p.attrs.get("format") != "chat":
            issues.append(Issue("error", f"{p.name} needs questions with reference answers (question and answer columns, "
                                "or conversations).", "problems"))
        n = int(p.attrs.get("rows") or 0)
        if settings["max_problems"]:
            n = min(n, int(settings["max_problems"]))
        k = int(settings["samples"])
        est = tokens_estimate(n * k, int(settings["max_tokens"]), backend)
        return f"{inputs['model'].name} attempts {n:,} problems {k} time(s) each, up to {int(settings['max_tokens']):,} tokens per attempt.", issues, est

    def run(self, ctx: RunContext) -> None:
        s, m = ctx.settings, ctx.inputs["model"]
        problems = problems_from(ctx.inputs["problems"])
        if s["max_problems"]:
            random.Random(int(s["seed"])).shuffle(problems)
            problems = problems[: int(s["max_problems"])]
        ctx.stage("Loading the model")
        sampler = R.Sampler(m, ctx.get_block, ctx.device, s["engine"], int(s["max_tokens"]), int(s["seed"]))
        ctx.log(f"Generating with {sampler.engine}.")
        prompts = [sampler.prompt(p["problem"], bool(s["thinking"])) for p in problems]
        k = int(s["samples"])
        ctx.stage("Solving")
        rows: list[dict[str, Any]] = []
        chunk = max(1, 256 // k) if sampler.engine == "vllm" else max(1, int(s["batch_size"]) // k or 1)
        for b in range(0, len(problems), chunk):
            if ctx.should_stop():
                raise StopRequested()
            outs = sampler.sample(prompts[b:b + chunk], k, should_stop=ctx.should_stop, **sample_kwargs(s))
            for p, pr, samples in zip(problems[b:b + chunk], prompts[b:b + chunk], outs):
                for j, smp in enumerate(samples):
                    rows.append({**p, "sample": j, "prompt": pr, "response": smp.text, "tokens": smp.tokens,
                                 "finished": smp.finished, "correct": R.check(smp.text, p["answer"], s["checker"])})
            done = min(b + chunk, len(problems))
            right = sum(r["correct"] for r in rows)
            ctx.emit("progress", {"done": done, "total": len(problems), "unit": "problems"})
            ctx.emit("metric", {"step": done, "accuracy": right / len(rows),
                                "mean_tokens": statistics.mean(r["tokens"] for r in rows)})
            last = rows[-1]
            ctx.emit("sample", {"step": done, "samples": [{"prompt": last["problem"][:300],
                                                            "output": ("✓ " if last["correct"] else "✗ ") + last["response"][-400:]}]})
        out = ctx.new_block("dataset", s.get("output_name") or f"{m.name} solving {ctx.inputs['problems'].name}", "text", {})
        write_rows(Path(out.path), rows)
        ctx.update_block(out.id, summarize_traces(rows, s, m))
        ctx.log(f"Right on {sum(r['correct'] for r in rows):,} of {len(rows):,} attempts.")


def summarize_traces(rows, s, m) -> dict[str, Any]:
    by_problem: dict[int, list[dict]] = {}
    for r in rows:
        by_problem.setdefault(r["problem_id"], []).append(r)
    k = max(len(v) for v in by_problem.values())
    attrs = {"format": "traces", "rows": len(rows), "problems": len(by_problem), "samples": k,
             "accuracy": sum(r["correct"] for r in rows) / len(rows),
             "mean_tokens": statistics.mean(r["tokens"] for r in rows),
             "finished": sum(r["finished"] for r in rows) / len(rows),
             "solvable": sum(any(r["correct"] for r in v) for v in by_problem.values()) / len(by_problem),
             "model_id": m.id, "model_name": m.name, "checker": s["checker"], "thinking": bool(s.get("thinking", True)),
             "sampling": {k2: s[k2] for k2 in ("max_tokens", "temperature", "top_p", "top_k")}}
    return attrs


# ---------------- Split into steps ----------------


class SplitSteps(Step):
    kind = "split_steps"
    label = "Split into steps"
    summary = "Cut each reasoning trace into steps, the units that get checked, labelled and rolled back."
    slots = [Slot("traces", "Traces", ["dataset"], "Reasoning traces from Solve problems.")]
    makes = ["dataset"]

    def settings(self, inputs):
        return [
            Setting("method", "Where steps end", "choice", "merged", "",
                    [Choice("merged", "Paragraphs, joined to a minimum size", "Blank lines end steps, but short paragraphs "
                            "are joined until a step has enough tokens. Usually the best balance."),
                     Choice("paragraphs", "Every paragraph", "Each blank line ends a step. Often hundreds per trace."),
                     Choice("at_turns", "Where the model reconsiders", "A new step only where a paragraph starts with "
                            "\"Wait\", \"Alternatively\", \"Let me check\" and similar.")]),
            Setting("min_tokens", "Smallest step", "int", 128, "Only for joined paragraphs: steps grow until they have at "
                    "least this many tokens.", min=1, max=100000),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        t = inputs["traces"]
        issues = []
        if not is_traces(t):
            issues.append(Issue("error", f"{t.name} isn't a set of reasoning traces. Make one with Solve problems.", "traces"))
        how = {"merged": f"joined paragraphs of at least {settings['min_tokens']} tokens", "paragraphs": "paragraphs",
               "at_turns": "places where the model reconsiders"}[settings["method"]]
        return f"Cut {t.attrs.get('rows', 0):,} traces into steps at {how}, and compare the other ways too.", issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        from transformers import AutoTokenizer

        s, t = ctx.settings, ctx.inputs["traces"]
        rows = load_rows(Path(t.path))
        model = ctx.get_block(t.attrs.get("model_id", "")) if t.attrs.get("model_id") else None
        tok_path = (ctx.get_block(model.attrs["base_id"]) if model and model.type == "adapter" else model)
        if tok_path is None:
            raise ValueError("The model that wrote these traces was deleted, so its tokenizer can't be loaded.")
        tok = AutoTokenizer.from_pretrained(tok_path.path)
        count = lambda x: len(tok(x, add_special_tokens=False)["input_ids"])
        ctx.stage("Cutting")
        thinkings = []
        for i, r in enumerate(rows):
            think, _ = R.split_thinking(r["response"])
            thinkings.append(think)
            ends = R.step_ends(think, s["method"], int(s["min_tokens"]), count)
            prev, steps = 0, []
            for e in ends:
                steps.append({"end": e, "tokens": count(think[prev:e])})
                prev = e
            r["steps"] = steps
            if i % 20 == 0:
                ctx.emit("progress", {"done": i + 1, "total": len(rows), "unit": "traces"})
        ctx.stage("Comparing ways to cut")
        compare = R.compare_methods(thinkings[:200], count, int(s["min_tokens"]))
        out = ctx.new_block("dataset", s.get("output_name") or f"{t.name}, in steps", "text", {})
        write_rows(Path(out.path), rows)
        n_steps = [len(r["steps"]) for r in rows]
        ctx.update_block(out.id, {**t.attrs, "format": "steps", "split": {"method": s["method"], "min_tokens": int(s["min_tokens"])},
                                  "steps_median": statistics.median(n_steps) if n_steps else 0, "compare": compare,
                                  "traces_id": t.id})
        ctx.log(f"A median of {statistics.median(n_steps) if n_steps else 0:.0f} steps per trace.")


# ---------------- Label steps ----------------


class LabelSteps(Step):
    kind = "label_steps"
    label = "Label steps"
    summary = ("Find where failed traces went wrong: restart the model from the end of a step many times, and see how "
               "often it still reaches the right answer.")
    slots = [Slot("model", "Model", ["weights", "adapter"], "The same model that wrote the traces."),
             Slot("traces", "Traces in steps", ["dataset"], "Traces cut into steps by Split into steps.")]
    makes = ["dataset"]

    def settings(self, inputs):
        t = inputs.get("traces")
        mt = int((t.attrs.get("sampling") or {}).get("max_tokens", 8192)) if t else 8192
        return [
            Setting("which", "Traces to label", "choice", "failed", "",
                    [Choice("failed", "Only wrong ones", "Find the step where each wrong trace went wrong."),
                     Choice("all", "All of them", "Also measure right traces, which a rollback could harm.")]),
            Setting("search", "How to search", "choice", "binary", "",
                    [Choice("binary", "Binary search", "About log₂(steps) checks per trace. Assumes that once a trace "
                            "goes wrong it stays wrong."),
                     Choice("every", "Every step", "Checks every step. Far more expensive, but shows recoveries and "
                            "measures how accurate the binary search is.")]),
            Setting("max_traces", "How many traces", "int", 0, "0 means all that qualify.", min=0, max=10_000_000),
            Setting("root_rollouts", "Attempts from the start", "int", 16, "Restarts from the problem alone, to measure how "
                    "solvable it is. With 16, a problem solved 10% of the time still shows up as solvable 81% of the time.",
                    min=1, max=1024),
            Setting("step_rollouts", "Attempts per checked step", "int", 6, "Restarts from each step the search checks.",
                    min=1, max=1024),
            Setting("confirm_rollouts", "Extra attempts to confirm", "int", 16, "More restarts at the two steps either side "
                    "of the drop the search found, so the labels aren't just noise.", min=0, max=1024),
            Setting("stride", "Also check every Nth step", "int", 0, "Restart from evenly spaced steps too, so Simulate rollback "
                    "has measurements to work with. 0 turns this off.", min=0, max=1000),
            Setting("viable", "Still on track at", "float", 0.4, "A step is still on track if restarts from it succeed at least "
                    "this often.", min=0.0, max=1.0, advanced=True),
            Setting("doomed", "Gone wrong at", "float", 0.1, "A step has gone wrong if restarts from it succeed at most this "
                    "often.", min=0.0, max=1.0, advanced=True),
            *sampling_settings(mt),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        t, m = inputs["traces"], inputs["model"]
        issues = engine_issue(settings, backend)
        if t.attrs.get("format") not in ("steps", "labeled"):
            issues.append(Issue("error", f"{t.name} hasn't been cut into steps. Run Split into steps first.", "traces"))
        elif t.attrs.get("model_id") and t.attrs["model_id"] != m.id and t.attrs.get("model_name") != m.name:
            issues.append(Issue("warning", f"These traces were written by {t.attrs.get('model_name')}, not {m.name}. Labels "
                                "only mean something for the model that wrote them.", "model"))
        if settings["viable"] <= settings["doomed"]:
            issues.append(Issue("error", "\"Still on track\" must be higher than \"Gone wrong\".", "viable"))
        rows = int(t.attrs.get("rows") or 0)
        wrong = rows if settings["which"] == "all" else round(rows * (1 - float(t.attrs.get("accuracy", 0.5))))
        if settings["max_traces"]:
            wrong = min(wrong, int(settings["max_traces"]))
        problems = int(t.attrs.get("problems") or rows)
        steps = float(t.attrs.get("steps_median") or 30)
        per = (math.ceil(math.log2(max(2, steps))) + 1) * int(settings["step_rollouts"]) + 2 * int(settings["confirm_rollouts"])
        if settings["search"] == "every":
            per = steps * int(settings["step_rollouts"])
        if settings["stride"]:
            per += steps / int(settings["stride"]) * int(settings["step_rollouts"])
        attempts = int(wrong * per + problems * int(settings["root_rollouts"]))
        est = tokens_estimate(attempts, int(settings["max_tokens"]), backend)
        est.assumptions.append(f"About {per:.0f} restarts per labelled trace.")
        return (f"Label up to {wrong:,} traces with about {attempts:,} restarts in all.", issues, est)

    def run(self, ctx: RunContext) -> None:
        s, t, m = ctx.settings, ctx.inputs["traces"], ctx.inputs["model"]
        rows = load_rows(Path(t.path))
        checker = t.attrs.get("checker", "math")
        ctx.stage("Loading the model")
        sampler = R.Sampler(m, ctx.get_block, ctx.device, s["engine"], int(s["max_tokens"]), int(s["seed"]))
        ctx.log(f"Generating with {sampler.engine}.")
        kw = sample_kwargs(s)

        def success_rates(queries: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
            """For each (row index, step index), restart n times from the end of that step. Step 0 is the problem alone."""
            if not queries or n == 0:
                return [(0, 0)] * len(queries)
            prompts = []
            for ri, si in queries:
                r = rows[ri]
                end = r["steps"][si - 1]["end"] if si > 0 else 0
                prompts.append(R.prefix_prompt(r["prompt"], r["response"], end) if si > 0 else r["prompt"])
            outs = sampler.sample(prompts, n, should_stop=ctx.should_stop, **kw)
            return [(sum(R.check(o.text, rows[ri]["answer"], checker) for o in outs_i), n)
                    for (ri, _), outs_i in zip(queries, outs)]

        def add(r, si, kn):
            k0, n0 = r["labels"]["checks"].get(str(si), (0, 0))
            r["labels"]["checks"][str(si)] = (k0 + kn[0], n0 + kn[1])

        def p(r, si):
            k, n = r["labels"]["checks"].get(str(si), (0, 0))
            return k / n if n else None

        # 1. How solvable is each problem, from the start?
        ctx.stage("Measuring how solvable each problem is")
        first_of: dict[Any, int] = {}
        for i, r in enumerate(rows):
            first_of.setdefault(r["problem_id"], i)
        roots = list(first_of.values())
        root_rates = {}
        for b in range(0, len(roots), 64):
            chunk = roots[b:b + 64]
            for ri, kn in zip(chunk, success_rates([(ri, 0) for ri in chunk], int(s["root_rollouts"]))):
                root_rates[rows[ri]["problem_id"]] = kn
            ctx.emit("progress", {"done": min(b + 64, len(roots)), "total": len(roots), "unit": "problems"})
        for r in rows:
            r["labels"] = {"checks": {"0": root_rates[r["problem_id"]]}, "p0": root_rates[r["problem_id"]][0] / max(1, root_rates[r["problem_id"]][1])}

        targets = [i for i, r in enumerate(rows) if r["steps"] and (s["which"] == "all" or not r["correct"])]
        if s["max_traces"]:
            targets = targets[: int(s["max_traces"])]
        viable, doomed = float(s["viable"]), float(s["doomed"])
        n_step = int(s["step_rollouts"])
        ctx.stage("Searching for where traces went wrong")
        ctx.log(f"Labelling {len(targets):,} traces.")

        # Measure the end of the last step too: does finishing from the complete thinking succeed?
        live = [i for i in targets if rows[i]["labels"]["p0"] > 0]
        for ri, kn in zip(live, success_rates([(ri, len(rows[ri]["steps"])) for ri in live], n_step)):
            add(rows[ri], len(rows[ri]["steps"]), kn)

        if s["search"] == "every":
            for ri in live:
                qs = [(ri, si) for si in range(1, len(rows[ri]["steps"]))]
                for q, kn in zip(qs, success_rates(qs, n_step)):
                    add(rows[ri], q[1], kn)
                ctx.emit("progress", {"done": live.index(ri) + 1, "total": len(live), "unit": "traces"})
        else:
            # Binary search, all traces in step together so each round is one big batch.
            bounds = {ri: [0, len(rows[ri]["steps"])] for ri in live if (p(rows[ri], len(rows[ri]["steps"])) or 0) <= doomed}
            rnd = 0
            while any(hi - lo > 1 for lo, hi in bounds.values()):
                rnd += 1
                qs = [(ri, (lo + hi) // 2) for ri, (lo, hi) in bounds.items() if hi - lo > 1]
                for (ri, mid), kn in zip(qs, success_rates(qs, n_step)):
                    add(rows[ri], mid, kn)
                    if kn[0] / kn[1] <= doomed:
                        bounds[ri][1] = mid
                    else:
                        bounds[ri][0] = mid
                ctx.log(f"Search round {rnd}: {len(qs)} traces narrowed.")
            # Confirm the drop with more restarts either side.
            if int(s["confirm_rollouts"]):
                qs = [(ri, x) for ri, (lo, hi) in bounds.items() for x in (lo, hi)]
                for q, kn in zip(qs, success_rates(qs, int(s["confirm_rollouts"]))):
                    add(rows[q[0]], q[1], kn)
        if int(s["stride"]):
            qs = [(ri, si) for ri in live for si in range(int(s["stride"]), len(rows[ri]["steps"]), int(s["stride"]))
                  if str(si) not in rows[ri]["labels"]["checks"]]
            for q, kn in zip(qs, success_rates(qs, n_step)):
                add(rows[q[0]], q[1], kn)

        # 2. Name what happened to each labelled trace.
        counts: dict[str, int] = {}
        for ri in targets:
            r = rows[ri]
            lab = r["labels"]
            lab["labelled"] = True
            checked = sorted((int(k), v[0] / v[1]) for k, v in lab["checks"].items() if v[1])
            lab["bucket"], lab["first_bad"] = classify(r, checked, viable, doomed)
            counts[lab["bucket"]] = counts.get(lab["bucket"], 0) + 1
        out = ctx.new_block("dataset", s.get("output_name") or f"{t.name}, labelled", "text", {})
        write_rows(Path(out.path), rows)
        ctx.update_block(out.id, {**t.attrs, "format": "labeled", "buckets": counts, "labelled": len(targets),
                                  "label_settings": {k: s[k] for k in ("which", "search", "root_rollouts", "step_rollouts",
                                                                       "confirm_rollouts", "stride", "viable", "doomed")}})
        ctx.log("What happened: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(counts.items())))


def classify(r, checked: list[tuple[int, float]], viable: float, doomed: float) -> tuple[str, int | None]:
    """What happened to a trace, from the success rates measured at its steps."""
    if r["correct"]:
        return "right", None
    p0 = r["labels"]["p0"]
    if p0 == 0:
        return "low_solvability", None
    if p0 < viable:
        pass  # rarely solved even from the start; a drop can still be found, but it's weak
    last = len(r["steps"])
    p_last = dict(checked).get(last)
    if p_last is not None and p_last > doomed:
        return "late_error", None  # finishing from the full thinking often succeeds: the error is after the reasoning
    # first measured step that's gone wrong, preceded by one still on track
    prev = None
    for si, pv in checked:
        if pv <= doomed and prev is not None:
            if prev[1] >= viable:
                recovered = any(pv2 >= viable for s2, pv2 in checked if s2 > si)
                return ("recovered_dip" if recovered else "derailment"), si
            return "gradual", si
        prev = (si, pv)
    return "unclear", None
