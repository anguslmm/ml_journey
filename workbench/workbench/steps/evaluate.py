"""Evaluate, Merge and Host: checking a model, making an adapter standalone, and serving it."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from ..blocks import Block
from ..families import text
from ..families.text_data import load_rows
from .base import Choice, Estimate, Issue, RunContext, Setting, Slot, Step

# ---------------- scoring answers ----------------


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def _last_number(s: str) -> float | None:
    found = re.findall(r"-?\d[\d,]*\.?\d*", s)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def _math(prompt: str, output: str, answer: str) -> float:
    from ..families.reasoning import check

    return float(check(output, answer, "math"))


BUILTIN_SCORERS: dict[str, Callable[[str, str, str], float]] = {
    "math": _math,
    "exact": lambda prompt, output, answer: float(_norm(output) == _norm(answer)),
    "contains": lambda prompt, output, answer: float(_norm(answer) in _norm(output)),
    "number": lambda prompt, output, answer: float(
        _last_number(answer) is not None and _last_number(output) == _last_number(answer)),
}


def load_grader(block: Block) -> Callable[[str, str, str], float]:
    code = (Path(block.path) / "grader.py").read_text()
    namespace: dict[str, Any] = {"__name__": "workbench_grader"}
    exec(compile(code, block.name, "exec"), namespace)
    if "score" not in namespace:
        raise ValueError(f"The grader {block.name} doesn't define score(prompt, output, answer).")
    return namespace["score"]


def example_of(row: dict[str, Any]) -> tuple[list[dict[str, str]], str] | None:
    """The conversation to ask and the reference answer, from a chat row."""
    msgs = row.get("messages")
    if not msgs:
        return None
    last = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=None)
    if last is None or last == 0:
        return None
    return msgs[:last], msgs[last]["content"]


# ---------------- Evaluate ----------------


class Evaluate(Step):
    kind = "evaluate"
    label = "Evaluate"
    summary = "Measure how well a model does on a dataset, and keep the results as a report."
    slots = [
        Slot("model", "Model", ["weights", "adapter"], "The model to test."),
        Slot("data", "Test data", ["dataset"], "Examples it should handle. Use data it didn't train on for an honest score."),
        Slot("grader", "Grader", ["grader"], "Your own scoring code. Only used when scoring answers.", optional=True),
    ]
    makes = ["report"]

    def settings(self, inputs):
        data = inputs.get("data")
        chat = bool(data and data.attrs.get("format") == "chat")
        grader = "grader" in inputs
        return [
            Setting("measure", "What to measure", "choice", "answers" if chat else "loss",
                    "Loss shows how surprised the model is by the data: lower is better and it works on any text. "
                    "Scoring answers asks every question and checks each reply.",
                    [Choice("loss", "Loss", "How well it predicts the text. Fast, and needs no right answers."),
                     Choice("answers", "Score answers", "Ask each question and check the reply against the reference.")]),
            Setting("scorer", "How to check answers", "choice", "grader" if grader else "contains",
                    "Only used when scoring answers.",
                    [Choice("contains", "Contains the answer", "The reply includes the reference answer somewhere."),
                     Choice("exact", "Exact match", "The reply is the reference answer, ignoring case and punctuation."),
                     Choice("number", "Same final number", "For maths: the last number in the reply matches."),
                     Choice("math", "Same maths answer", "Compares the boxed answer as mathematics, so 1/2, 0.5 and "
                            "\\frac{1}{2} all match. Reference solutions with a boxed answer work too."),
                     Choice("grader", "My grader", "Use the grader block connected above.")]),
            Setting("max_examples", "Examples to use", "int", 200,
                    "Larger samples give steadier scores but take longer. 0 uses them all.", min=0, max=1_000_000),
            Setting("max_new_tokens", "Reply length", "int", 128, "Most tokens per reply when scoring answers.",
                    min=1, max=4096, advanced=True),
            Setting("temperature", "Temperature", "float", 0.0,
                    "0 always picks the most likely word, so scores are repeatable.", min=0, max=2, advanced=True),
            Setting("output_name", "Name for the report", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        model, data = inputs["model"], inputs["data"]
        issues = []
        fmt = data.attrs.get("format")
        if settings["measure"] == "answers":
            if fmt != "chat":
                issues.append(Issue("error", "Scoring answers needs questions with reference answers (conversations "
                                    "or prompt and answer pairs). Measure loss instead, or use other data.", "data"))
            if settings["scorer"] == "grader" and "grader" not in inputs:
                issues.append(Issue("error", "Connect a grader, or choose a built-in way to check answers.", "grader"))
        elif "grader" in inputs:
            issues.append(Issue("note", "The grader is only used when scoring answers.", "grader"))
        if fmt == "pref":
            issues.append(Issue("error", "Preference pairs can't be evaluated this way yet.", "data"))
        n = data.attrs.get("rows") or 0
        limit = int(settings["max_examples"]) or n
        used = min(n, limit) if n else limit
        what = "loss" if settings["measure"] == "loss" else "answers"
        return f"Measure {model.name}'s {what} on {used:,} examples from {data.name}.", issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        import torch

        s = ctx.settings
        mblock, dblock = ctx.inputs["model"], ctx.inputs["data"]
        device = text.pick_device(ctx.device)
        ctx.stage("Loading the model")
        model, tok = text.load_model(mblock, ctx.get_block, device, trainable=False)
        model.eval()
        rows = load_rows(Path(dblock.path))
        limit = int(s["max_examples"])
        if limit and len(rows) > limit:
            import random

            rows = random.Random(0).sample(rows, limit)
        context = int(getattr(model.config, "max_position_embeddings", 1024) or 1024)
        context = min(context, 2048)
        examples: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        if s["measure"] == "loss":
            ctx.stage("Measuring loss")
            total, count = 0.0, 0
            with torch.no_grad():
                for i, row in enumerate(rows):
                    if "messages" in row:
                        ids, labels = text.render_chat(tok, row["messages"])
                    else:
                        ids = tok.encode(text.row_text(row), add_special_tokens=False)
                        if tok.bos_token_id is not None:
                            ids = [tok.bos_token_id] + ids
                        labels = list(ids)
                    ids, labels = ids[:context], labels[:context]
                    n = sum(1 for l in labels[1:] if l != text.IGNORE)
                    if n == 0:
                        continue
                    t_ids = torch.tensor([ids], device=device)
                    t_lab = torch.tensor([labels], device=device)
                    loss = model(input_ids=t_ids, labels=t_lab).loss.item()
                    total += loss * n
                    count += n
                    if i < 50:
                        examples.append({"text": tok.decode(ids)[:500], "loss": loss})
                    if i % 10 == 0:
                        ctx.emit("progress", {"done": i + 1, "total": len(rows), "unit": "examples"})
                    if ctx.should_stop():
                        from .base import StopRequested

                        raise StopRequested()
            if not count:
                raise ValueError("None of these examples had any text to measure.")
            metrics = {"loss": total / count, "perplexity": math.exp(min(50, total / count)), "tokens": count,
                       "examples": len(rows)}
            summary = f"loss {metrics['loss']:.3f}"
        else:
            ctx.stage("Asking questions")
            scorer = load_grader(ctx.inputs["grader"]) if s["scorer"] == "grader" else BUILTIN_SCORERS[s["scorer"]]
            scores = []
            for i, row in enumerate(rows):
                ex = example_of(row)
                if ex is None:
                    continue
                msgs, answer = ex
                prompt = text.plain_prompt(tok, msgs)
                out = text.generate(model, tok, [prompt], device, int(s["max_new_tokens"]), float(s["temperature"]), seed=i)[0]
                question = msgs[-1]["content"]
                try:
                    score = float(scorer(question, out, answer))
                    err = None
                except Exception as e:  # a grader bug shouldn't lose the whole evaluation
                    score, err = 0.0, f"{type(e).__name__}: {e}"
                scores.append(score)
                examples.append({"prompt": question, "output": out, "answer": answer, "score": score, **({"error": err} if err else {})})
                ctx.emit("metric", {"step": len(scores), "score": sum(scores) / len(scores)})
                if i < 3:
                    ctx.emit("sample", {"step": i, "samples": [{"prompt": question, "output": out}]})
                if ctx.should_stop():
                    from .base import StopRequested

                    raise StopRequested()
            if not scores:
                raise ValueError("None of these rows had a question followed by a reference answer.")
            mean = sum(scores) / len(scores)
            # A 95% interval for the mean, so small differences between models aren't over-read.
            sd = math.sqrt(sum((x - mean) ** 2 for x in scores) / max(1, len(scores) - 1))
            metrics = {"score": mean, "interval": 1.96 * sd / math.sqrt(len(scores)), "examples": len(scores),
                       "scorer": s["scorer"]}
            errors = sum(1 for e in examples if e.get("error"))
            if errors:
                metrics["grader_errors"] = errors
                ctx.log(f"Your grader raised an error on {errors} example(s); they scored 0.")
            summary = f"score {mean:.1%} ± {metrics['interval']:.1%}"
        out = ctx.new_block(
            "report", s.get("output_name") or f"{mblock.name} on {dblock.name}", mblock.family or "text",
            {"kind": "eval", "measure": s["measure"], "model_id": mblock.id, "model_name": mblock.name,
             "data_id": dblock.id, "data_name": dblock.name, "metrics": metrics, "summary": summary},
        )
        (Path(out.path) / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (Path(out.path) / "examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))
        ctx.log(f"{mblock.name}: {summary}.")


# ---------------- Merge ----------------


class Merge(Step):
    kind = "merge"
    label = "Merge"
    summary = "Fold an adapter into its base model, making one standalone model."
    slots = [Slot("adapter", "Adapter", ["adapter"], "The adapter to fold in. Its base model is found automatically.")]
    makes = ["weights"]

    def settings(self, inputs):
        return [Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True)]

    def check(self, inputs, settings, backend):
        a = inputs["adapter"]
        issues = []
        if not a.attrs.get("base_id"):
            issues.append(Issue("error", "This adapter doesn't know its base model, so it can't be merged.", "adapter"))
        return (f"Fold {a.name} into {a.attrs.get('base_name', 'its base model')}, making a model that runs "
                "without the adapter files."), issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        a = ctx.inputs["adapter"]
        ctx.stage("Loading")
        model, tok = text.load_model(a, ctx.get_block, text.pick_device("cpu"), trainable=False)
        ctx.stage("Merging")
        merged = model.merge_and_unload()
        out = ctx.new_block("weights", ctx.settings.get("output_name") or f"{a.attrs.get('base_name', 'Model')} + {a.name}",
                            "text", {})
        merged.save_pretrained(out.path, safe_serialization=True)
        tok.save_pretrained(out.path)
        ctx.update_block(out.id, {**text.model_attrs(merged, tok), "merged_from": a.id})
        ctx.log(f"Saved {out.name}.")


# ---------------- Host ----------------


class Host(Step):
    kind = "host"
    label = "Host"
    summary = "Serve a model behind an API that works with OpenAI's clients, and log every request."
    slots = [Slot("model", "Model", ["weights", "adapter"], "The model to serve.")]
    makes = ["endpoint"]
    families = ("text", "multimodal")

    def settings(self, inputs):
        return [
            Setting("max_new_tokens", "Longest reply", "int", 256, "Requests can ask for less.", min=1, max=8192),
            Setting("temperature", "Default temperature", "float", 0.7, "Used when a request doesn't set one.", min=0, max=2),
            Setting("system", "System prompt", "text", "",
                    "Added to the start of every conversation that doesn't bring its own. Leave empty for none.", advanced=True),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        m = inputs["model"]
        issues = []
        if backend.id != "local":
            issues.append(Issue("error", "Hosting runs on this computer for now. Choose This computer.", None))
        return f"Serve {m.name} on this computer, with every request logged.", issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        m = ctx.inputs["model"]
        s = ctx.settings
        ctx.stage("Checking the model loads")
        if m.family == "multimodal":
            from ..families import multimodal

            multimodal.load_model(m, ctx.get_block, text.pick_device("cpu"))
        else:
            text.load_model(m, ctx.get_block, text.pick_device("cpu"), trainable=False)
        out = ctx.new_block("endpoint", s.get("output_name") or f"{m.name} API", m.family or "text",
                            {"model_id": m.id, "model_name": m.name, "max_new_tokens": int(s["max_new_tokens"]),
                             "temperature": float(s["temperature"]), "system": s.get("system") or ""})
        (Path(out.path) / "endpoint.json").write_text(json.dumps({"model_id": m.id}))
        ctx.log("Ready. The endpoint starts as soon as this finishes.")
