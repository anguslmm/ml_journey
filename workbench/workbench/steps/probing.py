"""Steps that read a model's internal state during reasoning, train detectors on it, and act on them."""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from ..families import reasoning as R
from ..families.text_data import load_rows
from .base import Choice, Estimate, Issue, RunContext, Setting, Slot, Step, StopRequested
from .reasoning import engine_issue, problems_from, sample_kwargs, sampling_settings, summarize_traces, write_rows

FEATURES = [Choice("hidden", "Activations at the step's end", "The model's internal state at the last token of the step."),
            Choice("transition", "Change since the last step", "The state at this step and how it moved since the previous "
                   "one, so sudden shifts stand out."),
            Choice("hidden+logits", "Activations and confidence", "Activations plus the confidence features."),
            Choice("logits", "Confidence only (baseline)", "How unsure the model was while writing the step: entropy and "
                   "token probabilities. No activations."),
            Choice("length", "Position only (baseline)", "Just how far into the trace the step is.")]
TARGETS = [Choice("first_bad", "The step where a trace went wrong", "Trained on derailed traces: the step where restarts "
                  "stopped succeeding is risky, the steps before it are fine. Steps of right traces count as fine."),
           Choice("value", "Chance that carrying on fails", "Trained on every measured step: predicts how often restarting "
                  "from there would fail."),
           Choice("trace_fails", "Whether the whole trace ends wrong", "The usual probe in earlier work: every step gets "
                  "the trace's final result. Mixes up problems the model can't do with recoverable slips.")]


def load_acts(block) -> tuple[np.ndarray, list[dict]]:
    from safetensors.numpy import load_file

    acts = load_file(str(Path(block.path) / "activations.safetensors"))["acts"]
    meta = [json.loads(l) for l in open(Path(block.path) / "steps.jsonl") if l.strip()]
    return acts, meta


# ---------------- Record activations ----------------


class RecordActivations(Step):
    kind = "record_activations"
    label = "Record activations"
    summary = "Read the model's internal state at the end of every step, and how confident it was while writing each step."
    slots = [Slot("model", "Model", ["weights", "adapter"], "The model whose insides to read: the one that wrote the traces."),
             Slot("traces", "Traces in steps", ["dataset"], "Traces cut into steps, labelled or not.")]
    makes = ["activations"]

    def settings(self, inputs):
        return [
            Setting("layers", "Layers", "text", "25,50,75,95", "Which layers to read, as percentages of depth (\"50\" is "
                    "halfway), or exact layers like \"L12\". Separate with commas.", ),
            Setting("max_traces", "Traces to read", "int", 0, "0 means all.", min=0, max=10_000_000),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        t, m = inputs["traces"], inputs["model"]
        issues = []
        if t.attrs.get("format") not in ("steps", "labeled"):
            issues.append(Issue("error", f"{t.name} hasn't been cut into steps. Run Split into steps first.", "traces"))
        elif t.attrs.get("model_id") and t.attrs["model_id"] != m.id and t.attrs.get("model_name") != m.name:
            issues.append(Issue("warning", f"These traces were written by {t.attrs.get('model_name')}. Reading {m.name}'s "
                                "insides on another model's writing is a different experiment.", "model"))
        n = int(t.attrs.get("rows") or 0)
        if settings["max_traces"]:
            n = min(n, int(settings["max_traces"]))
        L = len([x for x in str(settings["layers"]).split(",") if x.strip()])
        steps = n * float(t.attrs.get("steps_median") or 30)
        width = int(m.attrs.get("width") or 2048)
        size_gb = steps * L * width * 2 / 1e9
        est = Estimate(memory_gb=round(size_gb + (m.attrs.get("params") or 0) * 2 / 1e9, 1))
        mean_tokens = float(t.attrs.get("mean_tokens") or 2000)
        rate = 4000 if (backend.device or "").startswith("cuda") else 300
        est.seconds = n * mean_tokens / rate
        est.assumptions.append(f"Saves about {size_gb:.1f} GB of activations: {steps:,.0f} steps × {L} layers × width {width}.")
        return f"Read {L} layer(s) at the end of every step of {n:,} traces, one pass per trace.", issues, est

    def run(self, ctx: RunContext) -> None:
        import torch
        from safetensors.numpy import save_file

        from ..families import probe, text

        s, t, m = ctx.settings, ctx.inputs["traces"], ctx.inputs["model"]
        rows = load_rows(Path(t.path))
        if s["max_traces"]:
            rows = rows[: int(s["max_traces"])]
        ctx.stage("Loading the model")
        device = torch.device(ctx.device)
        model, tok = text.load_model(m, ctx.get_block, device, trainable=False)
        model.eval()
        from ..inspect import parts

        n_layers = len(parts(model)["layers"])
        layers = probe.layer_ids(str(s["layers"]), n_layers)
        ctx.log(f"Reading layers {layers} of {n_layers}.")
        ctx.stage("Reading")
        acts, meta = probe.record(model, tok, device, rows, layers,
                                  on_progress=lambda a, b: ctx.emit("progress", {"done": a, "total": b, "unit": "traces"}),
                                  should_stop=ctx.should_stop)
        out = ctx.new_block("activations", s.get("output_name") or f"Activations of {m.name} ({len(layers)} layers)", "text", {})
        save_file({"acts": acts.numpy()}, str(Path(out.path) / "activations.safetensors"))
        with open(Path(out.path) / "steps.jsonl", "w") as f:
            for row in meta:
                f.write(json.dumps(row) + "\n")
        ctx.update_block(out.id, {"layers": layers, "n_layers": n_layers, "d_model": int(acts.shape[-1]), "steps": len(meta),
                                  "traces": len({x["row"] for x in meta}), "labelled": any(x["labelled"] for x in meta),
                                  "model_id": m.id, "model_name": m.name, "traces_id": t.id,
                                  "split": t.attrs.get("split"), "label_settings": t.attrs.get("label_settings")})
        ctx.log(f"Recorded {len(meta):,} steps.")


# ---------------- Train detector ----------------


class TrainDetector(Step):
    kind = "train_detector"
    label = "Train detector"
    summary = ("Train a small detector that reads a step's activations and says how risky the step is, and compare it "
               "with detectors that only see confidence or position.")
    slots = [Slot("activations", "Activations", ["activations"], "From Record activations, on labelled traces.")]
    makes = ["detector"]

    def settings(self, inputs):
        a = inputs.get("activations")
        layer_choices = [Choice("all", "All recorded layers", "Joined together.")]
        if a:
            layer_choices += [Choice(str(i), f"Layer {li}", f"{round((li + 1) / a.attrs['n_layers'] * 100)}% of the way "
                                     "through the model.") for i, li in enumerate(a.attrs.get("layers", []))]
        default_layer = str(len(a.attrs.get("layers", [])) // 2) if a and a.attrs.get("layers") else "all"
        return [
            Setting("target", "What it learns to spot", "choice", "first_bad", "", TARGETS),
            Setting("features", "What it reads", "choice", "hidden", "", FEATURES[:3]),
            Setting("layer", "Which layer", "choice", default_layer, "", layer_choices),
            Setting("model_kind", "Detector type", "choice", "linear", "",
                    [Choice("linear", "Linear probe", "A weighted sum of the features. Simple and hard to overfit."),
                     Choice("mlp", "Small network", "One hidden layer of 256. Can find curved boundaries; can also overfit.")]),
            Setting("heldout", "Problems held back for testing", "float", 0.3, "Whole problems are held back, so the "
                    "detector is judged on problems it never saw.", min=0.05, max=0.9),
            Setting("weight_decay", "Regularization", "float", 0.01, "Pulls weights towards zero to avoid overfitting.",
                    min=0, max=10, advanced=True),
            Setting("epochs", "Passes over the data", "int", 100, "", min=1, max=10000, advanced=True),
            Setting("seed", "Seed", "int", 0, "Also decides which problems are held back.", min=0, max=2**31 - 1, advanced=True),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        a = inputs["activations"]
        issues = []
        if settings["target"] != "trace_fails" and not a.attrs.get("labelled"):
            issues.append(Issue("error", f"{a.name} was recorded on traces that weren't labelled. Run Label steps, record "
                                "again, or choose \"Whether the whole trace ends wrong\".", "target"))
        what = {x.value: x.label.lower() for x in TARGETS}[settings["target"]]
        return (f"Train a {settings['model_kind']} detector to spot {what}, plus confidence-only and position-only "
                f"baselines on the same split.", issues, Estimate(seconds=60))

    def run(self, ctx: RunContext) -> None:
        from ..families import probe

        s, a = ctx.settings, ctx.inputs["activations"]
        acts, meta = load_acts(a)
        lab = a.attrs.get("label_settings") or {}
        viable, doomed = float(lab.get("viable", 0.4)), float(lab.get("doomed", 0.1))
        use, y = probe.targets(s["target"], meta, viable, doomed)
        if use.sum() < 10:
            raise ValueError("Fewer than 10 steps have a target for this choice. Label more traces, or pick another target.")
        test_probs = probe.split_problems([m for m, u in zip(meta, use) if u], float(s["heldout"]), int(s["seed"]))
        test = np.array([m["problem_id"] in test_probs for m in meta])
        train = use & ~test
        if y[train].min() == y[train].max():
            raise ValueError("The training steps are all the same kind, so there's nothing to learn. Label more traces.")
        layer = None if s["layer"] == "all" else int(s["layer"])
        models, results, all_scores = {}, {}, {}
        plan = [("detector", s["features"], s["model_kind"]), ("confidence", "logits", "linear"), ("position", "length", "linear")]
        for name, feats, kind in plan:
            ctx.stage(f"Training the {name} {'detector' if name == 'detector' else 'baseline'}")
            x = probe.featurize(feats, acts, meta, layer)
            det = probe.fit(x[train], y[train], kind, float(s["weight_decay"]), int(s["epochs"]), int(s["seed"]))
            sc = probe.scores(det, x)
            models[name] = det
            all_scores[name] = sc
            results[name] = probe.evaluate(sc, y, meta, use, test)
            ctx.log(f"{name}: AUROC {fmt(results[name]['auroc'])} on held-out problems, "
                    f"{fmt(results[name]['auroc_by_position'])} within position groups.")
        out = ctx.new_block("detector", s.get("output_name") or f"Detector: {s['target'].replace('_', ' ')}, {s['features']}, {s['model_kind']}", "text", {})
        config = {"target": s["target"], "features": s["features"], "layer": layer, "model_kind": s["model_kind"],
                  "layers": a.attrs["layers"], "test_problems": sorted(test_probs, key=str), "seed": int(s["seed"]),
                  "activations_id": a.id, "model_id": a.attrs.get("model_id"), "split": a.attrs.get("split"),
                  "viable": viable, "doomed": doomed}
        probe.save_detector(Path(out.path), models, config)
        np.save(Path(out.path) / "scores.npy", np.stack([all_scores[n] for n, _, _ in plan]))
        ctx.update_block(out.id, {**{k: config[k] for k in ("target", "features", "layer", "model_kind", "layers")},
                                  "results": results, "train_steps": int(train.sum()), "test_problems": len(test_probs),
                                  "activations_id": a.id, "model_id": a.attrs.get("model_id"), "model_name": a.attrs.get("model_name"),
                                  "split": a.attrs.get("split")})


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


# ---------------- Simulate rollback ----------------


class SimulateRollback(Step):
    kind = "simulate_rollback"
    label = "Simulate rollback"
    summary = ("Estimate, from restarts already measured, how accuracy would change if each detector rolled back one "
               "step where it first fired, against rolling back at random or by position.")
    slots = [Slot("detector", "Detector", ["detector"], "From Train detector."),
             Slot("activations", "Activations", ["activations"], "The labelled activations the detector was trained on.")]
    makes = ["report"]

    def settings(self, inputs):
        return [Setting("rates", "How often to fire", "lines", "0.1\n0.25\n0.5",
                        "Fractions of traces where each policy rolls back. Policies are compared at the same rate."),
                Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True)]

    def check(self, inputs, settings, backend):
        d, a = inputs["detector"], inputs["activations"]
        issues = []
        if d.attrs.get("activations_id") != a.id:
            issues.append(Issue("warning", f"{d.name} was trained on different activations. Its held-out problems may "
                                "not be held out here.", "activations"))
        ls = a.attrs.get("label_settings") or {}
        if not ls.get("stride") and ls.get("search") != "every":
            issues.append(Issue("note", "The labels only measured a few steps per trace, so most rollbacks are estimated "
                                "from an earlier measured step. Label with \"Also check every Nth step\" for sharper estimates.",
                                "activations"))
        if ls.get("which") != "all":
            issues.append(Issue("note", "Right traces weren't labelled, so rolling one back is estimated as restarting "
                                "from the problem.", "activations"))
        try:
            [float(x) for x in str(settings["rates"]).split()]
        except ValueError:
            issues.append(Issue("error", "Rates must be numbers between 0 and 1, one per line.", "rates"))
        return "Estimate accuracy after one rollback for each detector and for random and position triggers.", issues, Estimate(seconds=20)

    def run(self, ctx: RunContext) -> None:
        from ..families import probe

        s, d, a = ctx.settings, ctx.inputs["detector"], ctx.inputs["activations"]
        bundle = probe.load_detector(Path(d.path))
        cfg = bundle["config"]
        acts, meta = load_acts(a)
        test_set = set(map(str, cfg["test_problems"]))
        test = np.array([str(m["problem_id"]) in test_set for m in meta])
        feats = {"detector": cfg["features"], "confidence": "logits", "position": "length"}
        step_scores = {name: probe.scores(bundle["models"][name], probe.featurize(feats[name], acts, meta, cfg["layer"]))
                       for name in feats if name in bundle["models"]}
        rates = [float(x) for x in str(s["rates"]).split()]
        res = probe.simulate(meta, step_scores, test, rates, cfg.get("seed", 0))
        out = ctx.new_block("report", s.get("output_name") or f"Rollback simulation: {d.name}", "text",
                            {"kind": "rollback_sim", "detector_id": d.id})
        (Path(out.path) / "simulation.json").write_text(json.dumps(res, indent=2))
        ctx.update_block(out.id, {"simulation": res, "count": res.get("traces", 0)})
        best = max(((n, r) for n, rows in res.get("policies", {}).items() for r in rows), key=lambda x: x[1]["gain"], default=None)
        if best:
            ctx.log(f"Baseline accuracy {res['baseline_accuracy']:.1%} on {res['traces']} held-out traces. Best: {best[0]} at "
                    f"rate {best[1]['rate']}, {best[1]['gain']:+.1%}.")


# ---------------- Solve with rollback ----------------


class SolveWithRollback(Step):
    kind = "solve_rollback"
    label = "Solve with rollback"
    summary = ("Solve problems a step at a time; when the trigger fires at a step's end, erase that step from the model's "
               "memory and generate it again, counting every token written, kept or not.")
    slots = [Slot("model", "Model", ["weights", "adapter"], "The model that solves."),
             Slot("problems", "Problems", ["dataset"], "Questions with reference answers."),
             Slot("detector", "Detector", ["detector"], "Decides when to roll back. Not needed for random or position triggers.",
                  optional=True)]
    makes = ["dataset"]

    def settings(self, inputs):
        d = inputs.get("detector")
        split = (d.attrs.get("split") if d else None) or {}
        return [
            Setting("trigger", "When to roll back", "choice", "detector" if d else "random", "",
                    [Choice("detector", "When the detector says so", "Its risk score is above the threshold."),
                     Choice("random", "At random", "A control: rolls back random steps at the rate below."),
                     Choice("length", "Past a position", "A control: rolls back the first step that ends past a token count.")]),
            Setting("threshold", "Detector threshold", "float", 0.5, "Roll back when the risk score is above this.", min=0, max=1),
            Setting("random_rate", "Random rate", "float", 0.05, "Chance of rolling back each step, for the random trigger.",
                    min=0, max=1),
            Setting("length_tokens", "Position", "int", 2000, "For the position trigger.", min=1, max=1_000_000),
            Setting("retry", "How to retry", "choice", "resample", "",
                    [Choice("resample", "Just sample again", "The plainest retry. The step comes out differently only by chance."),
                     Choice("ban", "Avoid the same opening", "The retried step can't start with the same tokens as the erased one."),
                     Choice("repel", "Push away from the erased step", "For the first tokens of the retry, remove the direction "
                            "of the erased step's internal state from the model's activations."),
                     Choice("ban+repel", "Both", "")]),
            Setting("ban_tokens", "Opening tokens to avoid", "int", 3, "", min=0, max=100, advanced=True),
            Setting("repel_strength", "Push strength", "float", 1.0, "1 removes the direction completely.", min=0, max=5, advanced=True),
            Setting("repel_tokens", "Push for this many tokens", "int", 16, "", min=1, max=10000, advanced=True),
            Setting("max_retries", "Retries per step", "int", 2, "", min=1, max=100),
            Setting("max_rollbacks", "Rollbacks per problem", "int", 6, "", min=1, max=1000),
            Setting("method", "Where steps end", "choice", split.get("method", "merged"), "Must match how the detector's "
                    "training traces were cut.", [Choice("merged", "Paragraphs, joined to a minimum size"),
                                                   Choice("paragraphs", "Every paragraph")]),
            Setting("min_tokens", "Smallest step", "int", int(split.get("min_tokens", 128)), "", min=1, max=100000),
            Setting("max_problems", "Problems to use", "int", 0, "0 means all.", min=0, max=10_000_000),
            Setting("samples", "Attempts per problem", "int", 1, "", min=1, max=64),
            Setting("checker", "How to check answers", "choice", "math", "", [
                Choice("math", "Math"), Choice("number", "Last number"), Choice("exact", "Exact text"), Choice("contains", "Contains")]),
            Setting("thinking", "Think out loud", "bool", True, ""),
            *[x for x in sampling_settings() if x.key not in ("batch_size", "engine")],
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        issues = []
        d = inputs.get("detector")
        if settings["trigger"] == "detector" and d is None:
            issues.append(Issue("error", "Connect a detector, or choose a random or position trigger.", "detector"))
        if d is not None and d.attrs.get("model_id") and d.attrs["model_id"] != inputs["model"].id and d.attrs.get("model_name") != inputs["model"].name:
            issues.append(Issue("warning", f"{d.name} was trained on {d.attrs.get('model_name')}'s activations.", "detector"))
        if d is not None and settings["trigger"] == "detector" and d.attrs.get("features") in ("logits", "length"):
            pass
        split = (d.attrs.get("split") if d else None) or {}
        if d is not None and split and (split.get("method") != settings["method"] or int(split.get("min_tokens", 0)) != int(settings["min_tokens"])):
            issues.append(Issue("warning", "Steps are cut differently from the detector's training traces.", "method"))
        if settings["retry"] in ("repel", "ban+repel") and d is None:
            issues.append(Issue("note", "Without a detector, the push uses a layer two thirds of the way through.", "retry"))
        p = inputs["problems"]
        n = int(p.attrs.get("rows") or 0)
        if settings["max_problems"]:
            n = min(n, int(settings["max_problems"]))
        est = Estimate(tokens=n * int(settings["samples"]) * int(settings["max_tokens"]) // 2)
        rate = 30 if (backend.device or "").startswith("cuda") else 8
        est.seconds = est.tokens / rate
        if backend.price_per_hour:
            est.cost = round(backend.price_per_hour * (est.seconds + 600) / 3600, 2)
        est.assumptions.append("Generates one token at a time with transformers (about 30 a second on a GPU), so this is "
                               "slow; use it on a modest number of problems.")
        return f"Solve {n:,} problems, rolling back steps {settings['trigger'] if settings['trigger'] != 'detector' else 'the detector flags'}.", issues, est

    def run(self, ctx: RunContext) -> None:
        import torch

        from ..families import probe, text

        s, m = ctx.settings, ctx.inputs["model"]
        problems = problems_from(ctx.inputs["problems"])
        if s["max_problems"]:
            random.Random(int(s["seed"])).shuffle(problems)
            problems = problems[: int(s["max_problems"])]
        ctx.stage("Loading the model")
        device = torch.device(ctx.device)
        model, tok = text.load_model(m, ctx.get_block, device, trainable=False)
        model.eval()
        bundle = None
        if "detector" in ctx.inputs:
            bundle = probe.load_detector(Path(ctx.inputs["detector"].path))
            bundle["model"] = bundle["models"]["detector"]
        sampler_like = R.Sampler.__new__(R.Sampler)
        sampler_like.tok = tok
        guide = probe.Guide(model, tok, device, bundle, s["trigger"], float(s["threshold"]), float(s["random_rate"]),
                            int(s["length_tokens"]), s["retry"], int(s["ban_tokens"]), float(s["repel_strength"]),
                            int(s["repel_tokens"]), int(s["max_retries"]), int(s["max_rollbacks"]), int(s["min_tokens"]),
                            s["method"], int(s["seed"]))
        torch.manual_seed(int(s["seed"]))
        rows = []
        ctx.stage("Solving")
        try:
            total = len(problems) * int(s["samples"])
            for p in problems:
                pr = R.Sampler.prompt(sampler_like, p["problem"], bool(s["thinking"]))
                for j in range(int(s["samples"])):
                    if ctx.should_stop():
                        raise StopRequested()
                    res = guide.run(pr, int(s["max_tokens"]), float(s["temperature"]), float(s["top_p"]), int(s["top_k"]))
                    rows.append({**p, "sample": j, "prompt": pr, **res, "correct": R.check(res["response"], p["answer"], s["checker"])})
                    ctx.emit("progress", {"done": len(rows), "total": total, "unit": "attempts"})
                    ctx.emit("metric", {"step": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows),
                                        "mean_tokens": statistics.mean(r["tokens_total"] for r in rows),
                                        "rollbacks": statistics.mean(r["rollbacks"] for r in rows)})
        finally:
            guide.close()
        out = ctx.new_block("dataset", s.get("output_name") or f"{m.name} with rollback ({s['trigger']}, {s['retry']})", "text", {})
        write_rows(Path(out.path), rows)
        attrs = summarize_traces(rows, s, m)
        attrs.update({"mean_tokens_total": statistics.mean(r["tokens_total"] for r in rows),
                      "mean_rollbacks": statistics.mean(r["rollbacks"] for r in rows),
                      "rollback": {k: s[k] for k in ("trigger", "threshold", "random_rate", "length_tokens", "retry",
                                                     "max_retries", "max_rollbacks", "method", "min_tokens")}})
        ctx.update_block(out.id, attrs)
        ctx.log(f"Right on {sum(r['correct'] for r in rows)} of {len(rows)}, with {attrs['mean_rollbacks']:.1f} rollbacks "
                f"and {attrs['mean_tokens_total']:,.0f} tokens per attempt on average (counting erased ones).")


# ---------------- Accuracy vs tokens ----------------


class AccuracyVsTokens(Step):
    kind = "accuracy_vs_tokens"
    label = "Accuracy vs tokens"
    summary = ("Compare ways of solving at equal cost: accuracy against tokens generated, with majority voting over "
               "several attempts, on the problems every input shares.")
    slots = [Slot(k, f"Results {k.upper()}", ["dataset"], "Traces from Solve problems or Solve with rollback.",
                  optional=k != "a") for k in "abcd"]
    makes = ["report"]

    def settings(self, inputs):
        return [Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True)]

    def check(self, inputs, settings, backend):
        issues = []
        for k, b in inputs.items():
            if b.attrs.get("format") not in ("traces", "steps", "labeled"):
                issues.append(Issue("error", f"{b.name} isn't a set of traces.", k))
        return f"Plot accuracy against tokens for {len(inputs)} set(s) of results.", issues, Estimate(seconds=10)

    def run(self, ctx: RunContext) -> None:
        sets = {k: (b, load_rows(Path(b.path))) for k, b in sorted(ctx.inputs.items())}
        shared = None
        for _, rows in sets.values():
            ids = {str(r["problem_id"]) for r in rows}
            shared = ids if shared is None else shared & ids
        shared = shared or set()
        if not shared:
            raise ValueError("These results share no problems, so they can't be compared.")
        series = []
        for k, (b, rows) in sets.items():
            by: dict[str, list[dict]] = {}
            for r in rows:
                if str(r["problem_id"]) in shared:
                    by.setdefault(str(r["problem_id"]), []).append(r)
            kmax = min(len(v) for v in by.values())
            ks = sorted({1, *[2 ** i for i in range(1, 11) if 2 ** i <= kmax], kmax})
            points = []
            for kk in ks:
                correct, toks = [], []
                for v in by.values():
                    v = sorted(v, key=lambda r: r.get("sample", 0))[:kk]
                    toks.append(sum(r.get("tokens_total", r["tokens"]) for r in v))
                    if kk == 1:
                        correct.append(float(v[0]["correct"]))
                    else:
                        voted = R.majority([R.final_answer(r["response"]) for r in v])
                        correct.append(float(voted is not None and R.check(f"</think>\\boxed{{{voted}}}", v[0]["answer"], b.attrs.get("checker", "math"))))
                arr = np.array(correct)
                rng = np.random.default_rng(0)
                boots = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(500)]
                points.append({"attempts": kk, "accuracy": float(arr.mean()), "ci": [float(np.percentile(boots, 2.5)),
                               float(np.percentile(boots, 97.5))], "tokens": float(np.mean(toks))})
            series.append({"slot": k, "name": b.name, "block_id": b.id, "rollback": b.attrs.get("rollback"), "points": points})
        out = ctx.new_block("report", s_name(ctx) or "Accuracy vs tokens", "text", {"kind": "pareto"})
        res = {"problems": len(shared), "series": series}
        (Path(out.path) / "pareto.json").write_text(json.dumps(res, indent=2))
        ctx.update_block(out.id, {"pareto": res, "count": len(series)})


def s_name(ctx):
    return ctx.settings.get("output_name")
