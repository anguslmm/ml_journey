"""Pilot: sample traces for a small set of problems, then report on their length and how they split into steps.

    uv run python pilot.py generate --model Qwen/Qwen3-4B --out runs/qwen3-4b
    uv run python pilot.py report runs/qwen3-4b
"""

import argparse
import json
import statistics
from pathlib import Path

from backtrack import data, generate, grade, segment


def cmd_generate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = data.pilot_set(a.math, a.aime, a.seed)
    (out / "config.json").write_text(json.dumps({k: v for k, v in vars(a).items() if k != "fn"}, indent=2))
    done = set()
    traces = out / "traces.jsonl"
    if traces.exists():  # resume: skip problems already sampled
        done = {json.loads(l)["id"] for l in traces.read_text().splitlines() if l.strip()}
    todo = [p for p in problems if p["id"] not in done]
    print(f"{len(todo)} problems to sample ({len(done)} already done)")
    with open(traces, "a") as f:
        for i, (p, text, n, finished, secs) in enumerate(generate.generate(a.model, todo, a.max_tokens, a.engine, a.seed)):
            row = {**p, "response": text, "tokens": n, "finished": finished, "seconds": round(secs, 1),
                   "correct": grade.is_correct(text, p["answer"])}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(todo)}] {p['id']}: {n} tokens, {'finished' if finished else 'CUT OFF'}, "
                  f"{'right' if row['correct'] else 'wrong'}, {secs:.0f}s ({n / max(secs, 1e-9):.0f} tokens/s)")


def q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(f * len(xs)))] if xs else 0


def cmd_report(a):
    from transformers import AutoTokenizer

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    rows = [json.loads(l) for l in (run / "traces.jsonl").read_text().splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    ways = segment.methods(count)

    L = [f"# Pilot report: {cfg['model']}", "",
         f"{len(rows)} problems, up to {cfg['max_tokens']:,} tokens each, sampled at temperature "
         f"{generate.SAMPLING['temperature']}.", ""]
    right = sum(r["correct"] for r in rows)
    cut = sum(not r["finished"] for r in rows)
    L += ["## Accuracy and length", "",
          f"- Right: **{right} of {len(rows)}**. With this few problems the true rate could easily be 20 points either way; "
          "the pilot is for looking at traces, not measuring accuracy.",
          f"- Cut off before finishing: **{cut} of {len(rows)}**. A cut-off trace counts as wrong. If this is high, "
          "the token budget is too small for this model.", ""]
    L += ["| Source | Problems | Right | Median tokens | Longest |", "|---|---|---|---|---|"]
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        L.append(f"| {src} | {len(rs)} | {sum(r['correct'] for r in rs)} | {statistics.median(r['tokens'] for r in rs):,.0f} "
                 f"| {max(r['tokens'] for r in rs):,} |")
    speed = [r["tokens"] / r["seconds"] for r in rows if r["seconds"]]
    if speed:
        L += ["", f"Speed: about {statistics.median(speed):.0f} tokens a second per trace on this machine."]

    L += ["", "## How traces split into steps", "",
          "Each row is one way to cut the reasoning (before `</think>`) into steps. For finding \"the step that went "
          "wrong\" we want tens of steps per trace, each long enough to be a real idea (roughly 50 to 300 tokens).", "",
          "| Method | Steps per trace (median) | (90th percentile) | Tokens per step (median) | (10th–90th) | Steps under 20 tokens |",
          "|---|---|---|---|---|---|"]
    split = {}
    for name, fn in ways.items():
        per_trace, lens = [], []
        for r in rows:
            think, _ = grade.split_thinking(r["response"])
            steps = fn(think)
            split.setdefault(name, {})[r["id"]] = steps
            per_trace.append(len(steps))
            lens += [count(s) for s in steps]
        tiny = sum(x < 20 for x in lens) / max(1, len(lens))
        L.append(f"| {name} | {statistics.median(per_trace):.0f} | {q(per_trace, 0.9)} | {statistics.median(lens):.0f} "
                 f"| {q(lens, 0.1)}–{q(lens, 0.9)} | {tiny:.0%} |")
    L += ["", "- **paragraphs**: every blank line starts a step.",
          "- **merged_N**: paragraphs joined until each step has at least N tokens.",
          "- **at_turns**: a new step only where the model reconsiders (\"Wait\", \"Alternatively\", \"Let me check\").", ""]

    show = a.show_method
    L += [f"## Two traces cut with {show}", "",
          "Read these to judge whether the steps look like sensible units to check and retry.", ""]
    picks = [r for r in rows if r["correct"]][:1] + [r for r in rows if not r["correct"]][:1]
    for r in picks:
        L += [f"### {r['id']} ({'right' if r['correct'] else 'wrong'}, {r['tokens']:,} tokens; answer should be `{r['answer']}`)", "",
              f"> {r['problem'][:500]}", ""]
        steps = split[show][r["id"]]
        for i, s in enumerate(steps[: a.max_steps]):
            body = s if len(s) < 600 else s[:450] + " … " + s[-120:]
            L += [f"**Step {i + 1}** ({count(s)} tokens)", "", "```", body, "```", ""]
        if len(steps) > a.max_steps:
            L.append(f"*…and {len(steps) - a.max_steps} more steps.*")
        _, answer = grade.split_thinking(r["response"])
        L += ["", "**Final answer part:**", "", "```", (answer or "(never finished thinking)")[-600:], "```", ""]
    (run / "report.md").write_text("\n".join(L))
    print(f"Wrote {run / 'report.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", default="Qwen/Qwen3-4B")
    g.add_argument("--out", required=True)
    g.add_argument("--math", type=int, default=15, help="MATH Level 5 problems")
    g.add_argument("--aime", type=int, default=5, help="AIME 2025 problems")
    g.add_argument("--max-tokens", type=int, default=16384)
    g.add_argument("--engine", default="auto", choices=["auto", "vllm", "mlx", "hf"])
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(fn=cmd_generate)
    r = sub.add_parser("report")
    r.add_argument("run")
    r.add_argument("--show-method", default="merged_128")
    r.add_argument("--max-steps", type=int, default=40)
    r.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
