"""Real Local Evaluation Engine: Perplexity + Custom Prompt Rubrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from lathe.config import get_artifacts_dir
from lathe.engines.mlx_pretrain import generate_text_lathe, load_lathe_checkpoint
from lathe.registry import LatheRegistry
from lathe.schemas import ArtifactCategory, ArtifactRecord


def run_evaluation(
    *,
    registry: LatheRegistry,
    weights_artifact: ArtifactRecord,
    prompts: list[dict[str, Any]],
    corpus_artifact: ArtifactRecord | None = None,
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Evaluate a checkpoint on held-out perplexity (if corpus given) + custom prompt rubrics."""
    ckpt_dir = Path(weights_artifact.uri)
    results: list[dict[str, Any]] = []
    perplexity: float | None = None

    if ckpt_dir.exists() and (ckpt_dir / "config.json").exists() and (ckpt_dir / "model.safetensors").exists():
        model, cfg, tokenizer = load_lathe_checkpoint(ckpt_dir)

        if corpus_artifact is not None:
            val_path = Path(corpus_artifact.uri) / "val.txt"
            if val_path.exists():
                val_ids = tokenizer.encode(val_path.read_text(encoding="utf-8")).ids
                if len(val_ids) >= 8:
                    seq = min(cfg.max_seq_len, len(val_ids) - 1)
                    x = mx.array([val_ids[:seq]], dtype=mx.int32)
                    y = mx.array([val_ids[1 : seq + 1]], dtype=mx.int32)
                    loss = nn.losses.cross_entropy(model(x), y, reduction="mean")
                    mx.eval(loss)
                    perplexity = round(math.exp(min(float(loss.item()), 20.0)), 3)

        for item in prompts:
            prompt = str(item.get("prompt", ""))
            expect_contains = item.get("expect_contains")
            expect_json = bool(item.get("expect_json", False))
            out_text, ttft_ms, n_toks = generate_text_lathe(
                model, tokenizer, prompt, max_new_tokens=40, temperature=0.2
            )
            passed = True
            notes = []
            if expect_contains and expect_contains.lower() not in out_text.lower():
                passed = False
                notes.append(f"Missing expected substring '{expect_contains}'")
            if expect_json:
                try:
                    json.loads(out_text.strip())
                except Exception:
                    passed = False
                    notes.append("Output is not valid JSON")
            results.append(
                {
                    "prompt": prompt,
                    "output": out_text,
                    "ttft_ms": ttft_ms,
                    "tokens": n_toks,
                    "passed": passed,
                    "notes": "; ".join(notes) if notes else "Passed",
                }
            )
    else:
        import mlx_lm

        adapter_path = weights_artifact.uri if weights_artifact.subtype == "lora_adapter" else None
        base_ref = weights_artifact.metadata.get("base_model", weights_artifact.uri)
        model, tokenizer = mlx_lm.load(base_ref, adapter_path=adapter_path)

        for item in prompts:
            prompt = str(item.get("prompt", ""))
            expect_contains = item.get("expect_contains")
            expect_json = bool(item.get("expect_json", False))
            out_text = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=96, verbose=False)
            passed = True
            notes = []
            if expect_contains and expect_contains.lower() not in out_text.lower():
                passed = False
                notes.append(f"Missing expected substring '{expect_contains}'")
            if expect_json:
                try:
                    json.loads(out_text.strip())
                except Exception:
                    passed = False
                    notes.append("Output is not valid JSON")
            results.append(
                {
                    "prompt": prompt,
                    "output": out_text,
                    "passed": passed,
                    "notes": "; ".join(notes) if notes else "Passed",
                }
            )

    pass_rate = round(
        (sum(1 for r in results if r["passed"]) / max(len(results), 1)) * 100.0, 1
    )
    eval_dir = get_artifacts_dir(workspace) / f"eval_{weights_artifact.id}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "weights_artifact_id": weights_artifact.id,
        "weights_name": weights_artifact.name,
        "perplexity": perplexity,
        "pass_rate_pct": pass_rate,
        "num_prompts": len(results),
        "results": results,
    }
    report_path = eval_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    parents = [weights_artifact.id] + ([corpus_artifact.id] if corpus_artifact else [])
    return registry.register_artifact(
        name=f"eval-{weights_artifact.name}",
        category=ArtifactCategory.ANALYSIS,
        subtype="eval_report",
        format="JSON Eval Report",
        uri=str(report_path),
        size_bytes=report_path.stat().st_size,
        parent_ids=parents,
        metadata=report,
    )
