"""Real end-to-end MLX pretraining, Safetensors save/load, Logit Lens, Eval, Serve, and Export test."""

from pathlib import Path

from lathe.datasets import seed_starter_artifacts
from lathe.engines.evaluate import run_evaluation
from lathe.engines.export import export_weights_artifact
from lathe.engines.interp import run_logit_lens_and_attention
from lathe.engines.serve import LocalModelServer
from lathe.registry import LatheRegistry
from lathe.runner import JobRunner
from lathe.schemas import JobSpec


def test_real_mlx_pretrain_interp_eval_serve_export(tmp_path: Path) -> None:
    reg = LatheRegistry(tmp_path / "lathe.sqlite3")
    seed_starter_artifacts(reg, workspace=tmp_path)

    arts = reg.list_artifacts()
    arch = next(a for a in arts if a.category.value == "Architecture")
    corpus = next(a for a in arts if a.subtype == "raw_corpus")
    tok = next(a for a in arts if a.category.value == "Tokenizer")

    runner = JobRunner(reg, workspace=tmp_path)
    spec = JobSpec(
        operation="pretrain",
        name="real-mlx-smoke",
        inputs={"architecture": arch.id, "dataset": corpus.id, "tokenizer": tok.id},
        hyperparams={
            "steps": 12,
            "batch_size": 4,
            "seq_len": 32,
            "learning_rate": 1e-3,
            "eval_every": 6,
            "arch_override": {"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "d_ff": 128, "max_seq_len": 64},
        },
    )
    run = runner.execute_sync(spec)
    assert run.status == "completed", f"Run failed: {run.error}"
    assert run.output_artifact_id is not None

    metrics = reg.get_metrics(run.id)
    assert len(metrics) == 12
    # Verify real loss actually went down!
    assert metrics[-1].train_loss is not None and metrics[0].train_loss is not None
    assert metrics[-1].train_loss < metrics[0].train_loss

    weights_art = reg.get_artifact(run.output_artifact_id)
    assert weights_art is not None
    assert (Path(weights_art.uri) / "model.safetensors").exists()

    # Real Logit Lens + Attention extraction on the just-trained checkpoint
    probe = run_logit_lens_and_attention(weights_art, "Machine learning models", top_k=3)
    assert probe["n_layers"] == 2
    assert len(probe["logit_lens"]) >= 3
    assert len(probe["attention_maps"]) == 2

    # Real Eval (perplexity + prompt)
    eval_art = run_evaluation(
        registry=reg,
        weights_artifact=weights_art,
        prompts=[{"prompt": "Machine learning", "expect_contains": ""}],
        corpus_artifact=corpus,
        workspace=tmp_path,
    )
    assert eval_art.metadata["perplexity"] is not None

    # Real Local Serving + Trace Capture
    server = LocalModelServer()
    gen = server.generate(registry=reg, artifact=weights_art, prompt="Machine learning", max_tokens=10)
    assert gen["tokens_generated"] == 10
    assert len(reg.list_traces()) == 1

    # Real Portable Export
    exp = export_weights_artifact(registry=reg, artifact=weights_art, target_format="safetensors", workspace=tmp_path)
    assert (Path(exp["export_path"]) / "model.safetensors").exists()
