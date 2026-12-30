"""Unit tests for Typed Artifact Registry, DAG Planner, Estimator, Diagnostics, and YAML roundtrip."""

from pathlib import Path

from lathe.advisor import diagnose_metrics
from lathe.datasets import (
    ingest_raw_corpus,
    ingest_sft_chat,
    seed_starter_artifacts,
    train_bpe_tokenizer,
)
from lathe.hardware import estimate_training_footprint
from lathe.planner import build_lineage_graph, compatible_operations_for
from lathe.registry import LatheRegistry
from lathe.schemas import JobSpec, MetricPoint


def test_registry_and_lineage_dag(tmp_path: Path) -> None:
    reg = LatheRegistry(tmp_path / "test.sqlite3")
    corpus = ingest_raw_corpus(
        registry=reg,
        name="tiny-corpus",
        text="hello world transformer attention\n" * 40,
        workspace=tmp_path,
    )
    tok = train_bpe_tokenizer(
        registry=reg,
        corpus_artifact=corpus,
        name="tiny-bpe",
        vocab_size=128,
        workspace=tmp_path,
    )
    assert tok.parent_ids == [corpus.id]
    assert tok.metadata["vocab_size"] > 0

    compat = compatible_operations_for(corpus)
    valid_ids = {op["op_id"] for op in compat["valid"]}
    assert "train_tokenizer" in valid_ids
    assert "pretrain" in valid_ids
    assert "finetune_lora" not in valid_ids  # raw_corpus cannot go directly into SFT LoRA

    graph = build_lineage_graph(reg.list_artifacts())
    assert len(graph["nodes"]) == 2
    assert len(graph["edges"]) == 1
    assert graph["edges"][0]["source"] == corpus.id
    assert graph["edges"][0]["target"] == tok.id


def test_sft_ingestion_and_dedup(tmp_path: Path) -> None:
    reg = LatheRegistry(tmp_path / "test.sqlite3")
    art = ingest_sft_chat(
        registry=reg,
        name="dedup-test",
        records=[
            {"prompt": "hi", "completion": "hello"},
            {"prompt": "hi", "completion": "hello"},
            {"prompt": "bye", "completion": "goodbye"},
        ],
        workspace=tmp_path,
    )
    assert art.metadata["num_rows"] == 2
    assert art.metadata["duplicates_removed"] == 1
    assert (Path(art.uri) / "train.jsonl").exists()
    assert (Path(art.uri) / "dataset.parquet").exists()


def test_estimator_and_overfit_diagnostics() -> None:
    est_fit = estimate_training_footprint(
        operation="finetune_lora", param_count_millions=3000, method="qlora", backend_id="local_mlx"
    )
    assert est_fit["fits"] is True

    est_big = estimate_training_footprint(
        operation="finetune_lora", param_count_millions=70000, method="full", backend_id="local_mlx"
    )
    assert est_big["fits"] is False

    metrics = [
        MetricPoint(run_id="r1", step=100, train_loss=1.5, eval_loss=1.6),
        MetricPoint(run_id="r1", step=200, train_loss=1.0, eval_loss=1.1),
        MetricPoint(run_id="r1", step=300, train_loss=0.5, eval_loss=1.45),
    ]
    alerts = diagnose_metrics(metrics)
    assert any(a["code"] == "overfitting" and a["recommended_step"] == 200 for a in alerts)


def test_job_spec_yaml_roundtrip(tmp_path: Path) -> None:
    spec = JobSpec(
        operation="pretrain",
        name="smoke-pt",
        inputs={"architecture": "a1", "dataset": "d1", "tokenizer": "t1"},
        hyperparams={"steps": 20, "learning_rate": 5e-4},
    )
    raw = spec.to_yaml()
    loaded = JobSpec.from_yaml(raw)
    assert loaded == spec

    reg = LatheRegistry(tmp_path / "seed.sqlite3")
    seed_starter_artifacts(reg, workspace=tmp_path)
    assert len(reg.list_artifacts()) >= 5
