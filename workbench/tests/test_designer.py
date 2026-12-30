"""The architecture designer: its numbers match real models, and what it shows is what gets built."""

from conftest import wait_for
from test_end_to_end import story_file

SMOLLM2_135M = {"family": "text", "layers": 30, "width": 576, "heads": 9, "kv_heads": 3, "ffn": 1536,
                "context": 2048, "vocab": 49152, "tied": True, "rope_theta": 100000}


def test_counts_match_a_real_model(server):
    d = server.post("/api/architecture/describe", json=SMOLLM2_135M).json()
    assert d["ok"]
    assert d["params"] == 134_515_008  # SmolLM2-135M's published parameter count
    assert sum(d["parts"].values()) == d["params"], d["parts"]
    assert d["head_dim"] == 64
    m = d["memory"]
    assert m["train_gb"] > 4 * m["run_gb"] - m["cache_gb"] * 4  # training holds gradients and optimizer state too

    untied = server.post("/api/architecture/describe", json={**SMOLLM2_135M, "tied": False}).json()
    assert untied["params"] - d["params"] == 49152 * 576  # a separate output table


def test_refuses_shapes_that_cannot_work(server):
    for bad, words in [({"heads": 7}, "divide evenly by the number of attention heads"),
                       ({"kv_heads": 2}, "divide evenly by the key-value heads")]:
        d = server.post("/api/architecture/describe", json={**SMOLLM2_135M, **bad}).json()
        assert not d["ok"] and words in d["problem"]
        assert server.post("/api/blocks/architecture", json={**SMOLLM2_135M, **bad, "name": "x"}).status_code == 400


def test_what_you_design_is_what_trains(server):
    shape = {"family": "text", "layers": 2, "width": 64, "heads": 4, "kv_heads": 2, "ffn": 160, "context": 64,
             "vocab": 300, "tied": False, "rope_theta": 5000, "name": "Small GQA"}
    arch = server.post("/api/blocks/architecture", json=shape).json()
    data = server.post("/api/blocks/upload", files={"file": ("s.txt", story_file(120))}).json()
    tok = wait_for(server, server.post("/api/runs", json={"step": "train_tokenizer", "inputs": {"data": data["id"]},
                                                          "settings": {"vocab_size": 300}}).json()["id"])
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train", "inputs": {"weights": arch["id"], "data": data["id"], "tokenizer": tok["outputs"][0]},
        "settings": {"max_steps": 3}}).json()["id"])
    assert run["status"] == "succeeded", run["error"]
    weights = server.get(f"/api/blocks/{run['outputs'][0]}").json()
    import json
    from pathlib import Path

    config = json.loads((Path(weights["path"]) / "config.json").read_text())
    assert config["num_key_value_heads"] == 2 and config["tie_word_embeddings"] is False
    assert (config.get("rope_parameters") or config).get("rope_theta") == 5000
    vocab = config["vocab_size"]
    expected = server.post("/api/architecture/describe", json={**shape, "vocab": vocab}).json()["params"]
    assert weights["attrs"]["params"] == expected
