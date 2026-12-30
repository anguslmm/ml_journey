"""Upload text, learn a tokenizer, pretrain a tiny model from random weights, then ask it things."""

import random

from conftest import wait_for

WORDS = "the cat dog sat ran on a mat log big small red blue happy sad".split()


def story_file(n: int = 400) -> bytes:
    rng = random.Random(0)
    paras = []
    for _ in range(n):
        paras.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 20))) + ".")
    return "\n\n".join(paras).encode()


def test_pretrain_from_scratch(server):
    data = server.post("/api/blocks/upload", files={"file": ("stories.txt", story_file())}, data={"name": "Stories"})
    assert data.status_code == 200, data.text
    data = data.json()
    assert data["attrs"]["format"] == "plain" and data["attrs"]["rows"] == 400

    # Learn a tokenizer from the stories.
    run = server.post("/api/runs", json={"step": "train_tokenizer", "inputs": {"data": data["id"]},
                                         "settings": {"vocab_size": 300}}).json()
    run = wait_for(server, run["id"])
    assert run["status"] == "succeeded", run["error"]
    tok_id = run["outputs"][0]

    arch = server.post("/api/blocks/architecture",
                       json={"name": "Tiny", "layers": 2, "width": 64, "heads": 4, "context": 64}).json()

    # Without a tokenizer the plan explains what's missing instead of failing later.
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": arch["id"], "data": data["id"]}}).json()
    assert not plan["ok"]
    assert any("tokenizer" in i["message"] for i in plan["issues"])

    inputs = {"weights": arch["id"], "data": data["id"], "tokenizer": tok_id}
    plan = server.post("/api/plan", json={"step": "train", "inputs": inputs}).json()
    assert plan["ok"], plan["issues"]
    assert plan["settings"]["method"] == "full"
    assert plan["estimate"]["params"] > 0
    # Adapter-only training from random weights is refused with a reason.
    bad = server.post("/api/plan", json={"step": "train", "inputs": inputs, "settings": {"method": "lora"}}).json()
    assert not bad["ok"]

    settings = {"epochs": 3, "batch_size": 8, "learning_rate": 3e-3, "eval_every": 10, "sample_every": 0}
    run = server.post("/api/runs", json={"step": "train", "inputs": inputs, "settings": settings}).json()
    run = wait_for(server, run["id"])
    events = server.get(f"/api/runs/{run['id']}/events").json()
    assert run["status"] == "succeeded", (run["error"], [e for e in events if e["kind"] == "log"][-3:])

    metrics = [e["data"] for e in events if e["kind"] == "metric"]
    first_eval = metrics[0]["eval_loss"]
    last_eval = [m["eval_loss"] for m in metrics if m.get("eval_loss") is not None][-1]
    assert last_eval < first_eval * 0.7, (first_eval, last_eval)

    weights = server.get(f"/api/blocks/{run['outputs'][0]}").json()
    assert weights["type"] == "weights"
    assert weights["source"]["run_id"] == run["id"]
    assert weights["attrs"]["layers"] == 2

    # Ask the trained model to continue a prompt.
    run = server.post("/api/runs", json={"step": "generate", "inputs": {"model": weights["id"]},
                                         "settings": {"prompts": ["the cat"], "max_new_tokens": 12}}).json()
    run = wait_for(server, run["id"])
    assert run["status"] == "succeeded", run["error"]
    report = server.get(f"/api/blocks/{run['outputs'][0]}/preview").json()
    assert report["samples"][0]["output"].strip()

    # Downloads are a zip of standard files.
    zipped = server.get(f"/api/blocks/{weights['id']}/download")
    assert zipped.status_code == 200 and zipped.content[:2] == b"PK"
