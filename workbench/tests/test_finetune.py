"""Fine-tune existing weights on conversations with an adapter, and with all weights."""

import json

from conftest import wait_for
from test_end_to_end import story_file


def chat_file(n: int = 200) -> bytes:
    colours = ["red", "blue", "green", "black", "white"]
    rows = []
    for i in range(n):
        c = colours[i % len(colours)]
        rows.append({"instruction": f"what colour is the {c} ball", "output": f"the ball is {c}"})
    return "\n".join(json.dumps(r) for r in rows).encode()


def pretrained(server) -> tuple[dict, str]:
    """A small model trained from scratch, standing in for a downloaded base model."""
    chats = server.post("/api/blocks/upload", files={"file": ("c.jsonl", chat_file())}).json()
    # Learn the tokenizer from both, so the chat words exist as pieces.
    both = server.post("/api/blocks/upload", files={"file": ("both.txt", story_file(200) + b"\n\n" +
                       b"\n\n".join(f"User: what colour is the {c} ball\nAssistant: the ball is {c}".encode()
                                    for c in ["red", "blue", "green", "black", "white"] * 20))}).json()
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train_tokenizer", "inputs": {"data": both["id"]}, "settings": {"vocab_size": 320}}).json()["id"])
    arch = server.post("/api/blocks/architecture", json={"layers": 2, "width": 64, "heads": 4, "context": 64}).json()
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train", "inputs": {"weights": arch["id"], "data": both["id"], "tokenizer": run["outputs"][0]},
        "settings": {"epochs": 20, "batch_size": 8, "learning_rate": 3e-3, "sample_every": 0}}).json()["id"])
    assert run["status"] == "succeeded", run["error"]
    return server.get(f"/api/blocks/{run['outputs'][0]}").json(), chats["id"]


def test_adapter_and_full_finetune(server):
    base, chats = pretrained(server)
    chat_block = server.get(f"/api/blocks/{chats}").json()
    assert chat_block["attrs"]["format"] == "chat"

    inputs = {"weights": base["id"], "data": chats}
    plan = server.post("/api/plan", json={"step": "train", "inputs": inputs}).json()
    assert plan["ok"], plan["issues"]
    assert plan["settings"]["objective"] == "sup"  # chat data defaults to learning from examples

    # Adapter only.
    settings = {"method": "lora", "lora_rank": 8, "learning_rate": 1e-2, "epochs": 4, "eval_every": 20,
                "sample_every": 0}
    plan = server.post("/api/plan", json={"step": "train", "inputs": inputs, "settings": settings}).json()
    assert plan["estimate"]["trainable_params"] < plan["estimate"]["params"]
    run = wait_for(server, server.post("/api/runs", json={"step": "train", "inputs": inputs,
                                                          "settings": settings}).json()["id"])
    assert run["status"] == "succeeded", run["error"]
    adapter = server.get(f"/api/blocks/{run['outputs'][0]}").json()
    assert adapter["type"] == "adapter" and adapter["attrs"]["base_id"] == base["id"]
    events = server.get(f"/api/runs/{run['id']}/events").json()
    info = next(e["data"] for e in events if e["kind"] == "info")
    assert 0 < info["trainable"] < info["params"]
    evals = [e["data"]["eval_loss"] for e in events if e["kind"] == "metric" and e["data"].get("eval_loss") is not None]
    assert evals[-1] < evals[0] * 0.5, evals

    run = wait_for(server, server.post("/api/runs", json={
        "step": "generate", "inputs": {"model": adapter["id"]},
        "settings": {"prompts": ["what colour is the red ball"], "as_chat": "chat", "temperature": 0,
                     "max_new_tokens": 8}}).json()["id"])
    assert run["status"] == "succeeded", run["error"]
    out = server.get(f"/api/blocks/{run['outputs'][0]}/preview").json()["samples"][0]["output"]
    assert "ball" in out, out

    # All weights, from the same base.
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train", "inputs": inputs,
        "settings": {"method": "full", "learning_rate": 2e-3, "epochs": 2, "sample_every": 0}}).json()["id"])
    assert run["status"] == "succeeded", run["error"]
    tuned = server.get(f"/api/blocks/{run['outputs'][0]}").json()
    assert tuned["type"] == "weights" and tuned["attrs"]["params"] == base["attrs"]["params"]


def test_checks_explain_mismatches(server):
    text = server.post("/api/blocks/upload", files={"file": ("s.txt", story_file(50))}).json()
    arch = server.post("/api/blocks/architecture", json={"layers": 2, "width": 64, "heads": 4}).json()

    # A dataset in the weights slot.
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": text["id"], "data": text["id"]}}).json()
    assert not plan["ok"]
    assert "takes a weights or architecture" in plan["issues"][0]["message"]

    # Learning from examples needs conversations, not plain text.
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": arch["id"], "data": text["id"]},
                                          "settings": {"objective": "sup"}}).json()
    assert any("needs conversations" in i["message"] for i in plan["issues"])

    # Out-of-range settings are explained.
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": arch["id"], "data": text["id"]},
                                          "settings": {"batch_size": 0}}).json()
    assert any(i["where"] == "batch_size" for i in plan["issues"])

    # Every place a block can go, listed.
    uses = server.get(f"/api/blocks/{text['id']}/uses").json()
    assert {(u["step"], u["slot"]) for u in uses} >= {("train", "data"), ("train_tokenizer", "data")}

    # Bad architecture shapes are refused up front.
    r = server.post("/api/blocks/architecture", json={"layers": 2, "width": 65, "heads": 4})
    assert r.status_code == 400

    # A run that can't work is refused before it starts.
    r = server.post("/api/runs", json={"step": "train", "inputs": {"weights": arch["id"], "data": text["id"]}})
    assert r.status_code == 400


def test_cancel(server):
    text = server.post("/api/blocks/upload", files={"file": ("s.txt", story_file(400))}).json()
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train_tokenizer", "inputs": {"data": text["id"]}, "settings": {"vocab_size": 300}}).json()["id"])
    arch = server.post("/api/blocks/architecture", json={"layers": 2, "width": 64, "heads": 4, "context": 32}).json()
    run = server.post("/api/runs", json={
        "step": "train", "inputs": {"weights": arch["id"], "data": text["id"], "tokenizer": run["outputs"][0]},
        "settings": {"epochs": 100, "batch_size": 2, "sample_every": 0}})
    assert run.status_code == 200, run.text
    run = run.json()
    import time

    while server.get(f"/api/runs/{run['id']}").json()["status"] != "running":
        time.sleep(0.2)
    time.sleep(2)
    server.post(f"/api/runs/{run['id']}/cancel")
    run = wait_for(server, run["id"], timeout=60)
    assert run["status"] == "cancelled"
    assert server.get("/api/blocks", params={"type": "weights"}).json() == []
