"""Running steps on other machines: SSH, RunPod (against a fake API), and your own scripts.

The SSH tests need an SSH server that accepts a test key. Set WORKBENCH_TEST_SSH to
"host:port:user:key_path" (for example 127.0.0.1:2222:root:/path/to/key) to run them.
"""

import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

from conftest import wait_for
from test_end_to_end import story_file

SSH = os.environ.get("WORKBENCH_TEST_SSH")
needs_ssh = pytest.mark.skipif(not SSH, reason="set WORKBENCH_TEST_SSH to test remote machines")


def ssh_config(tmp_path) -> dict:
    host, port, user, key = SSH.split(":")
    # The test machine is this one, so use this environment's Python to skip installing packages.
    return {"host": host, "port": int(port), "user": user, "key_path": key, "python": sys.executable,
            "known_hosts": str(tmp_path / "known_hosts")}


def pretrain_remotely(server, backend_id: str) -> dict:
    data = server.post("/api/blocks/upload", files={"file": ("s.txt", story_file(200))}).json()
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train_tokenizer", "inputs": {"data": data["id"]}, "settings": {"vocab_size": 300},
        "backend": backend_id}).json()["id"])
    assert run["status"] == "succeeded", (run["error"], server.get(f"/api/runs/{run['id']}/events").json()[-3:])
    tok = run["outputs"][0]
    arch = server.post("/api/blocks/architecture", json={"layers": 1, "width": 32, "heads": 2, "context": 32}).json()
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train", "inputs": {"weights": arch["id"], "data": data["id"], "tokenizer": tok},
        "settings": {"epochs": 1, "sample_every": 0}, "backend": backend_id}).json()["id"])
    return run


@needs_ssh
def test_ssh_machine(server, tmp_path):
    b = server.post("/api/backends", json={"kind": "ssh", "name": "Test box", "config": ssh_config(tmp_path)})
    assert b.status_code == 200, b.text
    b = server.post(f"/api/backends/{b.json()['id']}/test").json()
    assert b["config"]["probe"]["torch"]

    run = pretrain_remotely(server, b["id"])
    events = server.get(f"/api/runs/{run['id']}/events").json()
    assert run["status"] == "succeeded", (run["error"], [e["data"] for e in events if e["kind"] == "log"][-5:])
    assert any("Uploading" in e["data"].get("message", "") for e in events if e["kind"] == "log")
    # The weights came back to this computer's library.
    weights = server.get(f"/api/blocks/{run['outputs'][0]}").json()
    assert (Path(weights["path"]) / "model.safetensors").exists()


@needs_ssh
def test_unreachable_machine_explains(server, tmp_path):
    cfg = {**ssh_config(tmp_path), "port": 1}
    b = server.post("/api/backends", json={"kind": "ssh", "name": "Nowhere", "config": cfg}).json()
    r = server.post(f"/api/backends/{b['id']}/test")
    assert r.status_code == 400 and "Couldn't" in r.json()["detail"]


# ---------------- RunPod, against a fake API ----------------


def fake_runpod(cost_per_hr: float):
    """A stand-in for RunPod's API whose pods are the SSH test server."""
    host, port, _, _ = SSH.split(":")
    state = {"pods": {}, "deleted": [], "created": []}
    app = FastAPI()

    @app.post("/pods")
    def create(body: dict):
        pid = f"pod{len(state['created']) + 1}"
        state["created"].append(body)
        state["pods"][pid] = {"id": pid, "desiredStatus": "RUNNING", "publicIp": host,
                              "portMappings": {"22": int(port)}, "costPerHr": cost_per_hr}
        return state["pods"][pid]

    @app.get("/pods/{pid}")
    def get(pid: str):
        return state["pods"][pid]

    @app.delete("/pods/{pid}")
    def delete(pid: str):
        state["deleted"].append(pid)
        state["pods"].pop(pid)
        return {}

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=free, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{free}", state, srv


def runpod_backend(server, tmp_path, url, **extra):
    cfg = ssh_config(tmp_path)
    config = {"api_key": "test", "rest_url": url, "key_path": cfg["key_path"], "known_hosts": cfg["known_hosts"],
              "gpu": "NVIDIA GeForce RTX 4090", **extra}
    return server.post("/api/backends", json={"kind": "runpod", "name": "Rented", "config": config}).json()


@needs_ssh
def test_runpod_rents_and_returns(server, tmp_path, monkeypatch):
    url, state, srv = fake_runpod(0.69)
    b = runpod_backend(server, tmp_path, url)
    assert b["price_per_hour"] > 0 and "api_key" not in b["config"]
    # The fake pod already has the packages, so point its Python at this environment's.
    monkeypatch.setattr("workbench.backends.runpod.RunPodBackend.start_worker",
                        lambda self, run_id, server_url, host=None, port=None, user=None, python=None:
                        type(self).__mro__[1].start_worker(self, run_id, server_url, host, port, user, sys.executable))
    data = server.post("/api/blocks/upload", files={"file": ("s.txt", story_file(100))}).json()
    plan = server.post("/api/plan", json={"step": "train_tokenizer", "inputs": {"data": data["id"]}, "backend": b["id"]}).json()
    assert plan["ok"]
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train_tokenizer", "inputs": {"data": data["id"]}, "settings": {"vocab_size": 300},
        "backend": b["id"]}).json()["id"])
    logs = [e["data"]["message"] for e in server.get(f"/api/runs/{run['id']}/events").json() if e["kind"] == "log"]
    assert run["status"] == "succeeded", (run["error"], logs[-6:])
    returned(state)  # the pod is returned just after the worker finishes
    assert state["created"][0]["env"]["PUBLIC_KEY"].startswith("ssh-")
    logs = [e["data"]["message"] for e in server.get(f"/api/runs/{run['id']}/events").json() if e["kind"] == "log"]
    assert any("Returned the machine" in m for m in logs)
    srv.should_exit = True


def returned(state, timeout=30):
    end = time.time() + timeout
    while time.time() < end and not state["deleted"]:
        time.sleep(0.2)
    assert state["deleted"] == ["pod1"]


@needs_ssh
def test_runpod_price_cap(server, tmp_path):
    url, state, srv = fake_runpod(5.0)
    b = runpod_backend(server, tmp_path, url, max_price=1.0)
    data = server.post("/api/blocks/upload", files={"file": ("s.txt", story_file(50))}).json()
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train_tokenizer", "inputs": {"data": data["id"]}, "backend": b["id"]}).json()["id"])
    assert run["status"] == "failed" and "above your limit" in run["error"]
    returned(state)
    srv.should_exit = True


# ---------------- your own scripts ----------------


def test_script_makes_a_block(server):
    data = server.post("/api/blocks/upload", files={"file": ("s.txt", story_file(40))}).json()
    code = '''
import json
from pathlib import Path

def run(ctx):
    rows = [json.loads(l) for l in open(Path(ctx.inputs["a"].path) / "data.jsonl")]
    ctx.metric(kept=len(rows[:10]))
    out = ctx.make("dataset", "First ten", {"format": "plain", "rows": 10})
    with open(Path(out.path) / "data.jsonl", "w") as f:
        for r in rows[:10]:
            f.write(json.dumps(r) + "\\n")
'''
    run = wait_for(server, server.post("/api/runs", json={
        "step": "script", "inputs": {"a": data["id"]}, "settings": {"code": code}}).json()["id"])
    assert run["status"] == "succeeded", run["error"]
    out = server.get(f"/api/blocks/{run['outputs'][0]}/preview").json()
    assert len(out["rows"]) == 5  # the preview shows five

    bad = server.post("/api/plan", json={"step": "script", "inputs": {}, "settings": {"code": "def run(ctx)\n  pass"}}).json()
    assert not bad["ok"] and bad["issues"][0]["message"].startswith("Line 1")


def test_crashed_worker_is_reported(server):
    code = "import os\n\ndef run(ctx):\n    ctx.log('about to crash')\n    os._exit(3)\n"
    run = wait_for(server, server.post("/api/runs", json={"step": "script", "settings": {"code": code}}).json()["id"])
    assert run["status"] == "failed" and "exit code 3" in run["error"]
