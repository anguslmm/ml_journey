"""Evaluate, merge and host a model, then watch its traffic."""

import json

import httpx

from conftest import wait_for
from test_finetune import pretrained


def run_step(server, step, inputs, settings=None):
    run = wait_for(server, server.post("/api/runs", json={"step": step, "inputs": inputs, "settings": settings or {}}).json()["id"])
    assert run["status"] == "succeeded", (run["error"], server.get(f"/api/runs/{run['id']}/events").json()[-3:])
    return run


def test_evaluate_merge_host(server):
    base, chats = pretrained(server)

    # Loss on the chat data, before any fine-tuning.
    r = run_step(server, "evaluate", {"model": base["id"], "data": chats}, {"measure": "loss", "max_examples": 40})
    before = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert before["attrs"]["metrics"]["loss"] > 0 and before["attrs"]["kind"] == "eval"

    # Fine-tune an adapter, then score its answers.
    r = run_step(server, "train", {"weights": base["id"], "data": chats},
                 {"method": "lora", "lora_rank": 8, "learning_rate": 1e-2, "epochs": 4, "sample_every": 0})
    adapter = r["outputs"][0]
    r = run_step(server, "evaluate", {"model": adapter, "data": chats},
                 {"measure": "answers", "scorer": "contains", "max_examples": 20, "max_new_tokens": 8})
    report = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert report["attrs"]["metrics"]["score"] >= 0.5, report["attrs"]
    preview = server.get(f"/api/blocks/{report['id']}/preview").json()
    assert len(preview["examples"]) == 20 and "answer" in preview["examples"][0]

    # Your own grader, including one with a bug, which costs points but not the run.
    g = server.post("/api/blocks/grader", json={"name": "Says ball", "code": "def score(p, o, a):\n    return 'ball' in o\n"}).json()
    r = run_step(server, "evaluate", {"model": adapter, "data": chats, "grader": g["id"]},
                 {"measure": "answers", "scorer": "grader", "max_examples": 5, "max_new_tokens": 8})
    assert server.get(f"/api/blocks/{r['outputs'][0]}").json()["attrs"]["metrics"]["score"] > 0
    bad = server.post("/api/blocks/grader", json={"name": "Broken", "code": "def score(p, o, a):\n    return 1 / 0\n"}).json()
    r = run_step(server, "evaluate", {"model": adapter, "data": chats, "grader": bad["id"]},
                 {"measure": "answers", "scorer": "grader", "max_examples": 3, "max_new_tokens": 4})
    m = server.get(f"/api/blocks/{r['outputs'][0]}").json()["attrs"]["metrics"]
    assert m["grader_errors"] == 3 and m["score"] == 0
    assert server.post("/api/blocks/grader", json={"code": "x = 1"}).status_code == 400

    compared = server.get("/api/reports/compare", params={"data_id": chats}).json()
    assert len(compared) == 4

    # Merge, and check the merged model answers like the adapter does.
    r = run_step(server, "merge", {"adapter": adapter})
    merged = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert merged["type"] == "weights" and merged["attrs"]["params"] == base["attrs"]["params"]
    ask = {"prompts": ["what colour is the blue ball"], "as_chat": "chat", "temperature": 0, "max_new_tokens": 8}
    a = run_step(server, "generate", {"model": adapter}, ask)
    b = run_step(server, "generate", {"model": merged["id"]}, ask)
    out_a = server.get(f"/api/blocks/{a['outputs'][0]}/preview").json()["samples"][0]["output"]
    out_b = server.get(f"/api/blocks/{b['outputs'][0]}/preview").json()["samples"][0]["output"]
    assert out_a == out_b, (out_a, out_b)

    # Host it, and talk to it the way an OpenAI client would.
    r = run_step(server, "host", {"model": merged["id"]}, {"max_new_tokens": 12, "temperature": 0})
    ep = r["outputs"][0]
    import time

    for _ in range(120):
        st = server.get(f"/api/endpoints/{ep}").json()
        if st["state"] != "starting":
            break
        time.sleep(0.5)
    assert st["state"] == "running", st
    url = st["url"]
    models = httpx.get(f"{url}/v1/models").json()
    assert models["data"][0]["id"]
    reply = httpx.post(f"{url}/v1/chat/completions", timeout=60,
                       json={"messages": [{"role": "user", "content": "what colour is the red ball"}]}).json()
    assert reply["choices"][0]["message"]["content"] and reply["usage"]["completion_tokens"] > 0
    with httpx.stream("POST", f"{url}/v1/chat/completions", timeout=60,
                      json={"messages": [{"role": "user", "content": "what colour is the green ball"}], "stream": True}) as s:
        chunks = [l for l in s.iter_lines() if l.startswith("data: ")]
    assert chunks[-1] == "data: [DONE]"
    streamed = "".join(json.loads(c[6:])["choices"][0]["delta"].get("content", "") for c in chunks[:-1])
    assert streamed
    done = httpx.post(f"{url}/v1/completions", json={"prompt": "User: hi\n", "max_tokens": 4}, timeout=60).json()
    assert "text" in done["choices"][0]
    nope = httpx.post(f"{url}/v1/chat/completions", timeout=60, json={"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "hi"}]}]})
    assert nope.status_code == 400 and "doesn't see pictures" in nope.json()["detail"]
    parts = httpx.post(f"{url}/v1/chat/completions", timeout=60, json={"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what colour is the red ball"}]}]})
    assert parts.status_code == 200
    # Through the app's own proxy, as the playground does.
    via = server.post(f"/api/endpoints/{ep}/chat", json={"messages": [{"role": "user", "content": "what colour is the black ball"}]})
    assert via.status_code == 200

    time.sleep(0.5)  # the streamed request is logged once its stream ends
    log = server.get(f"/api/endpoints/{ep}/requests").json()
    assert len(log) == 5  # four chats (the refused picture isn't logged) and one completion
    st = server.get(f"/api/endpoints/{ep}").json()
    assert st["stats"]["requests"] == 5 and st["stats"]["p50_ms"] > 0

    chats_logged = [x for x in log if x["kind"] == "chat"]
    server.post(f"/api/endpoints/{ep}/requests/{chats_logged[0]['id']}/rating", json={"rating": 1})
    server.post(f"/api/endpoints/{ep}/requests/{chats_logged[1]['id']}/rating", json={"rating": -1})
    good = server.post(f"/api/endpoints/{ep}/to-dataset", json={"only_good": True}).json()
    assert good["attrs"]["rows"] == 1
    every = server.post(f"/api/endpoints/{ep}/to-dataset", json={}).json()
    assert every["attrs"]["rows"] == 3  # four chats, minus the one marked bad

    server.post(f"/api/endpoints/{ep}/stop")
    assert server.get(f"/api/endpoints/{ep}").json()["state"] == "stopped"
