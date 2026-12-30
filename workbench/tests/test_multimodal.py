"""Models that see pictures: datasets of pictures with conversations, fine-tuning, and asking."""

import base64
import io
import json
import os
import time
import zipfile

import httpx

import pytest
from PIL import Image

from conftest import wait_for
from test_image import circles_zip

pytestmark = pytest.mark.skipif(os.environ.get("WORKBENCH_OFFLINE") == "1", reason="needs Hugging Face")
# This random test model's picture features barely separate green from blue, so two colours it can tell apart.
COLOURS = {"red": (220, 30, 30), "blue": (30, 60, 220)}


def colours_zip(per=9) -> bytes:
    buf = io.BytesIO()
    lines = []
    with zipfile.ZipFile(buf, "w") as z:
        for name, rgb in COLOURS.items():
            for i in range(per):
                b = io.BytesIO()
                shade = tuple(max(0, min(255, c + (i - per // 2) * 6)) for c in rgb)
                Image.new("RGB", (48, 48), shade).save(b, "PNG")
                z.writestr(f"img/{name}{i}.png", b.getvalue())
                lines.append(json.dumps({"file_name": f"{name}{i}.png", "question": "What colour is this?", "answer": name}))
        z.writestr("conversations.jsonl", "\n".join(lines))
    return buf.getvalue()


def run(server, step, inputs, settings=None, ok=True):
    r = wait_for(server, server.post("/api/runs", json={"step": step, "inputs": inputs, "settings": settings or {}}).json()["id"])
    if ok:
        assert r["status"] == "succeeded", (r["error"], [e["data"] for e in server.get(f"/api/runs/{r['id']}/events").json() if e["kind"] == "log"][-3:])
    return r


def answers(server, report_id):
    return server.get(f"/api/blocks/{report_id}/preview").json()["samples"]


def test_see_and_say(server):
    imp = run(server, "import", {}, {"repo": "trl-internal-testing/tiny-LlavaForConditionalGeneration", "what": "weights"})
    vlm = server.get(f"/api/blocks/{imp['outputs'][0]}").json()
    assert vlm["family"] == "multimodal" and vlm["attrs"]["params"] > 0

    ds = server.post("/api/blocks/upload", files={"file": ("colours.zip", colours_zip())}).json()
    assert ds["family"] == "multimodal" and ds["attrs"]["rows"] == 18 and ds["attrs"]["format"] == "image_chat"
    prev = server.get(f"/api/blocks/{ds['id']}/preview").json()["images"]
    assert prev[0]["caption"] == "What colour is this?" and prev[0]["answer"] in COLOURS

    # Asking needs pictures.
    plan = server.post("/api/plan", json={"step": "generate", "inputs": {"model": vlm["id"]}}).json()
    assert any("Connect a dataset of pictures" in i["message"] for i in plan["issues"])
    text = server.post("/api/blocks/upload", files={"file": ("t.txt", b"some words\n\nmore words")}).json()
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": vlm["id"], "data": text["id"]}}).json()
    assert any("text only" in i["message"] for i in plan["issues"])

    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": vlm["id"], "data": ds["id"]}}).json()
    assert plan["ok"], plan["issues"]
    assert plan["settings"]["method"] == "full"  # tiny models train every weight by default

    r = run(server, "train", {"weights": vlm["id"], "data": ds["id"]},
            {"epochs": 30, "batch_size": 6, "learning_rate": 2e-2, "eval_fraction": 0.0, "sample_every": 0})
    tuned = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert tuned["family"] == "multimodal" and tuned["type"] == "weights"
    g = run(server, "generate", {"model": tuned["id"], "images": ds["id"]}, {"max_images": 18, "max_new_tokens": 3})
    got = answers(server, g["outputs"][0])
    right = sum(1 for a in got if a["output"].strip().lower().startswith(a["expected"]))
    assert right >= 16, sorted(set((a["expected"], a["output"]) for a in got))
    assert server.get(f"/api/blocks/{g['outputs'][0]}/file", params={"path": got[0]["image"]}).status_code == 200

    # Host it and show it pictures the way an OpenAI client would.
    hosted(server, tuned["id"], ds["id"])

    # An adapter, and captioned pictures used as describe-this-picture examples.
    caps = server.post("/api/blocks/upload", files={"file": ("c.zip", circles_zip(8, 32))}).json()
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": vlm["id"], "data": caps["id"]},
                                          "settings": {"method": "lora"}}).json()
    assert plan["ok"], plan["issues"]
    r = run(server, "train", {"weights": vlm["id"], "data": caps["id"]},
            {"method": "lora", "epochs": 1, "batch_size": 2, "sample_every": 2, "sample_tokens": 4})
    adapter = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert adapter["type"] == "adapter" and adapter["family"] == "multimodal"
    events = server.get(f"/api/runs/{r['id']}/events").json()
    assert any(e["kind"] == "sample" and e["data"].get("images") for e in events)
    g = run(server, "generate", {"model": adapter["id"], "images": caps["id"]}, {"prompt": "What is this?", "max_images": 2,
                                                                                 "max_new_tokens": 4})
    assert len(answers(server, g["outputs"][0])) == 2


def data_url(rgb) -> str:
    b = io.BytesIO()
    Image.new("RGB", (48, 48), rgb).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def hosted(server, model_id, data_id):
    r = run(server, "host", {"model": model_id}, {"max_new_tokens": 3, "temperature": 0})
    ep = r["outputs"][0]
    for _ in range(240):
        st = server.get(f"/api/endpoints/{ep}").json()
        if st["state"] != "starting":
            break
        time.sleep(0.5)
    assert st["state"] == "running", st

    def ask(rgb, via_app=False):
        body = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(rgb)}}, {"type": "text", "text": "What colour is this?"}]}]}
        if via_app:
            return server.post(f"/api/endpoints/{ep}/chat", json=body)
        return httpx.post(f"{st['url']}/v1/chat/completions", json=body, timeout=120)

    for name, rgb in COLOURS.items():
        reply = ask(rgb).json()["choices"][0]["message"]["content"]
        assert reply.strip().lower().startswith(name), (name, reply)
    assert ask(COLOURS["red"], via_app=True).status_code == 200
    bad = httpx.post(f"{st['url']}/v1/chat/completions", timeout=60, json={"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}, {"type": "text", "text": "hi"}]}]})
    assert bad.status_code == 400 and "data URL" in bad.json()["detail"]

    log = server.get(f"/api/endpoints/{ep}/requests").json()
    pics = [p for r in log for m in (r["messages"] or []) for p in m.get("images", [])]
    assert len(pics) == len(COLOURS) + 1
    assert server.get(f"/api/blocks/{ep}/file", params={"path": pics[0]}).status_code == 200
    made = server.post(f"/api/endpoints/{ep}/to-dataset", json={}).json()
    assert made["family"] == "multimodal" and made["attrs"]["rows"] == len(COLOURS) + 1
    row = server.get(f"/api/blocks/{made['id']}/preview").json()["images"][0]
    assert row["caption"] == "What colour is this?" and row["answer"]
    server.post(f"/api/endpoints/{ep}/stop")
