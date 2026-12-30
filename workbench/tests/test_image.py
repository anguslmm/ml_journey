"""Image generators: datasets, training from scratch, text-to-image adapters, and drawing."""

import io
import os
import random
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from conftest import wait_for


def circles_zip(n=96, size=16, captions=True) -> bytes:
    """Red circles on white, in different places: easy to learn, easy to check."""
    rng = random.Random(0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(n):
            im = Image.new("RGB", (size, size), "white")
            r = rng.randint(3, 5)
            x, y = rng.randint(r, size - r), rng.randint(r, size - r)
            ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), fill=(220, 20, 20))
            b = io.BytesIO()
            im.save(b, "PNG")
            z.writestr(f"pics/{i:03d}.png", b.getvalue())
            if captions:
                z.writestr(f"pics/{i:03d}.txt", "a red circle")
        z.writestr("__MACOSX/._junk", b"x")
        z.writestr("pics/broken.png", b"not an image")
    return buf.getvalue()


def run(server, step, inputs, settings=None):
    r = wait_for(server, server.post("/api/runs", json={"step": step, "inputs": inputs, "settings": settings or {}}).json()["id"])
    assert r["status"] == "succeeded", (r["error"], [e for e in server.get(f"/api/runs/{r['id']}/events").json() if e["kind"] == "log"][-3:])
    return r


def pixels(server, report_id):
    samples = server.get(f"/api/blocks/{report_id}/preview").json()["samples"]
    out = []
    for s in samples:
        r = server.get(f"/api/blocks/{report_id}/file", params={"path": s["image"]})
        assert r.status_code == 200
        out.append(np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), dtype=np.float32))
    return np.stack(out)


def test_image_dataset_upload(server):
    ds = server.post("/api/blocks/upload", files={"file": ("circles.zip", circles_zip(20))}).json()
    assert ds["family"] == "image" and ds["attrs"]["rows"] == 20 and ds["attrs"]["format"] == "captioned"
    prev = server.get(f"/api/blocks/{ds['id']}/preview").json()
    assert prev["images"][0]["caption"] == "a red circle"
    assert server.get(f"/api/blocks/{ds['id']}/file", params={"path": prev["images"][0]["file"]}).status_code == 200
    assert server.get(f"/api/blocks/{ds['id']}/file", params={"path": "../../store.db"}).status_code == 404
    # Captions from a metadata file, and none at all.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(3):
            b = io.BytesIO()
            Image.new("RGB", (8, 8), "blue").save(b, "JPEG")
            z.writestr(f"{i}.jpg", b.getvalue())
        z.writestr("metadata.jsonl", '{"file_name": "0.jpg", "text": "blue"}\n')
    meta = server.post("/api/blocks/upload", files={"file": ("m.zip", buf.getvalue())}).json()
    assert meta["attrs"]["format"] == "images" and meta["attrs"]["captioned"] == 1
    bad = server.post("/api/blocks/upload", files={"file": ("x.zip", _zip({"a.png": b"nope"}))})
    assert bad.status_code == 400  # has an image name but nothing that opens


def _zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_pretrain_image_model(server):
    ds = server.post("/api/blocks/upload", files={"file": ("circles.zip", circles_zip())}).json()
    shape = {"family": "image", "resolution": 16, "width": 32, "levels": 2, "layers_per_block": 1}
    d = server.post("/api/architecture/describe", json=shape).json()
    assert d["ok"] and d["params"] > 10_000
    assert not server.post("/api/architecture/describe", json={**shape, "resolution": 15}).json()["ok"]
    arch = server.post("/api/blocks/architecture", json={**shape, "name": "Tiny drawer"}).json()
    assert arch["family"] == "image" and arch["attrs"]["params"] == d["params"]

    # Text data can't train an image model, and the image size must match.
    text_ds = server.post("/api/blocks/upload", files={"file": ("t.txt", b"hello there\n\nmore text")}).json()
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": arch["id"], "data": text_ds["id"]}}).json()
    assert any("draws images" in i["message"] for i in plan["issues"])
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": arch["id"], "data": ds["id"]},
                                          "settings": {"resolution": 32}}).json()
    assert any("built for 16px" in i["message"] for i in plan["issues"])

    before = run(server, "generate", {"model": _untrained(server, arch, ds)}, {"count": 4, "steps": 20})
    r = run(server, "train", {"weights": arch["id"], "data": ds["id"]},
            {"epochs": 60, "batch_size": 16, "learning_rate": 1e-3, "sample_every": 0})
    events = server.get(f"/api/runs/{r['id']}/events").json()
    evals = [e["data"]["eval_loss"] for e in events if e["kind"] == "metric" and e["data"].get("eval_loss") is not None]
    assert evals[-1] < evals[0] * 0.6, evals
    model = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert model["family"] == "image" and model["attrs"]["pipeline"] == "DDPMPipeline"
    g = run(server, "generate", {"model": model["id"]}, {"count": 8, "steps": 30})
    px = pixels(server, g["outputs"][0])
    noise = pixels(server, before["outputs"][0])
    red_vs_blue = (px[..., 0] - px[..., 2]).mean()
    assert px.mean() > 150 and red_vs_blue > 15, (px.mean(), red_vs_blue)  # bright, with red in it
    assert abs((noise[..., 0] - noise[..., 2]).mean()) < red_vs_blue / 2

    # Things that only work for text say so.
    uses = server.get(f"/api/blocks/{model['id']}/uses").json()
    assert any(u["step"] == "evaluate" and "works with text" in (u["reason"] or "") for u in uses)
    assert any(u["step"] == "generate" and u["reason"] is None for u in uses)


def _untrained(server, arch, ds):
    """The same shape after one tiny step, standing in for random weights."""
    r = run(server, "train", {"weights": arch["id"], "data": ds["id"]},
            {"max_steps": 1, "learning_rate": 1e-7, "sample_every": 0, "output_name": "untrained"})
    return r["outputs"][0]


@pytest.mark.skipif(os.environ.get("WORKBENCH_OFFLINE") == "1", reason="needs Hugging Face")
def test_text_to_image_adapter(server):
    imp = run(server, "import", {}, {"repo": "hf-internal-testing/tiny-stable-diffusion-torch", "what": "weights"})
    sd = server.get(f"/api/blocks/{imp['outputs'][0]}").json()
    assert sd["family"] == "image" and sd["attrs"]["text_to_image"] and sd["attrs"]["resolution"] > 0
    ds = server.post("/api/blocks/upload", files={"file": ("c.zip", circles_zip(16, 32))}).json()
    plan = server.post("/api/plan", json={"step": "train", "inputs": {"weights": sd["id"], "data": ds["id"]}}).json()
    assert plan["ok"], plan["issues"]
    assert plan["settings"]["method"] == "lora" and plan["settings"]["captions"] == "dataset"
    r = run(server, "train", {"weights": sd["id"], "data": ds["id"]},
            {"epochs": 8, "batch_size": 4, "resolution": 32, "learning_rate": 5e-3, "sample_every": 8,
             "sample_steps": 3, "sample_prompts": ["a red circle"]})
    events = server.get(f"/api/runs/{r['id']}/events").json()
    assert any(e["kind"] == "sample" and e["data"]["images"][0].startswith("data:image/png") for e in events)
    adapter = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert adapter["type"] == "adapter" and adapter["family"] == "image"
    ask = {"prompts": ["a red circle"], "count": 1, "steps": 4, "seed": 3}
    a = pixels(server, run(server, "generate", {"model": adapter["id"]}, ask)["outputs"][0])
    b = pixels(server, run(server, "generate", {"model": sd["id"]}, ask)["outputs"][0])
    assert a.shape == b.shape and np.abs(a - b).mean() > 0.5  # the adapter changes the picture

    # One prompt for every image, and a full fine-tune.
    r = run(server, "train", {"weights": sd["id"], "data": ds["id"]},
            {"method": "full", "captions": "prompt", "prompt": "sks circle", "max_steps": 2, "batch_size": 2,
             "resolution": 32, "sample_every": 0})
    full = server.get(f"/api/blocks/{r['outputs'][0]}").json()
    assert full["type"] == "weights" and full["attrs"]["text_to_image"]
    run(server, "generate", {"model": full["id"]}, {"prompts": ["sks circle"], "count": 1, "steps": 2})
