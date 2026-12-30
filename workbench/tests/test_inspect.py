"""Looking inside models: exact properties of the tools, on Llama-style and GPT-2 models."""

import time

import pytest
import torch

from conftest import wait_for
from test_finetune import pretrained
from workbench import inspect as ins


class CharTok:
    """Enough of a tokenizer for the inspection tools: one token per character."""
    bos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % 60) for c in text]

    def decode(self, ids, **_):
        return "".join(chr(ord("a") + (i % 26)) for i in ids)


def tiny(kind):
    torch.manual_seed(0)
    if kind == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=3, n_head=4)
        cfg._attn_implementation = "eager"
        return GPT2LMHeadModel(cfg).eval()
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    cfg._attn_implementation = "eager"
    return LlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("kind", ["llama", "gpt2"])
def test_tools_are_exact(kind):
    model, tok = tiny(kind), CharTok()
    text = "the cat sat"
    lens = ins.logit_lens(model, tok, "cpu", text)
    assert len(lens["layers"]) == 3 and len(lens["tokens"]) == len(text) + 1
    real = model(input_ids=ins.encode(tok, text, "cpu")).logits[0].argmax(-1)
    # The last layer of the lens is the model's actual prediction.
    assert [col[0]["token"] for col in lens["layers"][-1]] == [tok.decode([int(t)]) for t in real]

    att = ins.attention(model, tok, "cpu", text, layer=1)
    assert len(att["heads"]) == 4 and len(att["summary"]) == 3
    for row in att["heads"][0]:
        assert abs(sum(row) - 1) < 0.01  # each token's attention adds up to one
    assert all(x == 0 for x in att["heads"][0][0][1:])  # no token looks ahead

    p = ins.patch(model, tok, "cpu", "abcdef", "abcxef", answer="q", wrong="r")
    assert len(p["grid"]) == 3 and len(p["grid"][0]) == 7
    # Copying the last layer's output at the last position restores the clean answer exactly.
    assert abs(p["grid"][-1][-1] - 1) < 1e-3
    # Positions before the change can't carry any difference.
    assert all(abs(row[k]) < 1e-3 for row in p["grid"] for k in range(4))
    with pytest.raises(ValueError, match="same number of tokens"):
        ins.patch(model, tok, "cpu", "abc", "abcd")


def test_find_features_and_look_inside(server):
    base, chats = pretrained(server)
    plain = [b for b in server.get("/api/blocks").json() if b["type"] == "dataset" and b["attrs"]["format"] == "plain"][0]
    plan = server.post("/api/plan", json={"step": "train_sae", "inputs": {"model": base["id"], "data": plain["id"]},
                                          "settings": {"layer": 9}}).json()
    assert any("layers 0 to" in i["message"] for i in plan["issues"])
    run = wait_for(server, server.post("/api/runs", json={
        "step": "train_sae", "inputs": {"model": base["id"], "data": plain["id"]},
        "settings": {"layer": 1, "expansion": 4, "tokens": 3000, "epochs": 20, "sparsity": 1.0}}).json()["id"])
    assert run["status"] == "succeeded", run["error"]
    sae = server.get(f"/api/blocks/{run['outputs'][0]}").json()
    a = sae["attrs"]
    assert a["alive"] > 0 and a["explained"] > 0.3 and a["l0"] < a["d_sae"] / 2, a
    feats = server.get(f"/api/blocks/{sae['id']}/preview").json()["features"]
    one = server.get(f"/api/blocks/{sae['id']}/features/{feats[0]['id']}").json()
    assert one["examples"] and "token" in one["examples"][0]

    st = server.post(f"/api/inspect/{base['id']}/open").json()
    for _ in range(120):
        st = server.get(f"/api/inspect/{base['id']}").json()
        if st["state"] != "starting":
            break
        time.sleep(0.5)
    assert st["state"] == "running", st
    assert st["info"]["layers"] == base["attrs"]["layers"] and st["saes"][0]["id"] == sae["id"]
    call = lambda what, body: server.post(f"/api/endpoints/{base['id']}/inspect/{what}", json=body)  # noqa: E731
    assert len(call("lens", {"text": "the red ball"}).json()["layers"]) == base["attrs"]["layers"]
    assert call("attention", {"text": "the red ball", "layer": 0}).json()["layer"] == 0
    r = call("patch", {"clean": "the red ball", "corrupt": "the big ball"})
    assert r.status_code in (200, 400), r.text  # 400 only when both prompts predict the same word
    f = call("sae", {"sae_id": sae["id"], "text": "the red ball is red"}).json()
    assert len(f["features"]) == len(f["tokens"]) and any(f["features"])
    bad = call("lens", {"text": "word " * 100})
    assert bad.status_code == 400 and "up to" in bad.json()["detail"]
    server.post(f"/api/inspect/{base['id']}/close")
    assert server.get(f"/api/inspect/{base['id']}").json()["state"] == "stopped"
