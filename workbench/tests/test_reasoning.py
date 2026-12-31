"""The reasoning-research steps, end to end on a small model: solve, split, label, record, detect, simulate, roll back."""

import json
import os

import pytest

from conftest import wait_for

pytestmark = pytest.mark.skipif(os.environ.get("WORKBENCH_OFFLINE") == "1", reason="needs Hugging Face")


def run(server, step, inputs, settings=None):
    r = wait_for(server, server.post("/api/runs", json={"step": step, "inputs": inputs, "settings": settings or {}}).json()["id"], timeout=900)
    logs = [e["data"] for e in server.get(f"/api/runs/{r['id']}/events").json() if e["kind"] == "log"]
    assert r["status"] == "succeeded", (r["error"], logs[-4:])
    return r


def block(server, run_):
    return server.get(f"/api/blocks/{run_['outputs'][0]}").json()


def test_checker_and_steps():
    from workbench.families import reasoning as R

    assert R.check("<think>so</think> The answer is $\\boxed{\\frac{1}{2}}$.", "0.5")
    assert R.check("<think>x</think>\\boxed{1/2}", "We get $\\boxed{\\dfrac12}$")
    assert not R.check("<think>never closed", "5")
    assert not R.check("<think>x</think>\\boxed{3}", "5")
    assert R.majority(["1/2", "0.5", "3"]) in ("1/2", "0.5")
    think = "First idea here.\n\nSecond.\n\nWait, that's wrong.\n\nFix it."
    count = lambda s: len(s.split())
    assert len(R.step_ends(think, "paragraphs", 0, count)) == 4
    assert len(R.step_ends(think, "at_turns", 0, count)) == 2
    ends = R.step_ends(think, "merged", 4, count)
    assert ends[-1] == len(think) and all(count(think[a:b]) >= 2 for a, b in zip([0] + ends, ends))


def test_research_chain(server):
    imp = run(server, "import", {}, {"repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "what": "weights"})
    model = imp["outputs"][0]
    lines = [json.dumps({"problem": f"What is {a} + {b}? Put the answer in \\boxed{{}}.", "answer": str(a + b)})
             for a, b in [(1, 1), (2, 3), (4, 4), (10, 5), (7, 2), (3, 3), (6, 1), (9, 9), (12, 8), (5, 5), (8, 3), (2, 2)]]
    probs = server.post("/api/blocks/upload", files={"file": ("sums.jsonl", "\n".join(lines).encode())}).json()
    assert probs["attrs"]["format"] == "chat"

    fast = {"max_tokens": 48, "temperature": 0.8, "batch_size": 16}
    solve = block(server, run(server, "solve", {"model": model, "problems": probs["id"]},
                              {"samples": 4, "thinking": False, **fast}))
    a = solve["attrs"]
    assert a["format"] == "traces" and a["rows"] == 48 and a["samples"] == 4 and 0 <= a["accuracy"] <= 1
    prev = server.get(f"/api/blocks/{solve['id']}/preview").json()["traces"]
    assert len(prev) == 48 and "correct" in prev[0]

    split = block(server, run(server, "split_steps", {"traces": solve["id"]}, {"method": "merged", "min_tokens": 6}))
    assert split["attrs"]["format"] == "steps" and "paragraphs" in split["attrs"]["compare"]
    view = server.get(f"/api/blocks/{split['id']}/trace/0").json()
    assert view["steps"] and "text" in view["steps"][0]

    lab = block(server, run(server, "label_steps", {"model": model, "traces": split["id"]},
                            {"which": "all", "root_rollouts": 4, "step_rollouts": 3, "confirm_rollouts": 2, "stride": 1, **fast}))
    assert lab["attrs"]["format"] == "labeled" and sum(lab["attrs"]["buckets"].values()) == lab["attrs"]["labelled"]
    labelled = server.get(f"/api/blocks/{lab['id']}/trace/0").json()
    assert labelled["p0"] is not None

    acts = block(server, run(server, "record_activations", {"model": model, "traces": lab["id"]}, {"layers": "50,100"}))
    assert acts["type"] == "activations" and len(acts["attrs"]["layers"]) == 2 and acts["attrs"]["d_model"] == 576

    det = block(server, run(server, "train_detector", {"activations": acts["id"]},
                            {"target": "trace_fails", "features": "transition", "epochs": 30}))
    res = det["attrs"]["results"]
    assert set(res) == {"detector", "confidence", "position"}
    assert res["detector"]["auroc"] is None or 0 <= res["detector"]["auroc"] <= 1

    sim = block(server, run(server, "simulate_rollback", {"detector": det["id"], "activations": acts["id"]}, {"rates": "0.25\n0.5"}))
    s = sim["attrs"]["simulation"]
    assert set(s["policies"]) == {"detector", "confidence", "position", "random"} and len(s["policies"]["random"]) == 2

    roll = block(server, run(server, "solve_rollback", {"model": model, "problems": probs["id"], "detector": det["id"]},
                             {"trigger": "detector", "threshold": 0.0, "retry": "ban+repel", "max_problems": 3,
                              "method": "merged", "min_tokens": 6, "thinking": False, "max_tokens": 48}))
    ra = roll["attrs"]
    assert ra["rows"] == 3 and ra["mean_tokens_total"] >= ra["mean_tokens"]
    assert ra["mean_rollbacks"] > 0  # threshold 0 fires at every step end, until the retry limits

    rnd = block(server, run(server, "solve_rollback", {"model": model, "problems": probs["id"]},
                            {"trigger": "random", "random_rate": 0.5, "max_problems": 3, "thinking": False, "max_tokens": 48,
                             "min_tokens": 6}))
    par = block(server, run(server, "accuracy_vs_tokens", {"a": solve["id"], "b": roll["id"], "c": rnd["id"]}))
    p = par["attrs"]["pareto"]
    assert p["problems"] == 3 and len(p["series"]) == 3
    assert [pt["attempts"] for pt in p["series"][0]["points"]] == [1, 2, 4]


def test_rollback_leaves_no_trace():
    """After erasing tokens from the cache, the next prediction matches a fresh run on the kept text exactly."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    keep = tok("The capital of France is Paris. The capital of Italy", return_tensors="pt")["input_ids"]
    junk = tok(" is Berlin, which is wrong and should be forgotten", return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        fresh = m(input_ids=keep).logits[0, -1]
        cache = DynamicCache()
        m(input_ids=torch.cat([keep, junk], 1), past_key_values=cache, use_cache=True)
        drop = cache.get_seq_length() - (keep.shape[1] - 1)
        cache.crop(-drop)
        again = m(input_ids=keep[:, -1:], past_key_values=cache, use_cache=True).logits[0, -1]
        # and generation continues at the right positions afterwards
        nxt = again.argmax().view(1, 1)
        step2 = m(input_ids=nxt, past_key_values=cache, use_cache=True).logits[0, -1]
        fresh2 = m(input_ids=torch.cat([keep, nxt], 1)).logits[0, -1]
    assert torch.allclose(fresh, again, atol=1e-4)
    assert torch.allclose(step2, fresh2, atol=1e-4)


def test_download_then_upload_restores_the_block(server):
    lines = "\n".join(json.dumps({"problem": f"{i}+1?", "answer": str(i + 1)}) for i in range(3))
    b = server.post("/api/blocks/upload", files={"file": ("p.jsonl", lines.encode())}).json()
    z = server.get(f"/api/blocks/{b['id']}/download").content
    back = server.post("/api/blocks/upload", files={"file": ("p.zip", z)}).json()
    assert back["id"] != b["id"] and back["type"] == "dataset" and back["name"] == b["name"]
    assert back["attrs"] == b["attrs"] and back["source"].get("uploaded")
    assert server.get(f"/api/blocks/{back['id']}/preview").json()["rows"]
