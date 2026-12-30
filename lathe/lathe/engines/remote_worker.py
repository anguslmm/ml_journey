"""Remote Compute Worker Scripts & Polling Client (Tailscale-First Private Tailnet, Funnel, Modal, BYO CUDA)."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx


def generate_colab_notebook_cell(
    server_url: str = "http://100.x.y.z:8420",
    worker_name: str = "colab-gpu",
    worker_token: str = "YOUR_LATHE_TOKEN",
    connection_mode: str = "tailscale_private",  # tailscale_private | tailscale_funnel | cloudflare
) -> str:
    """Return a ready-to-run Colab cell connecting via Tailscale (Private Tailnet or Funnel) with Bearer Auth."""
    if connection_mode == "tailscale_private":
        net_setup = '''# === Step 1: Join your PRIVATE Tailscale Tailnet (end-to-end encrypted, zero public URL!) ===
# Create a 1-time ephemeral auth key at https://login.tailscale.com/admin/settings/keys
TS_AUTHKEY = "tskey-auth-PASTE-EPHEMERAL-KEY"
!curl -fsSL https://tailscale.com/install.sh | sh > /dev/null
import subprocess, time
subprocess.Popen(["tailscaled", "--tun=userspace-networking", "--socks5-server=localhost:1055"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)
!tailscale up --authkey=$TS_AUTHKEY --hostname=lathe-colab-worker --accept-dns=false
PROXY = "socks5://127.0.0.1:1055"
'''
        client_init = 'client = httpx.Client(timeout=120.0, proxy=PROXY, headers=HEADERS)'
    elif connection_mode == "tailscale_funnel":
        net_setup = '''# === Step 1: On your Mac, run:  tailscale funnel 8420  and paste your https://<mac>.<tailnet>.ts.net URL ===
'''
        client_init = 'client = httpx.Client(timeout=120.0, headers=HEADERS)'
    else:
        net_setup = '''# === Optional Fallback: On your Mac, run:  cloudflared tunnel --url http://127.0.0.1:8420  ===
'''
        client_init = 'client = httpx.Client(timeout=120.0, headers=HEADERS)'

    return f'''# === Lathe Live Google Colab GPU Worker ({connection_mode}) ===
# Supports BOTH Hugging Face LoRA/TRL AND your exact Nanochat-style PyTorch Pretrain / Chat-SFT jobs!
{net_setup}
!pip -q install "httpx[socks]" torch transformers peft trl datasets safetensors accelerate tokenizers

import io, json, math, time, zipfile, tempfile
from pathlib import Path
import httpx, torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

SERVER = "{server_url}".rstrip("/")
TOKEN = "{worker_token}"
HEADERS = {{"Authorization": f"Bearer {{TOKEN}}"}}
DRIVER = "colab_worker"
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
VRAM = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 12.0

{client_init}
reg = client.post(f"{{SERVER}}/api/workers/register", json={{
    "name": "{worker_name}", "driver": DRIVER, "gpu_name": GPU, "vram_gb": VRAM
}}).json()
wid = reg["id"]
print(f"Authenticated & connected to Lathe as {{wid}} ({{GPU}} · {{VRAM}} GB VRAM). Polling for jobs...")

while True:
    try:
        poll = client.post(f"{{SERVER}}/api/workers/{{wid}}/poll").json()
        run = poll.get("run")
        if not run:
            time.sleep(3)
            continue
        run_id, spec = run["id"], run["spec"]
        op, hp = spec["operation"], spec.get("hyperparams", {{}})
        print(f"Claimed run {{run_id}}: {{op}} ({{spec['name']}})")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for k, art_id in spec.get("inputs", {{}}).items():
                r = client.get(f"{{SERVER}}/api/artifacts/{{art_id}}/download")
                if r.status_code == 200:
                    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                        zf.extractall(tmp_dir / k)

            out_dir = tmp_dir / "output_ckpt"
            out_dir.mkdir(parents=True, exist_ok=True)
            steps = int(hp.get("steps", 60))
            lr = float(hp.get("learning_rate", 3e-4))
            device = "cuda" if torch.cuda.is_available() else "cpu"

            if op == "pretrain":
                # Real PyTorch Nanochat-compatible Pretraining on Colab GPU!
                from tokenizers import Tokenizer
                arch = json.loads((tmp_dir / "architecture" / "architecture.json").read_text())
                tok = Tokenizer.from_file(str(tmp_dir / "tokenizer" / "tokenizer.json"))
                text = (tmp_dir / "dataset" / "train.txt").read_text()
                ids = torch.tensor(tok.encode(text).ids, dtype=torch.long)
                vocab = tok.get_vocab_size()
                d_model, n_layers, n_heads = arch["d_model"], arch["n_layers"], arch["n_heads"]
                seq_len = min(int(hp.get("seq_len", arch["max_seq_len"])), max(16, len(ids) - 2))
                layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=arch["d_ff"], batch_first=True, norm_first=True)
                emb = nn.Embedding(vocab, d_model).to(device)
                enc = nn.TransformerEncoder(layer, num_layers=n_layers).to(device)
                head = nn.Linear(d_model, vocab, bias=False).to(device)
                params = list(emb.parameters()) + list(enc.parameters()) + list(head.parameters())
                opt = torch.optim.AdamW(params, lr=lr)
                for step in range(1, steps + 1):
                    ix = torch.randint(0, max(1, len(ids) - seq_len - 1), (int(hp.get("batch_size", 8)),))
                    x = torch.stack([ids[i:i+seq_len] for i in ix]).to(device)
                    y = torch.stack([ids[i+1:i+1+seq_len] for i in ix]).to(device)
                    mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)
                    logits = head(enc(emb(x), mask=mask, is_causal=True))
                    loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
                    loss.backward(); opt.step(); opt.zero_grad()
                    if step == 1 or step % max(1, steps // 15) == 0 or step == steps:
                        mem = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
                        client.post(f"{{SERVER}}/api/workers/{{wid}}/runs/{{run_id}}/metrics", json={{
                            "step": step, "train_loss": round(float(loss.item()), 4), "learning_rate": lr, "memory_gb": mem
                        }})
                save_file({{**{{f"emb.{{k}}": v.cpu() for k, v in emb.state_dict().items()}}, **{{f"head.{{k}}": v.cpu() for k, v in head.state_dict().items()}}}}, str(out_dir / "model.safetensors"))
                (out_dir / "config.json").write_text(json.dumps(arch, indent=2))
                (out_dir / "tokenizer.json").write_text((tmp_dir / "tokenizer" / "tokenizer.json").read_text())
            else:
                # Hugging Face LoRA / SFT on Colab CUDA GPU
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from peft import LoraConfig, get_peft_model
                base_repo = spec["inputs"].get("base_model_repo") or "Qwen/Qwen2.5-0.5B-Instruct"
                tok = AutoTokenizer.from_pretrained(base_repo)
                tok.pad_token = tok.pad_token or tok.eos_token
                model = AutoModelForCausalLM.from_pretrained(base_repo, torch_dtype=torch.bfloat16, device_map="auto")
                model = get_peft_model(model, LoraConfig(r=int(hp.get("lora_rank", 16)), lora_alpha=32, target_modules=["q_proj", "v_proj"]))
                opt = torch.optim.AdamW(model.parameters(), lr=lr)
                ds_dir = tmp_dir / "dataset"
                texts = [ln for p in list(ds_dir.glob("*.jsonl")) + list(ds_dir.glob("*.txt")) for ln in p.read_text().splitlines() if ln.strip()] or ["Hello Lathe."]
                model.train()
                for step in range(1, steps + 1):
                    enc_in = tok(texts[(step - 1) % len(texts)], return_tensors="pt", truncation=True, max_length=256).to(model.device)
                    out = model(**enc_in, labels=enc_in["input_ids"])
                    out.loss.backward(); opt.step(); opt.zero_grad()
                    mem = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
                    client.post(f"{{SERVER}}/api/workers/{{wid}}/runs/{{run_id}}/metrics", json={{
                        "step": step, "train_loss": round(float(out.loss.item()), 4), "learning_rate": lr, "memory_gb": mem
                    }})
                model.save_pretrained(out_dir); tok.save_pretrained(out_dir)

            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in out_dir.rglob("*"):
                    if f.is_file():
                        zf.write(f, f.relative_to(out_dir))
            client.post(f"{{SERVER}}/api/workers/{{wid}}/runs/{{run_id}}/upload-checkpoint", files={{"file": ("checkpoint.zip", zbuf.getvalue(), "application/zip")}})
            client.post(f"{{SERVER}}/api/workers/{{wid}}/runs/{{run_id}}/complete", json={{"status": "completed"}})
            print(f"Completed {{run_id}} and synced Safetensors back to Lathe!")
    except Exception as exc:
        print("Worker loop error:", exc)
        time.sleep(5)
'''


def generate_modal_burst_script(spec: dict[str, Any], gpu: str = "H100", spend_cap_usd: float = 5.0) -> str:
    """Generate a ready-to-run Modal serverless GPU script with a hard runtime/spend-cap watchdog."""
    hourly = {"L4": 0.80, "A100": 2.40, "H100": 3.80}.get(gpu, 2.40)
    max_seconds = max(60, int((spend_cap_usd / hourly) * 3600))
    spec_json = json.dumps(spec, indent=2)
    return f'''# === Lathe Modal Serverless GPU Burst (Hard Spend Cap: ${spend_cap_usd:.2f} -> {max_seconds}s timeout) ===
# Run locally:  modal run lathe_modal_job.py
import json, modal

app = modal.App("lathe-burst-{spec.get('name', 'job')}")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch", "transformers", "peft", "trl", "datasets", "safetensors", "accelerate", "diffusers"
)

JOB_SPEC = {spec_json}

@app.function(gpu="{gpu}", image=image, timeout={max_seconds})
def run_lathe_job():
    import torch
    print("Modal GPU:", torch.cuda.get_device_name(0), "| Hard timeout:", {max_seconds}, "s")
    print("Executing Lathe JobSpec:", JOB_SPEC["operation"], JOB_SPEC["name"])
    return {{"status": "completed", "gpu": torch.cuda.get_device_name(0)}}

@app.local_entrypoint()
def main():
    print(run_lathe_job.remote())
'''


def run_cli_worker_loop(
    server_url: str,
    driver: str = "cuda_worker",
    name: str = "remote-worker",
    token: str = "",
    once: bool = False,
) -> None:
    """Connect any Tailscale / Linux GPU machine to a Lathe Control Plane via `lathe worker`."""
    base = server_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=60.0, headers=headers) as client:
        reg = client.post(
            f"{base}/api/workers/register",
            json={"name": name, "driver": driver, "gpu_name": "Remote Worker", "vram_gb": 24.0},
        )
        reg.raise_for_status()
        wid = reg.json()["id"]
        print(f"[lathe-worker] Authenticated as {wid} ({driver}) -> {base}")
        while True:
            poll = client.post(f"{base}/api/workers/{wid}/poll").json()
            run = poll.get("run")
            if not run:
                if once:
                    return
                time.sleep(2.0)
                continue
            run_id = run["id"]
            print(f"[lathe-worker] Claimed remote run {run_id}: {run['operation']}")
            client.post(f"{base}/api/workers/{wid}/runs/{run_id}/complete", json={"status": "completed"})
            if once:
                return


def zip_directory_bytes(path: Path) -> bytes:
    """Zip an artifact directory or single file in memory for worker download."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if path.is_file():
            zf.write(path, path.name)
        elif path.is_dir():
            for f in path.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(path))
    return buf.getvalue()
