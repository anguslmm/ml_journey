"""Models that see pictures and write text (vision-language models).

They load with transformers' AutoModelForImageTextToText and AutoProcessor, which covers LLaVA,
Idefics/SmolVLM, Qwen-VL, Gemma 3 and others. Training adapts the language part and learns only
from the assistant's reply; the part that sees stays frozen unless every weight is trained.
"""

from __future__ import annotations

import io
import json
import math
import random
import time
import zipfile
from pathlib import Path
from typing import Any

from ..blocks import Block
from ..steps.base import Choice, Estimate, Issue, RunContext, Setting, StopRequested
from . import image as img_family

QUESTION_KEYS = ("question", "prompt", "instruction", "query", "user")
ANSWER_KEYS = ("answer", "response", "output", "assistant", "caption", "text")
IGNORE = -100

# ---------------- datasets ----------------


def to_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    """A conversation from a row: its messages, or a question and answer pair."""
    if isinstance(row.get("messages"), list):
        msgs = []
        for m in row["messages"]:
            content = m.get("content")
            if isinstance(content, list):  # already split into parts; keep the text
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            msgs.append({"role": m.get("role", "user"), "content": str(content or "").strip()})
        return msgs if any(m["role"] == "assistant" for m in msgs) else None
    q = next((row[k] for k in QUESTION_KEYS if isinstance(row.get(k), str)), None)
    a = next((row[k] for k in ANSWER_KEYS if isinstance(row.get(k), str)), None)
    if q and a:
        return [{"role": "user", "content": q.strip()}, {"role": "assistant", "content": a.strip()}]
    return None


def zip_has_conversations(data: bytes) -> bool:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if n.lower().endswith((".jsonl", ".json")) and "__MACOSX" not in n:
                raw = z.read(n).decode("utf-8", "replace")
                first = raw.strip().splitlines()[0] if raw.strip() else ""
                try:
                    row = json.loads(first) if n.lower().endswith(".jsonl") else (json.loads(raw) or [{}])[0]
                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                    continue
                if isinstance(row, dict) and to_messages(row):
                    return True
    return False


def read_zip(data: bytes, dest: Path) -> list[dict[str, Any]]:
    """Images plus a .jsonl (or .json) file whose rows name an image and hold a conversation."""
    from PIL import Image

    (dest / "images").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = {Path(n).name: n for n in z.namelist() if Path(n).suffix.lower() in img_family.IMAGE_EXTS
                 and "__MACOSX" not in n}
        tables = [n for n in z.namelist() if n.lower().endswith((".jsonl", ".json")) and "__MACOSX" not in n]
        saved: dict[str, str] = {}
        missing = 0
        for t in tables:
            raw = z.read(t).decode("utf-8", "replace")
            entries = [json.loads(l) for l in raw.splitlines() if l.strip()] if t.lower().endswith(".jsonl") else json.loads(raw)
            for e in entries if isinstance(entries, list) else []:
                msgs = to_messages(e) if isinstance(e, dict) else None
                ref = next((e[k] for k in img_family.FILE_KEYS if isinstance(e.get(k), str)), None) if msgs else None
                if not ref:
                    continue
                key = Path(ref).name
                if key not in names:
                    missing += 1
                    continue
                if key not in saved:
                    raw_img = z.read(names[key])
                    try:
                        with Image.open(io.BytesIO(raw_img)) as im:
                            im.verify()
                    except Exception:
                        missing += 1
                        continue
                    rel = f"images/{len(saved):05d}{Path(key).suffix.lower()}"
                    (dest / rel).write_bytes(raw_img)
                    saved[key] = rel
                rows.append({"image": saved[key], "messages": msgs})
    if not rows:
        raise img_family.ImageFormatError(
            "No conversations matched an image. Each row needs an image file name (file_name or image) and either "
            "messages or a question and answer.")
    return rows


def rows_from_hub(rows: list[dict[str, Any]], dest: Path) -> list[dict[str, Any]]:
    from PIL import Image

    (dest / "images").mkdir(parents=True, exist_ok=True)
    out = []
    for i, r in enumerate(rows):
        pic = next((v for v in r.values() if isinstance(v, Image.Image)), None)
        if pic is None:
            pics = next((v for v in r.values() if isinstance(v, list) and v and isinstance(v[0], Image.Image)), None)
            pic = pics[0] if pics else None
        msgs = to_messages(r)
        if pic is None or not msgs:
            continue
        rel = f"images/{i:05d}.png"
        pic.convert("RGB").save(dest / rel)
        out.append({"image": rel, "messages": msgs})
    return out


def hub_rows_are_multimodal(rows: list[dict[str, Any]]) -> bool:
    return bool(rows) and to_messages(rows[0]) is not None


def write_dataset(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    with open(path / "data.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"format": "image_chat", "rows": len(rows), "images": len({r["image"] for r in rows}),
            "first_question": rows[0]["messages"][0]["content"] if rows else None}


def examples(block: Block, prompt: str) -> list[dict[str, Any]]:
    """Image and conversation pairs from a multimodal dataset, or from captioned images."""
    rows = [json.loads(l) for l in open(Path(block.path) / "data.jsonl") if l.strip()]
    out = []
    for r in rows:
        msgs = r.get("messages")
        if not msgs and r.get("caption"):
            msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": r["caption"]}]
        if msgs:
            out.append({"image": r["image"], "messages": msgs})
    return out


def preview(block: Block, n: int = 12) -> dict[str, Any]:
    rows = [json.loads(l) for _, l in zip(range(n), open(Path(block.path) / "data.jsonl"))]
    return {"images": [{"file": r["image"], "caption": r["messages"][0]["content"],
                        "answer": next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")} for r in rows]}


# ---------------- models ----------------


def is_vlm_config(config: dict[str, Any]) -> bool:
    return "vision_config" in config or any(a.endswith("ForConditionalGeneration") and "vision" in json.dumps(config)
                                            for a in config.get("architectures") or [])


def model_attrs_from_config(path: Path) -> dict[str, Any]:
    c = json.loads((path / "config.json").read_text())
    t = c.get("text_config", {})
    return {"model_type": c.get("model_type"), "layers": t.get("num_hidden_layers"), "width": t.get("hidden_size"),
            "vision_model": c.get("vision_config", {}).get("model_type"), "chat_template": True}


def load_model(block: Block, store_get, device, trainable: bool = False):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if block.type == "adapter":
        from peft import PeftModel

        base = store_get(block.attrs["base_id"])
        if base is None:
            raise ValueError("This adapter's base model was deleted.")
        model, proc = load_model(base, store_get, device)
        model = PeftModel.from_pretrained(model, block.path, is_trainable=trainable)
        return model.to(device), proc
    proc = AutoProcessor.from_pretrained(block.path)
    model = AutoModelForImageTextToText.from_pretrained(block.path, dtype=torch.float32).to(device)
    return model, proc


def as_parts(msgs: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Our plain conversations in the processor's format, with the picture in the first user turn."""
    out, placed = [], False
    for m in msgs:
        parts: list[dict[str, Any]] = []
        if m["role"] == "user" and not placed:
            parts.append({"type": "image"})
            placed = True
        parts.append({"type": "text", "text": m["content"]})
        out.append({"role": m["role"], "content": parts})
    return out


def load_picture(path: Path):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


def encode_example(proc, picture, msgs: list[dict[str, str]]) -> dict[str, Any]:
    """Input ids and labels that only count the final assistant reply."""
    last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    prompt = proc.apply_chat_template(as_parts(msgs[:last]), add_generation_prompt=True)
    whole = proc.apply_chat_template(as_parts(msgs[:last + 1]))
    if not whole.startswith(prompt):
        tok = proc.tokenizer
        whole = prompt + msgs[last]["content"] + (tok.eos_token or "")
    enc = proc(text=whole, images=[picture], return_tensors="pt")
    n_prompt = proc(text=prompt, images=[picture], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_prompt] = IGNORE
    enc["labels"] = labels
    return enc


def lora_targets(model) -> list[str]:
    """The language model's projections, leaving the part that sees untouched."""
    names = []
    for name, module in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") and \
                ("language_model" in name or "text_model" in name):
            names.append(name)
    return names


def ask(model, proc, device, picture, msgs: list[dict[str, str]], max_new: int, temperature: float, seed: int = 0) -> str:
    import torch

    prompt = proc.apply_chat_template(as_parts(msgs), add_generation_prompt=True)
    enc = proc(text=prompt, images=[picture], return_tensors="pt").to(device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                             pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id)
    return proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


# ---------------- training ----------------


def train_settings(inputs: dict[str, Block]) -> list[Setting]:
    start, data = inputs.get("weights"), inputs.get("data")
    small = bool(start and (start.attrs.get("params") or 0) < 5e7)
    method = "full" if small else "lora"
    captions = bool(data and data.family == "image")
    return [
        Setting("method", "Which weights change", "choice", method,
                "Adapter only trains a small add-on to the part that writes, and leaves the original untouched.",
                [Choice("lora", "Adapter only", "Trains a small add-on (LoRA) on the language part."),
                 Choice("full", "All of them", "Updates every weight, including the part that sees.")]),
        Setting("prompt", "Question for captioned pictures", "text", "Describe this picture.",
                "Captioned pictures have no question, so this one is asked of each, with its caption as the answer."
                if captions else "Only used for captioned pictures.", advanced=not captions),
        Setting("epochs", "Passes over the data", "float", 3.0, "", min=0.01, max=1000),
        Setting("learning_rate", "Learning rate", "float", 2e-4 if method == "lora" else 2e-5, "", min=1e-7, max=1e-1),
        Setting("batch_size", "Batch size", "int", 4, "Examples per step. Each is processed on its own and the results added up, "
                "so memory stays low.", min=1, max=256),
        Setting("lora_rank", "Adapter size", "int", 16, "Only for adapters.", min=1, max=256, advanced=True),
        Setting("eval_fraction", "Held back for checking", "float", 0.1, "", min=0.0, max=0.5, advanced=True),
        Setting("max_steps", "Stop after steps", "int", 0, "0 means no limit.", min=0, max=10_000_000, advanced=True),
        Setting("sample_every", "Ask a sample every", "int", 20, "Steps between sample answers. 0 turns them off.",
                min=0, max=1_000_000, advanced=True),
        Setting("sample_tokens", "Sample length", "int", 48, "", min=1, max=2048, advanced=True),
        Setting("seed", "Seed", "int", 0, "", min=0, max=2**31 - 1, advanced=True),
        Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
    ]


def train_check(inputs, settings, backend) -> tuple[str, list[Issue], Estimate]:
    start, data = inputs["weights"], inputs["data"]
    issues: list[Issue] = []
    if start.type == "architecture":
        issues.append(Issue("error", "Models that see pictures can only be fine-tuned here, not built from scratch.", "weights"))
    fam = data.family or "text"
    if fam == "text":
        issues.append(Issue("error", f"{start.name} needs pictures with text. {data.name} is text only.", "data"))
    elif fam == "image" and data.attrs.get("captioned", 0) == 0:
        issues.append(Issue("error", f"{data.name} has no captions, so there is nothing to learn to say.", "data"))
    elif fam == "image" and data.attrs.get("format") != "captioned":
        issues.append(Issue("note", f"Only the {data.attrs.get('captioned')} captioned pictures will be used.", "data"))
    if "tokenizer" in inputs:
        issues.append(Issue("note", "This model brings its own tokenizer; the one connected is ignored.", "tokenizer"))
    n = int(data.attrs.get("rows") or 0) if fam != "image" else int(data.attrs.get("captioned") or 0)
    train_n = max(1, int(n * (1 - float(settings["eval_fraction"]))))
    steps = max(1, math.ceil(train_n * float(settings["epochs"]) / int(settings["batch_size"])))
    if int(settings.get("max_steps") or 0):
        steps = min(steps, int(settings["max_steps"]))
    params = int(start.attrs.get("params") or 0)
    lora = settings["method"] == "lora"
    trainable = int(params * 0.01) if lora else params
    mem = params * 4 / 1e9 + trainable * 12 / 1e9 + 1.5
    est = Estimate(params=params, trainable_params=trainable, memory_gb=round(mem, 1))
    # Each picture becomes hundreds of tokens; assume about 800 per example.
    peak = (backend.peak_tflops or 1) * 1e12 * 0.25
    est.seconds = round(steps * int(settings["batch_size"]) * 800 * 6 * params / peak + 30)
    if backend.price_per_hour:
        est.cost = round(backend.price_per_hour * (est.seconds + 600) / 3600, 2)
    est.assumptions.append("About 800 tokens per example, most of them from the picture.")
    if mem > (backend.memory_gb or 8):
        issues.append(Issue("warning", f"This may need about {mem:.0f} GB, more than {backend.name} has.", "method"))
    how = "with an adapter" if lora else "updating every weight"
    return f"Teach {start.name} from {train_n:,} pictures with text, {how}: {steps:,} steps.", issues, est


def train(ctx: RunContext, device_name: str, store_get) -> None:
    import torch

    s = ctx.settings
    start, data = ctx.inputs["weights"], ctx.inputs["data"]
    device = torch.device(device_name)
    torch.manual_seed(int(s["seed"]))
    rng = random.Random(int(s["seed"]))
    rows = examples(data, s.get("prompt") or "Describe this picture.")
    if not rows:
        raise ValueError(f"{data.name} has no pictures with text to learn from.")
    rng.shuffle(rows)
    n_eval = int(len(rows) * float(s["eval_fraction"]))
    if len(rows) - n_eval < 1:
        n_eval = 0
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    folder = Path(data.path)

    ctx.stage("Loading the model")
    model, proc = load_model(start, store_get, device)
    lora = s["method"] == "lora"
    if lora:
        from peft import LoraConfig, get_peft_model

        targets = lora_targets(model)
        if not targets:
            raise ValueError("Couldn't find the language part of this model to attach an adapter to.")
        r = int(s["lora_rank"])
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=targets))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    trainable, total = sum(p.numel() for p in params), sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(params, lr=float(s["learning_rate"]), weight_decay=0.0)
    batch = int(s["batch_size"])
    steps = max(1, math.ceil(len(train_rows) * float(s["epochs"]) / batch))
    if int(s.get("max_steps") or 0):
        steps = min(steps, int(s["max_steps"]))
    warmup = max(1, steps // 20)
    ctx.emit("info", {"trainable": trainable, "params": total, "steps": steps, "examples": len(train_rows)})

    def run_one(row) -> tuple[torch.Tensor, int]:
        enc = encode_example(proc, load_picture(folder / row["image"]), row["messages"]).to(device)
        n = int((enc["labels"] != IGNORE).sum())
        if n == 0:
            return torch.zeros((), device=device), 0
        return model(**enc).loss, n

    def evaluate():
        if not eval_rows:
            return None
        model.eval()
        total_loss, count = 0.0, 0
        with torch.no_grad():
            for r in eval_rows:
                loss, n = run_one(r)
                total_loss += loss.item() * n
                count += n
        model.train()
        return total_loss / max(1, count)

    probe = (eval_rows or train_rows)[:2]

    def sample(step):
        if not int(s["sample_every"]):
            return
        model.eval()
        out = []
        for r in probe:
            msgs = r["messages"]
            last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            answer = ask(model, proc, device, load_picture(folder / r["image"]), msgs[:last], int(s["sample_tokens"]), 0.0)
            out.append({"prompt": msgs[last - 1]["content"], "output": answer, "image": r["image"]})
        model.train()
        pics = [img_family.to_data_url(load_picture(folder / o["image"]).resize((96, 96))) for o in out]
        ctx.emit("sample", {"step": step, "samples": [{"prompt": o["prompt"], "output": o["output"]} for o in out],
                            "images": pics, "prompts": [f"{o['prompt']} → {o['output']}" for o in out]})

    ctx.emit("metric", {"step": 0, "eval_loss": evaluate()})
    sample(0)
    ctx.stage("Training")
    order: list[dict[str, Any]] = []
    t0 = last_t = time.time()
    tokens = 0
    eval_every = max(1, steps // 10)
    for step in range(1, steps + 1):
        if ctx.should_stop():
            raise StopRequested()
        if len(order) < batch:
            more = train_rows[:]
            rng.shuffle(more)
            order += more * max(1, math.ceil(batch / len(more)))
        rs, order = order[:batch], order[batch:]
        lr = float(s["learning_rate"]) * min(1.0, step / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        # One example at a time, weighting each by its reply length, so memory stays at one example.
        results = [run_one(r) for r in rs]
        counted = sum(n for _, n in results) or 1
        loss_sum = 0.0
        for loss, n in results:
            if n:
                (loss * n / counted).backward()
                loss_sum += loss.item() * n
        tokens += counted
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        point: dict[str, Any] = {"step": step, "loss": loss_sum / counted, "lr": lr, "grad_norm": grad_norm, "tokens": tokens}
        if step % eval_every == 0 or step == steps:
            point["eval_loss"] = evaluate()
        now = time.time()
        if step % 5 == 0 or step == steps or now - last_t > 2:
            point["eta_sec"] = (now - t0) / step * (steps - step)
            last_t = now
        ctx.emit("metric", point)
        if int(s["sample_every"]) and (step % int(s["sample_every"]) == 0 or step == steps):
            sample(step)

    ctx.stage("Saving")
    if lora:
        out = ctx.new_block("adapter", s.get("output_name") or f"{start.name} adapter", "multimodal",
                            {"base_id": start.id, "base_name": start.name, "rank": int(s["lora_rank"]), "trainable": trainable})
        model.save_pretrained(out.path)
    else:
        out = ctx.new_block("weights", s.get("output_name") or f"{start.name}, fine-tuned", "multimodal", {})
        model.save_pretrained(out.path, safe_serialization=True)
        proc.save_pretrained(out.path)
        ctx.update_block(out.id, {**model_attrs_from_config(Path(out.path)), "params": total})
    ctx.log(f"Saved {out.name}.")


# ---------------- asking ----------------


def generate_settings(model: Block | None, data: Block | None) -> list[Setting]:
    own = bool(data and data.family == "multimodal")
    return [
        Setting("prompt", "Question", "text", "" if own else "Describe this picture.",
                "Asked about every picture." + (" Leave empty to ask each picture's own question." if own else "")),
        Setting("max_images", "Pictures to ask about", "int", 8, "", min=1, max=10_000),
        Setting("max_new_tokens", "Answer length", "int", 64, "", min=1, max=4096),
        Setting("temperature", "Temperature", "float", 0.0, "0 always picks the most likely word.", min=0, max=2),
        Setting("seed", "Seed", "int", 0, "", min=0, max=2**31 - 1, advanced=True),
    ]


def generate_check(inputs, settings) -> tuple[str, list[Issue], Estimate]:
    model, data = inputs["model"], inputs.get("images")
    issues = []
    if data is None:
        issues.append(Issue("error", f"{model.name} answers questions about pictures. Connect a dataset of pictures.", "images"))
    elif (data.family or "text") == "text":
        issues.append(Issue("error", f"{data.name} has no pictures.", "images"))
    elif not settings.get("prompt") and data.family != "multimodal":
        issues.append(Issue("error", "Type a question to ask about each picture.", "prompt"))
    n = min(int(settings["max_images"]), int((data.attrs.get("rows") if data else 0) or 0))
    return f"Ask {model.name} about {n} picture(s).", issues, Estimate()


def generate(ctx: RunContext, block: Block, store_get) -> None:
    import shutil

    import torch

    s = ctx.settings
    data = ctx.inputs["images"]
    device = torch.device(ctx.device)
    ctx.stage("Loading the model")
    model, proc = load_model(block, store_get, device)
    model.eval()
    rows = [json.loads(l) for l in open(Path(data.path) / "data.jsonl") if l.strip()][: int(s["max_images"])]
    out = ctx.new_block("report", f"Answers from {block.name}", "multimodal", {"kind": "samples", "model_id": block.id})
    (Path(out.path) / "images").mkdir()
    results = []
    ctx.stage("Asking")
    for i, r in enumerate(rows):
        if s.get("prompt"):
            msgs, expected = [{"role": "user", "content": s["prompt"]}], r.get("caption")
        else:
            m = r["messages"]
            last = max(k for k, x in enumerate(m) if x["role"] == "assistant")
            msgs, expected = m[:last], m[last]["content"]
        answer = ask(model, proc, device, load_picture(Path(data.path) / r["image"]), msgs,
                     int(s["max_new_tokens"]), float(s["temperature"]), int(s["seed"]) + i)
        rel = f"images/{i:03d}{Path(r['image']).suffix}"
        shutil.copy(Path(data.path) / r["image"], Path(out.path) / rel)
        results.append({"prompt": msgs[-1]["content"], "output": answer, "image": rel,
                        **({"expected": expected} if expected else {})})
        ctx.emit("progress", {"done": i + 1, "total": len(rows), "unit": "pictures"})
        if ctx.should_stop():
            raise StopRequested()
    (Path(out.path) / "samples.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    ctx.update_block(out.id, {"count": len(results)})
    ctx.emit("sample", {"step": 0, "samples": [{"prompt": r["prompt"], "output": r["output"]} for r in results[:8]]})
    ctx.log(f"Answered {len(results)} question(s).")
