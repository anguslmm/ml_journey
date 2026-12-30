"""Image generators: datasets of images, diffusion models, training and sampling.

Every image model is stored as a diffusers pipeline folder (model_index.json plus parts), whether
it was imported or trained here, so one loader covers both:

- Models trained from scratch are unconditional UNets saved as a DDPMPipeline (unet + scheduler).
- Imported text-to-image models (Stable Diffusion 1.x/2.x style) have a VAE, a text encoder,
  a tokenizer, a UNet that reads the text, and a scheduler.
- Adapters are LoRA weights on a text-to-image UNet, saved the way diffusers loads them.
"""

from __future__ import annotations

import base64
import csv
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

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
CAPTION_KEYS = ("text", "caption", "prompt", "description", "sentence")
FILE_KEYS = ("file_name", "image", "file", "filename", "path")
ARCH_DEFAULTS = {"resolution": 32, "width": 64, "levels": 3, "layers_per_block": 2, "attention": True}

# ---------------- datasets ----------------


class ImageFormatError(ValueError):
    pass


def is_image_zip(filename: str, data: bytes) -> bool:
    if not filename.lower().endswith(".zip"):
        return False
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return any(Path(n).suffix.lower() in IMAGE_EXTS for n in z.namelist())


def _captions_from_table(name: str, raw: str) -> dict[str, str]:
    """file name -> caption, from a metadata.jsonl / captions.csv style file."""
    rows: list[dict[str, Any]] = []
    if name.endswith(".jsonl"):
        rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    elif name.endswith(".csv"):
        rows = list(csv.DictReader(io.StringIO(raw)))
    elif name.endswith(".json"):
        loaded = json.loads(raw)
        rows = loaded if isinstance(loaded, list) else [{"file_name": k, "text": v} for k, v in loaded.items()]
    out = {}
    for r in rows:
        f = next((r[k] for k in FILE_KEYS if isinstance(r.get(k), str)), None)
        c = next((r[k] for k in CAPTION_KEYS if isinstance(r.get(k), str)), None)
        if f and c:
            out[Path(f).name] = c.strip()
    return out


def read_image_zip(data: bytes, dest: Path) -> list[dict[str, Any]]:
    """Unpack a zip of images. Captions come from a .txt file beside each image, or from a
    metadata.jsonl / captions.csv / captions.json file listing file names and captions."""
    from PIL import Image

    folder = dest / "images"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n and not Path(n).name.startswith(".")]
        texts = {Path(n).with_suffix("").as_posix(): z.read(n).decode("utf-8", "replace").strip()
                 for n in names if n.lower().endswith(".txt")}
        table: dict[str, str] = {}
        for n in names:
            if Path(n).name.lower().split(".")[0] in ("metadata", "captions", "labels") and Path(n).suffix in (".jsonl", ".csv", ".json"):
                table.update(_captions_from_table(n.lower(), z.read(n).decode("utf-8", "replace")))
        rows, bad = [], []
        for n in sorted(names):
            ext = Path(n).suffix.lower()
            if ext not in IMAGE_EXTS:
                continue
            raw = z.read(n)
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.verify()
            except Exception:
                bad.append(Path(n).name)
                continue
            rel = f"images/{len(rows):05d}{ext}"
            (dest / rel).write_bytes(raw)
            row: dict[str, Any] = {"image": rel}
            caption = texts.get(Path(n).with_suffix("").as_posix()) or table.get(Path(n).name)
            if caption:
                row["caption"] = caption
            rows.append(row)
    if not rows:
        raise ImageFormatError("The zip has no images that could be opened." + (f" Unreadable: {', '.join(bad[:5])}." if bad else ""))
    return rows


def write_image_dataset(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from PIL import Image

    with open(path / "data.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sizes = []
    for r in rows[:200]:
        with Image.open(path / r["image"]) as im:
            sizes.append(im.size)
    captioned = sum(1 for r in rows if r.get("caption"))
    ws, hs = sorted(s[0] for s in sizes), sorted(s[1] for s in sizes)
    return {"format": "captioned" if captioned == len(rows) else "images", "rows": len(rows), "captioned": captioned,
            "width": ws[len(ws) // 2], "height": hs[len(hs) // 2],
            "first_caption": next((r["caption"] for r in rows if r.get("caption")), None)}


def rows_from_hub(rows: list[dict[str, Any]], dest: Path) -> list[dict[str, Any]]:
    """Hugging Face rows holding PIL images: save the images and keep any caption."""
    from PIL import Image

    (dest / "images").mkdir(parents=True, exist_ok=True)
    out = []
    for i, r in enumerate(rows):
        img = next((v for v in r.values() if isinstance(v, Image.Image)), None)
        if img is None:
            continue
        rel = f"images/{i:05d}.png"
        img.convert("RGB").save(dest / rel)
        row: dict[str, Any] = {"image": rel}
        caption = next((r[k] for k in CAPTION_KEYS if isinstance(r.get(k), str)), None)
        if caption:
            row["caption"] = caption
        out.append(row)
    return out


def has_images(rows: list[dict[str, Any]]) -> bool:
    from PIL import Image

    return bool(rows) and any(isinstance(v, Image.Image) for v in rows[0].values())


def load_image_rows(block: Block) -> list[dict[str, Any]]:
    return [json.loads(l) for l in open(Path(block.path) / "data.jsonl") if l.strip()]


def preview(block: Block, n: int = 24) -> dict[str, Any]:
    rows = load_image_rows(block)[:n]
    return {"images": [{"file": r["image"], "caption": r.get("caption")} for r in rows]}


# ---------------- architectures ----------------


def check_arch(a: dict[str, Any]) -> str | None:
    res, w, levels = int(a["resolution"]), int(a["width"]), int(a["levels"])
    if res % (2 ** (levels - 1)):
        return f"The image size must divide evenly by {2 ** (levels - 1)} for {levels} levels."
    if w % 8:
        return "Width must be a multiple of 8."
    return None


def unet_config(a: dict[str, Any]) -> dict[str, Any]:
    a = {**ARCH_DEFAULTS, **a}
    levels, w = int(a["levels"]), int(a["width"])
    channels = [w * m for m in (1, 2, 2, 4, 4, 8, 8)[:levels]]
    down, up = ["DownBlock2D"] * levels, ["UpBlock2D"] * levels
    if a.get("attention") and levels >= 2:
        # Attention is costly at high resolution, so only the two smallest levels get it.
        down[-2:] = ["AttnDownBlock2D"] * 2
        up[:2] = ["AttnUpBlock2D"] * 2
    return {"sample_size": int(a["resolution"]), "in_channels": 3, "out_channels": 3,
            "layers_per_block": int(a["layers_per_block"]), "block_out_channels": channels,
            "down_block_types": down, "up_block_types": up, "norm_num_groups": 8 if w < 32 else 32,
            "attention_head_dim": 8 if w < 64 else 32}


def count_arch_params(a: dict[str, Any]) -> int:
    import torch
    from diffusers import UNet2DModel

    with torch.device("meta"):
        return sum(p.numel() for p in UNet2DModel(**unet_config(a)).parameters())


# ---------------- loading ----------------


def pick_device(name: str):
    import torch

    return torch.device(name)


def model_index(block: Block) -> dict[str, Any]:
    path = Path(block.path) / "model_index.json"
    return json.loads(path.read_text()) if path.exists() else {}


def is_text_to_image(block: Block) -> bool:
    return "text_encoder" in model_index(block)


def load_pipeline(block: Block, store_get, device):
    import torch
    from diffusers import DiffusionPipeline

    if block.type == "adapter":
        base = store_get(block.attrs["base_id"])
        if base is None:
            raise ValueError("This adapter's base model was deleted.")
        pipe = load_pipeline(base, store_get, device)
        pipe.load_lora_weights(block.path)
        return pipe
    pipe = DiffusionPipeline.from_pretrained(block.path, torch_dtype=torch.float32)
    if getattr(pipe, "safety_checker", None) is not None:
        pipe.safety_checker = None
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def pipeline_attrs(path: Path) -> dict[str, Any]:
    idx = json.loads((path / "model_index.json").read_text())
    unet_cfg = json.loads((path / "unet" / "config.json").read_text()) if (path / "unet" / "config.json").exists() else {}
    vae_cfg = json.loads((path / "vae" / "config.json").read_text()) if (path / "vae" / "config.json").exists() else {}
    scale = 2 ** (len(vae_cfg.get("block_out_channels", [])) - 1) if vae_cfg else 1
    sample = unet_cfg.get("sample_size", 64)
    sample = sample[0] if isinstance(sample, list) else sample
    params = 0
    from safetensors import safe_open

    for f in path.rglob("*.safetensors"):
        with safe_open(str(f), framework="pt") as st:
            for k in st.keys():
                n = 1
                for d in st.get_slice(k).get_shape():
                    n *= d
                params += n
    if not params:
        import torch

        for f in path.rglob("*.bin"):
            params += sum(t.numel() for t in torch.load(f, map_location="cpu", weights_only=True).values()
                          if hasattr(t, "numel"))
    return {"pipeline": idx.get("_class_name"), "text_to_image": "text_encoder" in idx, "resolution": sample * scale,
            "params": params, "unet_params": None}


# ---------------- training ----------------


def train_settings(inputs: dict[str, Block]) -> list[Setting]:
    start, data = inputs.get("weights"), inputs.get("data")
    scratch = start is not None and start.type == "architecture"
    t2i = bool(start and not scratch and start.attrs.get("text_to_image"))
    res = int((start.attrs.get("resolution") if start else None) or 32)
    out = []
    if t2i:
        out.append(Setting("method", "Which weights change", "choice", "lora",
                           "Adapter only trains a small add-on to the image model and leaves the original untouched.",
                           [Choice("lora", "Adapter only", "Trains a small add-on (LoRA)."),
                            Choice("full", "The image model", "Updates every weight of the part that draws (the UNet).")]))
        captioned = bool(data and data.attrs.get("format") == "captioned")
        out.append(Setting("captions", "Describe each image with", "choice", "dataset" if captioned else "prompt",
                           "The model learns to link this text with your images.",
                           [Choice("dataset", "Its caption", "Uses the captions in the dataset."),
                            Choice("prompt", "One prompt for all", "Teaches a new subject or style under a single phrase.")]))
        out.append(Setting("prompt", "Prompt for all images", "text", "a photo in sks style",
                           "Used when every image shares one prompt. A rare word like sks gives the model a fresh name to attach "
                           "your subject to."))
    out += [
        Setting("epochs", "Passes over the data", "float", 20.0 if scratch else 5.0,
                "Image models need many passes. Watch the samples: stop when they look right.", min=0.01, max=10000),
        Setting("learning_rate", "Learning rate", "float", 2e-4 if scratch else (1e-4 if t2i else 5e-5),
                "How big each adjustment is.", min=1e-7, max=1e-1),
        Setting("batch_size", "Batch size", "int", 16 if scratch else 4, "Images per step.", min=1, max=1024),
        Setting("resolution", "Image size", "int", res, "Images are resized and cropped to this square size.", min=8, max=2048),
        Setting("lora_rank", "Adapter size", "int", 8, "Only for adapters.", min=1, max=256, advanced=True),
        Setting("flip", "Mirror images", "bool", True, "Randomly mirror images left to right, which helps small datasets.",
                advanced=True),
        Setting("eval_fraction", "Held back for checking", "float", 0.05, "", min=0.0, max=0.5, advanced=True),
        Setting("max_steps", "Stop after steps", "int", 0, "0 means no limit.", min=0, max=10_000_000, advanced=True),
        Setting("sample_every", "Draw samples every", "int", 200, "Steps between sample pictures. 0 turns them off.",
                min=0, max=1_000_000, advanced=True),
        Setting("sample_prompts", "Sample prompts", "lines", [data.attrs.get("first_caption") or "a photo"] if t2i and data else [],
                "Only for text-to-image models.", advanced=True),
        Setting("sample_steps", "Drawing steps", "int", 30, "Denoising steps for each sample.", min=1, max=1000, advanced=True),
        Setting("seed", "Seed", "int", 0, "", min=0, max=2**31 - 1, advanced=True),
        Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
    ]
    return out


def train_check(inputs, settings, backend) -> tuple[str, list[Issue], Estimate]:
    start, data = inputs["weights"], inputs["data"]
    issues: list[Issue] = []
    scratch = start.type == "architecture"
    t2i = (not scratch) and bool(start.attrs.get("text_to_image"))
    if (data.family or "text") != "image":
        issues.append(Issue("error", f"{start.name} draws images, but {data.name} is text. Use a dataset of images.", "data"))
    if "tokenizer" in inputs:
        issues.append(Issue("note", "Image models don't use a tokenizer here; it will be ignored.", "tokenizer"))
    if t2i and settings.get("captions") == "dataset" and data.attrs.get("format") != "captioned":
        have = data.attrs.get("captioned", 0)
        issues.append(Issue("error", f"Only {have} of {data.attrs.get('rows')} images have captions. Use one prompt for all, "
                            "or add captions.", "captions"))
    if not scratch and not t2i and start.attrs.get("pipeline") not in ("DDPMPipeline", "DDIMPipeline"):
        issues.append(Issue("error", f"Training {start.attrs.get('pipeline') or 'this kind of'} model isn't supported yet. "
                            "Supported: models made here, and Stable Diffusion style text-to-image models.", "weights"))
    n = int(data.attrs.get("rows") or 0)
    train_n = max(1, int(n * (1 - float(settings["eval_fraction"]))))
    steps = max(1, math.ceil(train_n * float(settings["epochs"]) / int(settings["batch_size"])))
    if int(settings.get("max_steps") or 0):
        steps = min(steps, int(settings["max_steps"]))
    if n and n < 20:
        issues.append(Issue("warning", f"Only {n} images. That's enough to teach one subject to a pretrained model, "
                            "but far too few to learn from scratch.", "data"))
    res = int(settings["resolution"])
    if scratch:
        params = count_arch_params(start.attrs)
        if res != int(start.attrs.get("resolution", res)):
            issues.append(Issue("error", f"{start.name} is built for {start.attrs['resolution']}px images. "
                                "Change the image size to match, or make a new architecture.", "resolution"))
    else:
        params = int(start.attrs.get("params") or 0)
    # Rough: activations scale with pixels and batch; weights and optimiser with parameters.
    trainable = params if (scratch or settings.get("method") != "lora") else int(params * 0.005)
    mem = params * 4 / 1e9 + trainable * 12 / 1e9 + int(settings["batch_size"]) * (res / 64) ** 2 * 0.15
    est = Estimate(params=params, trainable_params=trainable, memory_gb=round(mem + 0.5, 1))
    flops_per_img = (params if scratch else params * 0.6) * 6 * (res / 32) ** 2 * (1 if scratch else 0.25)
    peak = (backend.peak_tflops or 1) * 1e12 * 0.25
    est.seconds = round(steps * int(settings["batch_size"]) * flops_per_img / peak + 20)
    if backend.price_per_hour:
        est.cost = round(backend.price_per_hour * (est.seconds + 600) / 3600, 2)
    est.assumptions.append(f"{steps:,} steps of {settings['batch_size']} images at {res}px.")
    if mem > (backend.memory_gb or 8):
        issues.append(Issue("warning", f"This may need about {mem:.0f} GB, more than {backend.name} has. "
                            "Lower the batch size or image size.", "batch_size"))
    what = ("Teach " + start.name + " your images" + (" with an adapter" if settings.get("method") == "lora" else "")
            if t2i else ("Train " + start.name + " from scratch" if scratch else "Keep training " + start.name))
    return f"{what}: {train_n:,} images, {steps:,} steps.", issues, est


def _to_tensor(path: Path, res: int, flip: bool, rng: random.Random):
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = res / min(w, h)
        im = im.resize((max(res, round(w * s)), max(res, round(h * s))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - res) // 2, (h - res) // 2
        im = im.crop((left, top, left + res, top + res))
        if flip and rng.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def to_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def tensor_to_pil(t):
    from PIL import Image

    arr = ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def train(ctx: RunContext, device_name: str, store_get) -> None:
    import torch

    s = ctx.settings
    start, data = ctx.inputs["weights"], ctx.inputs["data"]
    device = pick_device(device_name)
    torch.manual_seed(int(s["seed"]))
    rng = random.Random(int(s["seed"]))
    scratch = start.type == "architecture"
    t2i = (not scratch) and bool(start.attrs.get("text_to_image"))
    res = int(s["resolution"])
    rows = load_image_rows(data)
    rng.shuffle(rows)
    n_eval = int(len(rows) * float(s["eval_fraction"]))
    if len(rows) - n_eval < 1:
        n_eval = 0
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    folder = Path(data.path)
    if t2i and s.get("captions") == "prompt":
        for r in rows:
            r["caption"] = s["prompt"]

    ctx.stage("Loading the model")
    from diffusers import DDIMScheduler, DDPMPipeline, DDPMScheduler, UNet2DModel

    pipe = None
    if scratch:
        unet = UNet2DModel(**unet_config(start.attrs))
        # A cosine noise schedule with velocity prediction. Predicting the noise on a linear schedule
        # leaves the model unable to say anything useful at the noisiest steps, so pictures drawn
        # from pure noise come out with the wrong colours and brightness.
        noise_sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                                    prediction_type="v_prediction")
    elif t2i:
        pipe = load_pipeline(start, store_get, device)
        unet = pipe.unet
        noise_sched = DDPMScheduler.from_config(pipe.scheduler.config)
        pipe.vae.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)
    else:
        pipe = load_pipeline(start, store_get, device)
        unet = pipe.unet
        noise_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    unet = unet.to(device)
    lora = t2i and s.get("method") == "lora"
    if lora:
        from peft import LoraConfig

        unet.requires_grad_(False)
        r = int(s["lora_rank"])
        unet.add_adapter(LoraConfig(r=r, lora_alpha=r, init_lora_weights="gaussian",
                                    target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    trainable, total_params = sum(p.numel() for p in params), sum(p.numel() for p in unet.parameters())
    opt = torch.optim.AdamW(params, lr=float(s["learning_rate"]), weight_decay=1e-2)
    batch = int(s["batch_size"])
    steps = max(1, math.ceil(len(train_rows) * float(s["epochs"]) / batch))
    if int(s.get("max_steps") or 0):
        steps = min(steps, int(s["max_steps"]))
    warmup = max(1, min(500, steps // 20))
    pred_type = noise_sched.config.get("prediction_type", "epsilon")
    ctx.emit("info", {"trainable": trainable, "params": total_params, "steps": steps, "examples": len(train_rows),
                      "unit": "images"})

    def encode(images, captions):
        """Pixels to what the UNet sees, and captions to what it reads."""
        if t2i:
            with torch.no_grad():
                latents = pipe.vae.encode(images).latent_dist.sample() * pipe.vae.config.scaling_factor
                ids = pipe.tokenizer(captions, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt").input_ids.to(device)
                text = pipe.text_encoder(ids)[0]
            return latents, text
        return images, None

    def loss_on(x0, text, gen=None):
        noise = torch.randn(x0.shape, generator=gen, device="cpu").to(device)
        t = torch.randint(0, noise_sched.config.num_train_timesteps, (x0.shape[0],), generator=gen, device="cpu").to(device)
        noisy = noise_sched.add_noise(x0, noise, t)
        out = unet(noisy, t, encoder_hidden_states=text).sample if text is not None else unet(noisy, t).sample
        target = noise_sched.get_velocity(x0, noise, t) if pred_type == "v_prediction" else noise
        return torch.nn.functional.mse_loss(out.float(), target.float())

    def batch_of(rs, flip):
        imgs = torch.stack([_to_tensor(folder / r["image"], res, flip, rng) for r in rs]).to(device)
        return imgs, [r.get("caption", "") for r in rs]

    def evaluate():
        if not eval_rows:
            return None
        unet.eval()
        gen = torch.Generator().manual_seed(1234)  # the same noise every time, so the numbers compare
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(eval_rows), batch):
                imgs, caps = batch_of(eval_rows[i:i + batch], False)
                x0, text = encode(imgs, caps)
                total += loss_on(x0, text, gen).item() * len(caps)
        unet.train()
        return total / len(eval_rows)

    prompts = [p for p in (s.get("sample_prompts") or []) if p and p.strip()] or ["a photo"]

    def sample(step):
        if not int(s["sample_every"]):
            return
        unet.eval()
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            if t2i:
                images = pipe(prompts[:4], num_inference_steps=int(s["sample_steps"]), generator=gen,
                              height=res, width=res).images
            else:
                sched = DDIMScheduler.from_config(noise_sched.config, timestep_spacing="trailing")
                sched.set_timesteps(int(s["sample_steps"]))
                x = torch.randn((4, 3, res, res), generator=gen).to(device)
                for t in sched.timesteps:
                    x = sched.step(unet(x, t).sample, t, x).prev_sample
                images = [tensor_to_pil(im) for im in x]
        size = max(64, res)
        ctx.emit("sample", {"step": step, "images": [to_data_url(im.resize((size, size))) for im in images],
                            "prompts": prompts[:4] if t2i else []})
        unet.train()

    ctx.emit("metric", {"step": 0, "eval_loss": evaluate()})
    sample(0)
    ctx.stage("Training")
    unet.train()
    t0 = last = time.time()
    order: list[dict[str, Any]] = []
    eval_every = max(1, steps // 20)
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
        imgs, caps = batch_of(rs, bool(s["flip"]))
        x0, text = encode(imgs, caps)
        loss = loss_on(x0, text)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss became {loss.item()} at step {step}. The learning rate is probably too high.")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        point: dict[str, Any] = {"step": step, "loss": loss.item(), "lr": lr, "grad_norm": grad_norm}
        if step % eval_every == 0 or step == steps:
            point["eval_loss"] = evaluate()
        now = time.time()
        if step % 5 == 0 or step == steps or now - last > 2:
            point["images_per_sec"] = step * batch / (now - t0)
            point["eta_sec"] = (now - t0) / step * (steps - step)
            last = now
        ctx.emit("metric", point)
        if int(s["sample_every"]) and (step % int(s["sample_every"]) == 0 or step == steps):
            sample(step)

    ctx.stage("Saving")
    unet.eval()
    if lora:
        from diffusers import StableDiffusionPipeline
        from peft.utils import get_peft_model_state_dict

        out = ctx.new_block("adapter", s.get("output_name") or f"{start.name} adapter", "image",
                            {"base_id": start.id, "base_name": start.name, "rank": int(s["lora_rank"]),
                             "trainable": trainable, "resolution": res,
                             "prompt": s.get("prompt") if s.get("captions") == "prompt" else None})
        StableDiffusionPipeline.save_lora_weights(out.path, unet_lora_layers=get_peft_model_state_dict(unet),
                                                  safe_serialization=True)
    elif scratch or not t2i:
        out = ctx.new_block("weights", s.get("output_name") or f"{start.name}, trained", "image", {})
        DDPMPipeline(unet=unet.cpu(), scheduler=noise_sched).save_pretrained(out.path, safe_serialization=True)
        ctx.update_block(out.id, {**pipeline_attrs(Path(out.path)), "resolution": res})
    else:
        out = ctx.new_block("weights", s.get("output_name") or f"{start.name}, fine-tuned", "image", {})
        pipe.unet = unet
        pipe.save_pretrained(out.path, safe_serialization=True)
        ctx.update_block(out.id, {**pipeline_attrs(Path(out.path)), "resolution": res})
    ctx.log(f"Saved {out.name}.")


# ---------------- generating ----------------


def generate_settings(model: Block | None) -> list[Setting]:
    t2i = bool(model and (model.type == "adapter" or model.attrs.get("text_to_image")))
    prompt = (model.attrs.get("prompt") if model else None) or "a photo of a cat"
    out = []
    if t2i:
        out.append(Setting("prompts", "Prompts", "lines", [prompt], "One prompt per line; one picture each."))
        out.append(Setting("guidance", "Follow the prompt", "float", 7.5,
                           "How strongly to follow the prompt. Higher is more literal but less natural.", min=0, max=30))
    out += [
        Setting("count", "Pictures" + (" per prompt" if t2i else ""), "int", 1 if t2i else 8, "", min=1, max=64),
        Setting("steps", "Drawing steps", "int", 30, "More steps give cleaner pictures but take longer.", min=1, max=1000),
        Setting("seed", "Seed", "int", 0, "Change for different pictures.", min=0, max=2**31 - 1),
    ]
    return out


def generate(ctx: RunContext, block: Block, store_get) -> None:
    import torch

    s = ctx.settings
    device = pick_device(ctx.device)
    ctx.stage("Loading the model")
    pipe = load_pipeline(block, store_get, device)
    t2i = hasattr(pipe, "text_encoder")
    out = ctx.new_block("report", f"Pictures from {block.name}", "image", {"kind": "images", "model_id": block.id})
    folder = Path(out.path) / "images"
    folder.mkdir()
    gen = torch.Generator().manual_seed(int(s["seed"]))
    results = []
    ctx.stage("Drawing")
    with torch.no_grad():
        if t2i:
            prompts = [p for p in s["prompts"] if p.strip()]
            images, used = [], []
            for p in prompts:
                for im in pipe(p, num_images_per_prompt=int(s["count"]), num_inference_steps=int(s["steps"]),
                               guidance_scale=float(s["guidance"]), generator=gen).images:
                    images.append(im)
                    used.append(p)
                if ctx.should_stop():
                    raise StopRequested()
        else:
            from diffusers import DDIMScheduler

            # "Trailing" spacing starts from the very noisiest step, which is where drawing begins.
            sched = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
            sched.set_timesteps(int(s["steps"]))
            res = pipe.unet.config.sample_size
            x = torch.randn((int(s["count"]), 3, res, res), generator=gen).to(device)
            for t in sched.timesteps:
                x = sched.step(pipe.unet(x, t).sample, t, x).prev_sample
            images, used = [tensor_to_pil(im) for im in x], [""] * x.shape[0]
    for i, (im, p) in enumerate(zip(images, used)):
        im.save(folder / f"{i:03d}.png")
        results.append({"prompt": p, "image": f"images/{i:03d}.png"})
    (Path(out.path) / "samples.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    ctx.update_block(out.id, {"count": len(results)})
    size = max(64, images[0].size[0]) if images else 64
    ctx.emit("sample", {"step": 0, "images": [to_data_url(im.resize((size, size))) for im in images[:8]],
                        "prompts": used[:8]})
    ctx.log(f"Drew {len(results)} picture(s).")
