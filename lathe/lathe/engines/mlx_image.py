"""Real MLX Image Generation Modality Plugin: Conditioned Flow-Matching (Rectified Flow) Generator.

Trains a real image velocity field locally on Apple Silicon Metal, saves Safetensors weights,
generates PNGs via Euler ODE integration, and returns full denoising trajectories for interpretability.
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from PIL import Image


class LatheFlowImageModel(nn.Module):
    """Compact conditioned Residual MLP Flow-Matching generator for fast local 16x16/32x32 image synthesis."""

    def __init__(self, img_size: int = 16, num_classes: int = 4, hidden_dim: int = 384):
        super().__init__()
        self.img_size = img_size
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.flat_dim = img_size * img_size * 3

        self.class_emb = nn.Embedding(max(num_classes, 1), 64)
        self.time_mlp = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_proj = nn.Linear(self.flat_dim + 128, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, self.flat_dim)

    def _time_embed(self, t: mx.array) -> mx.array:
        # Sinusoidal time embedding [B, 16]
        freqs = mx.array([2.0**i * math.pi for i in range(8)], dtype=mx.float32)
        angles = t[:, None] * freqs[None, :]
        return mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)

    def __call__(self, x_t: mx.array, t: mx.array, class_ids: mx.array) -> mx.array:
        c = self.class_emb(class_ids)
        te = self.time_mlp(self._time_embed(t))
        h = nn.silu(self.in_proj(mx.concatenate([x_t, c, te], axis=-1)))
        h = h + nn.silu(self.fc1(self.norm1(h)))
        h = h + nn.silu(self.fc2(self.norm2(h)))
        return self.out_proj(h)


def _tensor_to_png_b64(flat_img: np.ndarray, size: int, upscale: int = 96) -> str:
    arr = np.clip((flat_img.reshape(size, size, 3) + 1.0) * 127.5, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB").resize((upscale, upscale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_image_trajectory(
    ckpt_dir: Path,
    prompt_or_class: str,
    num_steps: int = 16,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate a real PNG + full denoising trajectory from a trained Flow-Matching Safetensors checkpoint."""
    cfg = json.loads((ckpt_dir / "image_config.json").read_text(encoding="utf-8"))
    model = LatheFlowImageModel(
        img_size=int(cfg["img_size"]),
        num_classes=int(cfg["num_classes"]),
        hidden_dim=int(cfg["hidden_dim"]),
    )
    weights = mx.load(str(ckpt_dir / "model.safetensors"))
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())

    classes: list[dict[str, Any]] = cfg.get("classes", [])
    class_id = 0
    matched_label = classes[0]["label"] if classes else "class_0"
    q = prompt_or_class.lower().strip()
    for c in classes:
        if c["label"].lower() in q or any(w in q for w in c["label"].lower().split()):
            class_id = int(c["id"])
            matched_label = c["label"]
            break

    if seed is not None:
        mx.random.seed(seed)
    x = mx.random.normal((1, model.flat_dim))
    c_arr = mx.array([class_id], dtype=mx.int32)
    dt = 1.0 / num_steps
    capture_steps = {0, num_steps // 4, num_steps // 2, (3 * num_steps) // 4, num_steps}
    trajectory = []

    for s in range(num_steps + 1):
        if s in capture_steps:
            mx.eval(x)
            b64 = _tensor_to_png_b64(np.array(x[0].tolist(), dtype=np.float32), model.img_size)
            trajectory.append({"step": s, "t": round(s / num_steps, 2), "image_b64": b64})
        if s < num_steps:
            t_arr = mx.array([s / num_steps], dtype=mx.float32)
            v = model(x, t_arr, c_arr)
            x = x + dt * v

    return {
        "prompt": prompt_or_class,
        "matched_class": matched_label,
        "class_id": class_id,
        "img_size": model.img_size,
        "image_b64": trajectory[-1]["image_b64"],
        "trajectory": trajectory,
    }


def run_mlx_image_train(
    *,
    dataset_dir: Path,
    out_dir: Path,
    steps: int = 80,
    batch_size: int = 16,
    learning_rate: float = 2e-3,
    hidden_dim: int = 384,
    on_metric: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Train a real MLX Flow-Matching image generator on a local image_caption dataset."""
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest:
        raise ValueError("Image dataset manifest is empty.")

    img_size = int(manifest[0]["width"])
    imgs = []
    cids = []
    classes_map: dict[int, str] = {}
    for row in manifest:
        pil = Image.open(dataset_dir / "images" / row["file"]).convert("RGB").resize((img_size, img_size))
        arr = (np.asarray(pil, dtype=np.float32) / 127.5) - 1.0
        imgs.append(arr.reshape(-1))
        cid = int(row["class_id"])
        cids.append(cid)
        classes_map[cid] = row["caption"]

    x_data_np = np.stack(imgs, axis=0)
    c_data_np = np.array(cids, dtype=np.int32)
    num_classes = max(cids) + 1

    model = LatheFlowImageModel(img_size=img_size, num_classes=num_classes, hidden_dim=hidden_dim)
    mx.eval(model.parameters())
    optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=1e-4)

    def flow_loss(m: LatheFlowImageModel, x1: mx.array, cid: mx.array):
        B = x1.shape[0]
        x0 = mx.random.normal(x1.shape)
        t = mx.random.uniform(shape=(B,))
        x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
        target_v = x1 - x0
        pred_v = m(x_t, t, cid)
        return mx.mean((pred_v - target_v) ** 2)

    loss_and_grad = nn.value_and_grad(model, flow_loss)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if should_cancel and should_cancel():
            break
        idx = np.random.randint(0, len(x_data_np), size=min(batch_size, len(x_data_np)))
        bx = mx.array(x_data_np[idx])
        bc = mx.array(c_data_np[idx])
        loss, grads = loss_and_grad(model, bx, bc)
        grads, total_norm = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)

        if on_metric and (step == 1 or step % max(5, steps // 12) == 0 or step == steps):
            on_metric(
                {
                    "step": step,
                    "train_loss": round(float(loss.item()), 4),
                    "eval_loss": None,
                    "learning_rate": learning_rate,
                    "grad_norm": round(float(total_norm.item()), 3),
                    "tokens_per_sec": round(batch_size / max(0.01, (time.perf_counter() - t0) / step), 1),
                    "memory_gb": round(mx.get_peak_memory() / (1024**3), 3) if hasattr(mx, "get_peak_memory") else 0.0,
                    "sample_output": f"Flow-matching velocity MSE={float(loss.item()):.4f} ({num_classes} classes, {img_size}x{img_size}px)",
                }
            )

    ckpt_dir = out_dir / "dit_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), dict(tree_flatten(model.parameters())))
    cfg = {
        "model_type": "lathe_flow_image",
        "img_size": img_size,
        "num_classes": num_classes,
        "hidden_dim": hidden_dim,
        "classes": [{"id": k, "label": v} for k, v in sorted(classes_map.items())],
    }
    (ckpt_dir / "image_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Generate one preview trajectory right away
    preview = generate_image_trajectory(ckpt_dir, cfg["classes"][0]["label"], num_steps=16, seed=7)
    return {
        "checkpoint_dir": str(ckpt_dir),
        "config": cfg,
        "preview": preview,
        "param_count": sum(v.size for _, v in tree_flatten(model.parameters())),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
