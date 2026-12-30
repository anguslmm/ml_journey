"""Real Apple Silicon MLX-LM LoRA / QLoRA Fine-Tuning Engine."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

# Matches standard mlx_lm.lora log lines:
# Iter 10: Train loss 1.842, Learning Rate 1.000e-04, It/sec 2.412, Tokens/sec 412.5, Trained Tokens 4200, Peak mem 3.210 GB
TRAIN_RE = re.compile(
    r"Iter\s+(\d+):\s+Train loss\s+([\d.]+)(?:,\s+Learning Rate\s+([\d.eE+-]+))?.*?(?:Tokens/sec\s+([\d.]+))?.*?(?:Peak mem\s+([\d.]+)\s+GB)?"
)
VAL_RE = re.compile(r"Iter\s+(\d+):\s+Val loss\s+([\d.]+)")


def run_mlx_finetune(
    *,
    model_repo_or_path: str,
    dataset_dir: Path,
    out_dir: Path,
    steps: int = 100,
    batch_size: int = 2,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    num_layers: int = 8,
    eval_every: int = 25,
    max_seq_length: int = 512,
    on_metric: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run real mlx_lm LoRA/QLoRA fine-tuning in an isolated Python subprocess and stream live metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    # Write explicit mlx_lm lora config yaml for full reproducibility and rank control
    lora_cfg = {
        "model": model_repo_or_path,
        "train": True,
        "data": str(dataset_dir),
        "fine_tune_type": "lora",
        "batch_size": batch_size,
        "iters": steps,
        "val_batches": 4,
        "learning_rate": learning_rate,
        "steps_per_report": max(1, min(10, steps // 10)),
        "steps_per_eval": max(1, eval_every),
        "save_every": max(1, eval_every),
        "adapter_path": str(adapter_dir),
        "max_seq_length": max_seq_length,
        "num_layers": num_layers,
        "grad_checkpoint": True,
        "lora_parameters": {
            "rank": lora_rank,
            "alpha": lora_rank * 2,
            "dropout": 0.05,
            "scale": 2.0,
        },
    }
    cfg_path = out_dir / "mlx_lora_config.yaml"
    cfg_path.write_text(yaml.safe_dump(lora_cfg, sort_keys=False), encoding="utf-8")

    cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(cfg_path)]
    log_path = out_dir / "train.log"
    t0 = time.perf_counter()

    latest_step = 0
    best_val_loss: float | None = None
    last_train_loss: float | None = None

    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            log_file.write(raw_line)
            log_file.flush()

            if should_cancel and should_cancel():
                proc.terminate()
                break

            line = raw_line.strip()
            m_train = TRAIN_RE.search(line)
            if m_train:
                step = int(m_train.group(1))
                tloss = float(m_train.group(2))
                lr = float(m_train.group(3)) if m_train.group(3) else learning_rate
                tps = float(m_train.group(4)) if m_train.group(4) else None
                mem = float(m_train.group(5)) if m_train.group(5) else None
                latest_step = step
                last_train_loss = tloss
                if on_metric:
                    on_metric(
                        {
                            "step": step,
                            "train_loss": round(tloss, 4),
                            "eval_loss": None,
                            "learning_rate": lr,
                            "grad_norm": None,
                            "tokens_per_sec": round(tps, 1) if tps is not None else None,
                            "memory_gb": round(mem, 3) if mem is not None else None,
                            "sample_output": None,
                        }
                    )
                continue

            m_val = VAL_RE.search(line)
            if m_val:
                step = int(m_val.group(1))
                vloss = float(m_val.group(2))
                if best_val_loss is None or vloss < best_val_loss:
                    best_val_loss = vloss
                if on_metric:
                    on_metric(
                        {
                            "step": step,
                            "train_loss": last_train_loss,
                            "eval_loss": round(vloss, 4),
                            "learning_rate": learning_rate,
                            "grad_norm": None,
                            "tokens_per_sec": None,
                            "memory_gb": None,
                            "sample_output": None,
                        }
                    )

        ret = proc.wait()

    if ret != 0 and not (should_cancel and should_cancel()):
        tail = log_path.read_text(encoding="utf-8")[-1500:]
        raise RuntimeError(f"mlx_lm lora exited with code {ret}.\n{tail}")

    # Save metadata linking base model + adapter
    meta = {
        "base_model": model_repo_or_path,
        "adapter_path": str(adapter_dir),
        "lora_rank": lora_rank,
        "num_layers": num_layers,
        "steps_completed": latest_step or steps,
        "best_val_loss": round(best_val_loss, 4) if best_val_loss is not None else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (adapter_dir / "lathe_adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
