"""Real local hardware detection (Apple Silicon / Metal / RAM) and memory/time estimator."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class HardwareProfile:
    chip: str
    arch: str
    os_version: str
    total_memory_gb: float
    usable_metal_gb: float
    mlx_available: bool
    mlx_device: str
    backends: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sysctl(key: str, default: str = "") -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return default


def detect_hardware() -> HardwareProfile:
    arch = platform.machine()
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or arch
    mem_bytes_str = _sysctl("hw.memsize", "0")
    try:
        total_gb = round(int(mem_bytes_str) / (1024**3), 1)
    except ValueError:
        total_gb = 16.0
    if total_gb <= 0:
        total_gb = 16.0

    # macOS typically reserves ~25% of unified memory for the OS/wired pool
    usable_metal_gb = round(total_gb * 0.75, 1)

    mlx_available = False
    mlx_device = "cpu"
    try:
        import mlx.core as mx  # type: ignore

        mlx_available = True
        mlx_device = str(mx.default_device())
        if hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
            info = mx.metal.device_info()
            max_rec = info.get("max_recommended_working_set_size")
            if isinstance(max_rec, (int, float)) and max_rec > 0:
                usable_metal_gb = round(max_rec / (1024**3), 1)
    except Exception:
        pass

    backends = [
        {
            "id": "local_mlx",
            "name": f"Local: {chip}",
            "driver": "LocalMLXDriver",
            "available": mlx_available,
            "vram_gb": usable_metal_gb,
            "hourly_usd": 0.0,
            "status": "ready" if mlx_available else "unavailable",
            "notes": f"Apple Silicon Metal unified memory (~{usable_metal_gb} GB usable of {total_gb} GB).",
        },
        {
            "id": "colab_worker",
            "name": "Google Colab Worker (Your Credits)",
            "driver": "ColabWorkerDriver",
            "available": True,
            "vram_gb": 40.0,
            "hourly_usd": 0.0,
            "status": "connectable",
            "notes": "Run the 1-cell Colab worker snippet to attach your Colab T4/L4/A100 runtime directly to Lathe.",
        },
        {
            "id": "cloud_h100",
            "name": "Cloud 1x H100 (Modal / RunPod — Phase 2)",
            "driver": "CloudGPUDriver",
            "available": False,
            "vram_gb": 80.0,
            "hourly_usd": 3.20,
            "status": "phase2_stub",
            "notes": "Planned automated burst backend with hard spend caps.",
        },
    ]

    return HardwareProfile(
        chip=chip,
        arch=arch,
        os_version=f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        total_memory_gb=total_gb,
        usable_metal_gb=usable_metal_gb,
        mlx_available=mlx_available,
        mlx_device=mlx_device,
        backends=backends,
    )


def estimate_training_footprint(
    *,
    operation: str,
    param_count_millions: float,
    method: str = "qlora",
    lora_rank: int = 16,
    batch_size: int = 4,
    seq_len: int = 512,
    steps: int = 200,
    backend_id: str = "local_mlx",
    hw: HardwareProfile | None = None,
) -> dict[str, Any]:
    """Estimate Metal/GPU memory (GB), runtime (minutes), fit status, and overfitting risk."""
    hw = hw or detect_hardware()
    backend = next((b for b in hw.backends if b["id"] == backend_id), hw.backends[0])
    vram_budget = float(backend["vram_gb"])

    # Weight memory in GB (bf16 = 2 bytes/param; 4-bit = 0.55 bytes/param incl. scales)
    params_b = max(param_count_millions, 1.0) / 1000.0
    if operation == "pretrain":
        # Parameters (fp32/bf16) + AdamW 2x moments + grads + activation cache
        weight_gb = params_b * 2.0
        optim_gb = params_b * 8.0
        act_gb = (batch_size * seq_len * (params_b**0.5) * 0.0012) + 0.35
        total_gb = weight_gb + optim_gb + act_gb
    else:
        if method == "qlora":
            weight_gb = params_b * 0.58
            adapter_gb = (lora_rank / 16.0) * params_b * 0.06
            act_gb = 0.8 + (batch_size * seq_len / 2048.0) * (params_b**0.6) * 0.9
            total_gb = weight_gb + adapter_gb + act_gb
        elif method == "lora":
            weight_gb = params_b * 2.05
            adapter_gb = (lora_rank / 16.0) * params_b * 0.08
            act_gb = 1.0 + (batch_size * seq_len / 2048.0) * (params_b**0.6) * 1.0
            total_gb = weight_gb + adapter_gb + act_gb
        else:  # full_ft
            weight_gb = params_b * 2.0
            optim_gb = params_b * 8.0
            act_gb = 1.5 + (batch_size * seq_len / 2048.0) * params_b * 1.4
            total_gb = weight_gb + optim_gb + act_gb

    total_gb = round(max(total_gb, 0.2), 2)
    fits = total_gb <= vram_budget
    utilization_pct = round(min(100.0, (total_gb / max(vram_budget, 1.0)) * 100.0), 1)

    # Rough throughput estimate on M2 Max (~400 GB/s bandwidth) vs CUDA
    speed_mult = 1.0 if backend_id == "local_mlx" else (3.5 if backend_id == "colab_worker" else 6.5)
    tokens_total = steps * batch_size * seq_len
    est_tok_per_sec = max(80.0, (18000.0 / max(params_b * 12.0, 0.5)) * speed_mult)
    est_seconds = max(3.0, tokens_total / est_tok_per_sec)
    est_minutes = round(est_seconds / 60.0, 1)
    est_cost = round((est_seconds / 3600.0) * float(backend["hourly_usd"]), 2)

    risk = "low"
    if operation != "pretrain" and lora_rank >= 64:
        risk = "high"
    elif operation != "pretrain" and lora_rank >= 32:
        risk = "medium"

    recommendation = (
        f"Fits comfortably on {backend['name']} ({total_gb} / {vram_budget} GB)."
        if fits
        else f"Exceeds {backend['name']} budget ({total_gb} > {vram_budget} GB). Switch to QLoRA 4-bit, reduce batch/sequence length, or dispatch to Colab / Cloud GPU."
    )

    return {
        "estimated_memory_gb": total_gb,
        "budget_memory_gb": vram_budget,
        "utilization_pct": utilization_pct,
        "fits": fits,
        "estimated_seconds": round(est_seconds, 1),
        "estimated_minutes": est_minutes,
        "estimated_cost_usd": est_cost,
        "overfit_risk": risk,
        "recommendation": recommendation,
        "backend": backend,
    }
