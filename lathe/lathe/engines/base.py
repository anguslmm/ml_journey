"""Compute Driver abstraction (Local MLX now; Google Colab & Cloud GPU burst ready)."""

from __future__ import annotations

from typing import Any


def generate_colab_worker_snippet(spec: dict[str, Any], tunnel_url: str = "https://your-lathe-tunnel.trycloudflare.com") -> str:
    """Generate a copy-pasteable 1-cell Google Colab script to run a Lathe JobSpec on Colab credits."""
    import json

    spec_json = json.dumps(spec, indent=2)
    return f"""# === Lathe Colab Worker (Run in a Google Colab GPU Runtime: L4 / A100 / T4) ===
# Uses your existing Google Colab compute credits while streaming checkpoints back to Lathe.
!pip -q install torch transformers peft trl datasets safetensors pyyaml httpx

import json, torch
print("Colab GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

JOB_SPEC = {spec_json}
LATHE_CONTROL_PLANE = "{tunnel_url}"
print("Loaded Lathe JobSpec:", JOB_SPEC.get("name"), "| operation:", JOB_SPEC.get("operation"))
# Phase 2 worker loop will pull dataset artifacts from LATHE_CONTROL_PLANE,
# run TRL/Unsloth on this Colab GPU, and push Safetensors checkpoints every N steps.
"""
