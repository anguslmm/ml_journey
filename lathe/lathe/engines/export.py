"""Portable Weight Exporter: Safetensors, MLX Quantized, LoRA Adapter, and GGUF handoff."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from lathe.config import get_exports_dir
from lathe.registry import LatheRegistry
from lathe.schemas import ArtifactCategory, ArtifactRecord


def _dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def export_weights_artifact(
    *,
    registry: LatheRegistry,
    artifact: ArtifactRecord,
    target_format: str,  # safetensors | mlx_4bit | lora_adapter | gguf
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Export weights into a standalone portable directory with provenance manifest."""
    exports_root = get_exports_dir(workspace)
    safe_name = artifact.name.replace("/", "_").replace(" ", "_")
    dest_dir = exports_root / f"{safe_name}_{target_format}"
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(artifact.uri)
    notes = ""

    if target_format in {"safetensors", "lora_adapter"}:
        if src_path.exists():
            shutil.copytree(src_path, dest_dir, dirs_exist_ok=True)
            notes = "Copied portable Safetensors + config + tokenizer ready for PyTorch, MLX, or Hugging Face."
        else:
            notes = f"Reference HF repo {artifact.uri} — use huggingface-cli download {artifact.uri} to pull locally."
    elif target_format == "mlx_4bit":
        if artifact.subtype == "lora_adapter":
            base_model = artifact.metadata.get("base_model", artifact.uri)
            cmd = [
                sys.executable,
                "-m",
                "mlx_lm",
                "fuse",
                "--model",
                str(base_model),
                "--adapter-path",
                str(src_path),
                "--save-path",
                str(dest_dir),
            ]
            subprocess.run(cmd, check=True)
            notes = "Fused LoRA adapter into base weights and saved portable MLX/Safetensors bundle."
        elif src_path.exists():
            shutil.copytree(src_path, dest_dir, dirs_exist_ok=True)
            notes = "Packaged MLX Safetensors bundle ready for Apple Silicon inference."
        else:
            cmd = [
                sys.executable,
                "-m",
                "mlx_lm",
                "convert",
                "--hf-path",
                artifact.uri,
                "--mlx-path",
                str(dest_dir),
                "-q",
            ]
            subprocess.run(cmd, check=True)
            notes = "Converted and 4-bit quantized into portable MLX format."
    elif target_format == "gguf":
        # Copy Safetensors base first and check if llama-quantize / convert_hf_to_gguf is on PATH
        if src_path.exists():
            shutil.copytree(src_path, dest_dir, dirs_exist_ok=True)
        converter = shutil.which("convert_hf_to_gguf.py") or shutil.which("llama-gguf")
        if converter:
            notes = f"Found local GGUF converter at {converter}; Safetensors bundle prepared at {dest_dir}."
        else:
            notes = (
                f"Prepared standard Safetensors bundle at {dest_dir}. "
                f"To convert to GGUF for Ollama/llama.cpp, run: "
                f"python convert_hf_to_gguf.py {dest_dir} --outtype q8_0"
            )
    else:
        raise ValueError(f"Unsupported export format: {target_format}")

    manifest = {
        "source_artifact_id": artifact.id,
        "source_name": artifact.name,
        "target_format": target_format,
        "export_path": str(dest_dir),
        "notes": notes,
    }
    (dest_dir / "lathe_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    exported_art = registry.register_artifact(
        name=f"{artifact.name}-{target_format}",
        category=ArtifactCategory.WEIGHTS,
        subtype="exported_bundle",
        format=target_format.upper(),
        uri=str(dest_dir),
        size_bytes=_dir_size(dest_dir),
        parent_ids=[artifact.id],
        metadata=manifest,
    )
    return {
        "artifact": exported_art.model_dump(),
        "export_path": str(dest_dir),
        "size_bytes": exported_art.size_bytes,
        "notes": notes,
    }
