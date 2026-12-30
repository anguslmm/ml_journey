"""Real Local OpenAI-Compatible Inference Engine with Multi-Turn Chat Support & TTFT/TPS Trace Logging."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from lathe.engines.mlx_pretrain import (
    format_chat_messages,
    generate_text_lathe,
    load_lathe_checkpoint,
)
from lathe.registry import LatheRegistry
from lathe.schemas import ArtifactRecord


class LocalModelServer:
    """Caches the active local model in unified memory and serves OpenAI-compatible completions."""

    def __init__(self) -> None:
        self._loaded_id: str | None = None
        self._kind: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self, artifact: ArtifactRecord) -> None:
        if self._loaded_id == artifact.id and self._model is not None:
            return
        ckpt_dir = Path(artifact.uri)
        if ckpt_dir.exists() and (ckpt_dir / "config.json").exists() and (ckpt_dir / "model.safetensors").exists():
            model, _, tokenizer = load_lathe_checkpoint(ckpt_dir)
            self._kind = "lathe_mlx"
            self._model = model
            self._tokenizer = tokenizer
            self._loaded_id = artifact.id
        else:
            import mlx_lm

            adapter_path = artifact.uri if artifact.subtype == "lora_adapter" else None
            base_ref = artifact.metadata.get("base_model", artifact.uri)
            model, tokenizer = mlx_lm.load(base_ref, adapter_path=adapter_path)
            self._kind = "mlx_lm"
            self._model = model
            self._tokenizer = tokenizer
            self._loaded_id = artifact.id

    def generate(
        self,
        *,
        registry: LatheRegistry,
        artifact: ArtifactRecord,
        prompt: str,
        messages: list[dict[str, str]] | None = None,
        use_chat_template: bool = False,
        max_tokens: int = 80,
        temperature: float = 0.6,
    ) -> dict[str, Any]:
        self._ensure_loaded(artifact)
        t0 = time.perf_counter()

        # Auto-use chat template if model was Chat-SFT'd or caller requested multi-turn chat
        is_chat_model = artifact.metadata.get("chat_template") == "lathe_chat_v1"
        if self._kind == "lathe_mlx":
            if (use_chat_template or is_chat_model) and messages:
                effective_prompt = format_chat_messages(messages)
                stops = ["<|end|>", "<|user|>"]
            else:
                effective_prompt = prompt
                stops = None
            text, ttft_ms, n_toks = generate_text_lathe(
                self._model,
                self._tokenizer,
                effective_prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                stop_strings=stops,
            )
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        else:
            import mlx_lm

            effective_prompt = prompt
            if messages and hasattr(self._tokenizer, "apply_chat_template"):
                try:
                    effective_prompt = self._tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    effective_prompt = prompt
            text = mlx_lm.generate(
                self._model,
                self._tokenizer,
                prompt=effective_prompt,
                max_tokens=max_tokens,
                verbose=False,
            )
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            n_toks = max(1, len(self._tokenizer.encode(text)))
            ttft_ms = round(total_ms / max(n_toks, 1), 1)

        tps = round(n_toks / max(total_ms / 1000.0, 0.001), 1)
        trace = registry.add_trace(
            model_artifact_id=artifact.id,
            prompt=prompt,
            response=text,
            ttft_ms=ttft_ms,
            latency_ms=total_ms,
            tokens_generated=n_toks,
        )
        return {
            "text": text,
            "ttft_ms": ttft_ms,
            "latency_ms": total_ms,
            "tokens_generated": n_toks,
            "tokens_per_sec": tps,
            "trace": trace,
        }
