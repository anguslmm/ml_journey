"""Typed Artifact taxonomy, rich Transformer Architecture Config, Job Specs, and lathe.yaml serialization."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ArtifactCategory(StrEnum):
    ARCHITECTURE = "Architecture"
    WEIGHTS = "Weights"
    DATASET = "Dataset"
    TOKENIZER = "Tokenizer"
    ANALYSIS = "Analysis"
    ENDPOINT = "Endpoint"


class ArtifactRecord(BaseModel):
    id: str
    name: str
    category: ArtifactCategory
    subtype: str
    modality: str = "llm"
    format: str
    uri: str
    size_bytes: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    parent_ids: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class TransformerArchConfig(BaseModel):
    """Configurable modern decoder-only Transformer supporting Nanochat, Llama/Qwen, GPT-2, and Sparse MoE variants."""

    name: str = "nanochat-d6-mini"
    vocab_size: int = 512
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 6
    d_ff: int = 1536
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    tie_embeddings: bool = False
    # Nuanced block-level architectural variations:
    norm_type: Literal["rmsnorm", "rmsnorm_nofit", "layernorm"] = "rmsnorm"
    qk_norm: bool = False
    mlp_type: Literal["swiglu", "relu_sq", "gelu", "moe"] = "swiglu"
    n_experts: int = 4
    moe_top_k: int = 2
    sliding_window: int | None = None

    def estimate_params(self) -> int:
        emb = self.vocab_size * self.d_model
        head_dim = self.d_model // max(self.n_heads, 1)
        attn = self.d_model * (self.n_heads * head_dim + 2 * self.n_kv_heads * head_dim + self.d_model)
        if self.mlp_type == "swiglu":
            mlp = 3 * self.d_model * self.d_ff
        elif self.mlp_type == "moe":
            # Router + N_experts standard 2-matrix MLPs (each sized d_ff)
            mlp = self.d_model * self.n_experts + self.n_experts * (2 * self.d_model * self.d_ff)
        else:  # relu_sq or gelu
            mlp = 2 * self.d_model * self.d_ff

        if self.norm_type == "rmsnorm_nofit":
            norms = 0
            final_norm = 0
        elif self.norm_type == "layernorm":
            norms = 4 * self.d_model
            final_norm = 2 * self.d_model
        else:
            norms = 2 * self.d_model
            final_norm = self.d_model

        per_layer = attn + mlp + norms
        lm_head = 0 if self.tie_embeddings else self.vocab_size * self.d_model
        return emb + self.n_layers * per_layer + final_norm + lm_head


class JobSpec(BaseModel):
    api_version: str = "lathe/v1"
    operation: str  # pretrain | chat_sft | finetune_lora | dpo_align | grpo_rlvr | train_sae | train_image_dit | train_vlm | train_tokenizer | evaluate
    name: str
    experiment: str = "default"
    notes: str = ""
    inputs: dict[str, str] = Field(default_factory=dict)
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    compute: dict[str, Any] = Field(default_factory=lambda: {"driver": "local_mlx"})
    outputs: dict[str, Any] = Field(default_factory=lambda: {"format": ["safetensors"]})

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(), sort_keys=False)

    @classmethod
    def from_yaml(cls, raw: str) -> JobSpec:
        data = yaml.safe_load(raw)
        return cls.model_validate(data)


class RunRecord(BaseModel):
    id: str
    name: str
    experiment: str = "default"
    notes: str = ""
    starred: bool = False
    tags: list[str] = Field(default_factory=list)
    operation: str
    status: str  # queued | queued_remote | running | completed | failed | cancelled
    driver: str
    spec: dict[str, Any]
    output_artifact_id: str | None = None
    error: str | None = None
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
    updated_at: str


class MetricPoint(BaseModel):
    run_id: str
    step: int
    train_loss: float | None = None
    eval_loss: float | None = None
    learning_rate: float | None = None
    grad_norm: float | None = None
    tokens_per_sec: float | None = None
    memory_gb: float | None = None
    sample_output: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
