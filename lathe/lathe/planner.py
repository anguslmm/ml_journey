"""Composable DAG Planner & Type-Compatibility Validator ('Not on Rails') across all modalities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lathe.schemas import ArtifactCategory, ArtifactRecord


@dataclass(frozen=True)
class OperationContract:
    op_id: str
    label: str
    modality: str
    description: str
    accepted_inputs: list[tuple[ArtifactCategory, set[str]]]
    output_category: ArtifactCategory
    output_subtype: str


OPERATIONS: list[OperationContract] = [
    OperationContract(
        op_id="train_tokenizer",
        label="Train BPE Tokenizer",
        modality="llm",
        description="Learn a custom subword vocabulary directly from a raw text corpus.",
        accepted_inputs=[(ArtifactCategory.DATASET, {"raw_corpus"})],
        output_category=ArtifactCategory.TOKENIZER,
        output_subtype="bpe",
    ),
    OperationContract(
        op_id="pretrain",
        label="Pretrain Transformer (MLX)",
        modality="llm",
        description="Initialize random weights from an Architecture and train next-token prediction on a raw corpus.",
        accepted_inputs=[
            (ArtifactCategory.ARCHITECTURE, {"transformer_llm"}),
            (ArtifactCategory.DATASET, {"raw_corpus"}),
            (ArtifactCategory.TOKENIZER, {"bpe", "sentencepiece", "hf_tokenizer"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="base_checkpoint",
    ),
    OperationContract(
        op_id="chat_sft",
        label="Native Chat SFT (Nanochat Stage 2)",
        modality="llm",
        description="Teach your own pretrained Lathe checkpoint to hold conversations with assistant-only loss masking.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint"}),
            (ArtifactCategory.DATASET, {"sft_chat"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="base_checkpoint",
    ),
    OperationContract(
        op_id="finetune_lora",
        label="Fine-Tune LoRA / QLoRA (MLX)",
        modality="llm",
        description="Adapt an existing base checkpoint on chat or instruction pairs using low-rank adapters.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "hf_repo"}),
            (ArtifactCategory.DATASET, {"sft_chat"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="lora_adapter",
    ),
    OperationContract(
        op_id="dpo_align",
        label="DPO Preference Alignment",
        modality="llm",
        description="Align a checkpoint using Direct Preference Optimization on chosen/rejected pairs.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "lora_adapter", "hf_repo"}),
            (ArtifactCategory.DATASET, {"preference_pairs"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="base_checkpoint",
    ),
    OperationContract(
        op_id="grpo_rlvr",
        label="GRPO / RLVR (Verifiable Rewards)",
        modality="llm",
        description="Sample rollouts, score with deterministic verifiers, and optimize policy via group-relative advantages.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "lora_adapter", "hf_repo"}),
            (ArtifactCategory.DATASET, {"rl_prompts"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="base_checkpoint",
    ),
    OperationContract(
        op_id="merge_weights",
        label="Merge / Interpolate Weights",
        modality="llm",
        description="Linearly or SLERP-interpolate two compatible checkpoints (or fuse adapter + base).",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "lora_adapter"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="base_checkpoint",
    ),
    OperationContract(
        op_id="capture_activations",
        label="Capture Layer Activations",
        modality="llm",
        description="Run a dataset through a checkpoint and cache layer residual-stream activations for SAE training.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "hf_repo"}),
            (ArtifactCategory.DATASET, {"raw_corpus", "sft_chat"}),
        ],
        output_category=ArtifactCategory.ANALYSIS,
        output_subtype="activation_cache",
    ),
    OperationContract(
        op_id="train_sae",
        label="Train Sparse Autoencoder (SAE)",
        modality="llm",
        description="Decompose dense layer activations into sparse, human-interpretable monosemantic features.",
        accepted_inputs=[
            (ArtifactCategory.ANALYSIS, {"activation_cache"}),
            (ArtifactCategory.WEIGHTS, {"base_checkpoint"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="sae_weights",
    ),
    OperationContract(
        op_id="logit_lens",
        label="Logit Lens, Attention & Steering",
        modality="llm",
        description="Inspect intermediate predictions, attention heads, SAE features, and live activation steering.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "lora_adapter", "hf_repo", "sae_weights"}),
        ],
        output_category=ArtifactCategory.ANALYSIS,
        output_subtype="interp_probe",
    ),
    OperationContract(
        op_id="train_image_dit",
        label="Train Image Flow-Matching (MLX)",
        modality="image_gen",
        description="Train a real text/class-conditioned image Flow-Matching generator with live denoising trajectories.",
        accepted_inputs=[
            (ArtifactCategory.DATASET, {"image_caption"}),
            (ArtifactCategory.ARCHITECTURE, {"dit_image"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="dit_checkpoint",
    ),
    OperationContract(
        op_id="train_vlm",
        label="Train Multimodal VLM (MLX)",
        modality="multimodal",
        description="Train a real vision-patch + language VLM with cross-modal patch attribution interpretability.",
        accepted_inputs=[
            (ArtifactCategory.DATASET, {"multimodal_vlm"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="vlm_checkpoint",
    ),
    OperationContract(
        op_id="evaluate",
        label="Run Evaluation Suite",
        modality="llm",
        description="Score a checkpoint on held-out perplexity and custom prompt/JSON rubrics.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "lora_adapter", "hf_repo"}),
        ],
        output_category=ArtifactCategory.ANALYSIS,
        output_subtype="eval_report",
    ),
    OperationContract(
        op_id="serve_local",
        label="Serve Local API",
        modality="all",
        description="Expose weights on /v1/chat/completions or /v1/images/generations with trace logging.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "lora_adapter", "hf_repo", "dit_checkpoint", "vlm_checkpoint"}),
        ],
        output_category=ArtifactCategory.ENDPOINT,
        output_subtype="local_server",
    ),
    OperationContract(
        op_id="export_weights",
        label="Export Portable Weights",
        modality="all",
        description="Package checkpoint into Safetensors, MLX quantized, LoRA adapter, or GGUF bundle.",
        accepted_inputs=[
            (ArtifactCategory.WEIGHTS, {"base_checkpoint", "lora_adapter", "hf_repo", "sae_weights", "dit_checkpoint", "vlm_checkpoint"}),
        ],
        output_category=ArtifactCategory.WEIGHTS,
        output_subtype="exported_bundle",
    ),
]


def compatible_operations_for(artifact: ArtifactRecord) -> dict[str, Any]:
    """Return both compatible next operations and plain-English explanations for blocked ones."""
    valid: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    for op in OPERATIONS:
        matched = any(
            artifact.category == req_cat and artifact.subtype in req_subtypes
            for req_cat, req_subtypes in op.accepted_inputs
        )
        if matched:
            valid.append(
                {
                    "op_id": op.op_id,
                    "label": op.label,
                    "modality": op.modality,
                    "description": op.description,
                    "produces": f"{op.output_category.value} ({op.output_subtype})",
                }
            )
        else:
            req_desc = ", ".join(
                f"{cat.value} ({'/'.join(sorted(subs))})" for cat, subs in op.accepted_inputs
            )
            blocked.append(
                {
                    "op_id": op.op_id,
                    "label": op.label,
                    "reason": f"Requires {req_desc}; this artifact is {artifact.category.value} ({artifact.subtype}).",
                }
            )

    return {"valid": valid, "blocked": blocked}


def build_lineage_graph(artifacts: list[ArtifactRecord]) -> dict[str, Any]:
    """Return nodes and typed edges representing the user's real artifact DAG."""
    id_set = {a.id for a in artifacts}
    nodes = []
    edges = []
    for a in artifacts:
        compat = compatible_operations_for(a)
        nodes.append(
            {
                "id": a.id,
                "name": a.name,
                "category": a.category.value,
                "subtype": a.subtype,
                "modality": a.modality,
                "format": a.format,
                "size_bytes": a.size_bytes,
                "metadata": a.metadata,
                "created_at": a.created_at,
                "valid_ops": compat["valid"],
                "blocked_ops": compat["blocked"],
            }
        )
        for pid in a.parent_ids:
            if pid in id_set:
                edges.append({"source": pid, "target": a.id, "label": f"produced {a.subtype}"})
    return {"nodes": nodes, "edges": edges}
