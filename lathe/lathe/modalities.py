"""Modality Plugin Architecture: LLM, Image Generation (Diffusion/DiT), and Multimodal (VLM)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModalityPlugin:
    id: str
    name: str
    description: str
    dataset_subtypes: list[str]
    architecture_subtypes: list[str]
    weight_subtypes: list[str]
    operations: list[str]
    interp_probes: list[str]
    serving_endpoint: str


MODALITY_PLUGINS: dict[str, ModalityPlugin] = {
    "llm": ModalityPlugin(
        id="llm",
        name="Language Models (LLM)",
        description="Decoder-only Transformers: pretraining from scratch, LoRA/QLoRA, DPO, GRPO/RLVR, weight merging, Logit Lens, SAEs & steering.",
        dataset_subtypes=["raw_corpus", "sft_chat", "preference_pairs", "rl_prompts"],
        architecture_subtypes=["transformer_llm"],
        weight_subtypes=["base_checkpoint", "lora_adapter", "hf_repo", "sae_weights", "exported_bundle"],
        operations=[
            "train_tokenizer",
            "pretrain",
            "finetune_lora",
            "dpo_align",
            "grpo_rlvr",
            "merge_weights",
            "capture_activations",
            "train_sae",
            "evaluate",
            "logit_lens",
            "serve_local",
            "export_weights",
        ],
        interp_probes=["logit_lens", "attention_heads", "sae_features", "activation_steering"],
        serving_endpoint="/v1/chat/completions",
    ),
    "image_gen": ModalityPlugin(
        id="image_gen",
        name="Image Generation (Diffusion / Flow Matching)",
        description="Class/text-conditioned Flow-Matching & Denoising Diffusion models locally in MLX (or Diffusers LoRA on Colab GPUs).",
        dataset_subtypes=["image_caption"],
        architecture_subtypes=["dit_image"],
        weight_subtypes=["dit_checkpoint", "exported_bundle"],
        operations=["train_image_dit", "serve_image", "export_weights"],
        interp_probes=["denoising_trajectory"],
        serving_endpoint="/v1/images/generations",
    ),
    "multimodal": ModalityPlugin(
        id="multimodal",
        name="Multimodal Vision-Language (VLM)",
        description="Vision patch encoder + cross-modal projector + language decoder trained on interleaved image+question+answer pairs.",
        dataset_subtypes=["multimodal_vlm"],
        architecture_subtypes=["vlm"],
        weight_subtypes=["vlm_checkpoint", "exported_bundle"],
        operations=["train_vlm", "vlm_attribution", "serve_vlm", "export_weights"],
        interp_probes=["cross_modal_patch_attribution"],
        serving_endpoint="/v1/chat/completions (with image_b64)",
    ),
}


def list_modalities() -> list[dict]:
    return [asdict(p) for p in MODALITY_PLUGINS.values()]
