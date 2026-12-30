"""Dataset ingestion, schema validation, Parquet storage, HF Hub importer, multi-modality datasets, and BPE tokenizer."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from lathe.config import get_artifacts_dir
from lathe.registry import LatheRegistry
from lathe.schemas import ArtifactCategory, ArtifactRecord


def ingest_raw_corpus(
    *,
    registry: LatheRegistry,
    name: str,
    text: str | None = None,
    source_path: Path | None = None,
    val_ratio: float = 0.1,
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Ingest raw text into a versioned Parquet + plain text train/val split artifact."""
    if text is None and source_path is not None:
        text = source_path.read_text(encoding="utf-8", errors="ignore")
    if not text or not text.strip():
        raise ValueError("Corpus text cannot be empty.")

    art_dir = get_artifacts_dir(workspace) / f"ds_{name.replace(' ', '_').lower()}"
    art_dir.mkdir(parents=True, exist_ok=True)

    chunks = [line.strip() for line in text.splitlines() if line.strip()]
    if len(chunks) < 2:
        step = max(200, len(text) // 20)
        chunks = [text[i : i + step] for i in range(0, len(text), step)]

    n_val = max(1, int(len(chunks) * val_ratio))
    train_chunks = chunks[:-n_val] if len(chunks) > n_val else chunks
    val_chunks = chunks[-n_val:]

    train_text = "\n".join(train_chunks)
    val_text = "\n".join(val_chunks)

    (art_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (art_dir / "val.txt").write_text(val_text, encoding="utf-8")

    table = pa.table(
        {
            "split": ["train"] * len(train_chunks) + ["val"] * len(val_chunks),
            "text": train_chunks + val_chunks,
            "char_len": [len(c) for c in train_chunks + val_chunks],
        }
    )
    parquet_path = art_dir / "dataset.parquet"
    pq.write_table(table, parquet_path)

    total_chars = len(train_text) + len(val_text)
    approx_tokens = max(1, total_chars // 4)

    return registry.register_artifact(
        name=name,
        category=ArtifactCategory.DATASET,
        subtype="raw_corpus",
        format="Apache Parquet + UTF-8",
        uri=str(art_dir),
        size_bytes=parquet_path.stat().st_size,
        metadata={
            "num_rows": len(chunks),
            "train_rows": len(train_chunks),
            "val_rows": len(val_chunks),
            "total_chars": total_chars,
            "approx_tokens": approx_tokens,
            "sample_rows": chunks[:3],
        },
    )


def ingest_sft_chat(
    *,
    registry: LatheRegistry,
    name: str,
    records: list[dict[str, Any]],
    val_ratio: float = 0.1,
    workspace: Path | None = None,
    parent_ids: list[str] | None = None,
) -> ArtifactRecord:
    """Ingest chat/instruction pairs into Parquet AND mlx-lm compatible train.jsonl/valid.jsonl."""
    if not records:
        raise ValueError("SFT dataset requires at least 1 record.")

    normalized: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if "messages" in rec and isinstance(rec["messages"], list):
            normalized.append({"messages": rec["messages"]})
        elif "prompt" in rec and "completion" in rec:
            normalized.append(
                {
                    "messages": [
                        {"role": "user", "content": str(rec["prompt"])},
                        {"role": "assistant", "content": str(rec["completion"])},
                    ]
                }
            )
        elif "instruction" in rec and "output" in rec:
            user_text = str(rec["instruction"])
            if rec.get("input"):
                user_text = f"{user_text}\n\n{rec['input']}"
            normalized.append(
                {
                    "messages": [
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": str(rec["output"])},
                    ]
                }
            )
        elif "text" in rec:
            normalized.append({"text": str(rec["text"])})
        else:
            raise ValueError(
                f"Row {idx} missing expected keys ('messages', 'prompt'+'completion', 'instruction'+'output', or 'text')."
            )

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for r in normalized:
        key = json.dumps(r, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(r)

    art_dir = get_artifacts_dir(workspace) / f"sft_{name.replace(' ', '_').lower()}"
    art_dir.mkdir(parents=True, exist_ok=True)

    n_val = max(1, int(len(unique) * val_ratio)) if len(unique) > 1 else 0
    train_rows = unique[:-n_val] if n_val > 0 else unique
    val_rows = unique[-n_val:] if n_val > 0 else unique

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(art_dir / "train.jsonl", train_rows)
    _write_jsonl(art_dir / "valid.jsonl", val_rows)
    _write_jsonl(art_dir / "test.jsonl", val_rows)

    json_strs = [json.dumps(r, ensure_ascii=False) for r in unique]
    table = pa.table(
        {
            "split": ["train"] * len(train_rows) + ["val"] * (len(unique) - len(train_rows)),
            "record_json": json_strs,
            "char_len": [len(s) for s in json_strs],
        }
    )
    parquet_path = art_dir / "dataset.parquet"
    pq.write_table(table, parquet_path)

    avg_chars = sum(len(s) for s in json_strs) / max(len(json_strs), 1)
    return registry.register_artifact(
        name=name,
        category=ArtifactCategory.DATASET,
        subtype="sft_chat",
        format="Apache Parquet + JSONL (mlx-lm)",
        uri=str(art_dir),
        size_bytes=parquet_path.stat().st_size,
        parent_ids=parent_ids or [],
        metadata={
            "num_rows": len(unique),
            "duplicates_removed": len(normalized) - len(unique),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "avg_approx_tokens": round(avg_chars / 4.0, 1),
            "sample_rows": unique[:3],
        },
    )


def ingest_preference_pairs(
    *,
    registry: LatheRegistry,
    name: str,
    records: list[dict[str, Any]],
    workspace: Path | None = None,
    parent_ids: list[str] | None = None,
) -> ArtifactRecord:
    """Ingest (prompt, chosen, rejected) preference pairs for DPO alignment."""
    if not records:
        raise ValueError("Preference dataset requires at least 1 row.")
    clean = []
    for idx, r in enumerate(records):
        if "prompt" not in r or "chosen" not in r or "rejected" not in r:
            raise ValueError(f"Row {idx} requires keys 'prompt', 'chosen', and 'rejected'.")
        clean.append(
            {
                "prompt": str(r["prompt"]),
                "chosen": str(r["chosen"]),
                "rejected": str(r["rejected"]),
            }
        )

    art_dir = get_artifacts_dir(workspace) / f"dpo_{name.replace(' ', '_').lower()}"
    art_dir.mkdir(parents=True, exist_ok=True)
    with (art_dir / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    json_strs = [json.dumps(r, ensure_ascii=False) for r in clean]
    table = pa.table(
        {
            "prompt": [r["prompt"] for r in clean],
            "chosen": [r["chosen"] for r in clean],
            "rejected": [r["rejected"] for r in clean],
            "record_json": json_strs,
            "char_len": [len(s) for s in json_strs],
        }
    )
    parquet_path = art_dir / "dataset.parquet"
    pq.write_table(table, parquet_path)

    return registry.register_artifact(
        name=name,
        category=ArtifactCategory.DATASET,
        subtype="preference_pairs",
        format="Apache Parquet + DPO JSONL",
        uri=str(art_dir),
        size_bytes=parquet_path.stat().st_size,
        parent_ids=parent_ids or [],
        metadata={"num_rows": len(clean), "sample_rows": clean[:3]},
    )


def ingest_rl_prompts(
    *,
    registry: LatheRegistry,
    name: str,
    records: list[dict[str, Any]],
    workspace: Path | None = None,
    parent_ids: list[str] | None = None,
) -> ArtifactRecord:
    """Ingest (prompt, verifier) rows for GRPO / RLVR verifiable-reward reinforcement learning."""
    if not records:
        raise ValueError("RL prompts dataset requires at least 1 row.")
    clean = []
    for idx, r in enumerate(records):
        if "prompt" not in r or "verifier" not in r:
            raise ValueError(f"Row {idx} requires keys 'prompt' and 'verifier'.")
        clean.append({"prompt": str(r["prompt"]), "verifier": str(r["verifier"])})

    art_dir = get_artifacts_dir(workspace) / f"rl_{name.replace(' ', '_').lower()}"
    art_dir.mkdir(parents=True, exist_ok=True)
    with (art_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    json_strs = [json.dumps(r, ensure_ascii=False) for r in clean]
    table = pa.table(
        {
            "prompt": [r["prompt"] for r in clean],
            "verifier": [r["verifier"] for r in clean],
            "record_json": json_strs,
            "char_len": [len(s) for s in json_strs],
        }
    )
    parquet_path = art_dir / "dataset.parquet"
    pq.write_table(table, parquet_path)

    return registry.register_artifact(
        name=name,
        category=ArtifactCategory.DATASET,
        subtype="rl_prompts",
        format="Apache Parquet + RLVR JSONL",
        uri=str(art_dir),
        size_bytes=parquet_path.stat().st_size,
        parent_ids=parent_ids or [],
        metadata={"num_rows": len(clean), "sample_rows": clean[:3]},
    )


def _render_shape_png(shape: str, color: tuple[int, int, int], size: int = 16, jitter: int = 0) -> Image.Image:
    img = Image.new("RGB", (size, size), (18, 18, 24))
    draw = ImageDraw.Draw(img)
    pad = 2 + (jitter % 2)
    if shape == "circle":
        draw.ellipse([pad, pad, size - 1 - pad, size - 1 - pad], fill=color)
    elif shape == "square":
        draw.rectangle([pad, pad, size - 1 - pad, size - 1 - pad], fill=color)
    elif shape == "triangle":
        draw.polygon([(size // 2, pad), (size - 1 - pad, size - 1 - pad), (pad, size - 1 - pad)], fill=color)
    else:  # cross
        mid = size // 2
        draw.rectangle([mid - 2, pad, mid + 2, size - 1 - pad], fill=color)
        draw.rectangle([pad, mid - 2, size - 1 - pad, mid + 2], fill=color)
    return img


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ingest_image_dataset(
    *,
    registry: LatheRegistry,
    name: str,
    items: list[dict[str, Any]],  # [{"image": PIL.Image, "caption": str, "class_id": int}]
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Persist real PNG images + captions into a versioned image_caption dataset artifact."""
    art_dir = get_artifacts_dir(workspace) / f"img_{name.replace(' ', '_').lower()}"
    img_dir = art_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    previews = []
    for idx, it in enumerate(items):
        fname = f"img_{idx:04d}.png"
        pil_img: Image.Image = it["image"]
        pil_img.save(img_dir / fname, format="PNG")
        row = {
            "file": fname,
            "caption": str(it["caption"]),
            "class_id": int(it.get("class_id", 0)),
            "width": pil_img.width,
            "height": pil_img.height,
        }
        manifest.append(row)
        if idx < 6:
            previews.append({**row, "b64": _img_to_b64(pil_img)})

    manifest_path = art_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    table = pa.table(
        {
            "file": [r["file"] for r in manifest],
            "caption": [r["caption"] for r in manifest],
            "class_id": [r["class_id"] for r in manifest],
            "char_len": [len(r["caption"]) for r in manifest],
        }
    )
    parquet_path = art_dir / "dataset.parquet"
    pq.write_table(table, parquet_path)

    classes = sorted({(r["class_id"], r["caption"]) for r in manifest})
    total_bytes = sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file())
    return registry.register_artifact(
        name=name,
        category=ArtifactCategory.DATASET,
        subtype="image_caption",
        modality="image_gen",
        format="PNG Gallery + Apache Parquet",
        uri=str(art_dir),
        size_bytes=total_bytes,
        metadata={
            "num_rows": len(manifest),
            "resolution": manifest[0]["width"] if manifest else 16,
            "classes": [{"id": cid, "label": lbl} for cid, lbl in classes],
            "sample_previews": previews,
        },
    )


def ingest_vlm_dataset(
    *,
    registry: LatheRegistry,
    name: str,
    items: list[dict[str, Any]],  # [{"image": PIL.Image, "question": str, "answer": str}]
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Persist interleaved image + question + answer pairs for Multimodal VLM training."""
    art_dir = get_artifacts_dir(workspace) / f"vlm_{name.replace(' ', '_').lower()}"
    img_dir = art_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    previews = []
    for idx, it in enumerate(items):
        fname = f"vlm_{idx:04d}.png"
        pil_img: Image.Image = it["image"]
        pil_img.save(img_dir / fname, format="PNG")
        row = {
            "file": fname,
            "question": str(it["question"]),
            "answer": str(it["answer"]),
            "width": pil_img.width,
            "height": pil_img.height,
        }
        manifest.append(row)
        if idx < 4:
            previews.append({**row, "b64": _img_to_b64(pil_img)})

    (art_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    table = pa.table(
        {
            "file": [r["file"] for r in manifest],
            "question": [r["question"] for r in manifest],
            "answer": [r["answer"] for r in manifest],
            "char_len": [len(r["question"]) + len(r["answer"]) for r in manifest],
        }
    )
    pq.write_table(table, art_dir / "dataset.parquet")
    total_bytes = sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file())

    return registry.register_artifact(
        name=name,
        category=ArtifactCategory.DATASET,
        subtype="multimodal_vlm",
        modality="multimodal",
        format="Interleaved PNG + Parquet",
        uri=str(art_dir),
        size_bytes=total_bytes,
        metadata={
            "num_rows": len(manifest),
            "resolution": manifest[0]["width"] if manifest else 16,
            "sample_previews": previews,
        },
    )


def import_hf_dataset(
    *,
    registry: LatheRegistry,
    repo_id: str,
    config_name: str = "default",
    split: str = "train",
    max_rows: int = 200,
    target_subtype: str = "raw_corpus",  # raw_corpus | sft_chat
    text_column: str = "text",
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Pull real rows from Hugging Face Datasets Server API into a local Lathe Parquet artifact."""
    rows: list[dict[str, Any]] = []
    offset = 0
    batch = min(100, max_rows)
    with httpx.Client(timeout=30.0) as client:
        while len(rows) < max_rows:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset={repo_id}&config={config_name}&split={split}&offset={offset}&length={batch}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
            fetched = [r["row"] for r in data.get("rows", [])]
            if not fetched:
                break
            rows.extend(fetched)
            offset += len(fetched)
            if len(fetched) < batch:
                break

    if not rows:
        raise ValueError(f"No rows returned from Hugging Face dataset {repo_id} ({config_name}/{split}).")

    short_name = repo_id.replace("/", "-") + f"-{split}-{len(rows)}"
    if target_subtype == "sft_chat":
        return ingest_sft_chat(registry=registry, name=short_name, records=rows[:max_rows], workspace=workspace)

    # Raw corpus: extract text_column (or fallback to first string field)
    lines: list[str] = []
    for r in rows[:max_rows]:
        if text_column in r and r[text_column]:
            lines.append(str(r[text_column]).replace("\n", " "))
        else:
            str_vals = [str(v) for v in r.values() if isinstance(v, str) and v.strip()]
            if str_vals:
                lines.append(" ".join(str_vals).replace("\n", " "))
    return ingest_raw_corpus(registry=registry, name=short_name, text="\n".join(lines), workspace=workspace)


def generate_seed_prompts(
    *,
    api_base_url: str,
    api_key: str,
    model_name: str,
    topic: str,
    count: int = 25,
) -> list[str]:
    """Use an OpenAI-compatible teacher LLM to auto-generate N diverse user prompts on a topic."""
    base = api_base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    instruction = (
        f"Generate exactly {count} diverse, realistic, distinct user prompts about: {topic}.\n"
        "Vary difficulty, phrasing, and edge cases. Return ONLY a plain newline-separated list "
        "with no numbering, no bullets, and no intro/outro text."
    )
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{base}/chat/completions",
            headers=headers,
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": instruction}],
                "temperature": 0.9,
                "max_tokens": min(4096, count * 40),
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]

    lines = []
    for raw in content.splitlines():
        cleaned = raw.strip().lstrip("0123456789.-•* ")
        if cleaned and len(cleaned) > 5:
            lines.append(cleaned)
    return lines[:count]


def generate_synthetic_dataset(
    *,
    registry: LatheRegistry,
    name: str,
    api_base_url: str,
    api_key: str,
    model_name: str,
    system_prompt: str,
    seed_prompts: list[str],
    target_subtype: str = "sft_chat",  # sft_chat | preference_pairs
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Distill synthetic SFT or DPO datasets from any OpenAI-compatible teacher model (API, Ollama, or local Lathe)."""
    if not seed_prompts:
        raise ValueError("Provide at least 1 seed prompt/topic.")
    base = api_base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    with httpx.Client(timeout=60.0) as client:
        for seed in seed_prompts:
            seed_clean = seed.strip()
            if not seed_clean:
                continue
            resp = client.post(
                f"{base}/chat/completions",
                headers=headers,
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": seed_clean},
                    ],
                    "temperature": 0.7,
                    "max_tokens": 256,
                },
            )
            resp.raise_for_status()
            body = resp.json()
            chosen = body["choices"][0]["message"]["content"].strip()

            if target_subtype == "preference_pairs":
                # Ask for a deliberately weak/unhelpful baseline response as the rejected pair
                bad_resp = client.post(
                    f"{base}/chat/completions",
                    headers=headers,
                    json={
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": "Give a brief, overly vague, unhelpful answer."},
                            {"role": "user", "content": seed_clean},
                        ],
                        "temperature": 0.8,
                        "max_tokens": 120,
                    },
                )
                bad_resp.raise_for_status()
                rejected = bad_resp.json()["choices"][0]["message"]["content"].strip()
                dpo_rows.append({"prompt": seed_clean, "chosen": chosen, "rejected": rejected})
            else:
                sft_rows.append({"prompt": seed_clean, "completion": chosen})

    if target_subtype == "preference_pairs":
        return ingest_preference_pairs(registry=registry, name=name, records=dpo_rows, workspace=workspace)
    return ingest_sft_chat(registry=registry, name=name, records=sft_rows, workspace=workspace)


def preview_dataset(artifact: ArtifactRecord, limit: int = 5) -> dict[str, Any]:
    """Read real rows and length distribution from a Parquet dataset artifact."""
    base = Path(artifact.uri)
    if artifact.subtype in {"image_caption", "multimodal_vlm"}:
        return {
            "rows": artifact.metadata.get("sample_previews", [])[:limit],
            "total_rows": artifact.metadata.get("num_rows", 0),
            "histogram": [],
            "is_visual": True,
        }

    parquet_path = base / "dataset.parquet"
    if not parquet_path.exists():
        return {"rows": artifact.metadata.get("sample_rows", [])[:limit], "histogram": []}

    table = pq.read_table(parquet_path)
    df_dict = table.to_pydict()
    lengths = df_dict.get("char_len", [])
    rows: list[Any] = []
    if "record_json" in df_dict:
        for s in df_dict["record_json"][:limit]:
            rows.append(json.loads(s))
    elif "text" in df_dict:
        rows = [{"text": t} for t in df_dict["text"][:limit]]

    tok_lens = [max(1, int(c // 4)) for c in lengths]
    histogram: list[dict[str, Any]] = []
    if tok_lens:
        lo, hi = min(tok_lens), max(tok_lens)
        span = max(1, (hi - lo + 1) // 5)
        for i in range(5):
            b_lo = lo + i * span
            b_hi = hi if i == 4 else (b_lo + span - 1)
            cnt = sum(1 for x in tok_lens if b_lo <= x <= b_hi)
            histogram.append({"bucket": f"{b_lo}-{b_hi} tok", "count": cnt})

    return {"rows": rows, "total_rows": len(lengths), "histogram": histogram}


def train_bpe_tokenizer(
    *,
    registry: LatheRegistry,
    corpus_artifact: ArtifactRecord,
    name: str,
    vocab_size: int = 2048,
    workspace: Path | None = None,
) -> ArtifactRecord:
    """Train a real Byte-Level BPE tokenizer on a raw_corpus dataset artifact."""
    train_txt = Path(corpus_artifact.uri) / "train.txt"
    if not train_txt.exists():
        raise FileNotFoundError(f"Expected {train_txt} inside corpus artifact.")

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"],
    )
    tok.train([str(train_txt)], trainer=trainer)

    tok_dir = get_artifacts_dir(workspace) / f"tok_{name.replace(' ', '_').lower()}"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_file = tok_dir / "tokenizer.json"
    tok.save(str(tok_file))

    return registry.register_artifact(
        name=name,
        category=ArtifactCategory.TOKENIZER,
        subtype="bpe",
        format="Hugging Face tokenizer.json",
        uri=str(tok_dir),
        size_bytes=tok_file.stat().st_size,
        parent_ids=[corpus_artifact.id],
        metadata={
            "vocab_size": tok.get_vocab_size(),
            "requested_vocab_size": vocab_size,
            "special_tokens": ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"],
        },
    )


def seed_starter_artifacts(registry: LatheRegistry, workspace: Path | None = None) -> None:
    """Ensure clean, real starter datasets/blueprints exist for LLM, Post-Training, Image Gen, and VLM."""
    existing = registry.list_artifacts()
    existing_subtypes = {(a.category.value, a.subtype) for a in existing}

    # 1. Starter LLM corpus + BPE tokenizer
    if ("Dataset", "raw_corpus") not in existing_subtypes:
        starter_prose = "\n".join(
            [
                "Machine learning models learn statistical structure from data by minimizing a differentiable loss function.",
                "A transformer processes tokens in parallel using self-attention and position-wise feed-forward networks.",
                "Grouped-query attention shares key and value projections across multiple query heads to shrink KV cache memory.",
                "Rotary position embeddings rotate query and key vectors so attention naturally encodes relative token distances.",
                "RMSNorm stabilizes residual streams by normalizing activation magnitude without computing or subtracting the mean.",
                "SwiGLU combines a SiLU-gated projection with a linear value projection to improve transformer expressivity.",
                "Low-rank adaptation freezes base model weights and updates compact factorized matrices A and B during fine-tuning.",
                "Quantized LoRA stores frozen base weights in four-bit blocks while keeping trainable adapter gradients in full precision.",
                "Overfitting occurs when training loss continues to decrease while held-out evaluation loss begins to rise.",
                "The logit lens projects intermediate residual stream activations through the final norm and unembedding matrix.",
                "Sparse autoencoders decompose polysemantic neuron activations into cleaner, more interpretable feature directions.",
                "Apple Silicon unified memory lets both CPU and Metal GPU access the same tensor buffers without PCIe copies.",
                "Checkpoint portability in Safetensors and GGUF guarantees your trained weights run anywhere without vendor lock-in.",
                "Evaluating checkpoints on held-out prompts alongside perplexity prevents silent regressions before deployment.",
            ]
            * 35
        )
        corpus_art = ingest_raw_corpus(
            registry=registry, name="ml-notes-starter-corpus", text=starter_prose, workspace=workspace
        )
        train_bpe_tokenizer(
            registry=registry,
            corpus_artifact=corpus_art,
            name="ml-notes-bpe-512",
            vocab_size=512,
            workspace=workspace,
        )

    # 2. Starter SFT chat dataset
    if ("Dataset", "sft_chat") not in existing_subtypes:
        sft_records = [
            {
                "prompt": "Classify this bug and reply in JSON: Webhook deliveries retried 4 times after HTTP 502.",
                "completion": '{"severity":"P2","area":"webhooks","reply":"Transient 502 responses triggered idempotent retries; no duplicate writes occurred."}',
            },
            {
                "prompt": "Classify this bug and reply in JSON: User uploaded a 90MB CSV and received HTTP 413.",
                "completion": '{"severity":"P2","area":"ingestion","reply":"Your 90MB file exceeded the 50MB API cap; please split the CSV or use bulk import."}',
            },
            {
                "prompt": "Classify this bug and reply in JSON: Production database primary failed over and writes return 500.",
                "completion": '{"severity":"P1","area":"database","reply":"We are actively investigating write errors following primary failover and will update in 15 minutes."}',
            },
            {
                "prompt": "Classify this bug and reply in JSON: Exported PDF chart has slightly clipped legend text.",
                "completion": '{"severity":"P3","area":"reporting","reply":"Thanks for flagging the PDF legend clipping; we have queued a layout fix for the next release."}',
            },
        ] * 8
        ingest_sft_chat(registry=registry, name="triage-json-starter-sft", records=sft_records, workspace=workspace)

    # 3. Starter DPO Preference Pairs
    if ("Dataset", "preference_pairs") not in existing_subtypes:
        pref_records = [
            {
                "prompt": "Machine learning models",
                "chosen": " learn statistical structure from data by minimizing a differentiable loss function.",
                "rejected": " are just random guesses that ignore the loss and output noise.",
            },
            {
                "prompt": "Grouped-query attention",
                "chosen": " shares key and value projections across multiple query heads to shrink KV cache memory.",
                "rejected": " duplicates every single key and value matrix unnecessarily.",
            },
            {
                "prompt": "Sparse autoencoders",
                "chosen": " decompose polysemantic neuron activations into cleaner, more interpretable feature directions.",
                "rejected": " compress every neuron into one dense tangled vector.",
            },
            {
                "prompt": "Overfitting occurs when",
                "chosen": " training loss continues to decrease while held-out evaluation loss begins to rise.",
                "rejected": " both training and evaluation losses steadily improve together.",
            },
        ] * 4
        ingest_preference_pairs(
            registry=registry, name="ml-accuracy-starter-dpo", records=pref_records, workspace=workspace
        )

    # 4. Starter RLVR / GRPO Prompts
    if ("Dataset", "rl_prompts") not in existing_subtypes:
        rl_records = [
            {"prompt": "Machine learning models", "verifier": "contains:loss"},
            {"prompt": "Grouped-query attention", "verifier": "contains:memory"},
            {"prompt": "Sparse autoencoders", "verifier": "contains:feature"},
            {"prompt": "A transformer processes", "verifier": "contains:attention"},
        ]
        ingest_rl_prompts(registry=registry, name="ml-concepts-starter-rlvr", records=rl_records, workspace=workspace)

    # 5. Starter Architecture Blueprints (LLM + Image DiT)
    if ("Architecture", "transformer_llm") not in existing_subtypes:
        arch_dir = get_artifacts_dir(workspace) / "arch_lathe_tiny_gqa"
        arch_dir.mkdir(parents=True, exist_ok=True)
        arch_cfg = {
            "name": "lathe-tiny-gqa-2m",
            "vocab_size": 512,
            "d_model": 192,
            "n_layers": 4,
            "n_heads": 6,
            "n_kv_heads": 2,
            "d_ff": 512,
            "max_seq_len": 128,
            "rope_theta": 10000.0,
            "tie_embeddings": True,
        }
        cfg_path = arch_dir / "architecture.json"
        cfg_path.write_text(json.dumps(arch_cfg, indent=2), encoding="utf-8")
        registry.register_artifact(
            name="lathe-tiny-gqa-2m",
            category=ArtifactCategory.ARCHITECTURE,
            subtype="transformer_llm",
            format="Lathe Arch JSON (RMSNorm + RoPE + GQA + SwiGLU)",
            uri=str(arch_dir),
            size_bytes=cfg_path.stat().st_size,
            metadata=arch_cfg,
        )

    # 5b. Starter Nanochat-style Architecture Blueprint (d=6: ReLU², QK-Norm, param-free RMSNorm, untied)
    if not any(a.name == "nanochat-d6-mini" for a in existing):
        nc_dir = get_artifacts_dir(workspace) / "arch_nanochat_d6_mini"
        nc_dir.mkdir(parents=True, exist_ok=True)
        nc_cfg = {
            "name": "nanochat-d6-mini",
            "vocab_size": 512,
            "d_model": 384,
            "n_layers": 6,
            "n_heads": 6,
            "n_kv_heads": 6,
            "d_ff": 1536,
            "max_seq_len": 256,
            "rope_theta": 10000.0,
            "tie_embeddings": False,
            "norm_type": "rmsnorm_nofit",
            "qk_norm": True,
            "mlp_type": "relu_sq",
            "n_experts": 4,
            "moe_top_k": 2,
            "sliding_window": None,
        }
        nc_path = nc_dir / "architecture.json"
        nc_path.write_text(json.dumps(nc_cfg, indent=2), encoding="utf-8")
        registry.register_artifact(
            name="nanochat-d6-mini",
            category=ArtifactCategory.ARCHITECTURE,
            subtype="transformer_llm",
            format="Nanochat Arch (NoParam RMSNorm + QK-Norm + ReLU²)",
            uri=str(nc_dir),
            size_bytes=nc_path.stat().st_size,
            metadata=nc_cfg,
        )

    # 6. Starter HF Base Weights
    if ("Weights", "hf_repo") not in existing_subtypes:
        for repo, params in [
            ("mlx-community/Qwen2.5-1.5B-Instruct-4bit", 1500),
            ("mlx-community/Qwen2.5-3B-Instruct-4bit", 3100),
        ]:
            registry.register_artifact(
                name=repo,
                category=ArtifactCategory.WEIGHTS,
                subtype="hf_repo",
                format="MLX 4-bit Safetensors (Hugging Face Hub)",
                uri=repo,
                size_bytes=int(params * 580_000),
                metadata={"hf_repo": repo, "param_count_millions": params, "quantized_bits": 4},
            )

    # 7. Starter Image-Caption Dataset (real 16x16 geometric color icons for fast local MLX Flow-Matching!)
    if ("Dataset", "image_caption") not in existing_subtypes:
        specs = [
            (0, "red circle", "circle", (235, 64, 64)),
            (1, "blue square", "square", (64, 130, 245)),
            (2, "green triangle", "triangle", (52, 211, 120)),
            (3, "gold cross", "cross", (245, 195, 55)),
        ]
        img_items = []
        for cid, cap, shape, base_rgb in specs:
            for k in range(12):
                rgb = tuple(int(np.clip(c + ((k % 3) - 1) * 14, 0, 255)) for c in base_rgb)
                img_items.append({"image": _render_shape_png(shape, rgb, size=16, jitter=k), "caption": cap, "class_id": cid})
        ingest_image_dataset(registry=registry, name="geometric-icons-16px", items=img_items, workspace=workspace)

    # 8. Starter Multimodal VLM Dataset (real 16x16 colored shapes with Q&A)
    if ("Dataset", "multimodal_vlm") not in existing_subtypes:
        specs = [
            ("red circle", "circle", (235, 64, 64)),
            ("blue square", "square", (64, 130, 245)),
            ("green triangle", "triangle", (52, 211, 120)),
            ("gold cross", "cross", (245, 195, 55)),
        ]
        vlm_items = []
        for label, shape, base_rgb in specs:
            color_word, shape_word = label.split()
            for k in range(8):
                rgb = tuple(int(np.clip(c + ((k % 3) - 1) * 10, 0, 255)) for c in base_rgb)
                pil = _render_shape_png(shape, rgb, size=16, jitter=k)
                vlm_items.append({"image": pil, "question": "What color and shape is this?", "answer": label})
                vlm_items.append({"image": pil, "question": "What shape is shown?", "answer": shape_word})
                vlm_items.append({"image": pil, "question": "What color is the icon?", "answer": color_word})
        ingest_vlm_dataset(registry=registry, name="visual-shapes-vlm", items=vlm_items, workspace=workspace)
