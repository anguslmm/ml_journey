"""Smaller steps: importing from Hugging Face, training a tokenizer, and generating samples."""

from __future__ import annotations

import json
from pathlib import Path

from ..blocks import Block
from ..families import text
from ..families.text_data import FormatError, write_dataset
from .base import Choice, Estimate, Issue, RunContext, Setting, Slot, Step


class ImportHub(Step):
    kind = "import"
    label = "Import"
    summary = "Bring a model, dataset or tokenizer in from Hugging Face by name."
    slots = []
    makes = ["weights", "dataset", "tokenizer"]
    families = ("text", "image")

    def settings(self, inputs):
        return [
            Setting("what", "What to import", "choice", "weights", "The kind of block to make.",
                    [Choice("weights", "A model"), Choice("dataset", "A dataset"), Choice("tokenizer", "A tokenizer")]),
            Setting("repo", "Name on Hugging Face", "text", "", "Such as Qwen/Qwen3-0.6B or roneneldan/TinyStories."),
            Setting("subset", "Subset", "text", "", "Some datasets have named parts. Leave empty for the default.",
                    advanced=True),
            Setting("split", "Split", "text", "train", "Which part of a dataset to take.", advanced=True),
            Setting("keep_where", "Keep only rows where", "text", "", "For datasets: a column and a value, such as "
                    "level = Level 5. Several conditions can be joined with \"and\". Leave empty to keep every row.",
                    advanced=True),
            Setting("max_rows", "Maximum rows", "int", 20000,
                    "Big datasets are cut to this many rows, so imports stay quick. 0 takes everything.",
                    min=0, max=100_000_000),
            Setting("output_name", "Name", "text", "", "Leave empty to use the name on Hugging Face.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        repo = (settings.get("repo") or "").strip()
        if not repo or "/" not in repo:
            return self.summary, [Issue("error", "Enter a name like owner/name, as shown on Hugging Face.", "repo")], Estimate()
        issues = []
        if settings["what"] == "dataset" and int(settings["max_rows"]) == 0:
            issues.append(Issue("warning", "Taking every row of a large dataset can download many gigabytes.", "max_rows"))
        return f"Import {repo} from Hugging Face.", issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        s = ctx.settings
        repo = s["repo"].strip()
        name = s.get("output_name") or repo.split("/")[-1]
        if s["what"] == "dataset":
            from datasets import load_dataset

            ctx.stage("Downloading rows")
            limit = int(s["max_rows"])
            ds = load_dataset(repo, s.get("subset") or None, split=s.get("split") or "train", streaming=bool(limit))
            rows = []
            keep = parse_filter(s.get("keep_where") or "")
            seen = 0
            for i, row in enumerate(ds):
                if limit and len(rows) >= limit:
                    break
                seen += 1
                if keep and not all(str(row.get(col, "")).strip() == val for col, val in keep):
                    continue
                rows.append(dict(row))
                if len(rows) % 2000 == 0:
                    ctx.emit("progress", {"done": i, "total": limit or None, "unit": "rows"})
            if keep and not rows:
                raise ValueError(f"No rows matched \"{s['keep_where']}\" in the {seen:,} rows read. Check the column "
                                 "name and value; values must match exactly.")
            from ..families import image, multimodal

            if image.has_images(rows) and multimodal.hub_rows_are_multimodal(rows):
                out = ctx.new_block("dataset", name, "multimodal", {}, source={"kind": "hub", "repo": repo})
                saved = multimodal.rows_from_hub(rows, Path(out.path))
                attrs = multimodal.write_dataset(Path(out.path), saved)
                ctx.update_block(out.id, attrs)
                ctx.log(f"Imported {attrs['rows']:,} pictures with conversations.")
                return
            if image.has_images(rows):
                out = ctx.new_block("dataset", name, "image", {}, source={"kind": "hub", "repo": repo})
                saved = image.rows_from_hub(rows, Path(out.path))
                attrs = image.write_image_dataset(Path(out.path), saved)
                ctx.update_block(out.id, attrs)
                ctx.log(f"Imported {attrs['rows']:,} images ({attrs['captioned']:,} with captions).")
                return
            out = ctx.new_block("dataset", name, "text", {}, source={"kind": "hub", "repo": repo})
            try:
                attrs = write_dataset(Path(out.path), rows)
            except FormatError as e:
                raise ValueError(str(e)) from e
            ctx.update_block(out.id, attrs)
            ctx.log(f"Imported {attrs['rows']:,} rows as {attrs['format']} data.")
            return
        from huggingface_hub import list_repo_files, snapshot_download

        ctx.stage("Downloading files")
        if s["what"] == "weights" and "model_index.json" in list_repo_files(repo):
            self._import_pipeline(ctx, repo, name)
            return
        patterns = ["*.json", "*.txt", "*.model", "tokenizer*", "*.jinja"]
        if s["what"] == "weights":
            patterns += ["*.safetensors"]
        block_type = s["what"]
        out = ctx.new_block(block_type, name, "text", {}, source={"kind": "hub", "repo": repo})
        snapshot_download(repo, local_dir=out.path, allow_patterns=patterns)
        tok = text.load_tokenizer(out.path)
        if block_type == "tokenizer":
            ctx.update_block(out.id, {"vocab_size": len(tok)})
            return
        config = json.loads((Path(out.path) / "config.json").read_text())
        archs = config.get("architectures") or []
        from ..families import multimodal

        if multimodal.is_vlm_config(config):
            if not list(Path(out.path).glob("*.safetensors")):
                raise ValueError(f"{repo} has no weights in safetensors format.")
            ctx.update_block(out.id, {**multimodal.model_attrs_from_config(Path(out.path)),
                                      "params": _count_safetensors(Path(out.path))}, family="multimodal")
            ctx.log(f"Imported {name}, a model that sees pictures and writes text.")
            return
        if not any(a.endswith("ForCausalLM") for a in archs):
            raise ValueError(f"{repo} isn't a text generation model ({', '.join(archs) or 'unknown type'}). "
                             "Other kinds of model are coming in later milestones.")
        if not list(Path(out.path).glob("*.safetensors")):
            raise ValueError(f"{repo} has no weights in safetensors format, which this milestone needs.")
        params = _count_safetensors(Path(out.path))
        c = config.get("text_config", config)
        ctx.update_block(out.id, {
            "params": params, "layers": c.get("num_hidden_layers"), "width": c.get("hidden_size"),
            "heads": c.get("num_attention_heads"), "ffn": c.get("intermediate_size"),
            "vocab_size": c.get("vocab_size"), "context": c.get("max_position_embeddings"),
            "model_type": c.get("model_type"), "chat_template": bool(getattr(tok, "chat_template", None)),
        })
        ctx.log(f"Imported {name}, about {params / 1e6:,.0f}M parameters.")


    @staticmethod
    def _import_pipeline(ctx: RunContext, repo: str, name: str) -> None:
        """A diffusers pipeline: an image generator made of several parts."""
        from huggingface_hub import list_repo_files, snapshot_download

        from ..families import image

        files = list_repo_files(repo)
        # Prefer safetensors. Older repos only have PyTorch .bin files; those are loaded in a mode
        # that reads tensors only and can't run code.
        weights = "safetensors" if any(f.endswith(".safetensors") for f in files) else "bin"
        out = ctx.new_block("weights", name, "image", {}, source={"kind": "hub", "repo": repo})
        snapshot_download(repo, local_dir=out.path, allow_patterns=["*.json", "*.txt", f"*.{weights}", "*/*.json",
                                                                       "*/*.txt", f"*/*.{weights}", "*/*.model"],
                          ignore_patterns=["*.fp16.*", "*non_ema*", "*.ema.*", "*.msgpack", "*flax*"])
        if not list(Path(out.path).rglob(f"*.{weights}")):
            raise ValueError(f"{repo} has no PyTorch weights.")
        if weights == "bin":
            ctx.log("This model only has older .bin weight files; they were loaded as plain tensors.")
        attrs = image.pipeline_attrs(Path(out.path))
        ctx.update_block(out.id, attrs)
        kind = "text-to-image model" if attrs["text_to_image"] else "image model"
        ctx.log(f"Imported {name}, a {kind} ({attrs['pipeline']}) of about {attrs['params'] / 1e6:,.0f}M parameters.")


def _count_safetensors(path: Path) -> int:
    from safetensors import safe_open

    total = 0
    for f in path.glob("*.safetensors"):
        with safe_open(str(f), framework="pt") as st:
            for k in st.keys():
                n = 1
                for d in st.get_slice(k).get_shape():
                    n *= d
                total += n
    return total


class TrainTokenizer(Step):
    kind = "train_tokenizer"
    label = "Train tokenizer"
    summary = "Learn how to split text into pieces, from your own data."
    slots = [Slot("data", "Text to learn from", ["dataset"], "Any text dataset.")]
    makes = ["tokenizer"]

    def settings(self, inputs):
        return [
            Setting("vocab_size", "Number of pieces", "int", 8192,
                    "More pieces means each word takes fewer tokens, but the model's first and last layers get "
                    "bigger. Simple text needs few; general text uses 32,000 or more.", min=260, max=262144),
            Setting("output_name", "Name", "text", "", "Leave empty for an automatic name.", advanced=True),
        ]

    def check(self, inputs, settings, backend):
        data: Block = inputs["data"]
        issues = []
        if (data.family or "text") != "text":
            issues.append(Issue("error", "Tokenizers are learned from text.", "data"))
        if data.attrs.get("format") == "pref":
            issues.append(Issue("error", "Learn a tokenizer from plain text or conversations.", "data"))
        chars = data.attrs.get("chars") or 0
        if chars and chars < int(settings["vocab_size"]) * 50:
            issues.append(Issue("warning", "That's a lot of pieces for this little text. Some will be rare and "
                                "poorly learned.", "vocab_size"))
        return f"Learn {settings['vocab_size']:,} word pieces from {data.name}.", issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        text.train_tokenizer(ctx)


class Generate(Step):
    kind = "generate"
    label = "Generate"
    summary = "Ask a model some prompts and keep its answers as a report."
    slots = [Slot("model", "Model", ["weights", "adapter"], "The model to ask."),
             Slot("images", "Pictures", ["dataset"], "Only for models that see pictures: the pictures to ask about.",
                  optional=True)]
    makes = ["report"]
    families = ("text", "image", "multimodal")

    def settings(self, inputs):
        model = inputs.get("model")
        if model is not None and model.family == "multimodal":
            from ..families import multimodal

            return multimodal.generate_settings(model, inputs.get("images"))
        if model is not None and model.family == "image":
            from ..families import image

            return image.generate_settings(model)
        chat = bool(model and model.attrs.get("chat_template")) or bool(model and model.attrs.get("objective") == "sup")
        return [
            Setting("prompts", "Prompts", "lines", ["Once upon a time"], "One prompt per line."),
            Setting("as_chat", "Treat prompts as", "choice", "chat" if chat else "text",
                    "Chat models expect a request; other models continue whatever text you give them.",
                    [Choice("text", "Text to continue"), Choice("chat", "Chat requests")]),
            Setting("max_new_tokens", "Length", "int", 96, "Tokens to write per prompt.", min=1, max=4096),
            Setting("temperature", "Temperature", "float", 0.8,
                    "How adventurous the writing is. 0 always picks the most likely word.", min=0, max=2),
            Setting("seed", "Seed", "int", 0, "Change for different samples.", min=0, max=2**31 - 1, advanced=True),
        ]

    def check(self, inputs, settings, backend):
        model: Block = inputs["model"]
        issues = []
        if model.family == "multimodal":
            from ..families import multimodal

            return multimodal.generate_check(inputs, settings)
        if "images" in inputs:
            issues.append(Issue("note", f"{model.name} doesn't look at pictures, so they'll be ignored.", "images"))
        if model.family == "image":
            if model.type == "adapter" and not model.attrs.get("base_id"):
                issues.append(Issue("error", "This adapter doesn't know its base model.", "model"))
            if "prompts" in settings and not [p for p in settings["prompts"] or [] if p.strip()]:
                issues.append(Issue("error", "Add at least one prompt.", "prompts"))
            n = int(settings["count"]) * max(1, len([p for p in settings.get("prompts") or [""] if p.strip()]))
            return f"Draw {n} picture(s) with {model.name}.", issues, Estimate()
        if not [p for p in settings.get("prompts") or [] if p.strip()]:
            issues.append(Issue("error", "Add at least one prompt.", "prompts"))
        if model.type == "adapter" and not model.attrs.get("base_id"):
            issues.append(Issue("error", "This adapter doesn't know its base model.", "model"))
        return f"Ask {model.name} {len(settings.get('prompts') or [])} prompt(s).", issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        s = ctx.settings
        block = ctx.inputs["model"]
        if block.family == "multimodal":
            from ..families import multimodal

            multimodal.generate(ctx, block, ctx.get_block)
            return
        if block.family == "image":
            from ..families import image

            image.generate(ctx, block, ctx.get_block)
            return
        ctx.stage("Loading the model")
        model, tok = text.load_model(block, ctx.get_block, text.pick_device(ctx.device), trainable=False)
        prompts = [p for p in s["prompts"] if p.strip()]
        texts = [text.plain_prompt(tok, [{"role": "user", "content": p}]) if s["as_chat"] == "chat" else p for p in prompts]
        ctx.stage("Writing")
        outs = text.generate(model, tok, texts, text.pick_device(ctx.device), int(s["max_new_tokens"]),
                             float(s["temperature"]), int(s["seed"]))
        results = [{"prompt": p, "output": o} for p, o in zip(prompts, outs)]
        ctx.emit("sample", {"step": 0, "samples": results})
        out = ctx.new_block("report", f"Samples from {block.name}", "text",
                            {"kind": "samples", "model_id": block.id, "count": len(results)})
        (Path(out.path) / "samples.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))


def parse_filter(text: str) -> list[tuple[str, str]]:
    """'level = Level 5 and type = Algebra' as [(column, value), ...]."""
    out = []
    for part in [p for p in text.split(" and ") if p.strip()]:
        if "=" not in part:
            raise ValueError(f"Couldn't read the condition \"{part.strip()}\". Write it as column = value.")
        col, val = part.split("=", 1)
        out.append((col.strip(), val.strip().strip("\"'")))
    return out
