"""The Train step. Pretraining, continued pretraining and fine-tuning are all this one step:
it takes starting weights (or an architecture, meaning random weights) and data."""

from __future__ import annotations

from typing import Any

from ..blocks import DATASET_FORMATS, Block
from ..families import text
from .base import Choice, Estimate, Issue, RunContext, Setting, Slot, Step

# Which dataset formats each goal can learn from.
GOAL_FORMATS = {"next": ["plain", "chat"], "sup": ["chat"]}
GOALS = [
    Choice("next", "Next word", "Learn to continue text. This is how pretraining works, and how a model learns new knowledge or style."),
    Choice("sup", "Examples", "Learn from conversations or request and answer pairs. Only the replies are learned, not the requests."),
]
UTIL_PCT = {"cuda": 30, "mps": 20, "cpu": 50}  # matches families.text.training_seconds
# Planned goals, shown with an explanation instead of silently missing.
LATER_GOALS = {
    "pref": "Learning from preference pairs is coming in a later milestone.",
    "rl": "Learning from rewards is coming in a later milestone.",
}


class Train(Step):
    kind = "train"
    label = "Train"
    summary = "Update a model's weights so it fits your data."
    slots = [
        Slot("weights", "Starting weights", ["weights", "architecture"],
             "A model to start from, or an architecture to start from random weights."),
        Slot("data", "Training data", ["dataset"], "The examples to learn from."),
        Slot("tokenizer", "Tokenizer", ["tokenizer"],
             "Only needed when starting from random weights. Existing models bring their own.", optional=True),
    ]
    makes = ["weights", "adapter"]
    families = ("text", "image", "multimodal")

    @staticmethod
    def _family(inputs) -> str:
        start = inputs.get("weights")
        return (start.family if start is not None else None) or "text"

    @classmethod
    def _image(cls, inputs) -> bool:
        return cls._family(inputs) != "text"

    @staticmethod
    def _module(inputs):
        from ..families import image, multimodal

        return image if Train._family(inputs) == "image" else multimodal

    def settings(self, inputs: dict[str, Block]) -> list[Setting]:
        if self._image(inputs):
            return self._module(inputs).train_settings(inputs)
        start = inputs.get("weights")
        data = inputs.get("data")
        scratch = start is not None and start.type == "architecture"
        fmt = data.attrs.get("format") if data else None
        goal = "sup" if fmt == "chat" and not scratch else "next"
        method = "full" if scratch or (start and (start.attrs.get("params") or 0) < 2e8) else "lora"
        context = min(int((start.attrs.get("context") if start else None) or 512), 1024 if scratch else 512)
        return [
            Setting("objective", "Goal", "choice", goal, "What the model learns to do with the data.", GOALS),
            Setting("method", "Which weights change", "choice", method,
                    "Adapter only trains a small add-on and leaves the original untouched: faster, smaller, "
                    "and much less memory. All of them can change the model more.",
                    [Choice("lora", "Adapter only", "Trains a small add-on (LoRA)."),
                     Choice("full", "All of them", "Updates every weight.")]),
            Setting("epochs", "Passes over the data", "float", 1.0 if not scratch else 1.0,
                    "How many times the model sees each example. More passes fit the data more closely, "
                    "but too many and it memorises instead of learning.", min=0.01, max=100),
            Setting("learning_rate", "Learning rate", "float", self._default_lr(scratch, method),
                    "How big each adjustment is. Too high and training becomes unstable; too low and it "
                    "barely learns.", min=1e-7, max=1e-1),
            Setting("batch_size", "Batch size", "int", 8 if not scratch else 16,
                    "How many examples are averaged into each adjustment. Bigger is smoother but uses more memory.",
                    min=1, max=1024),
            Setting("context", "Context length", "int", context,
                    "The longest stretch of tokens the model sees at once. Longer uses much more memory.",
                    min=16, max=32768),
            Setting("lora_rank", "Adapter size", "int", 16,
                    "Bigger adapters can learn more but take more memory. 8 to 32 is typical.", min=1, max=512,
                    advanced=True),
            Setting("weight_decay", "Weight decay", "float", 0.1 if scratch else 0.0,
                    "Gently pulls weights towards zero, which helps a model generalise.", min=0, max=1, advanced=True),
            Setting("eval_fraction", "Held back for testing", "float", 0.02,
                    "Share of the data the model never trains on, used to check it's learning, not memorising.",
                    min=0, max=0.5, advanced=True),
            Setting("max_steps", "Stop after this many steps", "int", 0,
                    "A hard limit, useful for quick trials. 0 means no limit.", min=0, max=10_000_000, advanced=True),
            Setting("eval_every", "Test every", "int", 50, "Steps between checks on the held-back data.",
                    min=1, max=1_000_000, advanced=True),
            Setting("sample_every", "Write samples every", "int", 100,
                    "Steps between writing sample outputs, so you can read what it's learning. 0 turns this off.",
                    min=0, max=1_000_000, advanced=True),
            Setting("sample_prompts", "Sample prompts", "lines", self._default_prompts(data, goal),
                    "What to ask the model when writing samples.", advanced=True),
            Setting("sample_tokens", "Sample length", "int", 48, "Tokens to write per sample.", min=1, max=2048,
                    advanced=True),
            Setting("seed", "Seed", "int", 0, "Change this to see how much results vary between runs.",
                    min=0, max=2**31 - 1, advanced=True),
            Setting("output_name", "Name for the result", "text", "", "Leave empty for an automatic name.",
                    advanced=True),
        ]

    def fill(self, inputs, settings):
        filled = super().fill(inputs, settings)
        # The usual learning rate depends on which weights change, so follow the chosen
        # method unless the person set a rate themselves.
        if settings.get("learning_rate") is None and "weights" in inputs and not self._image(inputs):
            filled["learning_rate"] = self._default_lr(inputs["weights"].type == "architecture", filled["method"])
        return filled

    @staticmethod
    def _default_lr(scratch: bool, method: str) -> float:
        if scratch:
            return 6e-4
        return 2e-4 if method == "lora" else 2e-5

    @staticmethod
    def _default_prompts(data: Block | None, goal: str) -> list[str]:
        if data is None or not data.path:
            return []
        from ..families.text_data import preview

        try:
            rows = preview(data.path, 2)
        except OSError:
            return []
        out = []
        for r in rows:
            if goal == "sup" and "messages" in r:
                first = next((m["content"] for m in r["messages"] if m["role"] == "user"), None)
                if first:
                    out.append(first[:200])
            elif "text" in r:
                out.append(" ".join(r["text"].split()[:6]))
        return out

    def check(self, inputs, settings, backend):
        if self._image(inputs):
            return self._module(inputs).train_check(inputs, settings, backend)
        start: Block = inputs["weights"]
        data: Block = inputs["data"]
        tok = inputs.get("tokenizer")
        issues: list[Issue] = []
        scratch = start.type == "architecture"
        lora = settings["method"] == "lora"
        goal = settings["objective"]

        # Families must match: a text model can't learn from images.
        fam_s, fam_d = start.family or "text", data.family or "text"
        if fam_s != fam_d:
            issues.append(Issue("error", f"{start.name} is a {fam_s} model, but {data.name} is {fam_d} data.", "data"))
        if fam_s != "text":
            issues.append(Issue("error", f"Training {fam_s} models is coming in a later milestone.", "weights"))

        fmt = data.attrs.get("format")
        if goal in LATER_GOALS:
            issues.append(Issue("error", LATER_GOALS[goal], "objective"))
        elif fmt not in GOAL_FORMATS[goal]:
            needs = " or ".join(DATASET_FORMATS[f] for f in GOAL_FORMATS[goal])
            issues.append(Issue(
                "error",
                f"This goal needs {needs}, but {data.name} is {DATASET_FORMATS.get(fmt, 'an unknown format')}. "
                "Pick other data, change the goal, or convert it with a Prepare step.", "data"))
        elif goal == "next" and fmt == "chat":
            issues.append(Issue("note", "Conversations will be learned as plain text, requests and replies alike.", "objective"))

        if scratch and tok is None:
            issues.append(Issue("error", "Starting from random weights needs a tokenizer. Train one from your text "
                                "with the Train tokenizer step, or import one.", "tokenizer"))
        if scratch and lora:
            issues.append(Issue("error", "Random weights can't be trained with an adapter only, because there's "
                                "nothing useful underneath. Choose All of them.", "method"))
        if not scratch and tok is not None:
            issues.append(Issue("note", f"{start.name} brings its own tokenizer, so {tok.name} will be ignored.", "tokenizer"))

        rows = data.attrs.get("rows") or 0
        if 0 < rows < 50 and not scratch:
            issues.append(Issue("warning", f"Only {rows} examples. The model may memorise them rather than learn "
                                "the pattern. Fewer passes or an adapter helps.", "data"))

        # Estimate size, memory and time.
        shape = text.shape_of(start)
        vocab = shape.get("vocab") or (tok.attrs.get("vocab_size") if tok else None) or 32000
        if scratch:
            params = text.shape_breakdown(start.attrs, vocab)["params"]
            shape["vocab"] = vocab
        else:
            params = start.attrs.get("params") or 0
        trainable = text.lora_params(shape, int(settings["lora_rank"])) if lora else params
        context = int(settings["context"])
        batch = int(settings["batch_size"])
        weight_bytes = 4  # this milestone trains in 32-bit everywhere; 16-bit comes later
        est = Estimate(params=params or None, trainable_params=trainable or None, assumptions=[])
        if params:
            est.memory_gb = round(text.training_memory_gb(params, trainable, shape, batch, context, weight_bytes), 1)
            avg_tokens = max(1, (data.attrs.get("avg_chars") or 400) // 4)
            per_example = context if goal == "next" else min(context, avg_tokens)
            total_tokens = int((data.attrs.get("chars") or rows * 400) / 4) if goal == "next" else rows * per_example
            tokens = int(total_tokens * float(settings["epochs"]))
            if int(settings.get("max_steps") or 0) > 0:
                tokens = min(tokens, int(settings["max_steps"]) * batch * per_example)
            est.tokens = tokens
            est.seconds = round(text.training_seconds(params, tokens, backend.peak_tflops, backend.device, lora))
            est.assumptions = [
                f"Assumes about {UTIL_PCT.get(backend.device, 20)}% of {backend.device_name}'s peak speed.",
                "Memory counts 32-bit weights, Adam optimiser state and a rough activation size.",
                "Token counts assume about 4 characters per token.",
            ]
            if backend.price_per_hour:
                est.cost = round(backend.price_per_hour * (est.seconds + 600) / 3600, 2)
                est.assumptions.append(
                    f"Cost is at ${backend.price_per_hour:.2f} an hour, including about 10 minutes to start the "
                    "machine and install packages.")
            if est.memory_gb > backend.memory_gb:
                fixes = "Try an adapter, a smaller batch or a shorter context." if not lora else "Try a smaller batch or a shorter context."
                issues.append(Issue("error", f"Needs about {est.memory_gb:.0f} GB, but {backend.name} has about "
                                    f"{backend.memory_gb:.0f} GB to spare. {fixes}", "batch_size"))
            elif est.memory_gb > backend.memory_gb * 0.8:
                issues.append(Issue("warning", f"Needs about {est.memory_gb:.0f} GB of the {backend.memory_gb:.0f} GB "
                                    "available. It may run out of memory.", "batch_size"))
            if backend.device == "cpu" and params > 5e7:
                issues.append(Issue("warning", "There's no GPU here, so a model this size will train very slowly.", None))
            if scratch and tokens and tokens / params < 5:
                issues.append(Issue("note", f"About {tokens / params:.1f} tokens per parameter. Models usually keep "
                                    "improving up to about 20, so more data or passes would help.", "epochs"))

        lr = float(settings["learning_rate"])
        typical = self._default_lr(scratch, settings["method"])
        if lr > typical * 10:
            issues.append(Issue("warning", f"{lr:g} is far above the usual {typical:g} for this kind of training. "
                                "Loss may jump around or blow up.", "learning_rate"))
        if lr < typical / 30:
            issues.append(Issue("warning", f"{lr:g} is far below the usual {typical:g}. It may barely learn.",
                                "learning_rate"))

        if scratch:
            summary = f"Pretrain {start.name} from random weights on {data.name}."
        elif start.source.get("kind") == "run":
            summary = f"Keep training {start.name}, a model you trained, on {data.name}."
        else:
            summary = f"Fine-tune {start.name} on {data.name}."
        if lora and not scratch:
            summary += " Only a small adapter is trained; the original weights stay as they are."
        return summary, issues, est

    def run(self, ctx: RunContext) -> None:
        if self._image(ctx.inputs):
            self._module(ctx.inputs).train(ctx, ctx.device, ctx.get_block)
            return
        text.train(ctx, ctx.device, ctx.get_block)
