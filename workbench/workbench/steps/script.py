"""Your script: run your own Python on any blocks, and make new blocks.

The script defines run(ctx). ctx.inputs maps a, b and c to the blocks connected (each has
.path, the folder holding its files, plus .type, .name and .attrs). ctx.device names the
best device on the machine running it. ctx.log(text), ctx.metric(step=..., loss=...) and
ctx.sample(prompt, output) report progress, and ctx.make(type, name, attrs) makes a new
block and returns it, with .path ready to write files into.
"""

from __future__ import annotations

import ast
from typing import Any

from ..blocks import BLOCK_TYPES
from .base import Choice, Estimate, Issue, RunContext, Setting, Slot, Step

ALL_TYPES = list(BLOCK_TYPES)

EXAMPLE = '''import json
from pathlib import Path


def run(ctx):
    data = ctx.inputs.get("a")
    if data is None:
        ctx.log("Connect a dataset to input a.")
        return
    rows = [json.loads(line) for line in open(Path(data.path) / "data.jsonl")]
    keep = [r for r in rows if len(r.get("text", "")) > 200]
    ctx.log(f"Kept {len(keep)} of {len(rows)} rows longer than 200 characters.")
    out = ctx.make("dataset", f"{data.name}, long rows", {"format": data.attrs["format"], "rows": len(keep)})
    with open(Path(out.path) / "data.jsonl", "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\\n")
'''


class Script(Step):
    kind = "script"
    label = "Your script"
    summary = "Run your own Python on any blocks, and make new ones."
    slots = [
        Slot("a", "Input a", ALL_TYPES, "Any block. Your script reads it as ctx.inputs['a'].", optional=True),
        Slot("b", "Input b", ALL_TYPES, "Any block, as ctx.inputs['b'].", optional=True),
        Slot("c", "Input c", ALL_TYPES, "Any block, as ctx.inputs['c'].", optional=True),
    ]
    makes = ALL_TYPES
    families = ("text", "image", "multimodal")

    def settings(self, inputs):
        return [
            Setting("code", "Script", "code", EXAMPLE,
                    "Define run(ctx). It runs on the chosen machine with PyTorch and transformers available."),
            Setting("family", "Kind of model the new blocks are for", "choice", "text",
                    "Lets other steps know what the blocks you make are.",
                    [Choice("text", "Text"), Choice("image", "Image"), Choice("multimodal", "Images and text")],
                    advanced=True),
        ]

    def check(self, inputs, settings, backend):
        issues: list[Issue] = []
        code = settings.get("code") or ""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return self.summary, [Issue("error", f"Line {e.lineno}: {e.msg}.", "code")], Estimate()
        if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
            issues.append(Issue("error", "Define a function called run(ctx). It's what gets called.", "code"))
        names = ", ".join(f"{k} = {v.name}" for k, v in inputs.items())
        return f"Run your script{' with ' + names if names else ''}.", issues, Estimate()

    def run(self, ctx: RunContext) -> None:
        s = ctx.settings
        family = s.get("family") or "text"
        step = {"n": 0}

        class Api:
            inputs = ctx.inputs
            settings = s
            device = getattr(ctx, "device", "cpu")

            @staticmethod
            def log(message: Any) -> None:
                ctx.log(str(message))

            @staticmethod
            def metric(**values: Any) -> None:
                step["n"] += 1
                values.setdefault("step", step["n"])
                ctx.emit("metric", values)

            @staticmethod
            def sample(prompt: str, output: str) -> None:
                ctx.emit("sample", {"step": step["n"], "samples": [{"prompt": prompt, "output": output}]})

            @staticmethod
            def make(type: str, name: str, attrs: dict | None = None):
                if type not in BLOCK_TYPES:
                    raise ValueError(f"Block type must be one of: {', '.join(BLOCK_TYPES)}.")
                return ctx.new_block(type, name, family, attrs or {}, {"kind": "run", "script": True})

            @staticmethod
            def update(block, attrs: dict) -> None:
                ctx.update_block(block.id, attrs)

            should_stop = staticmethod(ctx.should_stop)

        namespace: dict[str, Any] = {"__name__": "workbench_script"}
        exec(compile(s["code"], "your script", "exec"), namespace)
        ctx.stage("Running your script")
        namespace["run"](Api())
