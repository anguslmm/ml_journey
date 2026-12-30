"""Blocks: the things a user has.

A block is a typed artifact with files on disk and a record of where it came from.
Steps take blocks in and make new blocks. Nothing here knows how to train anything;
that lives in families and steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Every block has one of these types. Families decide which attributes each type carries.
BLOCK_TYPES = {
    "dataset": "Examples to learn from or test on",
    "tokenizer": "How text is split into pieces",
    "architecture": "A model's shape, without weights",
    "weights": "A model you can run",
    "adapter": "A small add-on that changes one base model",
    "grader": "Code that scores an answer",
    "report": "Scores, samples and charts",
    "endpoint": "A model running behind an API",
    "sae": "Features found inside one layer of a model",
}

# Dataset formats, in plain English. A dataset block's attrs["format"] is one of these keys.
DATASET_FORMATS = {
    "plain": "plain text",
    "chat": "conversations or request and answer pairs",
    "pref": "preference pairs",
    "prompts": "problems to practise on",
    "images": "images",
    "captioned": "images with captions",
    "image_chat": "pictures with conversations",
}


@dataclass
class Block:
    id: str
    type: str
    name: str
    family: str | None = None  # "text" for now; "image" and "multimodal" later
    attrs: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)  # {"kind": "hub"|"upload"|"run"|"manual", ...}
    path: str | None = None  # folder holding this block's files
    created_at: str | None = None

    def describe(self) -> str:
        """A one-line plain-English summary, used in explanations."""
        a = self.attrs
        if self.family == "image":
            p = f"{_human(a['params'])} parameters, " if a.get("params") else ""
            if self.type == "dataset":
                return f"{a.get('rows', 0):,} {DATASET_FORMATS.get(a.get('format', ''), 'images')}"
            if self.type == "architecture":
                return f"draws {a.get('resolution')}px pictures, {p}no weights yet"
            if self.type == "weights":
                what = "draws from a prompt" if a.get("text_to_image") else "draws pictures"
                return f"{p}{what}, {_origin(self.source)}"
            if self.type == "adapter":
                return f"picture add-on for {a.get('base_name', 'its base model')}"
            if self.type == "report":
                return f"{a.get('count', 0)} picture(s)"
        if self.family == "multimodal":
            p = f"{_human(a['params'])} parameters, " if a.get("params") else ""
            if self.type == "dataset":
                return f"{a.get('rows', 0):,} pictures with conversations"
            if self.type == "weights":
                return f"{p}sees pictures and writes, {_origin(self.source)}"
            if self.type == "adapter":
                return f"add-on for {a.get('base_name', 'its base model')}, which sees pictures"
            if self.type == "report":
                return f"{a.get('count', 0)} answer(s) about pictures"
        if self.type == "dataset":
            n = a.get("rows")
            size = f"{n:,} examples, " if n else ""
            return f"{size}{DATASET_FORMATS.get(a.get('format', ''), 'unknown format')}"
        if self.type == "weights":
            p = a.get("params")
            size = f"{_human(p)} parameters" if p else "a model"
            return f"{size}, {_origin(self.source)}"
        if self.type == "architecture":
            return f"{a.get('layers')} layers, width {a.get('width')}, no weights yet"
        if self.type == "adapter":
            return f"add-on for {a.get('base_name', 'its base model')}"
        if self.type == "sae":
            return f"{a.get('d_sae', 0):,} features from layer {a.get('layer')} of {a.get('model_name', 'a model')}"
        if self.type == "report" and a.get("kind") == "eval":
            return f"{a.get('summary', 'scores')}: {a.get('model_name')} on {a.get('data_name')}"
        if self.type == "endpoint":
            return f"serves {a.get('model_name', 'a model')}"
        if self.type == "report" and a.get("kind") == "samples":
            return f"{a.get('count', 'some')} sample(s) from one model"
        if self.type == "tokenizer":
            return f"{a.get('vocab_size', '?'):,} pieces" if a.get("vocab_size") else "a tokenizer"
        return BLOCK_TYPES.get(self.type, self.type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "family": self.family,
            "attrs": self.attrs,
            "source": self.source,
            "path": self.path,
            "created_at": self.created_at,
            "summary": self.describe(),
        }


def _human(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M" if n >= 1e7 else f"{n / 1e6:.1f}M"
    return f"{n / 1e3:.0f}K"


def _origin(source: dict[str, Any]) -> str:
    kind = source.get("kind")
    if kind == "hub":
        return f"from Hugging Face ({source.get('repo')})"
    if kind == "run":
        return "trained by you"
    if kind == "upload":
        return "uploaded"
    return "added by hand"
