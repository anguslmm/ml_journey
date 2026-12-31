"""Reading text datasets into one standard shape, without importing PyTorch.

Every text dataset block stores data.jsonl with one row per line, in one of these shapes:
  plain:   {"text": "..."}
  chat:    {"messages": [{"role": "user"|"assistant"|"system", "content": "..."}, ...]}
  pref:    {"prompt": [...messages], "chosen": "...", "rejected": "..."}
  prompts: {"prompt": "...", "answer": "..."}
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Iterable

ROLE_ALIASES = {
    "human": "user", "user": "user", "prompter": "user",
    "gpt": "assistant", "assistant": "assistant", "bot": "assistant", "model": "assistant",
    "system": "system",
}
PROMPT_KEYS = ("prompt", "instruction", "question", "problem", "input", "query")
ANSWER_KEYS = ("response", "completion", "output", "answer", "target", "solution")


class FormatError(ValueError):
    """Raised with a plain-English explanation when rows can't be understood."""


def _messages(raw: list[Any]) -> list[dict[str, str]]:
    out = []
    for m in raw:
        if not isinstance(m, dict):
            raise FormatError("Each message must be an object with a role and some content.")
        role = ROLE_ALIASES.get(str(m.get("role", m.get("from", ""))).lower())
        content = m.get("content", m.get("value"))
        if role is None or not isinstance(content, str):
            raise FormatError("Each message needs a role (user, assistant or system) and text content.")
        out.append({"role": role, "content": content})
    return out


def detect_format(row: dict[str, Any]) -> str:
    keys = set(row)
    if "messages" in keys or "conversations" in keys:
        return "chat"
    if "chosen" in keys and "rejected" in keys:
        return "pref"
    has_prompt = any(k in keys for k in PROMPT_KEYS)
    has_answer = any(k in keys for k in ANSWER_KEYS)
    if has_prompt and has_answer:
        return "chat"
    if "text" in keys or "content" in keys or "story" in keys:
        return "plain"
    shown = ", ".join(sorted(keys)[:8])
    raise FormatError(
        f"Couldn't tell what kind of data this is. Its columns are: {shown}. "
        "Expected text, messages, a prompt and a response, or chosen and rejected answers."
    )


def normalize(row: dict[str, Any], fmt: str) -> dict[str, Any]:
    if fmt == "plain":
        text = row.get("text", row.get("content", row.get("story")))
        if not isinstance(text, str):
            raise FormatError("Each row needs some text.")
        return {"text": text}
    if fmt == "chat":
        raw = row.get("messages", row.get("conversations"))
        if raw is not None:
            return {"messages": _messages(raw)}
        prompt = next(row[k] for k in PROMPT_KEYS if k in row)
        answer = next(row[k] for k in ANSWER_KEYS if k in row)
        # Alpaca-style data puts extra context in "input" alongside "instruction".
        if "instruction" in row and row.get("input") and prompt != row["input"]:
            prompt = f"{prompt}\n\n{row['input']}"
        return {"messages": [{"role": "user", "content": str(prompt)}, {"role": "assistant", "content": str(answer)}]}
    if fmt == "pref":
        prompt = row.get("prompt", "")
        prompt_msgs = _messages(prompt) if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        chosen, rejected = row["chosen"], row["rejected"]
        # Some datasets store whole conversations as chosen and rejected; keep the final reply.
        if isinstance(chosen, list):
            chosen = _messages(chosen)[-1]["content"]
        if isinstance(rejected, list):
            rejected = _messages(rejected)[-1]["content"]
        return {"prompt": prompt_msgs, "chosen": str(chosen), "rejected": str(rejected)}
    raise FormatError(f"Unknown format {fmt!r}.")


def read_upload(filename: str, data: bytes) -> list[dict[str, Any]]:
    """Turn an uploaded file into raw rows. Plain text files become one row per paragraph."""
    name = filename.lower()
    text = data.decode("utf-8", errors="replace")
    if name.endswith(".jsonl"):
        rows = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise FormatError(f"Line {i} isn't valid JSON: {e.msg}.") from e
        return rows
    if name.endswith(".json"):
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            loaded = next((v for v in loaded.values() if isinstance(v, list)), [loaded])
        return list(loaded)
    if name.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(text)))
    if name.endswith((".txt", ".md")):
        parts = [p.strip() for p in text.split("\n\n")]
        if len([p for p in parts if p]) < 2:
            parts = [p.strip() for p in text.splitlines()]
        return [{"text": p} for p in parts if p]
    raise FormatError("Upload a .txt, .md, .jsonl, .json or .csv file.")


def write_dataset(path: Path, rows: Iterable[dict[str, Any]], fmt: str | None = None) -> dict[str, Any]:
    """Normalize rows and write data.jsonl. Returns attrs for the dataset block."""
    rows = list(rows)
    if not rows:
        raise FormatError("The data is empty.")
    fmt = fmt or detect_format(rows[0])
    n = 0
    chars = 0
    with open(path / "data.jsonl", "w") as f:
        for row in rows:
            norm = normalize(row, fmt)
            chars += len(json.dumps(norm, ensure_ascii=False))
            f.write(json.dumps(norm, ensure_ascii=False) + "\n")
            n += 1
    return {"format": fmt, "rows": n, "chars": chars, "avg_chars": round(chars / n)}


def load_rows(path: Path) -> list[dict[str, Any]]:
    with open(Path(path) / "data.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def preview(path: Path, n: int = 5) -> list[dict[str, Any]]:
    out = []
    with open(Path(path) / "data.jsonl") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
            if len(out) >= n:
                break
    return out
