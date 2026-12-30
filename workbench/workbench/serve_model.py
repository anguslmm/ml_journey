"""Serves one model over HTTP, compatible with OpenAI's chat and completions APIs.

Started by the control server for an endpoint block:

    python -m workbench.serve_model --block blk_abc --port 9001

Every request is logged to requests.db in the endpoint's folder, which the control server
reads for monitoring. The same process also answers the inspection requests used by the
Look inside tools, since it already has the model loaded.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .families import text
from .store import Store

LOG_SCHEMA = """
create table if not exists requests (
    id text primary key, at real not null, kind text not null, messages text, prompt text,
    output text, prompt_tokens integer, completion_tokens integer, latency_ms real,
    error text, rating integer
);
"""


class RequestLog:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(LOG_SCHEMA)
        self.lock = threading.Lock()

    def add(self, **row: Any) -> str:
        rid = row.pop("id", None) or f"req_{uuid.uuid4().hex[:12]}"
        cols = ["id", "at", "kind", "messages", "prompt", "output", "prompt_tokens", "completion_tokens", "latency_ms", "error"]
        vals = [rid, row.get("at", time.time()), row["kind"], json.dumps(row.get("messages")) if row.get("messages") else None,
                row.get("prompt"), row.get("output"), row.get("prompt_tokens"), row.get("completion_tokens"),
                row.get("latency_ms"), row.get("error")]
        with self.lock:
            self.db.execute(f"insert into requests ({','.join(cols)}) values ({','.join('?' * len(cols))})", vals)
            self.db.commit()
        return rid


class ChatMessage(BaseModel):
    role: str
    # A string, or OpenAI-style parts: {"type": "text", "text": ...} and {"type": "image_url", "image_url": {"url": ...}}.
    content: str | list[dict[str, Any]]


def read_picture(url: str):
    """A picture from a data URL (or a local file path, for scripts on this computer)."""
    import base64
    import io

    from PIL import Image

    if url.startswith("data:"):
        try:
            raw = base64.b64decode(url.split(",", 1)[1])
        except Exception as e:
            raise ValueError("Couldn't read the picture's data URL.") from e
    elif url.startswith(("http://", "https://")):
        raise ValueError("Send pictures as data URLs (data:image/png;base64,...); this server doesn't fetch links.")
    else:
        raw = Path(url).read_bytes()
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    except Exception as e:
        raise ValueError("That isn't a picture this server can read.") from e


def split_parts(content) -> tuple[str, list[str]]:
    """The text of a message and the URLs of any pictures in it."""
    if isinstance(content, str):
        return content, []
    texts, urls = [], []
    for p in content:
        if p.get("type") == "text":
            texts.append(str(p.get("text", "")))
        elif p.get("type") == "image_url":
            u = p.get("image_url")
            urls.append(u.get("url", "") if isinstance(u, dict) else str(u))
    return "\n".join(texts), urls


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False


def log_folder(store: Store, block) -> Path:
    """Endpoints keep their request log with them; a model opened only to look inside keeps it aside."""
    if block.type == "endpoint":
        return Path(block.path)
    folder = store.home / "inspect" / block.id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def build_app(block_id: str, home: Path | None = None) -> FastAPI:
    import torch

    store = Store(home)
    ep = store.get_block(block_id)
    if ep is None:
        raise SystemExit(f"No block {block_id}")
    if ep.type == "endpoint":
        model_block = store.get_block(ep.attrs["model_id"])
        if model_block is None:
            raise SystemExit("The endpoint's model was deleted.")
    else:
        model_block = ep
    device = text.pick_device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    sees = model_block.family == "multimodal"
    proc = None
    if sees:
        from .families import multimodal

        model, proc = multimodal.load_model(model_block, store.get_block, device)
        tok = proc.tokenizer
    else:
        model, tok = text.load_model(model_block, store.get_block, device, trainable=False, attn="eager")
    model.eval()
    folder = log_folder(store, ep)
    log = RequestLog(folder / "requests.db")
    lock = threading.Lock()  # one generation at a time; a single model can't share its memory well
    name = ep.name
    defaults = ep.attrs
    app = FastAPI(title=name)
    app.state.model, app.state.tok, app.state.device, app.state.lock = model, tok, device, lock
    app.state.model_block, app.state.store = model_block, store

    def limit(n: int | None) -> int:
        cap = int(defaults.get("max_new_tokens") or 256)
        return min(n or cap, cap)

    def temp(t: float | None) -> float:
        return float(defaults.get("temperature", 0.7) if t is None else t)

    def encode_chat(msgs: list[dict[str, Any]], pictures: list) -> Any:
        if not sees:
            return tok(text.plain_prompt(tok, msgs), return_tensors="pt", add_special_tokens=False).to(device)
        parts = []
        for m in msgs:
            c: list[dict[str, Any]] = [{"type": "image"}] * m.get("pictures", 0)
            parts.append({"role": m["role"], "content": c + [{"type": "text", "text": m["content"]}]})
        prompt = proc.apply_chat_template(parts, add_generation_prompt=True)
        return proc(text=prompt, images=pictures or None, return_tensors="pt").to(device)

    def stream_tokens(enc, max_new: int, temperature: float):
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**enc, max_new_tokens=max_new, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                      top_p=0.95, pad_token_id=tok.pad_token_id, streamer=streamer)

        def go():
            with lock, torch.no_grad():
                model.generate(**kwargs)

        t = threading.Thread(target=go, daemon=True)
        t.start()
        return enc["input_ids"].shape[1], streamer, t

    def complete(enc, max_new: int, temperature: float) -> tuple[str, int, int]:
        with lock, torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=temperature > 0,
                                 temperature=max(temperature, 1e-5), top_p=0.95, pad_token_id=tok.pad_token_id)
            new = out[0, enc["input_ids"].shape[1]:]
            return tok.decode(new, skip_special_tokens=True), enc["input_ids"].shape[1], int(new.shape[0])

    @app.get("/health")
    def health():
        return {"ok": True, "model": model_block.name}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "workbench"}]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        t0 = time.time()
        rid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        msgs, pictures = [], []
        try:
            for m in req.messages:
                said, urls = split_parts(m.content)
                if urls and not sees:
                    raise ValueError(f"{model_block.name} doesn't see pictures. Send text only.")
                entry: dict[str, Any] = {"role": m.role, "content": said}
                if urls:
                    entry["pictures"] = len(urls)
                    saved = []
                    for u in urls:
                        pic = read_picture(u)
                        rel = f"pictures/{rid}-{len(pictures)}.png"
                        (folder / "pictures").mkdir(exist_ok=True)
                        pic.save(folder / rel)
                        pictures.append(pic)
                        saved.append(rel)
                    entry["images"] = saved  # kept in the log so the conversation can become training data
                msgs.append(entry)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if defaults.get("system") and not any(m["role"] == "system" for m in msgs):
            msgs = [{"role": "system", "content": defaults["system"]}] + msgs
        try:
            enc = encode_chat(msgs, pictures)
        except Exception as e:
            raise HTTPException(400, f"Couldn't prepare that conversation for this model: {e}") from e
        max_new = limit(req.max_completion_tokens or req.max_tokens)
        if req.stream:
            n_prompt, streamer, thread = stream_tokens(enc, max_new, temp(req.temperature))

            def events():
                parts = []
                for piece in streamer:
                    parts.append(piece)
                    chunk = {"id": rid, "object": "chat.completion.chunk", "created": int(t0), "model": name,
                             "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                thread.join()
                out = "".join(parts)
                end = {"id": rid, "object": "chat.completion.chunk", "created": int(t0), "model": name,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                yield f"data: {json.dumps(end)}\n\n"
                yield "data: [DONE]\n\n"
                log.add(id=rid, kind="chat", messages=msgs, output=out, prompt_tokens=n_prompt,
                        completion_tokens=len(tok.encode(out, add_special_tokens=False)), latency_ms=(time.time() - t0) * 1000)

            return StreamingResponse(events(), media_type="text/event-stream")
        try:
            out, n_prompt, n_new = complete(enc, max_new, temp(req.temperature))
        except Exception as e:
            log.add(id=rid, kind="chat", messages=msgs, error=str(e), latency_ms=(time.time() - t0) * 1000)
            raise HTTPException(500, str(e)) from e
        log.add(id=rid, kind="chat", messages=msgs, output=out, prompt_tokens=n_prompt, completion_tokens=n_new,
                latency_ms=(time.time() - t0) * 1000)
        return {
            "id": rid, "object": "chat.completion", "created": int(t0), "model": name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": out},
                         "finish_reason": "length" if n_new >= max_new else "stop"}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_new, "total_tokens": n_prompt + n_new},
        }

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        t0 = time.time()
        max_new = limit(req.max_tokens)
        enc = tok(req.prompt, return_tensors="pt", add_special_tokens=False).to(device)
        out, n_prompt, n_new = complete(enc, max_new, temp(req.temperature))
        rid = f"cmpl-{uuid.uuid4().hex[:16]}"
        log.add(id=rid, kind="completion", prompt=req.prompt, output=out, prompt_tokens=n_prompt, completion_tokens=n_new,
                latency_ms=(time.time() - t0) * 1000)
        return {"id": rid, "object": "text_completion", "created": int(t0), "model": name,
                "choices": [{"index": 0, "text": out, "finish_reason": "length" if n_new >= max_new else "stop"}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_new, "total_tokens": n_prompt + n_new}}

    try:
        from .inspect import add_inspect_routes
    except ImportError:
        pass
    else:
        add_inspect_routes(app)
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", required=True, help="An endpoint, or a model to open for inspection.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    uvicorn.run(build_app(args.block), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
