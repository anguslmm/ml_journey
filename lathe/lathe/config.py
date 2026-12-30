"""Workspace paths, runtime configuration, and worker bearer token management for Lathe."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def get_workspace_dir() -> Path:
    """Return the root directory for Lathe's local state (.lathe/)."""
    env_dir = os.environ.get("LATHE_HOME")
    if env_dir:
        root = Path(env_dir).expanduser().resolve()
    else:
        root = Path.cwd() / ".lathe"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_db_path(workspace: Path | None = None) -> Path:
    return (workspace or get_workspace_dir()) / "lathe.sqlite3"


def get_artifacts_dir(workspace: Path | None = None) -> Path:
    d = (workspace or get_workspace_dir()) / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_runs_dir(workspace: Path | None = None) -> Path:
    d = (workspace or get_workspace_dir()) / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_exports_dir(workspace: Path | None = None) -> Path:
    d = (workspace or get_workspace_dir()) / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_worker_token(workspace: Path | None = None) -> str:
    """Return (or generate and persist) the bearer token authenticating remote Colab/Tailscale workers."""
    env_tok = os.environ.get("LATHE_WORKER_TOKEN")
    if env_tok:
        return env_tok.strip()
    ws = workspace or get_workspace_dir()
    tok_file = ws / "worker_token"
    if tok_file.exists():
        existing = tok_file.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    token = f"lathe_{secrets.token_urlsafe(24)}"
    tok_file.write_text(token, encoding="utf-8")
    try:
        tok_file.chmod(0o600)
    except OSError:
        pass
    return token
