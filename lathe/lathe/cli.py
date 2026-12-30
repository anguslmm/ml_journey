"""Lathe CLI: `lathe up`, `lathe run lathe.yaml`, `lathe worker`, `lathe hardware`, `lathe artifacts`."""

from __future__ import annotations

import json
import sys
import webbrowser
from pathlib import Path

import uvicorn

from lathe.config import get_workspace_dir
from lathe.datasets import seed_starter_artifacts
from lathe.engines.remote_worker import run_cli_worker_loop
from lathe.hardware import detect_hardware
from lathe.registry import LatheRegistry
from lathe.runner import JobRunner
from lathe.schemas import JobSpec
from lathe.server import create_app


def _flag(args: list[str], name: str, default: str) -> str:
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
    return default


def main() -> None:
    args = sys.argv[1:]
    cmd = args[0] if args else "up"

    if cmd == "up":
        host = _flag(args, "--host", "127.0.0.1")
        port = int(_flag(args, "--port", "8420"))
        no_browser = "--no-browser" in args
        url = f"http://{host}:{port}"
        print(f"Lathe Studio starting on {url}")
        if not no_browser:
            webbrowser.open(url)
        uvicorn.run(create_app(), host=host, port=port, log_level="info")

    elif cmd == "hardware":
        print(json.dumps(detect_hardware().to_dict(), indent=2))

    elif cmd == "artifacts":
        ws = get_workspace_dir()
        reg = LatheRegistry(ws / "lathe.sqlite3")
        seed_starter_artifacts(reg, workspace=ws)
        for a in reg.list_artifacts():
            print(f"{a.id}  [{a.category.value}:{a.subtype}]  {a.name}  ({a.format})")

    elif cmd == "run":
        if len(args) < 2:
            print("Usage: lathe run <path/to/lathe.yaml>", file=sys.stderr)
            sys.exit(1)
        spec_path = Path(args[1])
        spec = JobSpec.from_yaml(spec_path.read_text(encoding="utf-8"))
        ws = get_workspace_dir()
        reg = LatheRegistry(ws / "lathe.sqlite3")
        seed_starter_artifacts(reg, workspace=ws)
        runner = JobRunner(reg, workspace=ws)
        print(f"Running {spec.operation} job '{spec.name}'...")
        result = runner.execute_sync(spec)
        print(json.dumps(result.model_dump(), indent=2))
        if result.status == "failed":
            sys.exit(1)

    elif cmd == "worker":
        server = _flag(args, "--server", "http://127.0.0.1:8420")
        driver = _flag(args, "--driver", "cuda_worker")
        name = _flag(args, "--name", "remote-worker")
        token = _flag(args, "--token", "")
        run_cli_worker_loop(server, driver=driver, name=name, token=token)

    else:
        print(
            "Commands: lathe up [--port 8420] [--no-browser] | lathe run <lathe.yaml> | "
            "lathe worker --server <url> | lathe hardware | lathe artifacts"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
