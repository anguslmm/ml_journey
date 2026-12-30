import socket
import threading
import time

import httpx
import pytest
import uvicorn

from workbench.server import create_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path):
    """A real server on a free port, with its library in a temporary folder."""
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    app = create_app(tmp_path / "home", server_url=url)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.05)
    with httpx.Client(base_url=url, timeout=60) as client:
        yield client
    srv.should_exit = True
    thread.join(timeout=5)


def wait_for(client: httpx.Client, run_id: str, timeout: float = 300) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("succeeded", "failed", "cancelled"):
            return run
        time.sleep(0.3)
    raise TimeoutError(run_id)
