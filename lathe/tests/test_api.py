"""FastAPI Control Plane integration tests."""

from pathlib import Path

from fastapi.testclient import TestClient
from lathe.server import create_app


def test_fastapi_endpoints(tmp_path: Path) -> None:
    app = create_app(workspace=tmp_path)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    hw = client.get("/api/hardware").json()
    assert hw["total_memory_gb"] > 0

    arts = client.get("/api/artifacts").json()
    assert len(arts) >= 5

    graph = client.get("/api/graph").json()
    assert len(graph["nodes"]) >= 5

    est = client.post("/api/estimate", json={"operation": "pretrain", "param_count_millions": 20}).json()
    assert est["fits"] is True

    yml = client.post(
        "/api/jobs/yaml",
        json={"operation": "pretrain", "name": "test-yaml", "inputs": {}},
    ).json()
    assert "api_version: lathe/v1" in yml["yaml"]
