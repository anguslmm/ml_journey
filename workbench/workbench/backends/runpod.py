"""Renting a GPU on RunPod for one run.

For each run: rent a pod with the chosen GPU, wait for SSH, run the worker over SSH (see
remote.py), then delete the pod whether the run succeeded, failed or was stopped. Two caps
protect spending: a maximum price per hour (checked against the price RunPod reports for the
pod) and a maximum number of hours per run, after which the pod is deleted.
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .base import BackendInfo
from .local import CUDA_PEAKS, log_tail
from .remote import SSHBackend

REST = "https://rest.runpod.io/v1"
GRAPHQL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

# Used until the live list is fetched with a key. Prices are rough on-demand rates.
KNOWN_GPUS = [
    {"id": "NVIDIA GeForce RTX 4090", "name": "RTX 4090", "memory_gb": 24, "price": 0.69},
    {"id": "NVIDIA RTX A6000", "name": "RTX A6000", "memory_gb": 48, "price": 0.49},
    {"id": "NVIDIA L40S", "name": "L40S", "memory_gb": 48, "price": 0.86},
    {"id": "NVIDIA A100 80GB PCIe", "name": "A100 80GB", "memory_gb": 80, "price": 1.64},
    {"id": "NVIDIA H100 80GB HBM3", "name": "H100 80GB", "memory_gb": 80, "price": 2.99},
]


class RunPodAPI:
    def __init__(self, api_key: str, rest: str = REST, graphql: str = GRAPHQL):
        self.client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
        self.rest = rest.rstrip("/")
        self.graphql = graphql
        self.api_key = api_key

    def _check(self, r: httpx.Response) -> Any:
        if r.status_code == 401:
            raise PermissionError("RunPod didn't accept the API key.")
        if r.status_code >= 400:
            raise RuntimeError(f"RunPod said {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    def gpu_types(self) -> list[dict[str, Any]]:
        q = {"query": "query { gpuTypes { id displayName memoryInGb securePrice communityPrice } }"}
        data = self._check(self.client.post(self.graphql, json=q, params={"api_key": self.api_key}))
        out = []
        for g in (data or {}).get("data", {}).get("gpuTypes", []):
            price = g.get("securePrice") or g.get("communityPrice")
            if price:
                out.append({"id": g["id"], "name": g.get("displayName") or g["id"], "memory_gb": g.get("memoryInGb"), "price": price})
        return sorted(out, key=lambda g: g["price"])

    def create_pod(self, name: str, gpu: str, public_key: str, disk_gb: int) -> dict[str, Any]:
        body = {
            "name": name, "imageName": IMAGE, "gpuTypeIds": [gpu], "gpuCount": 1,
            "containerDiskInGb": disk_gb, "volumeInGb": 0, "ports": ["22/tcp"],
            "env": {"PUBLIC_KEY": public_key}, "cloudType": "SECURE",
        }
        return self._check(self.client.post(f"{self.rest}/pods", json=body))

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._check(self.client.get(f"{self.rest}/pods/{pod_id}"))

    def delete_pod(self, pod_id: str) -> None:
        self._check(self.client.delete(f"{self.rest}/pods/{pod_id}"))


class RunPodBackend(SSHBackend):
    kind = "runpod"

    def __init__(self, backend_id: str, name: str, config: dict[str, Any], home: Path, save=None):
        super().__init__(backend_id, name, config, home, save)
        self.done: dict[str, threading.Event] = {}
        self.codes: dict[str, int | None] = {}
        self.stopping: set[str] = set()

    def api(self) -> RunPodAPI:
        if not self.config.get("api_key"):
            raise PermissionError("Add a RunPod API key first.")
        return RunPodAPI(self.config["api_key"], self.config.get("rest_url", REST), self.config.get("graphql_url", GRAPHQL))

    def gpu(self) -> dict[str, Any]:
        gpus = self.config.get("gpus") or KNOWN_GPUS
        return next((g for g in gpus if g["id"] == self.config.get("gpu")), gpus[0])

    def test(self) -> BackendInfo:
        self.config["gpus"] = self.api().gpu_types() or KNOWN_GPUS
        self.save(self.config)
        return self.info()

    def info(self) -> BackendInfo:
        g = self.gpu()
        peak = next((v for k, v in CUDA_PEAKS.items() if k in g["name"]), 100.0)
        notes = [f"Rented for each run and deleted afterwards. Runs stop after {self.max_hours():g} hours."]
        if not self.config.get("gpus"):
            notes.append("Prices are rough until the key is tested.")
        return BackendInfo(id=self.id, name=self.name, device="cuda", device_name=g["name"],
                           memory_gb=float(g.get("memory_gb") or 24), peak_tflops=peak,
                           capabilities={"fp16", "bf16", "4bit"}, price_per_hour=float(g["price"]), notes=notes)

    def max_hours(self) -> float:
        return float(self.config.get("max_hours") or 4)

    def public_config(self) -> dict[str, Any]:
        return {"gpu": self.config.get("gpu"), "gpus": self.config.get("gpus") or KNOWN_GPUS,
                "max_hours": self.max_hours(), "max_price": self.config.get("max_price"),
                "key_path": self.config.get("key_path"), "has_key": bool(self.config.get("api_key"))}

    # ---- running ----

    def launch(self, run_id: str, server_url: str) -> None:
        self.done[run_id] = threading.Event()
        threading.Thread(target=self._lifecycle, args=(run_id, server_url), daemon=True).start()

    def _lifecycle(self, run_id: str, server_url: str) -> None:
        api = None
        pod_id = None
        started = time.time()
        price = None
        try:
            api = self.api()
            key_path = Path(self.config.get("key_path") or "~/.ssh/id_ed25519").expanduser()
            pub = Path(str(key_path) + ".pub")
            if not pub.exists():
                raise FileNotFoundError(f"Couldn't find the public key {pub}. RunPod needs it to let this computer in.")
            g = self.gpu()
            self.report(run_id, f"Renting an {g['name']} on RunPod (about ${g['price']:.2f} an hour).")
            pod = api.create_pod(f"workbench-{run_id}", g["id"], pub.read_text().strip(), int(self.config.get("disk_gb") or 50))
            pod_id = pod["id"]
            host, port = self._wait_for_ssh(api, pod_id, run_id)
            pod = api.get_pod(pod_id)
            price = pod.get("costPerHr") or pod.get("adjustedCostPerHr") or g["price"]
            cap = self.config.get("max_price")
            if cap and float(price) > float(cap):
                raise RuntimeError(f"The pod costs ${float(price):.2f} an hour, above your limit of ${float(cap):.2f}.")
            self.report(run_id, "Machine is ready. Starting the worker.")
            proc = self.start_worker(run_id, server_url, host=host, port=port, user="root", python="python3")
            deadline = started + self.max_hours() * 3600
            while proc.poll() is None:
                if time.time() > deadline:
                    self.report(run_id, f"Reached the {self.max_hours():g} hour limit, so the machine is being returned.")
                    self.fail(run_id, f"Stopped at the {self.max_hours():g} hour limit to cap spending.")
                    proc.terminate()
                    break
                time.sleep(5)
            self.codes[run_id] = proc.wait()
        except Exception as e:  # report every setup failure on the run itself
            self.codes[run_id] = None
            self.fail(run_id, str(e))
        finally:
            if pod_id and api:
                for attempt in range(5):
                    try:
                        api.delete_pod(pod_id)
                        hours = (time.time() - started) / 3600
                        cost = f", roughly ${hours * float(price):.2f}" if price else ""
                        self.report(run_id, f"Returned the machine after {hours * 60:.0f} minutes{cost}.")
                        break
                    except Exception as e:
                        if attempt == 4:
                            self.report(run_id, f"Couldn't delete RunPod pod {pod_id}: {e}. Delete it in RunPod's console to stop charges.")
                            self.fail(run_id, f"The rented machine {pod_id} may still be running. Delete it in RunPod's console.")
                        time.sleep(3)
            self.done[run_id].set()

    def _wait_for_ssh(self, api: RunPodAPI, pod_id: str, run_id: str) -> tuple[str, int]:
        end = time.time() + 15 * 60
        said = False
        while time.time() < end:
            if run_id in self.stopping:
                raise RuntimeError("Stopped before the machine was ready.")
            pod = api.get_pod(pod_id)
            ip = pod.get("publicIp")
            port = (pod.get("portMappings") or {}).get("22")
            if ip and port:
                ok = subprocess.run(self.ssh_args(ip, int(port), "root") + ["true"], capture_output=True, timeout=30)
                if ok.returncode == 0:
                    return ip, int(port)
            if not said:
                self.report(run_id, "Waiting for the machine to start. This usually takes one to five minutes.")
                said = True
            time.sleep(5)
        raise TimeoutError("The rented machine didn't become reachable within 15 minutes.")

    def cancel(self, run_id: str) -> None:
        self.stopping.add(run_id)
        super().cancel(run_id)

    def is_alive(self, run_id: str) -> bool:
        ev = self.done.get(run_id)
        return ev is not None and not ev.is_set()

    def wait(self, run_id: str) -> tuple[int | None, str]:
        ev = self.done.get(run_id)
        if ev:
            ev.wait()
        return self.codes.get(run_id), log_tail(self.home / "runs" / run_id / "worker.log")
