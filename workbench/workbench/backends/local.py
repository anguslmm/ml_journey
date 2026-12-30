"""The local backend: runs workers as processes on the same computer as the server."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from .base import Backend, BackendInfo

# Rough peak 16-bit speeds in TFLOPS, only for time estimates. Real speed for small
# models is usually far below peak; estimates apply a utilisation factor on top.
CUDA_PEAKS = {
    "H100": 756.0, "A100": 312.0, "L40S": 362.0, "4090": 165.0, "3090": 71.0,
    "A6000": 155.0, "L4": 121.0, "T4": 65.0, "A10": 125.0,
}


def _total_ram_gb() -> float:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True)
            return int(out.stdout.strip()) / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (OSError, ValueError, subprocess.CalledProcessError):
        return 8.0


def _mac_chip() -> str:
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or "Apple silicon"
    except (OSError, subprocess.CalledProcessError):
        return "Apple silicon"


def _mac_peak(chip: str) -> float:
    # GPU fp16 peaks are roughly: base M chips ~4, Pro ~7-9, Max ~13-16, Ultra ~27-32.
    for tag, peak in (("Ultra", 27.0), ("Max", 13.6), ("Pro", 7.0)):
        if tag in chip:
            return peak
    return 4.0


@lru_cache(maxsize=1)
def detect() -> BackendInfo:
    import torch

    ram = _total_ram_gb()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = props.name
        peak = next((v for k, v in CUDA_PEAKS.items() if k in name), 50.0)
        caps = {"fp16", "4bit"}
        if torch.cuda.is_bf16_supported():
            caps.add("bf16")
        return BackendInfo(
            id="local", name="This computer", device="cuda", device_name=name,
            memory_gb=props.total_memory / 1e9, peak_tflops=peak, capabilities=caps,
        )
    if torch.backends.mps.is_available():
        chip = _mac_chip()
        # Macs share memory between CPU and GPU. Leave room for the system and other apps.
        return BackendInfo(
            id="local", name="This Mac", device="mps", device_name=chip,
            memory_gb=round(ram * 0.7, 1), peak_tflops=_mac_peak(chip), capabilities={"fp16", "bf16"},
            notes=["Memory is shared with the rest of the Mac, so about 70% is counted as usable."],
        )
    return BackendInfo(
        id="local", name="This computer", device="cpu", device_name=platform.processor() or "CPU",
        memory_gb=round(ram * 0.7, 1), peak_tflops=0.5, capabilities=set(),
        notes=["No GPU found, so training runs on the processor. Fine for tiny models only."],
    )


def log_tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


class LocalBackend(Backend):
    id = "local"
    kind = "local"

    def __init__(self, home: Path):
        self.home = home
        self.procs: dict[str, subprocess.Popen] = {}

    def info(self) -> BackendInfo:
        return detect()

    def launch(self, run_id: str, server_url: str) -> None:
        log = open(self.home / "runs" / run_id / "worker.log", "ab")
        env = {**os.environ, "WORKBENCH_HOME": str(self.home), "PYTHONUNBUFFERED": "1"}
        self.procs[run_id] = subprocess.Popen(
            [sys.executable, "-m", "workbench.worker", "--run", run_id, "--server", server_url],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        )

    def cancel(self, run_id: str) -> None:
        # The worker polls for cancellation and stops cleanly; this is the fallback.
        proc = self.procs.get(run_id)
        if proc and proc.poll() is None:
            proc.terminate()

    def is_alive(self, run_id: str) -> bool:
        proc = self.procs.get(run_id)
        return proc is not None and proc.poll() is None

    def wait(self, run_id: str) -> tuple[int | None, str]:
        proc = self.procs.get(run_id)
        code = proc.wait() if proc else None
        return code, log_tail(self.home / "runs" / run_id / "worker.log")
