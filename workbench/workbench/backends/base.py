"""Compute backends: places a run can execute.

A backend describes itself (device, memory, speed, what it can do) so steps can check a
plan against it before launch, and it can start and stop workers. Every backend runs
the same worker program; only how it gets started differs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BackendInfo:
    id: str
    name: str  # shown to the user, such as "This computer"
    device: str  # "cuda" | "mps" | "cpu"
    device_name: str  # such as "Apple M2 Max" or "NVIDIA RTX 4090"
    memory_gb: float  # memory available for training (GPU memory, or unified memory on Macs)
    peak_tflops: float  # rough peak speed for 16-bit maths, used only for time estimates
    capabilities: set[str] = field(default_factory=set)  # such as {"bf16", "4bit"}
    price_per_hour: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["capabilities"] = sorted(self.capabilities)
        return d


class Backend:
    id: str = ""

    def info(self) -> BackendInfo:
        raise NotImplementedError

    def launch(self, run_id: str, server_url: str) -> None:
        raise NotImplementedError

    def cancel(self, run_id: str) -> None:
        raise NotImplementedError

    def is_alive(self, run_id: str) -> bool:
        raise NotImplementedError
