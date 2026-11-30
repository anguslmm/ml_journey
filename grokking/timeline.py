"""
What was changing inside the model while the loss looked flat?

Run from the repo root, after train.py has finished:
    uv run grokking/timeline.py

train.py saved a copy of the weights every 500 steps. This measures two things
on each copy and lines them up under the loss curve.

  Middle chart: how much of the embedding table is made of the rings the
  FINISHED model uses. Near 0 = no rings yet. Near 1 = nothing but rings.

  Bottom chart: the total size of all the weights (every weight squared, added
  up). Weight decay pushes this down; memorised answers hold it up.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from train import p

here = Path(__file__).parent
n_rings = 3


def wave_strengths(embed: torch.Tensor) -> list[float]:
    """How much of the number rows is each wave, for 1..56 laps. Sums to 1."""
    table = embed[:p] - embed[:p].mean(dim=0)
    numbers = torch.arange(p)
    strength = []
    for laps in range(1, p // 2 + 1):
        angle = 2 * math.pi * laps * numbers / p
        cos_dir, sin_dir = torch.cos(angle) @ table, torch.sin(angle) @ table
        strength.append((cos_dir.norm() ** 2 + sin_dir.norm() ** 2).item())
    total = sum(strength)
    return [s / total for s in strength]


def main() -> None:
    run = torch.load(here / "run.pt")
    final = wave_strengths(run["model"]["embed"])
    rings = sorted(range(len(final)), key=lambda i: -final[i])[:n_rings]  # index = laps - 1
    print("rings in the finished model:", [i + 1 for i in rings], "laps")

    steps = sorted(run["checkpoints"])
    per_ring: list[list[float]] = [[] for _ in rings]
    size = []
    for step in steps:
        weights = run["checkpoints"][step]
        share = wave_strengths(weights["embed"])
        for line, i in zip(per_ring, rings):
            line.append(share[i])
        size.append(sum((w**2).sum().item() for w in weights.values()))

    fig, (ax_loss, ax_rings, ax_size) = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

    xs, train_loss, test_loss = zip(*run["history"])
    ax_loss.plot(xs, train_loss, label="train")
    ax_loss.plot(xs, test_loss, label="test")
    ax_loss.set_yscale("log")
    ax_loss.set_ylabel("loss")
    ax_loss.legend()

    for line, i in zip(per_ring, rings):
        ax_rings.plot(steps, line, label=f"{i + 1}-lap ring")
    ax_rings.plot(steps, [sum(v) for v in zip(*per_ring)], color="black", lw=2.5, label="all of them")
    ax_rings.set_ylim(0, 1)
    ax_rings.set_ylabel("share of embedding table")
    ax_rings.legend()

    ax_size.plot(steps, size, color="tab:purple")
    ax_size.set_ylabel("total size of all weights")
    ax_size.set_xlabel("step")

    for ax in (ax_loss, ax_rings, ax_size):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(here / "timeline.png", dpi=130)
    print(f"saved {here / 'timeline.png'}")


if __name__ == "__main__":
    main()
