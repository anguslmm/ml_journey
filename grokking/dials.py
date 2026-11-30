"""
Do the number embeddings really sit on circles?

Run from the repo root, after train.py has finished:
    uv run grokking/dials.py

The embedding table gives each number 0..112 a point in 128-dimensional space.
Nobody can picture that. What you can do is pick two directions through that space
and plot every number using only those two coordinates, like looking at the shadow
of a 3D object on a wall. This script picks the shadows where a circle should show
up if the model stores numbers as positions in repeating cycles.

Top chart: for each possible cycle (1 lap across 0..112, 2 laps, ... 56 laps), how
much of the embedding table is that wave. A few tall bars = a few cycles in use.

Bottom row: one shadow per tall bar. Each dot is one number. The numbers 0, 1, 2, 3
are labelled so you can see how far one step moves you round.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from train import p

here = Path(__file__).parent
n_shown = 5


def main() -> None:
    run = torch.load(here / "run.pt")
    table = run["model"]["embed"][:p]  # (113, 128): one row per number, "=" dropped
    table = table - table.mean(dim=0)  # remove the part every number shares

    numbers = torch.arange(p)
    strength = []
    planes = []
    for laps in range(1, p // 2 + 1):
        # Two waves that go round `laps` times as the number goes 0..112
        angle = 2 * math.pi * laps * numbers / p
        cos_dir = torch.cos(angle) @ table  # a direction in the 128-dim space
        sin_dir = torch.sin(angle) @ table
        strength.append((cos_dir.norm() ** 2 + sin_dir.norm() ** 2).item())
        # Tidy the two directions into a clean pair of axes to plot against
        axes, _ = torch.linalg.qr(torch.stack([cos_dir, sin_dir], dim=1))
        planes.append(axes)  # (128, 2)

    total = sum(strength)
    share = [s / total for s in strength]
    top = sorted(range(len(share)), key=lambda i: -share[i])[:n_shown]
    print(f"top {n_shown} cycles hold {sum(share[i] for i in top):.1%} of the embedding table")

    fig = plt.figure(figsize=(16, 8))
    bars = fig.add_subplot(2, 1, 1)
    bars.bar(range(1, len(share) + 1), share)
    bars.set_xlabel("laps across 0..112")
    bars.set_ylabel("share of embedding table")

    for col, i in enumerate(top):
        laps = i + 1
        xy = table @ planes[i]  # (113, 2): every number's position in this shadow
        ax = fig.add_subplot(2, n_shown, n_shown + col + 1)
        ax.scatter(xy[:, 0], xy[:, 1], c=numbers, cmap="viridis", s=18)
        for n in range(4):
            ax.annotate(str(n), xy[n].tolist(), fontsize=11, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_title(f"{laps} laps (repeats every {p / laps:.1f}), {share[i]:.0%}")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(here / "dials.png", dpi=150)
    print(f"saved {here / 'dials.png'}")


if __name__ == "__main__":
    main()
