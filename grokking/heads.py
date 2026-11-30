"""
What decides how much each attention head looks at `a` versus `b`?

Run from the repo root, after train.py has finished:
    uv run grokking/heads.py

One column per head.

Top row: a 113 x 113 picture like the neuron ones. Row is `a`, column is `b`,
brightness is the share of the "=" slot's attention that goes to `a` (the rest
goes almost entirely to `b`).

Bottom row: each head has a "liking" for every number: the more it likes a
number, the more attention that number gets. This chart breaks that liking into
repeating cycles, like the top chart in dials.py. Tall bars = the cycles this
head's attention moves in.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from train import Transformer, make_data, n_heads, p

here = Path(__file__).parent


def main() -> None:
    run = torch.load(here / "run.pt")
    model = Transformer()
    model.load_state_dict(run["model"])
    tokens, _ = make_data()
    with torch.no_grad():
        _, cache = model(tokens)

    # pattern is (12769 questions, 4 heads, 3 to, 3 from). Keep "=" looking at a and at b.
    to_a = cache["pattern"][:, :, -1, 0].T.reshape(n_heads, p, p)  # [head, a, b]
    to_b = cache["pattern"][:, :, -1, 1].T.reshape(n_heads, p, p)

    # Attention is a softmax, so log(to_a / to_b) = (liking for a) - (liking for b).
    # Averaging over every b leaves the liking for each a, up to a constant.
    liking = (to_a.log() - to_b.log()).mean(dim=2)  # [head, number]

    numbers = torch.arange(p)
    fig, axes = plt.subplots(2, n_heads, figsize=(4.5 * n_heads, 9))
    for head in range(n_heads):
        ax = axes[0, head]
        ax.imshow(to_a[head], cmap="viridis", origin="lower", vmin=0, vmax=1)
        ax.set_title(f"head {head}: share of attention on a")
        ax.set_xlabel("b")
        ax.set_ylabel("a")

        centred = liking[head] - liking[head].mean()
        strength = []
        for laps in range(1, p // 2 + 1):
            angle = 2 * math.pi * laps * numbers / p
            strength.append(((torch.cos(angle) @ centred) ** 2 + (torch.sin(angle) @ centred) ** 2).item())
        total = sum(strength)
        share = [s / total for s in strength]
        ax = axes[1, head]
        ax.bar(range(1, len(share) + 1), share)
        ax.set_title(f"head {head}: cycles in its liking for a number")
        ax.set_xlabel("laps across 0..112")
        top = sorted(range(len(share)), key=lambda i: -share[i])[:3]
        print(f"head {head}: " + ", ".join(f"{i + 1} laps {share[i]:.0%}" for i in top))

    fig.tight_layout()
    fig.savefig(here / "heads.png", dpi=130)
    print(f"saved {here / 'heads.png'}")


if __name__ == "__main__":
    main()
