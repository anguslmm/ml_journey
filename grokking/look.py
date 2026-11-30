"""
A first look inside: what do individual MLP neurons respond to?

Run from the repo root, after train.py has finished:
    uv run grokking/look.py

Each picture is one neuron. The picture is a 113 x 113 grid: the row is `a`, the
column is `b`, and the brightness is how strongly that neuron fires on `a b =`.

Top row: the model while it was only memorising. Bottom row: the same neurons in
the finished model.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from train import Transformer, make_data, p

here = Path(__file__).parent
early_step = 1500  # train loss is already ~0 here, test loss is ~35


def neuron_grids(weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run every possible question, return each neuron's firing as (512, 113, 113)."""
    model = Transformer()
    model.load_state_dict(weights)
    tokens, _ = make_data()
    with torch.no_grad():
        _, cache = model(tokens)
    at_equals = cache["neurons"][:, -1]  # (12769, 512): the "=" position only
    return at_equals.T.reshape(-1, p, p)


def main() -> None:
    run = torch.load(here / "run.pt")
    early = neuron_grids(run["checkpoints"][early_step])
    final = neuron_grids(run["model"])

    # Show the neurons that vary the most in the finished model
    chosen = final.flatten(1).var(dim=1).topk(5).indices.tolist()

    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for col, n in enumerate(chosen):
        for row, (grids, label) in enumerate([(early, f"step {early_step}"), (final, "final")]):
            ax = axes[row, col]
            ax.imshow(grids[n], cmap="viridis", origin="lower")
            ax.set_title(f"neuron {n}, {label}")
            ax.set_xlabel("b")
            ax.set_ylabel("a")
    fig.tight_layout()
    fig.savefig(here / "neurons.png", dpi=150)
    print(f"saved {here / 'neurons.png'}")


if __name__ == "__main__":
    main()
