"""
Does the model actually depend on the rings? Damage it on purpose and see.

Run from the repo root, after train.py has finished:
    uv run grokking/ablate.py

Each experiment edits the embedding table, runs all 12,769 questions through the
edited model, and reports the loss and how many it gets wrong. Nothing is
retrained and run.pt is not changed.

A "wave" here is one cycle's contribution to the embedding table: the part of
every number's row that goes round N times as the number goes 0..112. Removing a
wave flattens that ring to a single point and leaves everything else alone.

Guessing at random scores loss 4.73 and gets about 12,656 wrong.
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from train import Transformer, make_data, p

here = Path(__file__).parent
n_rings = 3


def wave(table: torch.Tensor, laps: int) -> torch.Tensor:
    """The part of the (113, 128) table that is a wave with this many laps."""
    angle = 2 * math.pi * laps * torch.arange(p) / p
    cos, sin = torch.cos(angle), torch.sin(angle)
    return (2 / p) * (torch.outer(cos, cos @ table) + torch.outer(sin, sin @ table))


def main() -> None:
    run = torch.load(here / "run.pt")
    weights = run["model"]
    tokens, answers = make_data()
    original = weights["embed"][:p].clone()  # (113, 128), the "=" row is left alone

    waves = {laps: wave(original, laps) for laps in range(1, p // 2 + 1)}
    by_strength = sorted(waves, key=lambda laps: -waves[laps].norm().item())
    rings = by_strength[:n_rings]  # the strong ones
    weakest = by_strength[-1]  # a wave the model barely uses, as a control
    shared = original.mean(dim=0)  # the part every number has in common

    def test(name: str, table: torch.Tensor) -> None:
        edited = {k: v.clone() for k, v in weights.items()}
        edited["embed"][:p] = table
        model = Transformer()
        model.load_state_dict(edited)
        with torch.no_grad():
            logits, _ = model(tokens)
        loss = F.cross_entropy(logits.double(), answers).item()
        wrong = int((logits.argmax(dim=1) != answers).sum())
        print(f"{name:<46} loss {loss:>10.4g}   wrong {wrong:>5} of {len(answers)}")

    print(f"rings found: {rings} laps.  control wave: {weakest} laps\n")
    test("untouched model", original)
    print()
    for laps in rings:
        test(f"remove the {laps}-lap ring", original - waves[laps])
    print()
    test(f"remove the {weakest}-lap wave (control)", original - waves[weakest])
    print()
    test(f"remove all {n_rings} rings, keep everything else", original - sum(waves[laps] for laps in rings))
    test(f"keep ONLY the {n_rings} rings, remove everything else", shared + sum(waves[laps] for laps in rings))


if __name__ == "__main__":
    main()
