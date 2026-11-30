"""
How much of the trained model can be cut while it still gets every question right?

Run from the repo root, after train.py has finished:
    uv run grokking/shrink.py

Nothing is retrained and run.pt is not changed. Three cuts, each applied on top of
the one before, and each only kept if all 12,769 questions are still right:

  1. EMBEDDING: throw away everything except the three rings.
  2. HEADS: try removing attention heads, one at a time, for as long as it works.
  3. NEURONS: remove MLP neurons one small batch at a time. Each round, every
     remaining neuron is tried, and the ones that hurt least are removed. Stops
     when removing any further neuron would get a question wrong.

"Removing" a head or neuron means replacing its output with its average output
over all questions, so it can no longer tell one question from another.

"Margin" is how many points the right answer beats the best wrong answer by, on
the model's WORST question. Above zero means everything is still right. It is the
safety buffer left.
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from train import Transformer, d_head, d_mlp, d_model, make_data, n_heads, p

here = Path(__file__).parent
n_rings = 3


def rings_only(embed: torch.Tensor) -> torch.Tensor:
    """The embedding table with the number rows rebuilt from just the strongest rings."""
    table = embed[:p]
    numbers = torch.arange(p)
    waves = []
    for laps in range(1, p // 2 + 1):
        angle = 2 * math.pi * laps * numbers / p
        cos, sin = torch.cos(angle), torch.sin(angle)
        waves.append((2 / p) * (torch.outer(cos, cos @ table) + torch.outer(sin, sin @ table)))
    strongest = sorted(waves, key=lambda w: -w.norm().item())[:n_rings]
    edited = embed.clone()
    edited[:p] = table.mean(dim=0) + sum(strongest)
    return edited


def before_mlp(w: dict[str, torch.Tensor], embed: torch.Tensor, tokens: torch.Tensor, dead_heads: list[int]):
    """
    The model up to just before the MLP, at the "=" slot only, written out by hand
    so each head's contribution can be handled separately.
    """
    n = tokens.shape[0]
    resid = embed[tokens] + w["pos_embed"]  # (n, 3, 128)
    q = (resid[:, -1] @ w["query.weight"].T).view(n, n_heads, 1, d_head)
    k = (resid @ w["key.weight"].T).view(n, 3, n_heads, d_head).transpose(1, 2)
    v = (resid @ w["value.weight"].T).view(n, 3, n_heads, d_head).transpose(1, 2)
    pattern = (q @ k.transpose(-1, -2) / math.sqrt(d_head)).softmax(dim=-1)
    mixed = (pattern @ v).squeeze(2)  # (n, heads, 32): what each head gathered
    out = resid[:, -1].clone()
    for head in range(n_heads):
        wires = w["attn_out.weight"][:, head * d_head : (head + 1) * d_head]  # this head's slice
        written = mixed[:, head] @ wires.T  # (n, 128): what this head adds to the "=" slot
        if head in dead_heads:
            written = written.mean(dim=0, keepdim=True).expand_as(written)
        out = out + written
    return out


def margin(scores: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    """Right answer's score minus the best wrong answer's score, per question."""
    right = scores.gather(-1, answers.unsqueeze(-1)).squeeze(-1)
    wrong = scores.scatter(-1, answers.unsqueeze(-1), float("-inf")).max(dim=-1).values
    return right - wrong


def main() -> None:
    torch.set_grad_enabled(False)
    w = torch.load(here / "run.pt")["model"]
    tokens, answers = make_data()

    def finish(mid: torch.Tensor) -> torch.Tensor:
        firing = F.relu(mid @ w["mlp_in.weight"].T + w["mlp_in.bias"])
        return (mid + firing @ w["mlp_out.weight"].T + w["mlp_out.bias"]) @ w["unembed"]

    def report(name: str, scores: torch.Tensor) -> bool:
        m = margin(scores, answers)
        loss = F.cross_entropy(scores.double(), answers).item()
        ok = bool((m > 0).all())
        print(f"{name:<44} right {(m > 0).float().mean().item():>6.1%}   loss {loss:>9.3g}   margin {m.min().item():>7.2f}")
        return ok

    # Check the hand-written model matches the real one before trusting anything below
    real = Transformer()
    real.load_state_dict(w)
    gap = (finish(before_mlp(w, w["embed"], tokens, [])) - real(tokens)[0]).abs().max().item()
    print(f"hand-written model differs from the real one by at most {gap:.1e}\n")

    if not report("untouched model", real(tokens)[0]):
        print("\nThe model does not get everything right to begin with, so there is nothing to protect.")
        return

    # 1. EMBEDDING
    embed = rings_only(w["embed"])
    if not report(f"1. embedding: only the {n_rings} rings", finish(before_mlp(w, embed, tokens, []))):
        print("   that broke something, so the full embedding is kept")
        embed = w["embed"]

    # 2. HEADS
    dead_heads: list[int] = []
    while True:
        tries = []
        for head in range(n_heads):
            if head not in dead_heads:
                m = margin(finish(before_mlp(w, embed, tokens, dead_heads + [head])), answers).min().item()
                tries.append((m, head))
                print(f"   try removing head {head}: margin would be {m:.2f}")
        best_margin, best = max(tries)
        if best_margin <= 0 or len(tries) == 1:
            break
        dead_heads.append(best)
        report(f"2. removed head {best}", finish(before_mlp(w, embed, tokens, dead_heads)))
    print(f"   heads removed: {dead_heads or 'none'}")

    # 3. NEURONS
    mid = before_mlp(w, embed, tokens, dead_heads)
    firing = F.relu(mid @ w["mlp_in.weight"].T + w["mlp_in.bias"])  # (n, 512)
    swing = firing - firing.mean(dim=0)  # how far each neuron is from its average, per question
    votes = w["mlp_out.weight"].T @ w["unembed"]  # (512, 113): each neuron's push on each answer
    scores = finish(mid)
    alive = list(range(d_mlp))
    print()
    while alive:
        # For every neuron still alive: what would the worst margin be without it?
        worst = []
        for start in range(0, len(alive), 32):
            batch = torch.tensor(alive[start : start + 32])
            without = scores.unsqueeze(0) - swing[:, batch].T.unsqueeze(2) * votes[batch].unsqueeze(1)
            worst.append(margin(without, answers.expand(len(batch), -1)).min(dim=1).values)
        order = torch.cat(worst).argsort(descending=True)
        removed_this_round = 0
        for i in order[: max(1, len(alive) // 40)].tolist():
            neuron = alive[i]
            trial = scores - torch.outer(swing[:, neuron], votes[neuron])
            if margin(trial, answers).min() <= 0:
                break
            scores = trial
            alive[i] = -1
            removed_this_round += 1
        alive = [n for n in alive if n != -1]
        if removed_this_round == 0:
            break
        if len(alive) % 25 < removed_this_round or len(alive) < 60:
            report(f"3. {len(alive)} neurons left", scores)

    print()
    report(f"FINAL: {n_heads - len(dead_heads)} heads, {len(alive)} neurons", scores)

    head_weights = 4 * d_head * d_model
    neuron_weights = 2 * d_model + 1
    before = sum(v.numel() for v in w.values())
    cut = (
        (p * d_model - (p * 2 * n_rings + 2 * n_rings * d_model + d_model) if embed is not w["embed"] else 0)
        + len(dead_heads) * head_weights
        + (d_mlp - len(alive)) * neuron_weights
    )
    print(f"\nrough weight count: {before:,} before, about {before - cut:,} needed ({(before - cut) / before:.0%})")
    print(f"surviving neurons: {sorted(alive)}")


if __name__ == "__main__":
    main()
