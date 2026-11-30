"""
Train a tiny transformer to do addition mod 113, and watch it "grok".

Run from the repo root:
    uv run grokking/train.py

The task: the model sees three tokens, `a b =`, and must predict (a + b) mod 113.
There are only 113 * 113 = 12,769 possible questions. We train on 30% of them and
test on the other 70%, which the model never sees.

What to watch for in the printed losses:
  1. Within ~1000 steps train loss hits ~0 while test loss goes UP. The model has
     memorised its 3,830 training answers and knows nothing about the rest.
  2. Thousands of steps later, with train loss already perfect, test loss suddenly
     collapses. The model has switched from a lookup table to an actual algorithm
     for modular addition. That switch is called grokking.

The point of the project is what comes after this file: opening the trained model
up and working out what that algorithm is, from the weights.
"""

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

here = Path(__file__).parent

# Task
p = 113  # the modulus. Tokens 0..112 are numbers, token 113 is "="
train_fraction = 0.3

# Model size
d_model = 128  # width of the residual stream
n_heads = 4
d_head = d_model // n_heads
d_mlp = 512

# Training
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 30_000
lr = 1e-3
weight_decay = 1.0  # very high on purpose. This is what pushes it off memorising
log_every = 100
checkpoint_every = 500


class Transformer(nn.Module):
    """
    One attention layer, one MLP, no LayerNorm. As small as a transformer gets.

    Everything reads from and adds to one running vector per token, the "residual
    stream" (`resid` below). Follow that variable and you have followed the model:

        resid = token embedding + position embedding
        resid = resid + attention(resid)     # move information between tokens
        resid = resid + mlp(resid)           # compute on it, one token at a time
        logits = resid at the "=" token @ unembed

    forward() also returns a `cache` of every intermediate value, because looking
    at those is the whole job later.
    """

    def __init__(self) -> None:
        super().__init__()
        scale = 1 / math.sqrt(d_model)
        self.embed = nn.Parameter(torch.randn(p + 1, d_model) * scale)
        self.pos_embed = nn.Parameter(torch.randn(3, d_model) * scale)

        # Attention. Each head asks "which earlier tokens should I look at?" (query
        # and key) and "what do I copy from them?" (value), then writes the result
        # back into the residual stream (out).
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.attn_out = nn.Linear(d_model, d_model, bias=False)

        self.mlp_in = nn.Linear(d_model, d_mlp)
        self.mlp_out = nn.Linear(d_mlp, d_model)

        self.unembed = nn.Parameter(torch.randn(d_model, p) * scale)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n, seq = tokens.shape  # seq is always 3: a, b, =
        cache: dict[str, torch.Tensor] = {}

        resid = self.embed[tokens] + self.pos_embed
        cache["resid_start"] = resid

        # Split the 128 dims into 4 heads of 32: (n, seq, 128) -> (n, heads, seq, 32)
        def split_heads(x: torch.Tensor) -> torch.Tensor:
            return x.view(n, seq, n_heads, d_head).transpose(1, 2)

        q = split_heads(self.query(resid))
        k = split_heads(self.key(resid))
        v = split_heads(self.value(resid))

        # pattern[i, h, to, from] = how much head h, at token `to`, looks at token `from`.
        # Each row sums to 1. (A normal language model masks out future tokens here.
        # We only ever read the answer at the last token, so there is nothing to hide.)
        scores = q @ k.transpose(-1, -2) / math.sqrt(d_head)
        pattern = scores.softmax(dim=-1)
        cache["pattern"] = pattern

        attn = (pattern @ v).transpose(1, 2).reshape(n, seq, d_model)
        resid = resid + self.attn_out(attn)
        cache["resid_mid"] = resid

        neurons = F.relu(self.mlp_in(resid))
        cache["neurons"] = neurons
        resid = resid + self.mlp_out(neurons)
        cache["resid_end"] = resid

        logits = resid[:, -1] @ self.unembed  # only the "=" position predicts
        return logits, cache


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    """Every possible question, in order: row a * p + b is the question `a b =`."""
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    equals = torch.full_like(a, p)
    return torch.stack([a, b, equals], dim=1), (a + b) % p


def loss_fn(logits: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    # float64 because train loss gets down near 1e-7, where float32 runs out of
    # digits and the gradients turn to noise. (This is also why we train on CPU:
    # Apple's MPS backend has no float64. The model is small enough not to care.)
    return F.cross_entropy(logits.double(), answers)


def main() -> None:
    torch.manual_seed(0)
    tokens, answers = make_data()

    shuffled = torch.randperm(p * p)
    n_train = int(train_fraction * p * p)
    train, test = shuffled[:n_train], shuffled[n_train:]

    model = Transformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))

    history: list[tuple[int, float, float]] = []
    start = time.time()
    checkpoints: dict[int, dict[str, torch.Tensor]] = {}

    for step in range(steps + 1):
        # Full batch: every training question, every step. No dataloader needed.
        logits, _ = model(tokens[train])
        loss = loss_fn(logits, answers[train])

        if step % log_every == 0:
            with torch.no_grad():
                test_logits, _ = model(tokens[test])
                test_loss = loss_fn(test_logits, answers[test]).item()
            history.append((step, loss.item(), test_loss))
            if step % 1000 == 0:
                print(f"step {step:>6}  train {loss.item():.2e}  test {test_loss:.2e}  {time.time() - start:>5.0f}s")

        if step % checkpoint_every == 0:
            checkpoints[step] = {name: w.detach().clone() for name, w in model.state_dict().items()}

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.save(
        {"model": model.state_dict(), "checkpoints": checkpoints, "history": history, "train": train, "test": test},
        here / "run.pt",
    )

    xs, train_losses, test_losses = zip(*history)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(xs, train_losses, label="train")
    ax.plot(xs, test_losses, label="test")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.legend()
    fig.savefig(here / "loss.png", dpi=150, bbox_inches="tight")
    print(f"saved {here / 'run.pt'} and {here / 'loss.png'}")


if __name__ == "__main__":
    main()
