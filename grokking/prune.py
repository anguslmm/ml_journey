"""
How many of the 512 MLP neurons does the trained model actually need?

Run from the repo root, after train.py has finished:
    uv run grokking/prune.py

Nothing is retrained and run.pt is not changed. The script ranks the neurons from
most to least important, then keeps only the top N and checks all 12,769
questions, for smaller and smaller N.

"Removing" a neuron here means replacing its output with its average output over
all questions. It can no longer tell one question from another, but the rest of
the model doesn't get a sudden jolt from a value going missing.

Importance = how much a neuron's output varies across questions, times how
strongly it writes into the residual stream. A neuron that never changes, or
whose output is barely used, scores near zero.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from train import Transformer, d_mlp, make_data

here = Path(__file__).parent
keep_counts = [512, 400, 300, 250, 200, 150, 125, 100, 75, 50, 40, 30, 20, 10]


def main() -> None:
    run = torch.load(here / "run.pt")
    weights = run["model"]
    tokens, answers = make_data()

    model = Transformer()
    model.load_state_dict(weights)
    with torch.no_grad():
        _, cache = model(tokens)
    firing = cache["neurons"][:, -1]  # (12769, 512): only the "=" slot matters

    write_strength = weights["mlp_out.weight"].norm(dim=0)  # (512,)
    importance = firing.std(dim=0) * write_strength
    ranked = importance.argsort(descending=True)
    average = firing.mean(dim=0)

    never_fire = int((firing.max(dim=0).values == 0).sum())
    print(f"{never_fire} of {d_mlp} neurons never fire on any question\n")

    for keep in keep_counts:
        removed = ranked[keep:]
        edited = {k: v.clone() for k, v in weights.items()}
        # Fold each removed neuron's average output into the bias, then cut its wire
        edited["mlp_out.bias"] += weights["mlp_out.weight"][:, removed] @ average[removed]
        edited["mlp_out.weight"][:, removed] = 0
        model.load_state_dict(edited)
        with torch.no_grad():
            logits, _ = model(tokens)
        loss = F.cross_entropy(logits.double(), answers).item()
        wrong = int((logits.argmax(dim=1) != answers).sum())
        print(f"keep top {keep:>3} neurons   loss {loss:>10.4g}   wrong {wrong:>5} of {len(answers)}")


if __name__ == "__main__":
    main()
