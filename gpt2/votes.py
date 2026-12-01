"""
Which parts of GPT-2 cast the final votes for the answer?

Run from the repo root:
    uv run gpt2/votes.py
    uv run gpt2/votes.py "The capital of France is" " Paris" " Rome" " Paris" " French"

The arguments are a prompt, then pairs of tokens to compare.

Patching asked "what changes if I swap some information?". This asks a different
question, on a single normal run: the last token's residual stream is a sum of 25
pieces (the embedding, plus what each of the 12 attention layers and 12 MLPs
added). The final scores are read off that sum, so each piece's share of a score
can be read off separately. This is called direct logit attribution.

For each pair, say " Paris" and " Rome", it shows how much each piece pushed
" Paris" above " Rome". Positive = voted for the first token.

Two things to keep in mind:
  - It only counts DIRECT votes. A layer that set things up for a later layer
    gets no credit here, the later layer does.
  - The final LayerNorm rescales the stream by its overall size. That size is
    treated as a fixed number for this prompt, which makes the shares add up
    exactly. The script checks that they do.

Writes gpt2/votes.png and prints the same numbers.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

here = Path(__file__).parent
model_name = "openai-community/gpt2"  # the full name: plain "gpt2" would be mistaken for this folder
defaults = ["The capital of France is", " Paris", " Rome", " Paris", " French"]


def first(output):
    """A module returns its result, sometimes wrapped in a tuple with extras."""
    return output[0] if isinstance(output, tuple) else output


def main() -> None:
    args = sys.argv[1:] if len(sys.argv) >= 4 else defaults
    prompt, words = args[0], args[1:]
    pairs = list(zip(words[0::2], words[1::2]))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    torch.set_grad_enabled(False)
    layers = model.transformer.h
    norm = model.transformer.ln_f
    unembed = model.lm_head.weight  # (50257, 768)

    # Record what every attention layer and every MLP adds, at the last token
    pieces: dict[str, torch.Tensor] = {}
    hooks = []
    for n, layer in enumerate(layers, start=1):
        hooks.append(layer.attn.register_forward_hook(lambda _m, _i, out, n=n: pieces.update({f"attn {n}": first(out)[0, -1]})))
        hooks.append(layer.mlp.register_forward_hook(lambda _m, _i, out, n=n: pieces.update({f"mlp {n}": first(out)[0, -1]})))
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    out = model(ids, output_hidden_states=True)
    for hook in hooks:
        hook.remove()

    names = ["embedding"] + [f"{kind} {n}" for n in range(1, len(layers) + 1) for kind in ("attn", "mlp")]
    pieces["embedding"] = out.hidden_states[0][0, -1]  # token + position, before any layer
    stream = sum(pieces[name] for name in names)  # the last token's stream just before the final LayerNorm
    size = (stream - stream.mean()).pow(2).mean().add(norm.eps).sqrt()  # the number LayerNorm divides by

    print(f"prompt: {prompt!r}\n")
    fig, axes = plt.subplots(len(pairs), 1, figsize=(12, 4 * len(pairs)), squeeze=False)
    for ax, (word_a, word_b) in zip(axes[:, 0], pairs):
        a, b = tokenizer(word_a).input_ids[0], tokenizer(word_b).input_ids[0]
        # A piece's vote: push it through LayerNorm (with the size held fixed), then
        # compare how well it matches token a's unembed row against token b's.
        direction = norm.weight * (unembed[a] - unembed[b])
        votes = [((pieces[name] - pieces[name].mean()) / size @ direction).item() for name in names]
        leftover = (norm.bias @ (unembed[a] - unembed[b])).item()  # LayerNorm's own constant
        real = (out.logits[0, -1, a] - out.logits[0, -1, b]).item()

        print(f"{word_a!r} over {word_b!r}: real score {real:+.2f}, pieces add up to {sum(votes) + leftover:+.2f}")
        ranked = sorted(zip(votes, names), key=lambda v: -abs(v[0]))
        for vote, name in ranked[:8]:
            print(f"   {name:<10} {vote:+6.2f}")
        print()

        colors = ["tab:gray" if n == "embedding" else "tab:blue" if n.startswith("attn") else "tab:orange" for n in names]
        ax.bar(range(len(names)), votes, color=colors)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
        ax.set_ylabel("direct vote")
        ax.set_title(f"{prompt!r}: who votes for {word_a!r} over {word_b!r}?   (blue = attention, orange = MLP)")
    fig.tight_layout()
    fig.savefig(here / "votes.png", dpi=130)
    print(f"saved {here / 'votes.png'}")


if __name__ == "__main__":
    main()
