"""
Where in GPT-2 does the information that decides the answer live?

Run from the repo root:
    uv run gpt2/patch.py
    uv run gpt2/patch.py "The capital of France is" "The capital of Italy is" " Paris" " Rome"

Two prompts that differ in one place, and the answer each should give:

    clean:    The capital of France is   ->  " Paris"
    corrupt:  The capital of Italy is    ->  " Rome"

The score we track is (score for " Paris") minus (score for " Rome") at the last
token. It should be positive on the clean prompt and negative on the corrupt one.

Then the experiment, which is called activation patching. Run the CORRUPT prompt,
but at one spot (one layer, one token position) overwrite the residual stream with
what it was at that same spot in the CLEAN run. Let the rest of the model carry on
as normal and see what the score does:

    0.0 = no effect: the model still behaves as if it read "Italy"
    1.0 = fully flipped: it now behaves as if it read "France"

Doing that for every layer and every position gives a map of where the
France-vs-Italy information is at each depth. Writes gpt2/patch.png and prints the
same numbers as text.

The two prompts must be cut into the same number of tokens, so the spots line up.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

here = Path(__file__).parent
model_name = "openai-community/gpt2"  # the full name: plain "gpt2" would be mistaken for this folder
defaults = ["The capital of France is", "The capital of Italy is", " Paris", " Rome"]


def stream_of(block_output):
    """A layer returns its residual stream, sometimes wrapped in a tuple with extras."""
    return block_output[0] if isinstance(block_output, tuple) else block_output


def main() -> None:
    clean_prompt, corrupt_prompt, clean_answer, corrupt_answer = sys.argv[1:5] if len(sys.argv) >= 5 else defaults
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    torch.set_grad_enabled(False)
    layers = model.transformer.h  # the 12 layers

    clean_ids = tokenizer(clean_prompt, return_tensors="pt").input_ids
    corrupt_ids = tokenizer(corrupt_prompt, return_tensors="pt").input_ids
    clean_tokens = [tokenizer.decode(i) for i in clean_ids[0]]
    corrupt_tokens = [tokenizer.decode(i) for i in corrupt_ids[0]]
    print("clean:  ", clean_tokens)
    print("corrupt:", corrupt_tokens)
    if len(clean_tokens) != len(corrupt_tokens):
        print("\nThese have different numbers of tokens, so the positions don't line up. Try another pair.")
        return

    answer_ids = []
    for answer in (clean_answer, corrupt_answer):
        pieces = tokenizer(answer).input_ids
        if len(pieces) > 1:
            print(f"note: {answer!r} is {len(pieces)} tokens, using only the first: {tokenizer.decode(pieces[0])!r}")
        answer_ids.append(pieces[0])

    def score(logits: torch.Tensor) -> float:
        last = logits[0, -1]
        return (last[answer_ids[0]] - last[answer_ids[1]]).item()

    # Clean run: record the residual stream coming out of every layer
    clean_streams: list[torch.Tensor] = []
    recorders = [layer.register_forward_hook(lambda _m, _i, out: clean_streams.append(stream_of(out))) for layer in layers]
    clean_score = score(model(clean_ids).logits)
    for recorder in recorders:
        recorder.remove()

    corrupt_score = score(model(corrupt_ids).logits)
    print(f"\nscore = ({clean_answer!r} minus {corrupt_answer!r})")
    print(f"  clean prompt:   {clean_score:+.2f}")
    print(f"  corrupt prompt: {corrupt_score:+.2f}")
    if clean_score <= corrupt_score:
        print("\nThe model doesn't prefer the clean answer on the clean prompt, so there is nothing to trace.")
        return

    n_layers, n_positions = len(layers), len(clean_tokens)
    flipped = torch.zeros(n_layers, n_positions)
    for layer in range(n_layers):
        for position in range(n_positions):

            def overwrite(_module, _inputs, out, layer=layer, position=position):
                stream = stream_of(out).clone()
                stream[:, position] = clean_streams[layer][:, position]
                return (stream, *out[1:]) if isinstance(out, tuple) else stream

            patch = layers[layer].register_forward_hook(overwrite)
            patched_score = score(model(corrupt_ids).logits)
            patch.remove()
            flipped[layer, position] = (patched_score - corrupt_score) / (clean_score - corrupt_score)

    labels = [c if c == k else f"{k}→{c}" for c, k in zip(clean_tokens, corrupt_tokens)]
    print("\nhow far each patch flips the answer (0 = not at all, 1 = completely)\n")
    print(" " * 10 + "".join(f"{label!r:>18}" for label in labels))
    for layer in range(n_layers):
        print(f"layer {layer + 1:<4}" + "".join(f"{value:>18.2f}" for value in flipped[layer].tolist()))

    fig, ax = plt.subplots(figsize=(1.6 * n_positions + 3, 7))
    image = ax.imshow(flipped, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n_positions), [repr(label) for label in labels], rotation=30, ha="right")
    ax.set_yticks(range(n_layers), [f"layer {n + 1}" for n in range(n_layers)])
    ax.set_title("Patching the clean residual stream into the corrupt run\n(blue = flips the answer toward the clean one)")
    fig.colorbar(image, label="how far the answer flips")
    fig.tight_layout()
    fig.savefig(here / "patch.png", dpi=130)
    print(f"\nsaved {here / 'patch.png'}")


if __name__ == "__main__":
    main()
