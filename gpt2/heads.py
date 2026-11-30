"""
Which attention heads carry the France-vs-Italy information to the last token?

Run from the repo root:
    uv run gpt2/heads.py
    uv run gpt2/heads.py "The capital of France is" "The capital of Italy is" " Paris" " Rome"

patch.py showed WHERE the information is at each depth. Attention is the only
thing that can move information from one token position to another, so some heads
must be doing the carrying. GPT-2 small has 12 layers x 12 heads = 144 of them.

Same experiment as patch.py, but finer. Run the CORRUPT prompt, and for one head
at a time, overwrite what that head writes into the LAST token's residual stream
with what it wrote there in the CLEAN run. Everything else stays corrupt.

    0.0 = that head makes no difference
    1.0 = that head alone flips the answer completely

Writes gpt2/heads.png and prints the heads that matter most.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

here = Path(__file__).parent
model_name = "openai-community/gpt2"  # the full name: plain "gpt2" would be mistaken for this folder
defaults = ["The capital of France is", "The capital of Italy is", " Paris", " Rome"]


def main() -> None:
    clean_prompt, corrupt_prompt, clean_answer, corrupt_answer = sys.argv[1:5] if len(sys.argv) >= 5 else defaults
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    torch.set_grad_enabled(False)
    layers = model.transformer.h
    n_layers, n_heads = len(layers), model.config.n_head
    head_size = model.config.n_embd // n_heads  # 768 / 12 = 64

    clean_ids = tokenizer(clean_prompt, return_tensors="pt").input_ids
    corrupt_ids = tokenizer(corrupt_prompt, return_tensors="pt").input_ids
    if clean_ids.shape != corrupt_ids.shape:
        print("These prompts have different numbers of tokens, so the positions don't line up.")
        return
    answer_ids = [tokenizer(answer).input_ids[0] for answer in (clean_answer, corrupt_answer)]

    def score(logits: torch.Tensor) -> float:
        last = logits[0, -1]
        return (last[answer_ids[0]] - last[answer_ids[1]]).item()

    # Inside each layer's attention, the 12 heads' results sit side by side in one
    # 768-long vector (64 values per head) just before a final matrix, c_proj, mixes
    # them into the residual stream. Grabbing the input to c_proj gives each head's
    # result separately.
    mixers = [layer.attn.c_proj for layer in layers]

    clean_heads: list[torch.Tensor] = []
    recorders = [m.register_forward_pre_hook(lambda _m, inputs: clean_heads.append(inputs[0])) for m in mixers]
    clean_score = score(model(clean_ids).logits)
    for recorder in recorders:
        recorder.remove()
    corrupt_score = score(model(corrupt_ids).logits)
    print(f"score = ({clean_answer!r} minus {corrupt_answer!r}):  clean {clean_score:+.2f}   corrupt {corrupt_score:+.2f}\n")

    flipped = torch.zeros(n_layers, n_heads)
    for layer in range(n_layers):
        for head in range(n_heads):
            mine = slice(head * head_size, (head + 1) * head_size)

            def overwrite(_module, inputs, layer=layer, mine=mine):
                heads = inputs[0].clone()
                heads[:, -1, mine] = clean_heads[layer][:, -1, mine]  # last token only
                return (heads,)

            patch = mixers[layer].register_forward_pre_hook(overwrite)
            flipped[layer, head] = (score(model(corrupt_ids).logits) - corrupt_score) / (clean_score - corrupt_score)
            patch.remove()

    print("heads that flip the answer most when given their clean output:")
    for value, index in zip(*flipped.flatten().topk(8)):
        print(f"   layer {index.item() // n_heads + 1:>2}, head {index.item() % n_heads:>2}:  {value.item():+.2f}")
    print("\nheads that push the other way most:")
    for value, index in zip(*(-flipped).flatten().topk(3)):
        print(f"   layer {index.item() // n_heads + 1:>2}, head {index.item() % n_heads:>2}:  {-value.item():+.2f}")
    print(f"\nall 144 added together: {flipped.sum().item():+.2f}")

    limit = max(flipped.abs().max().item(), 0.05)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(flipped, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(n_heads), [f"head {h}" for h in range(n_heads)], rotation=45, ha="right")
    ax.set_yticks(range(n_layers), [f"layer {n + 1}" for n in range(n_layers)])
    ax.set_title("Patching one head's clean output into the corrupt run, at the last token\n(blue = flips the answer toward the clean one)")
    fig.colorbar(image, label="how far the answer flips")
    fig.tight_layout()
    fig.savefig(here / "heads.png", dpi=130)
    print(f"saved {here / 'heads.png'}")


if __name__ == "__main__":
    main()
