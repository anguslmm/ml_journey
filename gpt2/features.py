"""
Break GPT-2's residual stream into sparse autoencoder features.

Run from the repo root:
    uv run gpt2/features.py
    uv run gpt2/features.py "The capital of France is"
    uv run gpt2/features.py "The capital of France is" 10      # prompt, layer

The first run downloads a pretrained sparse autoencoder (SAE). Nothing is trained.

This is the first script here to use the standard tools: TransformerLens to run
the model with every internal value available by name, and SAELens to load an SAE
that someone else already trained on GPT-2 small.

The SAE takes the 768-number residual stream at one position and rewrites it as a
few active "features" out of about 25,000. Each feature has a direction in the
residual stream, like the France direction, but found automatically.

For the last two tokens of the prompt it prints the most active features, with:
  - how strongly each fired
  - which next tokens that feature's direction votes for (a rough hint at meaning)
  - a Neuronpedia link, where you can see the text that fires it most

It also prints two sanity checks: how many features are active, and how much of
the stream the SAE's rebuilt version explains. For the layer 8 SAE the published
numbers are about 60 active and about 90% explained.

"Layer N" means the stream after layer N, counting 1 to 12 as in the other
scripts. Layers 0 to 11 are available. TransformerLens calls this
blocks.N.hook_resid_pre: the stream on its way INTO block N, counting from 0.
"""

import sys

import torch
from sae_lens import SAE
from sae_lens.load_model import boot_transformer_bridge

model_name = "openai-community/gpt2"  # the full name: plain "gpt2" would be mistaken for this folder
release = "gpt2-small-res-jb"
shown = 8


def main() -> None:
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    torch.set_grad_enabled(False)

    # This SAE was trained on a GPT-2 whose weights were "centred": every vector in
    # the residual stream has its own average subtracted. Same model, same
    # predictions, but the SAE only fits if we look at the stream the same way.
    model = boot_transformer_bridge(model_name, center_writing_weights=True)
    hook = f"blocks.{layer}.hook_resid_pre"
    sae = SAE.from_pretrained(release, hook)

    tokens = model.to_tokens(prompt)  # adds a start-of-text token at the front, as the SAE expects
    words = model.to_str_tokens(prompt)
    _, cache = model.run_with_cache(tokens)
    stream = cache[hook][0]  # (tokens, 768)

    features = sae.encode(stream)  # (tokens, ~25,000), mostly zeros
    rebuilt = sae.decode(features)

    print(f"prompt: {prompt!r}   layer {layer}   {features.shape[1]:,} features\n")
    print("sanity check, per token (start-of-text token left out):")
    for position in range(1, len(words)):
        missed = (stream[position] - rebuilt[position]).pow(2).sum()
        total = (stream[position] - stream[1:].mean(dim=0)).pow(2).sum()
        active = int((features[position] > 0).sum())
        print(f"   {words[position]!r:<12} {active:>4} features active, {1 - (missed / total).item():>5.0%} of the stream explained")

    page = getattr(sae.cfg.metadata, "neuronpedia_id", None) or f"gpt2-small/{layer}-res-jb"
    for position in range(max(1, len(words) - 2), len(words)):
        print(f"\ntop features at {words[position]!r}")
        top = features[position].topk(shown)
        for strength, feature in zip(top.values.tolist(), top.indices.tolist()):
            if strength <= 0:
                break
            votes = sae.W_dec[feature] @ model.W_U  # this feature's direction, read as next-token votes
            liked = "  ".join(repr(model.to_string([i])) for i in votes.topk(6).indices.tolist())
            print(f"   #{feature:<6} fired {strength:>6.2f}   votes for: {liked}")
            print(f"            https://www.neuronpedia.org/{page}/{feature}")


if __name__ == "__main__":
    main()
