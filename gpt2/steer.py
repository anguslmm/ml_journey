"""
Steering: push GPT-2's residual stream in a chosen direction and watch its writing change.

Run from the repo root:
    uv run gpt2/steer.py
    uv run gpt2/steer.py "I think that you"
    uv run gpt2/steer.py "I think that you" 6 0 0.5 1 2      # prompt, layer, strengths

Everything so far has been about explaining what the model does. This is the
other use of the same knowledge: changing what it does, with no retraining.

  1. Run the model on the `positive` sentences below and on the `negative` ones.
  2. At one layer, average the residual stream for each group and subtract. The
     result is one direction in the 768-dim space: "what differs between these".
  3. Generate text as normal, but at that layer add the direction to the stream
     at every position, scaled by a strength.

Strength is measured against the stream's own typical length at that layer:
0 = untouched, 1 = the push is as long as the stream itself. Negative strengths
push the opposite way. Too high and the text falls apart, which is worth seeing.

Edit the two lists to steer along something else.
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "openai-community/gpt2"  # the full name: plain "gpt2" would be mistaken for this folder

positive = ["I love you so much", "This is wonderful news", "What a beautiful day", "I am so happy today"]
negative = ["I hate you so much", "This is terrible news", "What an awful day", "I am so angry today"]

samples_per_strength = 2
new_tokens = 30


def main() -> None:
    prompt = sys.argv[1] if len(sys.argv) > 1 else "I think that you"
    layer_number = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    strengths = [float(s) for s in sys.argv[3:]] or [0, 0.5, 1, 2, -1]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    torch.set_grad_enabled(False)
    layer = model.transformer.h[layer_number - 1]

    def streams(text: str) -> torch.Tensor:
        """The residual stream after the chosen layer, one row per token."""
        ids = tokenizer(text, return_tensors="pt").input_ids
        after_layer = model(ids, output_hidden_states=True).hidden_states[layer_number][0]
        # GPT-2's very first position carries an unusually huge vector that would
        # swamp any average, so it is left out.
        return after_layer[1:]

    direction = torch.stack([streams(t).mean(dim=0) for t in positive]).mean(dim=0)
    direction -= torch.stack([streams(t).mean(dim=0) for t in negative]).mean(dim=0)
    typical = streams(prompt + " " + positive[0]).norm(dim=1).mean().item()
    print(f"layer {layer_number}: the raw difference is {direction.norm().item() / typical:.2f}x the stream's typical length")
    direction = direction / direction.norm() * typical  # now strength 1 = one stream-length

    inputs = tokenizer(prompt, return_tensors="pt")
    for strength in strengths:

        def push(_module, _inputs, out, strength=strength):
            if isinstance(out, tuple):
                return (out[0] + strength * direction, *out[1:])
            return out + strength * direction

        hook = layer.register_forward_hook(push)
        print(f"\nstrength {strength:+g}")
        for sample in range(samples_per_strength):
            torch.manual_seed(sample)  # same dice for every strength, so only the push differs
            ids = model.generate(
                **inputs, max_new_tokens=new_tokens, do_sample=True, top_k=50, pad_token_id=tokenizer.eos_token_id
            )
            print("   " + tokenizer.decode(ids[0]).replace("\n", " "))
        hook.remove()


if __name__ == "__main__":
    main()
