"""
What does one attention head look at, and what does it write?

Run from the repo root:
    uv run gpt2/inspect_head.py              # layer 10, head 8
    uv run gpt2/inspect_head.py 11 0         # another head
    uv run gpt2/inspect_head.py 10 8 "The capital of Spain is"   # extra prompts to try it on

Layers are numbered 1 to 12 and heads 0 to 11, the same as in heads.png.

For each prompt it prints two things about that head, at the last token:

  LOOKS AT: how the head splits its attention across the tokens of the prompt.

  WRITES: the head's output is a vector added to the residual stream. Pushing
  that vector straight through the unembed shows which next tokens it is voting
  for. This skips the final LayerNorm, so treat it as a good approximation of the
  head's direct vote, not an exact one.
"""

import math
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "openai-community/gpt2"  # the full name: plain "gpt2" would be mistaken for this folder
default_prompts = ["The capital of France is", "The capital of Italy is"]


def main() -> None:
    layer_number = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    head = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    prompts = sys.argv[3:] or default_prompts

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    torch.set_grad_enabled(False)

    attention = model.transformer.h[layer_number - 1].attn
    width = model.config.n_embd  # 768
    head_size = width // model.config.n_head  # 64
    mine = slice(head * head_size, (head + 1) * head_size)
    unembed = model.lm_head.weight  # (50257, 768): one row per possible next token

    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        tokens = [tokenizer.decode(i) for i in ids[0]]

        # c_attn makes every head's query, key and value in one go: 3 x 768 values
        # per token. c_proj's input is every head's result, 64 values per head.
        grabbed = {}
        hooks = [
            attention.c_attn.register_forward_hook(lambda _m, _i, out: grabbed.update(qkv=out)),
            attention.c_proj.register_forward_pre_hook(lambda _m, inputs: grabbed.update(results=inputs[0])),
        ]
        model(ids)
        for hook in hooks:
            hook.remove()

        query, key, _value = grabbed["qkv"][0].split(width, dim=-1)  # each (tokens, 768)
        # The last token's query against every token's key, for this head only
        match = key[:, mine] @ query[-1, mine] / math.sqrt(head_size)
        looks_at = match.softmax(dim=0)

        # This head's share of what the attention layer adds to the last token's stream
        written = grabbed["results"][0, -1, mine] @ attention.c_proj.weight[mine]  # (768,)
        votes = unembed @ written  # (50257,)

        print(f"\n{prompt!r}   layer {layer_number}, head {head}")
        print("  LOOKS AT")
        for token, share in zip(tokens, looks_at.tolist()):
            print(f"    {share:>6.1%}  {token!r:<12} {'#' * round(share * 40)}")
        print("  WRITES: votes most for")
        print("    " + "  ".join(repr(tokenizer.decode(i)) for i in votes.topk(12).indices))
        print("  WRITES: votes most against")
        print("    " + "  ".join(repr(tokenizer.decode(i)) for i in (-votes).topk(12).indices))


if __name__ == "__main__":
    main()
