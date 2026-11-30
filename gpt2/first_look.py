"""
First look at GPT-2: what does it predict, and when does it decide?

Run from the repo root:
    uv run gpt2/first_look.py
    uv run gpt2/first_look.py "The capital of France is"

The first run downloads the model (about 500 MB). Nothing is trained.

GPT-2 small has the same parts as the modular addition model, just more of them:
an embedding, then 12 layers that each have attention and an MLP, all adding into
one residual stream per token, then an unembed that turns the last token's stream
into a score for every possible next token.

Prints three things:
  1. How the prompt is cut into tokens.
  2. The model's top guesses for the next token.
  3. The same question asked early: if we stopped after layer N and read the
     answer off the residual stream right there, what would the model say?
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

default_prompt = "The Eiffel Tower is located in the city of"

# The full name matters: plain "gpt2" would be mistaken for this folder, which is also called gpt2
model_name = "openai-community/gpt2"


def show(token: str) -> str:
    """Make spaces and newlines visible. Most GPT-2 tokens start with a space."""
    return repr(token)


def main() -> None:
    prompt = sys.argv[1] if len(sys.argv) > 1 else default_prompt
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()

    ids = tokenizer(prompt, return_tensors="pt").input_ids  # (1, number of tokens)
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)

    print(f"prompt: {prompt!r}\n")
    print(f"1. TOKENS ({ids.shape[1]} of them, out of a vocabulary of {out.logits.shape[-1]:,})")
    print("   " + "  ".join(show(tokenizer.decode(i)) for i in ids[0]))

    # Scores for the next token come from the LAST position, same as our "=" slot
    probs = out.logits[0, -1].softmax(dim=-1)
    top = probs.topk(10)
    print("\n2. TOP GUESSES for the next token")
    for prob, i in zip(top.values, top.indices):
        print(f"   {prob.item():>6.1%}  {show(tokenizer.decode(i))}")
    answer = int(top.indices[0])

    # out.hidden_states has 13 entries: the residual stream at every position after
    # the embedding, then after each of the 12 layers. To read an answer off an
    # early one, apply the model's final LayerNorm and unembed to it, as if the
    # model ended there.
    print(f"\n3. STOPPING EARLY: after each layer, how likely is {show(tokenizer.decode(answer))}?")
    print("   after        its chance   its rank   top guess at this point")
    streams = out.hidden_states
    for layer, stream in enumerate(streams):
        if layer == len(streams) - 1:
            scores = out.logits[0, -1]  # the real output
        else:
            with torch.no_grad():
                scores = model.lm_head(model.transformer.ln_f(stream[0, -1]))
        early = scores.softmax(dim=-1)
        rank = int((early > early[answer]).sum()) + 1
        name = "embedding" if layer == 0 else f"layer {layer}"
        print(f"   {name:<10}  {early[answer].item():>9.2%}  {rank:>9,}   {show(tokenizer.decode(early.argmax()))}")


if __name__ == "__main__":
    main()
