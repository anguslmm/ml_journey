# gpt2: tracing one sentence through a real model

## Summary

After the modular addition model, I tried the same kind of work on GPT-2 small. It has 12 layers, 144 attention heads and 124 million weights, so understanding all of it is off the table. I picked one sentence and traced it.

The sentence: `The capital of France is`.

I got a partial answer. Two ingredients reach the last token separately, the country and the question. I found the parts that carry the country. I did not find how the two get combined.

## The method

Activation patching. Take two prompts that differ in one word. Run the second, but at one spot overwrite the residual stream with what the first run had there. See how far the answer flips.

Layers are numbered 1 to 12 here. Papers usually count from 0.

## The country

Prompts: `The capital of France is` against `The capital of Italy is`.

- The country stays at its own token through layer 8.
- It crosses to the last token over layers 9 to 11, mostly at layer 10.
- Two heads do most of it: layer 10 head 8 (0.47 of the full flip) and layer 11 head 0 (0.33).

Those heads look at the country and write a cloud of related words: French, France, Hollande, Marseille, Paris. For Italy, Rome isn't even in the top twelve. Asking about the language or the president gives the same list. The heads carry "France" and have no idea what the question is.

## The question

Prompts: `The capital of France is` against `The language of France is`.

- The France token is never involved.
- The question reaches the last token gradually, over layers 6 to 9.
- No head matters much. The strongest is worth about 0.09, and a dozen others chip in.

So the last token knows it wants a capital before it knows which country.

## A hypothesis that didn't hold up

I tried `Frank hit Matt. This left a bruise on` and thought layers 10 and 11 were working out who hit whom. Then I checked what the model predicts for `Matt was hit by Frank. This left a bruise on`. It offered Frank, the wrong person, and not Matt. It was just repeating the most recent name.

Lesson learned: check what the model does before explaining how it does it.

## What I didn't do

- Find how "a capital" and "France" combine into Paris. It may just be votes adding up.
- Test the MLPs at all.
- Run more than one or two prompts per experiment. Everything here is an anecdote until that's done.

## A note on agent usage

Claude wrote the scripts. I chose the prompts, ran them and read the results.
