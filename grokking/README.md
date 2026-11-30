# grokking: taking apart a model that learned modular addition

## Summary

I trained a tiny transformer to compute `(a + b) mod 113`, watched it memorize, then watched it suddenly generalize. Then I opened it up to see what it had learned.

The short version: it stores each number as a position on three circles, and adds by combining positions. I could show that by breaking it on purpose.

This replicates [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217). Nothing here is a new result. It was new to me, that's for sure.

## The model

One layer, 4 attention heads, residual stream of 128, MLP of 512. No LayerNorm. 226,688 weights.

It sees three tokens, `a b =`, and predicts the answer. There are only 12,769 possible questions. I trained on 30% of them and tested on the rest. AdamW, lr 1e-3, weight decay 1.0. 30,000 steps took about 20 minutes on an M2 Max CPU.

## What happened in training

![loss](loss.png)

- By step 1,500 it had memorized the training set. Test loss was about 35, far worse than guessing.
- Nothing visible happened for 7,000 steps.
- Between steps 9,000 and 12,500 test loss fell by eight orders of magnitude.

## What I found inside

**The embedding is three circles.** Three waves hold 97% of the embedding table: 19, 20 and 5 laps across 0..112. Plot the numbers along the right two directions and they sit on a ring.

![rings](dials.png)

**Each head works on one ring.** Head 0 follows the 20-lap cycle, head 3 the 19-lap one, heads 1 and 2 the 5-lap one.

**The MLP does the adding.** Before it, the `=` slot points at nothing. After it, the slot points at the right answer on all three rings.

**Each ring votes with a wave.** The three waves only line up on the right answer.

## Does the model depend on this?

Out of 12,769 questions:

| Change to the embedding | Result |
|---|---|
| Remove the 19-lap ring | 15% right |
| Remove the 20-lap ring | 29% right |
| Remove the 5-lap ring | 29% right |
| Remove an unused wave (31 laps) | no change |
| Remove all three rings | 0.9% right, same as guessing |
| Keep only the three rings | all but a handful right |
| Keep four rings | all right |

## The flat stretch wasn't flat

![timeline](timeline.png)

The rings start at 5% of the table, which is what chance gives. They grow slowly the whole time the loss looks stuck, reaching about 30% by step 8,500. Then they take over. Total weight size falls to about a quarter of its peak as the memorized answers drain away.

## How small can it get?

Without retraining, deleting whole parts: all 4 heads are needed, and about 150 of the 512 neurons. That leaves roughly half the weights. Less than I expected.

## What I didn't do

- Work out how the neurons do the multiplication.
- Try more than one seed. The cycle lengths are supposed to change with the seed.
- Retrain after pruning.

## A note on agent usage

Claude wrote every script in this folder. I ran them, read the results, argued about what they meant, and picked what to try next. Lesson learned: a rounded "100.0%" can hide wrong answers. Print the count.
