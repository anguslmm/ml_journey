"""
Follow one question through the model, stage by stage.

Run from the repo root, after train.py has finished:
    uv run grokking/trace.py            # opens a window with sliders for a and b
    uv run grokking/trace.py 5 110      # start on a particular question
    uv run grokking/trace.py 5 110 out.png   # no window, just save a picture

One row per ring (the three strongest cycles in the embedding table). Read each
row left to right:

  1. IN: the ring you already know. Every number is a grey dot; this question's
     `a` is red and `b` is blue. Nothing has been combined yet.

  3. OUT: a different ring, made from the unembed table instead of the embedding
     table. Here each grey dot is a possible ANSWER. The green dot is the right
     answer. The arrows show what is written in the "=" slot, seen from this
     ring's angle: grey = before the MLP, orange = after the MLP.

  4. SCORE: how many points this ring alone gives to each possible answer. The
     green line marks the right answer.

Bottom row:

  2. ATTENTION: for each of the 4 heads, how the "=" slot splits its attention
     between a, b and itself.

  5. TOTAL: the model's real scores for all 113 answers (all rings and
     everything else added up), and which one it picks.
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.widgets import Slider

from train import Transformer, make_data, p

here = Path(__file__).parent
n_rings = 3
red, blue, green, orange, grey = "#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#bbbbbb"


def ring_planes(table: torch.Tensor) -> list[tuple[float, int, torch.Tensor]]:
    """
    table is (113, 128): one row per number. For each cycle, find the pair of
    directions in the 128-dim space where that wave lives, and how strong it is.
    """
    table = table - table.mean(dim=0)
    numbers = torch.arange(p)
    found = []
    for laps in range(1, p // 2 + 1):
        angle = 2 * math.pi * laps * numbers / p
        cos_dir, sin_dir = torch.cos(angle) @ table, torch.sin(angle) @ table
        strength = (cos_dir.norm() ** 2 + sin_dir.norm() ** 2).item()
        axes, _ = torch.linalg.qr(torch.stack([cos_dir, sin_dir], dim=1))
        found.append((strength, laps, axes))  # axes is (128, 2)
    return found


def one_wave(scores: torch.Tensor, laps: int) -> torch.Tensor:
    """Keep only the part of the 113 scores that is a wave with this many laps."""
    waves = torch.fft.rfft(scores)
    kept = torch.zeros_like(waves)
    kept[laps] = waves[laps]
    return torch.fft.irfft(kept, n=p)


def main() -> None:
    run = torch.load(here / "run.pt")
    model = Transformer()
    model.load_state_dict(run["model"])
    weights = run["model"]

    embed_table = weights["embed"][:p]  # (113, 128): row n is how number n goes IN
    answer_table = weights["unembed"].T  # (113, 128): row n is how answer n is read OUT
    answer_table = answer_table - answer_table.mean(dim=0)

    in_planes = sorted(ring_planes(embed_table), key=lambda r: -r[0])[:n_rings]
    laps_shown = [laps for _, laps, _ in in_planes]
    out_planes = {laps: axes for _, laps, axes in ring_planes(answer_table)}

    in_rings = [(embed_table - embed_table.mean(dim=0)) @ axes for _, _, axes in in_planes]
    out_rings = [answer_table @ out_planes[laps] for laps in laps_shown]

    # Run every question once, to learn how long the orange arrows typically are.
    # Arrows get scaled so a typical one reaches the ring.
    all_tokens, _ = make_data()
    with torch.no_grad():
        _, everything = model(all_tokens)
    arrow_scale = []
    for laps, ring in zip(laps_shown, out_rings):
        typical = (everything["resid_end"][:, -1] @ out_planes[laps]).norm(dim=1).median()
        arrow_scale.append((ring.norm(dim=1).mean() / typical).item())

    fig = plt.figure(figsize=(15, 13))
    grid = fig.add_gridspec(n_rings + 1, 3, width_ratios=[1, 1, 1.6], bottom=0.11, top=0.94, hspace=0.38)
    ring_axes = [[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(n_rings)]
    attention_ax = fig.add_subplot(grid[n_rings, 0])
    total_ax = fig.add_subplot(grid[n_rings, 1:])

    def draw(a: int, b: int) -> None:
        answer = (a + b) % p
        with torch.no_grad():
            logits, cache = model(torch.tensor([[a, b, p]]))
        scores = logits[0]
        before_mlp = cache["resid_mid"][0, -1]  # what's in the "=" slot after attention
        after_mlp = cache["resid_end"][0, -1]  # ... and after the MLP

        for row, laps in enumerate(laps_shown):
            ax_in, ax_out, ax_score = ring_axes[row]
            for ax in (ax_in, ax_out, ax_score):
                ax.clear()

            ring = in_rings[row]
            ax_in.scatter(ring[:, 0], ring[:, 1], c=grey, s=10)
            for n, color, name in [(a, red, "a"), (b, blue, "b")]:
                ax_in.scatter(*ring[n], c=color, s=90, zorder=3)
                ax_in.annotate(f" {name}={n}", ring[n].tolist(), color=color, fontsize=11, fontweight="bold")
            ax_in.set_title(f"1. IN: {laps}-lap ring of numbers")

            ring = out_rings[row]
            ax_out.scatter(ring[:, 0], ring[:, 1], c=grey, s=10)
            ax_out.scatter(*ring[answer], c=green, s=110, zorder=3)
            ax_out.annotate(f" {answer}", ring[answer].tolist(), color=green, fontsize=11, fontweight="bold")
            for state, color in [(before_mlp, "#666666"), (after_mlp, orange)]:
                tip = (state @ out_planes[laps]) * arrow_scale[row]
                ax_out.annotate("", tip.tolist(), (0, 0), arrowprops={"arrowstyle": "->", "color": color, "lw": 2.5})
            ax_out.set_title(f'3. OUT: {laps}-lap ring of answers, "=" slot as arrow')

            for ax in (ax_in, ax_out):
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_xticks([])
                ax.set_yticks([])

            ax_score.plot(one_wave(scores, laps), color=orange)
            ax_score.axvline(answer, color=green, lw=1.5)
            ax_score.set_title(f"4. SCORE each answer gets from the {laps}-lap ring alone")
            ax_score.set_xlim(0, p - 1)

        attention_ax.clear()
        pattern = cache["pattern"][0, :, -1, :]  # (4 heads, 3): where "=" looks
        bottom = torch.zeros(pattern.shape[0])
        for slot, (name, color) in enumerate([("a", red), ("b", blue), ("=", grey)]):
            attention_ax.bar(range(pattern.shape[0]), pattern[:, slot], bottom=bottom, color=color, label=name)
            bottom += pattern[:, slot]
        attention_ax.set_xticks(range(pattern.shape[0]), [f"head {h}" for h in range(pattern.shape[0])])
        attention_ax.set_title('2. ATTENTION: where "=" looks')
        attention_ax.legend(loc="lower right", fontsize=8)

        total_ax.clear()
        pick = int(scores.argmax())
        total_ax.bar(range(p), scores, color=[green if n == answer else grey for n in range(p)], width=1.0)
        total_ax.set_xlim(-1, p)
        total_ax.set_title(f"5. TOTAL score for every answer.  Model picks {pick}, right answer is {answer}")
        total_ax.set_xlabel("possible answer")

        fig.suptitle(f"{a}  {b}  =   →   ({a} + {b}) mod {p} = {answer}", fontsize=15, fontweight="bold")
        fig.canvas.draw_idle()

    a0 = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    b0 = int(sys.argv[2]) if len(sys.argv) > 2 else 110
    slider_a = Slider(fig.add_axes((0.12, 0.05, 0.76, 0.02)), "a", 0, p - 1, valinit=a0, valstep=1, color=red)
    slider_b = Slider(fig.add_axes((0.12, 0.02, 0.76, 0.02)), "b", 0, p - 1, valinit=b0, valstep=1, color=blue)
    for slider in (slider_a, slider_b):
        slider.on_changed(lambda _: draw(int(slider_a.val), int(slider_b.val)))
    draw(a0, b0)

    if len(sys.argv) > 3:
        fig.savefig(sys.argv[3], dpi=110)
        print(f"saved {sys.argv[3]}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
