"""
Spin the number embeddings around in 3D.

Run from the repo root, after train.py has finished:
    uv run grokking/explore.py

Writes grokking/explore.html and opens it in your browser. Each dot is one number
0..112. You pick which three directions through the 128-dim embedding space become
the x, y and z axes. Drag to rotate, scroll to zoom, hover a dot to see its number.

Two kinds of direction are on offer:
  - "N laps (a)" and "N laps (b)": the pair of directions where the N-lap ring
    lives, for the strongest few rings. Pick (a) and (b) of the same ring to see
    the circle; mix rings to see how they wind around each other.
  - "column 0" .. "column 127": the raw columns of the embedding table.
"""

import json
import math
import webbrowser
from pathlib import Path

import torch

from train import d_model, p

here = Path(__file__).parent
n_rings = 4

page = """<!doctype html>
<meta charset="utf-8">
<title>Embedding explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { margin: 0; font: 14px system-ui, sans-serif; background: #111; color: #ddd; }
  #bar { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; padding: 10px 14px; }
  select, input[type=number] { background: #222; color: #ddd; border: 1px solid #444; padding: 3px; }
  input[type=number] { width: 4.5em; }
  #plot { width: 100vw; height: calc(100vh - 52px); }
</style>
<div id="bar">
  <label>x <select id="x"></select></label>
  <label>y <select id="y"></select></label>
  <label>z <select id="z"></select></label>
  <label><input type="checkbox" id="line"> join 0 → 1 → 2 → …</label>
  <label>highlight number <input type="number" id="pick" min="0" max="112" placeholder="none"></label>
</div>
<div id="plot"></div>
<script>
const names = NAMES, coords = COORDS, start = START;  // coords[axis][number]
const numbers = coords[0].map((_, n) => n);
const el = id => document.getElementById(id);

for (const [i, id] of ["x", "y", "z"].entries()) {
  for (const [j, name] of names.entries()) el(id).add(new Option(name, j));
  el(id).value = start[i];
}

function draw() {
  const [x, y, z] = ["x", "y", "z"].map(id => coords[el(id).value]);
  const traces = [{
    type: "scatter3d", x, y, z, text: numbers,
    mode: el("line").checked ? "lines+markers" : "markers",
    marker: { size: 4, color: numbers, colorscale: "Viridis", colorbar: { title: "number", thickness: 12 } },
    line: { color: "rgba(160,160,160,0.45)", width: 2 },
    hovertemplate: "number %{text}<extra></extra>",
  }];
  const n = parseInt(el("pick").value);
  if (n >= 0 && n < numbers.length) traces.push({
    type: "scatter3d", mode: "markers+text", x: [x[n]], y: [y[n]], z: [z[n]],
    text: [String(n)], textposition: "top center", textfont: { color: "#fff", size: 16 },
    marker: { size: 9, color: "#ff4d4d" }, hoverinfo: "skip",
  });
  const axis = id => ({ title: names[el(id).value], color: "#aaa", gridcolor: "#333", backgroundcolor: "#111" });
  Plotly.react("plot", traces, {
    paper_bgcolor: "#111", font: { color: "#ddd" }, showlegend: false, uirevision: "keep",
    margin: { l: 0, r: 0, t: 0, b: 0 },
    scene: { xaxis: axis("x"), yaxis: axis("y"), zaxis: axis("z"), aspectmode: "data" },
  }, { responsive: true });
}
for (const id of ["x", "y", "z", "line", "pick"]) el(id).addEventListener("input", draw);
draw();
</script>
"""


def main() -> None:
    run = torch.load(here / "run.pt")
    table = run["model"]["embed"][:p]  # (113, 128): one row per number, "=" dropped
    table = table - table.mean(dim=0)

    # Find the strongest rings, the same way dials.py does
    numbers = torch.arange(p)
    rings = []
    for laps in range(1, p // 2 + 1):
        angle = 2 * math.pi * laps * numbers / p
        cos_dir, sin_dir = torch.cos(angle) @ table, torch.sin(angle) @ table
        strength = (cos_dir.norm() ** 2 + sin_dir.norm() ** 2).item()
        axes, _ = torch.linalg.qr(torch.stack([cos_dir, sin_dir], dim=1))
        rings.append((strength, laps, axes))
    rings.sort(key=lambda r: -r[0])

    names: list[str] = []
    coords: list[list[float]] = []
    for _, laps, axes in rings[:n_rings]:
        xy = table @ axes  # (113, 2): every number's position in this ring's plane
        names += [f"{laps} laps (a)", f"{laps} laps (b)"]
        coords += [xy[:, 0].tolist(), xy[:, 1].tolist()]
    for col in range(d_model):
        names.append(f"column {col}")
        coords.append(table[:, col].tolist())

    start = [0, 1, 4]  # strongest ring's two directions, plus one from the third ring
    html = page.replace("NAMES", json.dumps(names)).replace("COORDS", json.dumps(coords))
    html = html.replace("START", json.dumps(start))
    out = here / "explore.html"
    out.write_text(html)
    print(f"saved {out}")
    webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
