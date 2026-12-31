// Views for the reasoning-research blocks: traces and their steps, detector scores,
// the rollback simulation, and accuracy against tokens.
import { useEffect, useMemo, useRef, useState } from "react";
import { type Block } from "./api";

const pct = (v: number | null | undefined, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
const num = (v: number | null | undefined, d = 3) => (v == null ? "–" : v.toFixed(d));

// ---------------- traces ----------------

const BUCKETS: Record<string, string> = {
  right: "Right: the trace got it right",
  low_solvability: "Can't solve: restarts from the problem rarely succeed",
  derailment: "Derailed: solvable, then one step made it hopeless",
  late_error: "Late slip: still solvable at the last step, but the answer came out wrong",
  gradual: "Gradual: the chance of success slid down over several steps",
  recovered_dip: "Recovered dip: dropped, then climbed back",
  unclear: "Unclear: the measurements don't fit a pattern",
};

export function TraceBrowser({ block, traces }: { block: Block; traces: any[] }) {
  const [filter, setFilter] = useState("all");
  const [open, setOpen] = useState<number | null>(null);
  const buckets = useMemo(() => [...new Set(traces.map((t) => t.bucket).filter(Boolean))], [traces]);
  const shown = traces.filter((t) =>
    filter === "all" ? true : filter === "right" ? t.correct : filter === "wrong" ? !t.correct : t.bucket === filter);
  const a = block.attrs;
  return (
    <section>
      <h4>Traces</h4>
      {a.buckets && (
        <table className="small">
          <thead><tr><th>Kind of trace</th><th>Count</th></tr></thead>
          <tbody>
            {Object.entries(a.buckets as Record<string, number>).map(([k, v]) => (
              <tr key={k}><td title={BUCKETS[k]}>{BUCKETS[k]?.split(":")[0] ?? k}</td><td>{v}</td></tr>
            ))}
          </tbody>
        </table>
      )}
      {a.compare && <SplitCompare compare={a.compare} chosen={a.split?.method} />}
      <div className="row">
        <label htmlFor="trace-filter">Show</label>
        <select id="trace-filter" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="all">All {traces.length}</option>
          <option value="right">Right ones</option>
          <option value="wrong">Wrong ones</option>
          {buckets.map((b) => <option key={b} value={b}>{BUCKETS[b]?.split(":")[0] ?? b}</option>)}
        </select>
      </div>
      <div className="trace-list scroll-y">
        {shown.slice(0, 300).map((t) => (
          <button key={t.index} className={`trace-item ${open === t.index ? "on" : ""}`} onClick={() => setOpen(open === t.index ? null : t.index)}>
            <span className={t.correct ? "ok" : "bad"}>{t.correct ? "✓ right" : "✗ wrong"}</span>
            <span className="note">{t.tokens.toLocaleString()} tokens{t.steps ? ` · ${t.steps} steps` : ""}
              {t.bucket ? ` · ${BUCKETS[t.bucket]?.split(":")[0] ?? t.bucket}` : ""}{t.rollbacks ? ` · ${t.rollbacks} rollbacks` : ""}
              {!t.finished ? " · ran out of room" : ""}</span>
            <span>{t.problem}</span>
          </button>
        ))}
      </div>
      {open != null && <TraceView blockId={block.id} index={open} />}
    </section>
  );
}

function SplitCompare({ compare, chosen }: { compare: Record<string, any>; chosen?: string }) {
  const names: Record<string, string> = { paragraphs: "Every paragraph", merged: "Paragraphs joined to a minimum", at_turns: "At words like \"wait\"" };
  return (
    <details>
      <summary>How the ways of cutting compare</summary>
      <table className="small">
        <thead><tr><th>Cut at</th><th>Steps per trace</th><th>Tokens per step</th></tr></thead>
        <tbody>
          {Object.entries(compare).map(([k, v]) => (
            <tr key={k}><td>{names[k] ?? k}{k === chosen ? " (used)" : ""}</td>
              <td>{num(v.steps_median ?? v.steps, 0)}</td><td>{num(v.tokens_median ?? v.tokens, 0)}</td></tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

function TraceView({ blockId, index }: { blockId: string; index: number }) {
  const [t, setT] = useState<any>(null);
  useEffect(() => {
    setT(null);
    fetch(`/api/blocks/${blockId}/trace/${index}`).then((r) => r.json()).then(setT);
  }, [blockId, index]);
  if (!t) return <p className="note">Loading the trace…</p>;
  return (
    <div className="trace">
      <p className="prompt">{t.problem}</p>
      <p className="note">
        Reference answer <b>{t.answer}</b> · gave <b>{t.given ?? "nothing"}</b> · {t.correct ? "right" : "wrong"}
        {t.p0 != null && <> · restarts from the problem succeed {pct(t.p0)} of the time ({t.p0_n} tries)</>}
      </p>
      {t.bucket && <p className="note">{BUCKETS[t.bucket] ?? t.bucket}</p>}
      <p className="note">Each step shows how often restarts from just after it reached the right answer, where that was measured.</p>
      {t.steps.map((s: any, i: number) => {
        const ev = t.events?.filter((e: any) => e.step === i) ?? [];
        return (
          <div key={i} className={`step ${s.first_bad ? "first-bad" : ""}`}>
            <div className="step-head">
              <b>Step {i + 1}</b><span className="note">{s.tokens} tokens</span>
              {s.p != null && (
                <span className="pbar" title={`${pct(s.p)} of ${s.n} restarts succeeded`}>
                  <i style={{ width: `${s.p * 100}%` }} /><span>{pct(s.p)} of {s.n}</span>
                </span>
              )}
              {s.first_bad && <span className="bad">went wrong here</span>}
              {ev.filter((e: any) => e.rolled_back).length > 0 && <span className="note">rolled back {ev.filter((e: any) => e.rolled_back).length}×</span>}
            </div>
            <div className="step-text">{s.text}</div>
          </div>
        );
      })}
      {t.final && <div className="step"><div className="step-head"><b>Final answer</b></div><div className="step-text">{t.final}</div></div>}
    </div>
  );
}

// ---------------- detectors ----------------

const ROLE: Record<string, string> = {
  detector: "Detector (activations)",
  confidence: "Confidence only",
  position: "Position only",
  random: "At random",
};

export function DetectorView({ results }: { results: Record<string, any> }) {
  const rows = Object.entries(results);
  return (
    <section>
      <h4>How well each spots risky steps, on held-out problems</h4>
      <table className="small">
        <thead><tr><th></th><th>AUROC</th><th>95% range</th><th>Within position</th><th>Top-1 step</th><th>Calibration error</th></tr></thead>
        <tbody>
          {rows.map(([k, r]) => (
            <tr key={k}>
              <td>{ROLE[k] ?? k}</td>
              <td>{num(r.auroc)}</td>
              <td>{r.auroc_ci ? `${num(r.auroc_ci[0], 2)}–${num(r.auroc_ci[1], 2)}` : "–"}</td>
              <td>{num(r.auroc_by_position)}</td>
              <td>{r.localization ? `${pct(r.localization.top1)} (chance ${pct(r.localization.chance_top1)})` : "–"}</td>
              <td>{num(r.calibration_error)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        {rows[0]?.[1] && `${rows[0][1].steps.toLocaleString()} held-out steps, ${rows[0][1].risky.toLocaleString()} of them risky. `}
        AUROC: the chance a random risky step scores higher than a random fine one (0.5 is guessing).
        "Within position" compares only steps at similar points in their traces, so "later steps are riskier" can't help.
        Top-1: on derailed traces, how often the highest-scoring step is the one that went wrong.
        The detector is only interesting if it beats both baselines, especially within position.
      </p>
    </section>
  );
}

// ---------------- charts ----------------

type Series = { name: string; points: { x: number; y: number; lo?: number; hi?: number; note?: string }[] };
const COLORS = ["var(--cat-1)", "var(--cat-2)", "var(--cat-3)", "var(--cat-4)", "var(--cat-5)"];
const W = 380, H = 220, PAD = { l: 42, r: 14, t: 10, b: 34 };

function ticks(lo: number, hi: number, n = 4): number[] {
  const span = hi - lo || 1;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) ?? raw;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function XYChart({ series, xLabel, yLabel, fx, fy, zero, columns }: {
  series: Series[]; xLabel: string; yLabel: string; fx: (v: number) => string; fy: (v: number) => string; zero?: boolean;
  columns: [string, string, string, string];
}) {
  const [hover, setHover] = useState<{ s: number; p: number } | null>(null);
  const [table, setTable] = useState(false);
  const svg = useRef<SVGSVGElement>(null);
  const all = series.flatMap((s) => s.points);
  const xs = all.map((p) => p.x);
  const ys = all.flatMap((p) => [p.y, p.lo ?? p.y, p.hi ?? p.y]).concat(zero ? [0] : []);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const pad = (Math.max(...ys) - Math.min(...ys)) * 0.08 || 0.01;
  const y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const x = (v: number) => PAD.l + ((v - x0) / (x1 - x0 || 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - PAD.t - PAD.b);
  const onMove = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W, py = ((e.clientY - r.top) / r.height) * H;
    let best: { s: number; p: number; d: number } | null = null;
    series.forEach((s, si) => s.points.forEach((p, pi) => {
      const d = Math.hypot(x(p.x) - px, y(p.y) - py);
      if (!best || d < best.d) best = { s: si, p: pi, d };
    }));
    setHover(best && (best as any).d < 40 ? { s: (best as any).s, p: (best as any).p } : null);
  };
  const hp = hover ? series[hover.s].points[hover.p] : null;
  if (!all.length) return <p className="note">Nothing to plot.</p>;
  return (
    <div className="chart">
      <div className="chart-head">
        <div className="legend">
          {series.map((s, i) => <span key={s.name}><i style={{ background: COLORS[i % COLORS.length] }} />{s.name}</span>)}
        </div>
        <button className="link" onClick={() => setTable(!table)}>{table ? "Show chart" : "Show numbers"}</button>
      </div>
      {table ? (
        <table className="small">
          <thead><tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>
            {series.flatMap((s) => s.points.map((p, i) => (
              <tr key={s.name + i}><td>{s.name}</td><td>{fx(p.x)}</td><td>{fy(p.y)}</td>
                <td>{p.lo != null ? `${fy(p.lo)} to ${fy(p.hi!)}` : ""}{p.note ? ` ${p.note}` : ""}</td></tr>
            )))}
          </tbody>
        </table>
      ) : (
        <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} against ${xLabel}`}
          onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
          {ticks(y0, y1).map((v) => (
            <g key={v}>
              <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} className={zero && Math.abs(v) < 1e-9 ? "axis" : "grid"} />
              <text x={PAD.l - 6} y={y(v) + 4} textAnchor="end" className="tick">{fy(v)}</text>
            </g>
          ))}
          {ticks(x0, x1, 4).map((v) => <text key={v} x={x(v)} y={H - 18} textAnchor="middle" className="tick">{fx(v)}</text>)}
          <text x={(PAD.l + W - PAD.r) / 2} y={H - 3} textAnchor="middle" className="tick">{xLabel}</text>
          <line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b} y2={H - PAD.b} className="axis" />
          {series.map((s, si) => {
            const c = COLORS[si % COLORS.length];
            const pts = [...s.points].sort((a, b) => a.x - b.x);
            return (
              <g key={s.name}>
                {pts.map((p, i) => p.lo != null && (
                  <line key={i} x1={x(p.x)} x2={x(p.x)} y1={y(p.lo)} y2={y(p.hi!)} stroke={c} strokeWidth={1} opacity={0.5} />
                ))}
                {pts.length > 1 && <path d={pts.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join("")}
                  fill="none" stroke={c} strokeWidth={2} strokeLinejoin="round" />}
                {pts.map((p, i) => <circle key={i} cx={x(p.x)} cy={y(p.y)} r={4} fill={c} stroke="var(--panel)" strokeWidth={2} />)}
              </g>
            );
          })}
          {hp && <circle cx={x(hp.x)} cy={y(hp.y)} r={7} fill="none" stroke="var(--ink)" strokeWidth={1.5} pointerEvents="none" />}
        </svg>
      )}
      {!table && hp && (
        <div className="readout">
          {series[hover!.s].name} · {xLabel.toLowerCase()} {fx(hp.x)} · {yLabel.toLowerCase()} {fy(hp.y)}
          {hp.lo != null && <> (95% range {fy(hp.lo)} to {fy(hp.hi!)})</>}{hp.note && <> · {hp.note}</>}
        </div>
      )}
    </div>
  );
}

export function SimulationView({ sim }: { sim: any }) {
  if (!sim?.traces) return <p className="note">No held-out traces had measurements to simulate with.</p>;
  const series: Series[] = Object.entries(sim.policies as Record<string, any[]>).map(([k, rows]) => ({
    name: ROLE[k] ?? k,
    points: rows.map((r) => ({ x: r.rate, y: r.gain, lo: r.gain_ci?.[0], hi: r.gain_ci?.[1],
      note: `${Math.round(r.extra_tokens).toLocaleString()} tokens thrown away per trace` })),
  }));
  return (
    <section>
      <h4>Estimated change in accuracy after one rollback</h4>
      <p className="note">
        {sim.traces} held-out traces, {pct(sim.baseline_accuracy, 1)} right without rollback. Each line rolls back the step
        where its trigger first fires, on the given share of traces, and uses restarts already measured to estimate the result.
        Lines are 95% ranges across problems.
      </p>
      <XYChart series={series} xLabel="Share of traces rolled back" yLabel="Change in accuracy" zero
        fx={(v) => pct(v)} fy={(v) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}`}
        columns={["Trigger", "Share rolled back", "Change (points)", "95% range"]} />
      <p className="note">
        Go if the detector line sits clearly above "at random" and "position only" at the same share. If they overlap,
        rollback isn't using anything the detector knows.
      </p>
    </section>
  );
}

export function ParetoView({ pareto }: { pareto: any }) {
  const series: Series[] = pareto.series.map((s: any) => ({
    name: s.name,
    points: s.points.map((p: any) => ({ x: p.tokens, y: p.accuracy, lo: p.ci[0], hi: p.ci[1],
      note: p.attempts > 1 ? `majority vote of ${p.attempts}` : "one attempt" })),
  }));
  return (
    <section>
      <h4>Accuracy against tokens generated</h4>
      <p className="note">
        On the {pareto.problems} problems every input shares. Each point is one attempt, or a majority vote over several;
        tokens count everything written, including steps that were rolled back. A method is worth it only if it sits above
        the voting curve at the same cost.
      </p>
      <XYChart series={series} xLabel="Tokens per problem" yLabel="Accuracy"
        fx={(v) => (v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}k` : `${Math.round(v)}`)} fy={(v) => pct(v)}
        columns={["Results", "Tokens per problem", "Accuracy", "95% range"]} />
    </section>
  );
}

export function researchFacts(b: Block): [string, string][] | null {
  const a = b.attrs;
  const out: [string, string][] = [];
  if (b.type === "dataset" && ["traces", "steps", "labeled"].includes(a.format)) {
    out.push(["Traces", `${a.rows.toLocaleString()} (${a.problems} problems × ${a.samples})`]);
    out.push(["Right", pct(a.accuracy, 1)]);
    out.push(["Solved at least once", `${a.solvable} of ${a.problems} problems`]);
    out.push(["Average length", `${Math.round(a.mean_tokens).toLocaleString()} tokens`]);
    if (a.mean_tokens_total) out.push(["Including erased steps", `${Math.round(a.mean_tokens_total).toLocaleString()} tokens`]);
    if (a.mean_rollbacks != null) out.push(["Rollbacks per attempt", num(a.mean_rollbacks, 1)]);
    if (a.finished != null) out.push(["Finished in time", pct(a.finished)]);
    if (a.steps_median) out.push(["Steps per trace", `${Math.round(a.steps_median)} (median)`]);
    if (a.labelled) out.push(["Labelled", a.labelled.toLocaleString()]);
    if (a.model_name) out.push(["Written by", a.model_name]);
    return out;
  }
  if (b.type === "activations") {
    out.push(["Steps", a.steps.toLocaleString()]);
    out.push(["Traces", a.traces.toLocaleString()]);
    out.push(["Layers", `${a.layers.join(", ")} of ${a.n_layers}`]);
    out.push(["Width", `${a.d_model}`]);
    out.push(["Labelled", a.labelled ? "yes" : "no"]);
    if (a.model_name) out.push(["Model", a.model_name]);
    return out;
  }
  if (b.type === "detector") {
    const t: Record<string, string> = { first_bad: "the step where a trace went wrong", value: "chance that carrying on fails", trace_fails: "whether the trace ends wrong" };
    out.push(["Spots", t[a.target] ?? a.target]);
    out.push(["Reads", `${a.features}, ${a.layer == null ? "all layers" : `layer ${a.layers?.[a.layer]}`}`]);
    out.push(["Type", a.model_kind === "linear" ? "linear probe" : "small network"]);
    out.push(["Trained on", `${a.train_steps?.toLocaleString()} steps; ${a.test_problems} problems held out`]);
    return out;
  }
  return null;
}
