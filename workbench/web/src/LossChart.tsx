// Training and held-out loss over steps. Two series, one axis, with a hover readout
// and a table view for exact numbers.
import { useMemo, useRef, useState } from "react";

type Point = { step: number; loss?: number; eval_loss?: number | null };

// Drawn close to the inspector's width so text stays readable at its real size.
const W = 380;
const H = 210;
const PAD = { l: 34, r: 66, t: 10, b: 26 };

function ticks(lo: number, hi: number, n = 4): number[] {
  const span = hi - lo || 1;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) ?? raw;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

export default function LossChart({ points }: { points: Point[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const svg = useRef<SVGSVGElement>(null);

  const train = points.filter((p) => p.loss != null) as { step: number; loss: number }[];
  const held = points.filter((p) => p.eval_loss != null) as { step: number; eval_loss: number }[];

  const geo = useMemo(() => {
    const steps = points.map((p) => p.step);
    const vals = [...train.map((p) => p.loss), ...held.map((p) => p.eval_loss)];
    const x0 = Math.min(...steps, 0);
    const x1 = Math.max(...steps, 1);
    const y0 = Math.max(0, Math.min(...vals) * 0.95);
    const y1 = Math.max(...vals) * 1.02;
    const x = (s: number) => PAD.l + ((s - x0) / (x1 - x0 || 1)) * (W - PAD.l - PAD.r);
    const y = (v: number) => PAD.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - PAD.t - PAD.b);
    return { x0, x1, y0, y1, x, y };
  }, [points]);

  if (train.length + held.length === 0) return <p className="note">Waiting for the first steps.</p>;

  const line = (pts: { step: number; v: number }[]) => pts.map((p, i) => `${i ? "L" : "M"}${geo.x(p.step).toFixed(1)},${geo.y(p.v).toFixed(1)}`).join("");
  const trainPts = train.map((p) => ({ step: p.step, v: p.loss }));
  const heldPts = held.map((p) => ({ step: p.step, v: p.eval_loss }));
  const nearest = <T extends { step: number }>(arr: T[], s: number) =>
    arr.reduce<T | null>((best, p) => (best == null || Math.abs(p.step - s) < Math.abs(best.step - s) ? p : best), null);

  const onMove = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const s = geo.x0 + ((px - PAD.l) / (W - PAD.l - PAD.r)) * (geo.x1 - geo.x0);
    setHover(Math.max(geo.x0, Math.min(geo.x1, s)));
  };
  const ht = hover != null ? nearest(train, hover) : null;
  const hh = hover != null ? nearest(held, hover) : null;
  const hs = ht?.step ?? hh?.step;
  const lastT = trainPts.at(-1);
  const lastH = heldPts.at(-1);
  // Keep end labels apart when the lines end close together.
  let ly1 = lastT ? geo.y(lastT.v) : 0;
  let ly2 = lastH ? geo.y(lastH.v) : 0;
  if (lastT && lastH && Math.abs(ly1 - ly2) < 16) {
    const mid = (ly1 + ly2) / 2;
    const up = ly1 <= ly2 ? -8 : 8;
    ly1 = mid + up;
    ly2 = mid - up;
  }

  return (
    <div className="chart">
      <div className="chart-head">
        <div className="legend">
          <span><i style={{ background: "var(--series-1)" }} />Training loss</span>
          {held.length > 0 && <span><i style={{ background: "var(--series-2)" }} />Held-back loss</span>}
        </div>
        <button className="link" onClick={() => setTable(!table)}>{table ? "Show chart" : "Show numbers"}</button>
      </div>
      {table ? (
        <div className="scroll-y">
          <table>
            <thead><tr><th>Step</th><th>Training loss</th><th>Held-back loss</th></tr></thead>
            <tbody>
              {points.filter((p) => p.loss != null || p.eval_loss != null).slice(-200).reverse().map((p) => (
                <tr key={p.step}><td>{p.step}</td><td>{p.loss?.toFixed(4) ?? ""}</td><td>{p.eval_loss?.toFixed(4) ?? ""}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Loss over training steps"
          onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
          {ticks(geo.y0, geo.y1).map((v) => (
            <g key={v}>
              <line x1={PAD.l} x2={W - PAD.r} y1={geo.y(v)} y2={geo.y(v)} className="grid" />
              <text x={PAD.l - 6} y={geo.y(v) + 4} textAnchor="end" className="tick">{v}</text>
            </g>
          ))}
          {ticks(geo.x0, geo.x1, 4).map((s) => (
            <text key={s} x={geo.x(s)} y={H - 8} textAnchor="middle" className="tick">{s}</text>
          ))}
          <line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b} y2={H - PAD.b} className="axis" />
          <path d={line(trainPts)} fill="none" stroke="var(--series-1)" strokeWidth={2} strokeLinejoin="round" />
          {heldPts.length > 1 && <path d={line(heldPts)} fill="none" stroke="var(--series-2)" strokeWidth={2} strokeLinejoin="round" />}
          {heldPts.map((p) => (
            <circle key={p.step} cx={geo.x(p.step)} cy={geo.y(p.v)} r={4} fill="var(--series-2)" stroke="var(--panel)" strokeWidth={2} />
          ))}
          {lastT && <text x={W - PAD.r + 8} y={ly1 + 4} className="end">Training</text>}
          {lastH && <text x={W - PAD.r + 8} y={ly2 + 4} className="end">Held back</text>}
          {hs != null && (
            <g pointerEvents="none">
              <line x1={geo.x(hs)} x2={geo.x(hs)} y1={PAD.t} y2={H - PAD.b} className="cross" />
              {ht && <circle cx={geo.x(ht.step)} cy={geo.y(ht.loss)} r={4} fill="var(--series-1)" stroke="var(--panel)" strokeWidth={2} />}
            </g>
          )}
        </svg>
      )}
      {!table && hs != null && (
        <div className="readout">
          Step {hs}
          {ht && <> · training {ht.loss.toFixed(3)}</>}
          {hh && <> · held back {hh.eval_loss.toFixed(3)} (step {hh.step})</>}
        </div>
      )}
    </div>
  );
}
