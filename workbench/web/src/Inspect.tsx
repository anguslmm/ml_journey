// Looking inside a model: what it predicts after each layer, its attention, activation patching
// and the features a sparse autoencoder found.
import { useEffect, useState } from "react";
import { api, type Block } from "./api";

type Status = { state: string; error?: string; info?: { layers: number; model: string }; saes: Block[] };
const show = (t: string) => t.replace(/\n/g, "↵").replace(/^ /, "␣") || "∅";

// Sequential: one hue, see-through near zero so it works on light and dark panels.
const seq = (p: number) => ({ background: `rgba(37, 125, 224, ${Math.min(1, Math.max(0, p)).toFixed(3)})`, color: p > 0.55 ? "#fff" : undefined });
// Diverging: blue for "brings the clean answer back", red for "pushes away from it", nothing in between.
const div = (v: number) => {
  const a = Math.min(1, Math.abs(v));
  return { background: v >= 0 ? `rgba(27, 100, 190, ${a.toFixed(3)})` : `rgba(236, 70, 71, ${a.toFixed(3)})`, color: a > 0.55 ? "#fff" : undefined };
};

export default function InspectView({ block, onClose }: { block: Block; onClose: () => void }) {
  const [st, setSt] = useState<Status | null>(null);
  const [tab, setTab] = useState<"lens" | "attention" | "patch" | "features">("lens");
  useEffect(() => {
    let alive = true;
    api.inspectOpen(block.id).catch(() => {});
    const poll = () => api.inspectStatus(block.id).then((s) => {
      if (!alive) return;
      setSt(s);
      if (s.state === "starting" || s.state === "stopped") setTimeout(poll, 1000);
    });
    poll();
    return () => { alive = false; };
  }, [block.id]);
  const close = () => { api.inspectClose(block.id); onClose(); };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const ready = st?.state === "running";
  return (
    <div className="overlay" role="dialog" aria-label={`Look inside ${block.name}`}>
      <div className="overlay-head">
        <div>
          <span className="kind">Look inside</span>
          <h2>{block.name}</h2>
        </div>
        <span className="note">{!st || st.state === "starting" || st.state === "stopped" ? "Loading the model…" : st.state === "failed" ? "" : `${st.info?.layers ?? "?"} layers`}</span>
        <button onClick={close}>Close</button>
      </div>
      {st?.state === "failed" && <div className="issue error">{st.error}</div>}
      <div className="tabs" role="tablist">
        {([["lens", "Predictions by layer"], ["attention", "Attention"], ["patch", "What matters (patching)"], ["features", `Features (${st?.saes.length ?? 0})`]] as const).map(([k, label]) => (
          <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{label}</button>
        ))}
      </div>
      <div className="overlay-body">
        {tab === "lens" && <Lens id={block.id} ready={ready} />}
        {tab === "attention" && <Attention id={block.id} ready={ready} layers={st?.info?.layers ?? 1} />}
        {tab === "patch" && <Patch id={block.id} ready={ready} />}
        {tab === "features" && <Features id={block.id} ready={ready} saes={st?.saes ?? []} />}
      </div>
    </div>
  );
}

function useRun<T>(id: string, what: string) {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = (body: Record<string, any>) => {
    setBusy(true); setErr(null);
    api.inspect(id, what, body).then(setData).catch((e) => setErr(e.message)).finally(() => setBusy(false));
  };
  return { data, err, busy, run };
}

function Prompt({ value, onChange, onRun, busy, ready, label = "Text" }: { value: string; onChange: (s: string) => void; onRun: () => void; busy: boolean; ready: boolean; label?: string }) {
  return (
    <div className="row compose">
      <div className="field grow">
        <label>{label}</label>
        <input value={value} onChange={(e) => onChange(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ready && onRun()} />
      </div>
      <button className="primary" disabled={!ready || busy || !value.trim()} onClick={onRun}>{busy ? "Working…" : "Look"}</button>
    </div>
  );
}

// ---------------- logit lens ----------------

function Lens({ id, ready }: { id: string; ready: boolean }) {
  const [text, setText] = useState("The capital of France is");
  const { data, err, busy, run } = useRun<{ tokens: string[]; layers: { token: string; p: number }[][][] }>(id, "lens");
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [table, setTable] = useState(false);
  const cell = hover && data ? data.layers[hover[0]][hover[1]] : null;
  return (
    <div className="grid1">
      <p className="note">Each layer passes its work to the next. Here, every layer's output goes straight to the final prediction step, showing what the model would guess for the next word if it stopped there. Read down a column to watch the guess form. Darker means more confident.</p>
      <Prompt value={text} onChange={setText} onRun={() => run({ text })} busy={busy} ready={ready} />
      {err && <div className="issue error">{err}</div>}
      {data && (
        <>
          <div className="readout">{cell && hover ? `Layer ${hover[0]}, after "${show(data.tokens[hover[1]])}": ${cell.map((c) => `"${show(c.token)}" ${(c.p * 100).toFixed(0)}%`).join(", ")}` : "Hover a cell for the top guesses."}</div>
          <div className="heat-wrap">
            <table className="heat" onMouseLeave={() => setHover(null)}>
              <thead><tr><th>Layer</th>{data.tokens.map((t, i) => <th key={i} title="The text so far ends with this token">{show(t)}</th>)}</tr></thead>
              <tbody>
                {data.layers.map((row, l) => (
                  <tr key={l}>
                    <th>{l}</th>
                    {row.map((c, i) => (
                      <td key={i} style={seq(c[0].p)} onMouseEnter={() => setHover([l, i])}>{show(c[0].token)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button className="link" onClick={() => setTable(!table)}>{table ? "Hide numbers" : "Show numbers"}</button>
          {table && (
            <table className="small"><thead><tr><th>Layer</th>{data.tokens.map((t, i) => <th key={i}>{show(t)}</th>)}</tr></thead>
              <tbody>{data.layers.map((row, l) => <tr key={l}><th>{l}</th>{row.map((c, i) => <td key={i}>{show(c[0].token)} {(c[0].p * 100).toFixed(1)}%</td>)}</tr>)}</tbody>
            </table>
          )}
        </>
      )}
    </div>
  );
}

// ---------------- attention ----------------

function Attention({ id, ready, layers }: { id: string; ready: boolean; layers: number }) {
  const [text, setText] = useState("The cat sat on the mat because the cat was tired");
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const { data, err, busy, run } = useRun<{ tokens: string[]; layer: number; heads: number[][][]; summary: { prev: number; first: number; self: number }[][] }>(id, "attention");
  const [hover, setHover] = useState<[number, number] | null>(null);
  const go = (l = layer) => run({ text, layer: l });
  const habit = (s: { prev: number; first: number; self: number }) =>
    s.prev > 0.5 ? "previous token" : s.self > 0.5 ? "itself" : s.first > 0.6 ? "the start" : "spread out";
  const m = data?.heads[head];
  return (
    <div className="grid1">
      <p className="note">Attention is how a token gathers information from earlier tokens. Each head learns its own habit: some look at the word just before, some park on the first token when they have nothing to do, and some find earlier copies of the current word. Rows are the token doing the looking.</p>
      <Prompt value={text} onChange={setText} onRun={() => go()} busy={busy} ready={ready} />
      <div className="row">
        <label htmlFor="att-layer">Layer</label>
        <select id="att-layer" value={layer} onChange={(e) => { const l = +e.target.value; setLayer(l); if (data) go(l); }}>
          {Array.from({ length: layers }, (_, i) => <option key={i} value={i}>{i}</option>)}
        </select>
      </div>
      {err && <div className="issue error">{err}</div>}
      {data && m && (
        <>
          <div className="heads">
            {data.summary[data.layer].map((s, h) => (
              <button key={h} aria-pressed={h === head} onClick={() => setHead(h)}>
                Head {h}<small>{habit(s)}</small>
              </button>
            ))}
          </div>
          <div className="readout">{hover ? `"${show(data.tokens[hover[0]])}" looks at "${show(data.tokens[hover[1]])}": ${(m[hover[0]][hover[1]] * 100).toFixed(0)}%` : "Hover a cell to read it."}</div>
          <div className="heat-wrap">
            <table className="heat square" onMouseLeave={() => setHover(null)}>
              <thead><tr><th />{data.tokens.map((t, i) => <th key={i} className="vert"><span>{show(t)}</span></th>)}</tr></thead>
              <tbody>
                {m.map((row, i) => (
                  <tr key={i}><th>{show(data.tokens[i])}</th>
                    {row.map((v, j) => <td key={j} style={seq(v)} onMouseEnter={() => setHover([i, j])} aria-label={`${(v * 100).toFixed(0)}%`} />)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

// ---------------- activation patching ----------------

function Patch({ id, ready }: { id: string; ready: boolean }) {
  const [clean, setClean] = useState("The Eiffel Tower is in the city of");
  const [corrupt, setCorrupt] = useState("The Colosseum is in the city of");
  const [answer, setAnswer] = useState("");
  const [wrong, setWrong] = useState("");
  const { data, err, busy, run } = useRun<{ tokens: string[]; corrupt_tokens: string[]; answer: string; wrong: string; grid: number[][]; clean_diff: number; corrupt_diff: number }>(id, "patch");
  const [hover, setHover] = useState<[number, number] | null>(null);
  return (
    <div className="grid1">
      <p className="note">Run two prompts that differ in a word or two. Then rerun the second, copying in one piece of the first run's activity at a time, at one layer and one position. Where the copy brings back the first prompt's answer, that piece carries the information. Blue brings the answer back; red pushes it further away.</p>
      <div className="grid2">
        <div className="field"><label>Clean prompt</label><input value={clean} onChange={(e) => setClean(e.target.value)} /></div>
        <div className="field"><label>Changed prompt (same length)</label><input value={corrupt} onChange={(e) => setCorrupt(e.target.value)} /></div>
        <div className="field"><label>Its answer (optional)</label><input value={answer} placeholder="The model's own guess" onChange={(e) => setAnswer(e.target.value)} /></div>
        <div className="field"><label>Changed answer (optional)</label><input value={wrong} placeholder="The model's own guess" onChange={(e) => setWrong(e.target.value)} /></div>
      </div>
      <button className="primary" disabled={!ready || busy} onClick={() => run({ clean, corrupt, answer, wrong })}>{busy ? "Patching…" : "Patch"}</button>
      {err && <div className="issue error">{err}</div>}
      {data && (
        <>
          <p className="note">Comparing "{show(data.answer)}" (clean) with "{show(data.wrong)}" (changed). 100% means the clean answer is fully restored.</p>
          <div className="readout">{hover ? `Layer ${hover[0]}, "${show(data.tokens[hover[1]])}" (changed: "${show(data.corrupt_tokens[hover[1]])}"): ${(data.grid[hover[0]][hover[1]] * 100).toFixed(0)}% restored` : "Hover a cell to read it."}</div>
          <div className="heat-wrap">
            <table className="heat" onMouseLeave={() => setHover(null)}>
              <thead><tr><th>Layer</th>{data.tokens.map((t, i) => <th key={i} className={t !== data.corrupt_tokens[i] ? "changed" : ""}>{show(t)}</th>)}</tr></thead>
              <tbody>
                {data.grid.map((row, l) => (
                  <tr key={l}><th>{l}</th>{row.map((v, i) => <td key={i} style={div(v)} onMouseEnter={() => setHover([l, i])}>{Math.round(v * 100)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="legend-row"><span className="swatch" style={div(-1)} /> pushes away <span className="swatch" style={div(0)} /> no effect <span className="swatch" style={div(1)} /> restores · underlined tokens differ</div>
        </>
      )}
    </div>
  );
}

// ---------------- SAE features ----------------

type Feature = { id: number; freq: number; max: number; examples: { before: string; token: string; after: string; act: number }[] };

function Features({ id, ready, saes }: { id: string; ready: boolean; saes: Block[] }) {
  const [sae, setSae] = useState<string>(saes[0]?.id ?? "");
  const [text, setText] = useState("Once upon a time, a little dog ran to the park.");
  const { data, err, busy, run } = useRun<{ tokens: string[]; features: { feature: number; act: number }[][] }>(id, "sae");
  const [pos, setPos] = useState<number | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  useEffect(() => { if (!sae && saes[0]) setSae(saes[0].id); }, [saes]);
  if (!saes.length) return <p className="note">No features found for this model yet. Add a Find features step with this model and some text, run it, then come back here.</p>;
  const max = data ? Math.max(1e-6, ...data.features.flat().map((f) => f.act)) : 1;
  return (
    <div className="grid1">
      <p className="note">A sparse autoencoder splits a layer's activity into features, each active on only some tokens. Type text to see which features fire on each token, then open a feature to see what else makes it fire.</p>
      <div className="row">
        <label htmlFor="sae">Features</label>
        <select id="sae" value={sae} onChange={(e) => setSae(e.target.value)}>{saes.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}</select>
      </div>
      <Prompt value={text} onChange={setText} onRun={() => run({ sae_id: sae, text })} busy={busy} ready={ready} />
      {err && <div className="issue error">{err}</div>}
      {data && (
        <div className="tokens">
          {data.tokens.map((t, i) => {
            const top = data.features[i][0]?.act ?? 0;
            return <button key={i} className="tok" aria-pressed={pos === i} style={seq(top / max)} onClick={() => setPos(i)}>{show(t)}</button>;
          })}
        </div>
      )}
      {data && pos != null && (
        <div className="grid1">
          <b>Features on "{show(data.tokens[pos])}"</b>
          {data.features[pos].length === 0 && <p className="note">None fired here.</p>}
          {data.features[pos].map((f) => (
            <button key={f.feature} className="link" onClick={() => setOpen(f.feature)}>Feature {f.feature} · strength {f.act.toFixed(2)}</button>
          ))}
        </div>
      )}
      {open != null && <FeatureDetail saeId={sae} feature={open} />}
    </div>
  );
}

export function FeatureDetail({ saeId, feature }: { saeId: string; feature: number }) {
  const [f, setF] = useState<Feature | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setF(null); api.feature(saeId, feature).then(setF).catch((e) => setErr(e.message)); }, [saeId, feature]);
  if (err) return <div className="issue error">{err}</div>;
  if (!f) return null;
  return (
    <div className="card">
      <b>Feature {f.id}</b>
      <p className="note">Fires on {(f.freq * 100).toFixed(2)}% of tokens. Its strongest examples, with the token it fired on highlighted:</p>
      {f.examples.map((e, i) => (
        <div key={i} className="ctx"><span>{e.before}</span><mark style={seq(e.act / f.max)}>{e.token}</mark><span>{e.after}</span><small>{e.act.toFixed(2)}</small></div>
      ))}
    </div>
  );
}

export function FeatureBrowser({ block }: { block: Block }) {
  const [feats, setFeats] = useState<Feature[]>([]);
  const [open, setOpen] = useState<number | null>(null);
  const [q, setQ] = useState("");
  useEffect(() => { api.preview(block.id).then((d: any) => setFeats(d.features ?? [])); }, [block.id]);
  const a = block.attrs;
  const shown = feats.filter((f) => !q || f.examples.some((e) => (e.before + e.token + e.after).toLowerCase().includes(q.toLowerCase()))).slice(0, 80);
  return (
    <>
      <div className="tiles">
        <div className="tile"><span>In use</span><b>{a.alive.toLocaleString()}</b><small>{a.dead.toLocaleString()} never fired</small></div>
        <div className="tile"><span>Per token</span><b>{a.l0}</b><small>features active</small></div>
        <div className="tile"><span>Rebuilt</span><b>{Math.round(a.explained * 100)}%</b><small>of the layer's activity</small></div>
      </div>
      <div className="field"><label htmlFor="fq">Find features whose top example contains</label><input id="fq" value={q} onChange={(e) => setQ(e.target.value)} /></div>
      <div className="feature-list">
        {shown.map((f) => (
          <button key={f.id} aria-pressed={open === f.id} onClick={() => setOpen(f.id)}>
            <b>{f.id}</b>
            <span className="ctx">{f.examples[0] && <><span>{f.examples[0].before.slice(-30)}</span><mark>{f.examples[0].token}</mark></>}</span>
            <small>{(f.freq * 100).toFixed(1)}%</small>
          </button>
        ))}
      </div>
      {open != null && <FeatureDetail saeId={block.id} feature={open} />}
    </>
  );
}
