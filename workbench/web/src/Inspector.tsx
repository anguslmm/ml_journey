// The right-hand panel: details and actions for whatever is selected.
import { useEffect, useRef, useState } from "react";
import {
  api, duration, human, TYPE_LABEL,
  type Backend, type Block, type BlockUse, type Plan, type Run, type Setting, type StepInfo,
} from "./api";
import RunView from "./RunView";
import { EndpointView, GraderCode, ReportView } from "./Panels";
import { FeatureBrowser } from "./Inspect";
import { DetectorView, ParetoView, researchFacts, SimulationView, TraceBrowser } from "./Research";

// ---------------- blocks ----------------

export function BlockPanel({ block, inWorkspace, onAdd, onUse, onChanged, onDeleted, onSelectBlock, onMade, onInspect, extra }: {
  block: Block;
  inWorkspace: boolean;
  onAdd: () => void;
  onUse: (u: BlockUse) => void;
  onChanged: () => void;
  onDeleted: () => void;
  onSelectBlock: (id: string) => void;
  onMade: (b: Block) => void;
  onInspect: () => void;
  extra?: React.ReactNode;
}) {
  const [uses, setUses] = useState<BlockUse[]>([]);
  const [preview, setPreview] = useState<{ rows?: any[]; samples?: any[]; files?: string[]; images?: { file: string; caption?: string; answer?: string }[];
    traces?: any[]; results?: Record<string, any>; simulation?: any; pareto?: any } | null>(null);
  const [name, setName] = useState(block.name);

  useEffect(() => {
    setName(block.name);
    setPreview(null);
    api.uses(block.id).then(setUses).catch(() => setUses([]));
    api.preview(block.id).then(setPreview).catch(() => setPreview(null));
  }, [block.id]);

  const facts = blockFacts(block);
  return (
    <div className="panel">
      <span className="kind">{TYPE_LABEL[block.type] ?? block.type}</span>
      <input className="title-input" value={name} aria-label="Name"
        onChange={(e) => setName(e.target.value)}
        onBlur={() => name.trim() && name !== block.name && api.renameBlock(block.id, name.trim()).then(onChanged)} />
      <p className="note">{block.summary}</p>
      {facts.length > 0 && (
        <dl className="kv">
          {facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
        </dl>
      )}
      {!inWorkspace && <button className="primary" onClick={onAdd}>Add to workspace</button>}
      {extra}
      {["weights", "adapter"].includes(block.type) && (block.family ?? "text") === "text" && <button onClick={onInspect}>Look inside</button>}
      {block.type === "sae" && <FeatureBrowser block={block} />}
      {block.type === "report" && !block.attrs.kind?.match(/^(rollback_sim|pareto)$/) && <ReportView block={block} onSelectBlock={onSelectBlock} />}
      {preview?.results && <DetectorView results={preview.results} />}
      {preview?.simulation && <SimulationView sim={preview.simulation} />}
      {preview?.pareto && <ParetoView pareto={preview.pareto} />}
      {block.type === "grader" && <GraderCode block={block} />}
      {block.type === "endpoint" && <EndpointView block={block} onMadeDataset={onMade} />}

      {uses.length > 0 && (
        <section>
          <h4>Use it in</h4>
          <div className="uses">
            {uses.map((u) => (
              <button key={u.step + u.slot} disabled={!!u.reason} onClick={() => onUse(u)} title={u.reason ?? u.summary}>
                {u.label} <small>as {u.slot_label.toLowerCase()}{u.reason ? `: ${u.reason}` : ""}</small>
              </button>
            ))}
          </div>
        </section>
      )}

      {preview?.traces && <TraceBrowser block={block} traces={preview.traces} />}
      {preview?.rows && (
        <section>
          <h4>First rows</h4>
          {preview.rows.map((r, i) => <RowPreview key={i} row={r} />)}
        </section>
      )}
      {preview?.images && (
        <section>
          <h4>First images</h4>
          <div className="thumbs">
            {preview.images.map((im, i) => (
              <figure key={i}><img src={fileUrl(block.id, im.file)} alt={im.caption ?? `Image ${i + 1}`} loading="lazy" />
                {im.caption && <figcaption>{im.caption}{im.answer && <><br /><b>{im.answer}</b></>}</figcaption>}</figure>
            ))}
          </div>
        </section>
      )}
      {preview?.samples && (
        <section>
          <h4>{block.family === "multimodal" ? "Answers" : preview.samples[0]?.image ? "Pictures" : "Samples"}</h4>
          {block.family === "multimodal" ? preview.samples.map((s, i) => (
            <div key={i} className="sample seen">
              {s.image && <img src={fileUrl(block.id, s.image)} alt={`Picture ${i + 1}`} />}
              <div><span className="prompt">{s.prompt}</span><span className="output">{s.output}</span>
                {s.expected && <span className="note">Expected: {s.expected}</span>}</div>
            </div>
          )) : preview.samples[0]?.image ? (
            <div className="thumbs big">
              {preview.samples.map((s, i) => (
                <figure key={i}><img src={fileUrl(block.id, s.image)} alt={s.prompt || `Picture ${i + 1}`} />{s.prompt && <figcaption>{s.prompt}</figcaption>}</figure>
              ))}
            </div>
          ) : preview.samples.map((s, i) => (
            <div key={i} className="sample"><span className="prompt">{s.prompt}</span><span className="output">{s.output}</span></div>
          ))}
        </section>
      )}

      <div className="row">
        <a className="button" href={`/api/blocks/${block.id}/download`}>Download</a>
        <button className="danger" onClick={() => {
          if (confirm(`Delete ${block.name} and its files? This can't be undone.`)) api.deleteBlock(block.id).then(onDeleted);
        }}>Delete</button>
      </div>
      {block.path && <p className="note mono">{block.path}</p>}
    </div>
  );
}

function RowPreview({ row }: { row: any }) {
  if (row.text != null) return <div className="sample"><span className="output">{clip(row.text, 400)}</span></div>;
  if (row.messages)
    return (
      <div className="sample">
        {row.messages.map((m: any, i: number) => (
          <span key={i} className={m.role === "assistant" ? "output" : "prompt"}><b>{m.role}:</b> {clip(m.content, 300)}</span>
        ))}
      </div>
    );
  return <pre className="log">{clip(JSON.stringify(row, null, 1), 400)}</pre>;
}

const clip = (s: string, n: number) => (s.length > n ? s.slice(0, n) + "…" : s);

function blockFacts(b: Block): [string, string][] {
  const a = b.attrs;
  const out: [string, string][] = [];
  const research = researchFacts(b);
  if (research) return research;
  if (b.family === "multimodal") {
    if (a.params) out.push(["Parameters", human(a.params)]);
    if (b.type === "dataset") {
      out.push(["Conversations", a.rows.toLocaleString()]);
      out.push(["Pictures", a.images.toLocaleString()]);
    }
    if (a.vision_model) out.push(["Sees with", a.vision_model]);
    if (a.layers) out.push(["Language layers", `${a.layers}`]);
    if (a.rank) out.push(["Adapter size", `${a.rank}`]);
    if (a.base_name) out.push(["Base model", a.base_name]);
    if (b.source.repo) out.push(["From", b.source.repo]);
    return out;
  }
  if (b.family === "image") {
    if (a.params) out.push(["Parameters", human(a.params)]);
    if (b.type === "dataset") {
      out.push(["Images", a.rows.toLocaleString()]);
      out.push(["With captions", a.captioned.toLocaleString()]);
      out.push(["Typical size", `${a.width} × ${a.height}`]);
    } else if (a.resolution) out.push(["Picture size", `${a.resolution} × ${a.resolution}`]);
    if (b.type === "weights") out.push(["Draws from", a.text_to_image ? "a text prompt" : "nothing (no prompt)"]);
    if (b.type === "architecture") out.push(["Levels", `${a.levels}, starting ${a.width} wide`]);
    if (a.rank) out.push(["Adapter size", `${a.rank}`]);
    if (a.base_name) out.push(["Base model", a.base_name]);
    if (b.source.repo) out.push(["From", b.source.repo]);
    return out;
  }
  if (a.params) out.push(["Parameters", human(a.params)]);
  if (a.layers) out.push(["Layers", `${a.layers}`]);
  if (a.width) out.push(["Width", `${a.width}`]);
  if (a.heads) out.push(["Attention heads", `${a.heads}`]);
  if (a.context) out.push(["Context", `${a.context.toLocaleString()} tokens`]);
  if (a.vocab_size) out.push(["Vocabulary", a.vocab_size.toLocaleString()]);
  if (a.rows) out.push(["Examples", a.rows.toLocaleString()]);
  if (a.avg_chars) out.push(["Average length", `${a.avg_chars.toLocaleString()} characters`]);
  if (a.rank) out.push(["Adapter size", `${a.rank}`]);
  if (a.base_name) out.push(["Base model", a.base_name]);
  if (b.source.repo) out.push(["From", b.source.repo]);
  if (b.source.filename) out.push(["File", b.source.filename]);
  return out;
}

const fileUrl = (id: string, path: string) => `/api/blocks/${id}/file?path=${encodeURIComponent(path)}`;

// ---------------- steps ----------------

export function StepPanel({ step, inputs, settings, runId, blocks, backends, backendId, onBackend, onSetting, onPickInput, onRun, onSelectBlock, onRunChanged }: {
  step: StepInfo;
  inputs: Record<string, string>;
  settings: Record<string, any>;
  runId?: string;
  blocks: Block[];
  backends: Backend[];
  backendId: string;
  onBackend: (id: string) => void;
  onSetting: (key: string, value: any) => void;
  onPickInput: (slot: string, blockId: string | null) => void;
  onRun: (plan: Plan) => Promise<void>;
  onSelectBlock: (id: string) => void;
  onRunChanged: (r: Run) => void;
}) {
  const backend = backends.find((b) => b.id === backendId) ?? backends[0] ?? null;
  const [described, setDescribed] = useState<StepInfo>(step);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [planError, setPlanError] = useState<string | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const [starting, setStarting] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const runRef = useRef<HTMLElement>(null);
  const inputsKey = JSON.stringify(inputs);
  const settingsKey = JSON.stringify(settings);

  // Show the live run as soon as one starts.
  const firstRun = useRef(runId);
  useEffect(() => {
    if (runId && runId !== firstRun.current) runRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [runId]);

  useEffect(() => {
    api.describeStep(step.kind, inputs).then(setDescribed).catch(() => setDescribed(step));
  }, [step.kind, inputsKey]);

  useEffect(() => {
    const t = setTimeout(() => {
      api.plan(step.kind, inputs, settings, backend?.id ?? "local").then((p) => { setPlan(p); setPlanError(null); }).catch((e) => setPlanError(e.message));
    }, 250);
    return () => clearTimeout(t);
  }, [step.kind, inputsKey, settingsKey, backend?.id, backend?.device_name]);

  const issuesFor = (where: string) => plan?.issues.filter((i) => i.where === where) ?? [];
  const general = plan?.issues.filter((i) => !i.where || !(described.settings.some((s) => s.key === i.where) || described.slots.some((s) => s.name === i.where))) ?? [];
  const basic = described.settings.filter((s) => !s.advanced);
  const extra = described.settings.filter((s) => s.advanced);
  const value = (s: Setting) => settings[s.key] ?? plan?.settings[s.key] ?? s.default;

  return (
    <div className="panel">
      <span className="kind">Step</span>
      <h3>{described.label}</h3>
      <p className="note">{described.summary}</p>

      {runId && (
        <section ref={runRef} className="latest">
          <h4>Latest run</h4>
          <RunView runId={runId} blocks={blocks} onSelectBlock={onSelectBlock} onRunChanged={onRunChanged} />
        </section>
      )}

      {runId && <h4>Settings</h4>}
      {described.slots.map((slot) => {
        const options = blocks.filter((b) => slot.accepts.includes(b.type));
        return (
          <div className="field" key={slot.name}>
            <label htmlFor={`slot-${slot.name}`}>{slot.label}{slot.optional ? <small> optional</small> : null}</label>
            <select id={`slot-${slot.name}`} value={inputs[slot.name] ?? ""} onChange={(e) => onPickInput(slot.name, e.target.value || null)}>
              <option value="">{options.length ? "Choose…" : `No ${slot.accepts.map((t) => TYPE_LABEL[t].toLowerCase()).join(" or ")} blocks yet`}</option>
              {slot.accepts.map((t) => {
                const group = options.filter((b) => b.type === t);
                return group.length ? (
                  <optgroup key={t} label={TYPE_LABEL[t]}>
                    {group.map((b) => <option key={b.id} value={b.id}>{b.name}</option>)}
                  </optgroup>
                ) : null;
              })}
            </select>
            <small className="help">{slot.help}</small>
            <Issues issues={issuesFor(slot.name)} />
          </div>
        );
      })}

      {basic.map((s) => <SettingField key={s.key} s={s} value={value(s)} onChange={(v) => onSetting(s.key, v)} issues={issuesFor(s.key)} />)}
      {extra.length > 0 && (
        <button className="link" onClick={() => setAdvanced(!advanced)}>{advanced ? "Fewer settings" : `More settings (${extra.length})`}</button>
      )}
      {advanced && extra.map((s) => <SettingField key={s.key} s={s} value={value(s)} onChange={(v) => onSetting(s.key, v)} issues={issuesFor(s.key)} />)}

      <section className="plan">
        {backends.length > 1 && (
          <div className="field">
            <label htmlFor="run-on">Run on</label>
            <select id="run-on" value={backend?.id ?? "local"} onChange={(e) => onBackend(e.target.value)}>
              {backends.map((b) => (
                <option key={b.id} value={b.id}>
                  {b.name}: {b.device_name}, {Math.round(b.memory_gb)} GB{b.price_per_hour ? `, $${b.price_per_hour.toFixed(2)}/hr` : ""}
                </option>
              ))}
            </select>
          </div>
        )}
        {planError && <div className="issue error">{planError}</div>}
        {plan && (
          <>
            <p className="say">{plan.summary}</p>
            <Issues issues={general} />
            <EstimateView plan={plan} backend={backend} />
          </>
        )}
        {runError && <div className="issue error">{runError}</div>}
        <button className="primary big" disabled={!plan?.ok || starting}
          onClick={async () => {
            setStarting(true);
            setRunError(null);
            try { await onRun(plan!); } catch (e: any) { setRunError(e.message); } finally { setStarting(false); }
          }}>
          {starting ? "Starting…" : runId ? "Run again" : `Run on ${backend?.name ?? "this computer"}`}
        </button>
      </section>

    </div>
  );
}

function Issues({ issues }: { issues: { level: string; message: string }[] }) {
  if (!issues.length) return null;
  return <>{issues.map((i, k) => <div key={k} className={`issue ${i.level}`}>{i.message}</div>)}</>;
}

function SettingField({ s, value, onChange, issues }: { s: Setting; value: any; onChange: (v: any) => void; issues: any[] }) {
  const id = `set-${s.key}`;
  let control;
  if (s.kind === "choice") {
    control = (
      <div className="choices" role="radiogroup" aria-label={s.label}>
        {s.choices.map((c) => (
          <button key={String(c.value)} role="radio" aria-checked={value === c.value} onClick={() => onChange(c.value)}>
            {c.label}{c.help && <small>{c.help}</small>}
          </button>
        ))}
      </div>
    );
  } else if (s.kind === "code") {
    control = (
      <textarea id={id} className="code" rows={18} spellCheck={false} value={value ?? ""}
        onKeyDown={(e) => {
          if (e.key === "Tab") {
            e.preventDefault();
            const t = e.currentTarget;
            const { selectionStart: a, selectionEnd: b } = t;
            onChange(t.value.slice(0, a) + "    " + t.value.slice(b));
            requestAnimationFrame(() => { t.selectionStart = t.selectionEnd = a + 4; });
          }
        }}
        onChange={(e) => onChange(e.target.value)} />
    );
  } else if (s.kind === "lines") {
    control = (
      <textarea id={id} rows={3} value={(value ?? []).join("\n")}
        onChange={(e) => onChange(e.target.value.split("\n"))} />
    );
  } else if (s.kind === "bool") {
    control = <label className="check"><input id={id} type="checkbox" checked={!!value} onChange={(e) => onChange(e.target.checked)} /> On</label>;
  } else if (s.kind === "text") {
    control = <input id={id} value={value ?? ""} onChange={(e) => onChange(e.target.value)} />;
  } else {
    control = <NumberInput id={id} value={value} integer={s.kind === "int"} onChange={onChange} />;
  }
  return (
    <div className="field">
      {s.kind !== "choice" ? <label htmlFor={id}>{s.label}</label> : <span className="label">{s.label}</span>}
      {control}
      {s.kind !== "choice" && <small className="help">{s.help}</small>}
      <Issues issues={issues} />
    </div>
  );
}

// Lets people type freely ("3e-4", "0.") and only reports numbers that parse.
export function NumberInput({ id, value, integer = false, onChange }: { id: string; value: number; integer?: boolean; onChange: (v: number) => void }) {
  const [text, setText] = useState(fmt(value));
  useEffect(() => {
    if (parseFloat(text) !== value) setText(fmt(value));
  }, [value]);
  return (
    <input id={id} inputMode="decimal" value={text}
      onChange={(e) => {
        setText(e.target.value);
        const n = Number(e.target.value);
        if (e.target.value.trim() !== "" && isFinite(n)) onChange(integer ? Math.round(n) : n);
      }} />
  );
}

const fmt = (v: any) => (v == null ? "" : typeof v === "number" && v !== 0 && Math.abs(v) < 1e-3 ? v.toExponential() : String(v));

function EstimateView({ plan, backend }: { plan: Plan; backend: Backend | null }) {
  const e = plan.estimate;
  if (e.params == null && e.memory_gb == null && e.seconds == null) return null;
  const memPct = e.memory_gb != null && backend ? Math.min(100, (e.memory_gb / backend.memory_gb) * 100) : null;
  return (
    <div className="estimate">
      <dl className="kv">
        {e.params != null && <div><dt>Model size</dt><dd>{human(e.params)} parameters</dd></div>}
        {e.trainable_params != null && e.trainable_params !== e.params && (
          <div><dt>Being trained</dt><dd>{human(e.trainable_params)} ({((e.trainable_params / (e.params || 1)) * 100).toFixed(2)}%)</dd></div>
        )}
        {e.tokens != null && <div><dt>Tokens to read</dt><dd>{human(e.tokens)}</dd></div>}
        {e.seconds != null && <div><dt>Rough time</dt><dd>{duration(e.seconds)}</dd></div>}
        {e.cost != null && <div><dt>Rough cost</dt><dd>${e.cost.toFixed(2)}</dd></div>}
        {e.memory_gb != null && backend && (
          <div><dt>Memory</dt><dd>about {e.memory_gb < 1 ? e.memory_gb.toFixed(1) : Math.round(e.memory_gb)} GB of {Math.round(backend.memory_gb)} GB</dd></div>
        )}
      </dl>
      {memPct != null && (
        <div className={`bar ${memPct > 80 ? "hot" : ""}`} aria-label="Share of memory needed"><span style={{ width: `${memPct}%` }} /></div>
      )}
      {e.assumptions.length > 0 && (
        <details>
          <summary>How this is worked out</summary>
          <ul>{e.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
        </details>
      )}
    </div>
  );
}

// ---------------- making blocks ----------------

export function UploadPanel({ onMade }: { onMade: (b: Block) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <div className="panel">
      <span className="kind">New block</span>
      <h3>Upload data</h3>
      <p className="note">Plain text (.txt, .md) becomes one example per paragraph. JSON Lines, JSON and CSV are read by their columns: text, conversations (messages), or prompt and response pairs are all recognised. A .zip of images becomes an image dataset; captions come from a .txt file beside each image, or a metadata.jsonl or captions.csv listing file names and captions. If the .jsonl rows hold a question and answer (or messages) for each file name, it becomes pictures with conversations, for models that see.</p>
      <div className="field">
        <label htmlFor="u-file">File</label>
        <input id="u-file" type="file" accept=".txt,.md,.jsonl,.json,.csv,.zip"
          onChange={(e) => { const f = e.target.files?.[0] ?? null; setFile(f); if (f && !name) setName(f.name.replace(/\.[^.]+$/, "")); }} />
      </div>
      <div className="field"><label htmlFor="u-name">Name</label><input id="u-name" value={name} onChange={(e) => setName(e.target.value)} /></div>
      {err && <div className="issue error">{err}</div>}
      <button className="primary" disabled={!file || busy} onClick={() => {
        setBusy(true); setErr(null);
        api.upload(file!, name).then(onMade).catch((e) => setErr(e.message)).finally(() => setBusy(false));
      }}>{busy ? "Reading…" : "Upload"}</button>
    </div>
  );
}
