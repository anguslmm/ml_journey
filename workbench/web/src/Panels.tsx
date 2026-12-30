// Panels for particular block types: evaluation reports, graders and hosted endpoints.
import { useEffect, useRef, useState } from "react";
import { api, type Block } from "./api";

// ---------------- evaluation reports ----------------

export function ReportView({ block, onSelectBlock }: { block: Block; onSelectBlock: (id: string) => void }) {
  const [data, setData] = useState<{ metrics?: any; examples?: any[] } | null>(null);
  const [others, setOthers] = useState<Block[]>([]);
  const [wrongOnly, setWrongOnly] = useState(false);
  useEffect(() => {
    api.preview(block.id).then((d: any) => setData(d));
    if (block.attrs.data_id) api.compare(block.attrs.data_id).then(setOthers);
  }, [block.id]);
  if (block.attrs.kind !== "eval" || !data?.metrics) return null;
  const m = data.metrics;
  const answers = block.attrs.measure === "answers";
  const examples = (data.examples ?? []).filter((e) => !wrongOnly || (e.score ?? 1) < 1);
  return (
    <>
      <div className="tiles">
        {answers ? (
          <>
            <div className="tile"><span>Score</span><b>{(m.score * 100).toFixed(1)}%</b><small>± {(m.interval * 100).toFixed(1)} points, 95% interval</small></div>
            <div className="tile"><span>Examples</span><b>{m.examples}</b><small>checked by {scorerName(m.scorer)}</small></div>
          </>
        ) : (
          <>
            <div className="tile"><span>Loss</span><b>{m.loss.toFixed(3)}</b><small>lower is better</small></div>
            <div className="tile"><span>Perplexity</span><b>{m.perplexity < 1000 ? m.perplexity.toFixed(1) : m.perplexity.toExponential(1)}</b><small>like choosing between this many words</small></div>
          </>
        )}
      </div>
      {m.grader_errors ? <div className="issue warning">The grader raised an error on {m.grader_errors} example(s); they scored 0.</div> : null}

      {others.length > 1 && (
        <section>
          <h4>Every model tested on {block.attrs.data_name}</h4>
          <table>
            <thead><tr><th>Model</th><th>{answers ? "Score" : "Loss"}</th></tr></thead>
            <tbody>
              {others.filter((o) => o.attrs.measure === block.attrs.measure).map((o) => (
                <tr key={o.id} className={o.id === block.id ? "here" : ""}>
                  <td><button className="link" onClick={() => onSelectBlock(o.id)}>{o.attrs.model_name}</button></td>
                  <td>{answers ? `${(o.attrs.metrics.score * 100).toFixed(1)}% ± ${(o.attrs.metrics.interval * 100).toFixed(1)}` : o.attrs.metrics.loss.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {answers && <p className="note">When two intervals overlap, the difference may be chance. More examples narrow them.</p>}
        </section>
      )}

      {answers && (
        <section>
          <div className="row between">
            <h4>Answers</h4>
            <label className="check"><input type="checkbox" checked={wrongOnly} onChange={(e) => setWrongOnly(e.target.checked)} /> Only misses</label>
          </div>
          {examples.slice(0, 60).map((e, i) => (
            <div key={i} className={`sample ${e.score >= 1 ? "right" : "wrong"}`}>
              <span className="prompt">{e.prompt}</span>
              <span className="output">{e.output || <i>(nothing)</i>}</span>
              <span className="answer">Expected: {e.answer} · scored {e.score}{e.error ? ` · ${e.error}` : ""}</span>
            </div>
          ))}
        </section>
      )}
    </>
  );
}

const scorerName = (s: string) => ({ contains: "containing the answer", exact: "exact match", number: "final number", grader: "your grader" } as any)[s] ?? s;

// ---------------- graders ----------------

export function GraderPanel({ example, onMade }: { example: string; onMade: (b: Block) => void }) {
  const [name, setName] = useState("My grader");
  const [code, setCode] = useState(example);
  const [err, setErr] = useState<string | null>(null);
  return (
    <div className="panel">
      <span className="kind">New block</span>
      <h3>Grader</h3>
      <p className="note">Python that scores one answer. Evaluate calls score(prompt, output, answer) for every example and averages the results. Return 1 for right, 0 for wrong, or anything between for partly right.</p>
      <div className="field"><label htmlFor="g-name">Name</label><input id="g-name" value={name} onChange={(e) => setName(e.target.value)} /></div>
      <div className="field">
        <label htmlFor="g-code">Code</label>
        <textarea id="g-code" className="code" rows={14} spellCheck={false} value={code} onChange={(e) => setCode(e.target.value)} />
      </div>
      {err && <div className="issue error">{err}</div>}
      <button className="primary" onClick={() => api.newGrader(name, code).then(onMade).catch((e) => setErr(e.message))}>Make grader</button>
    </div>
  );
}

export function GraderCode({ block }: { block: Block }) {
  const [code, setCode] = useState("");
  useEffect(() => { api.preview(block.id).then((d: any) => setCode(d.code ?? "")); }, [block.id]);
  return <pre className="log code-view">{code}</pre>;
}

// ---------------- endpoints ----------------

type Status = { state: string; url: string | null; error?: string; stats: any };
type Msg = { role: string; content: string; picture?: string; id?: string; rating?: number };

export function EndpointView({ block, onMadeDataset }: { block: Block; onMadeDataset: (b: Block) => void }) {
  const [st, setSt] = useState<Status | null>(null);
  const [log, setLog] = useState<any[]>([]);
  const [tab, setTab] = useState<"chat" | "log" | "use">("chat");
  const [err, setErr] = useState<string | null>(null);

  const refresh = () => {
    api.endpoint(block.id).then(setSt).catch(() => {});
    api.endpointRequests(block.id).then(setLog).catch(() => {});
  };
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, [block.id]);

  if (!st) return <p className="note">Checking…</p>;
  const s = st.stats;
  return (
    <>
      <div className="row between">
        <span className={`status ${st.state === "running" ? "succeeded" : st.state === "failed" ? "failed" : st.state === "starting" ? "running" : ""}`}>
          {{ running: "Serving", starting: "Loading the model", stopped: "Stopped", failed: "Failed" }[st.state] ?? st.state}
        </span>
        {st.state === "running" || st.state === "starting"
          ? <button onClick={() => api.endpointStop(block.id).then(refresh)}>Stop</button>
          : <button className="primary" onClick={() => api.endpointStart(block.id).then(refresh).catch((e) => setErr(e.message))}>Start</button>}
      </div>
      {st.error && <div className="issue error">{st.error}</div>}
      {err && <div className="issue error">{err}</div>}

      <div className="tiles">
        <div className="tile"><span>Requests</span><b>{s.requests}</b><small>{s.errors ? `${s.errors} failed` : "none failed"}</small></div>
        <div className="tile"><span>Typical wait</span><b>{s.p50_ms != null ? `${(s.p50_ms / 1000).toFixed(1)}s` : "–"}</b><small>{s.p95_ms != null ? `slowest 5%: ${(s.p95_ms / 1000).toFixed(1)}s` : ""}</small></div>
        <div className="tile"><span>Speed</span><b>{s.tokens_per_sec != null ? Math.round(s.tokens_per_sec) : "–"}</b><small>tokens a second</small></div>
      </div>
      {s.requests > 0 && <HourBars counts={s.per_hour} />}

      <div className="tabs" role="tablist">
        {(["chat", "log", "use"] as const).map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
            {{ chat: "Try it", log: `Requests (${s.requests})`, use: "Use from code" }[t]}
          </button>
        ))}
      </div>
      {tab === "chat" && <Playground block={block} ready={st.state === "running"} onSent={refresh} />}
      {tab === "log" && <RequestLog block={block} log={log} onChanged={refresh} onMadeDataset={onMadeDataset} good={s.rated_good} />}
      {tab === "use" && <UseFromCode url={st.url} name={block.name} sees={block.family === "multimodal"} />}
    </>
  );
}

function HourBars({ counts }: { counts: number[] }) {
  const max = Math.max(1, ...counts);
  const [hover, setHover] = useState<number | null>(null);
  return (
    <div className="hours">
      <div className="hours-bars" onMouseLeave={() => setHover(null)}>
        {counts.map((c, i) => (
          <div key={i} className="hb" onMouseEnter={() => setHover(i)} aria-label={`${23 - i} hours ago: ${c} requests`}>
            <span style={{ height: `${(c / max) * 100}%` }} />
          </div>
        ))}
      </div>
      <div className="readout">{hover != null ? `${23 - hover === 0 ? "This hour" : `${23 - hover} hours ago`}: ${counts[hover]} requests` : "Requests per hour, last 24 hours"}</div>
    </div>
  );
}

function Playground({ block, ready, onSent }: { block: Block; ready: boolean; onSent: () => void }) {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [picture, setPicture] = useState<string | null>(null);
  const sees = block.family === "multimodal";
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [msgs]);
  const pick = (f: File | undefined) => {
    if (!f) return;
    const r = new FileReader();
    r.onload = () => setPicture(r.result as string);
    r.readAsDataURL(f);
  };
  const send = async () => {
    if (!draft.trim()) return;
    const next: Msg[] = [...msgs, { role: "user", content: draft.trim(), ...(picture ? { picture } : {}) }];
    setMsgs(next); setDraft(""); setPicture(null); setBusy(true); setErr(null);
    try {
      const r = await api.endpointChat(block.id, next.map(({ role, content, picture: p }) => ({
        role, content: p ? [{ type: "image_url", image_url: { url: p } }, { type: "text", text: content }] : content,
      })));
      setMsgs([...next, { role: "assistant", content: r.choices[0].message.content, id: r.id }]);
      onSent();
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  const rate = (i: number, rating: number) => {
    const m = msgs[i];
    if (!m.id) return;
    api.rateRequest(block.id, m.id, m.rating === rating ? 0 : rating).then(() => {
      setMsgs(msgs.map((x, k) => (k === i ? { ...x, rating: x.rating === rating ? 0 : rating } : x)));
      onSent();
    });
  };
  return (
    <div className="playground">
      {msgs.length === 0 && <p className="note">Talk to the model{sees ? ", and show it pictures" : ""}. Mark good replies, and later turn the good conversations into training data.</p>}
      {msgs.map((m, i) => (
        <div key={i} className={`bubble ${m.role}`}>
          {m.picture && <img className="said-picture" src={m.picture} alt="Picture you sent" />}
          {m.content}
          {m.role === "assistant" && m.id && (
            <span className="rate">
              <button aria-pressed={m.rating === 1} onClick={() => rate(i, 1)} title="Good reply">Good</button>
              <button aria-pressed={m.rating === -1} onClick={() => rate(i, -1)} title="Bad reply">Bad</button>
            </span>
          )}
        </div>
      ))}
      <div ref={end} />
      {err && <div className="issue error">{err}</div>}
      {sees && (
        <div className="row attach">
          {picture && <img className="said-picture" src={picture} alt="Picture to send" />}
          <label className="button">{picture ? "Change picture" : "Add a picture"}
            <input type="file" accept="image/*" hidden onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} /></label>
          {picture && <button className="link" onClick={() => setPicture(null)}>Remove</button>}
        </div>
      )}
      <div className="row compose">
        <textarea rows={2} value={draft} placeholder={ready ? "Ask something" : "Waiting for the model to load"} disabled={!ready || busy}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
        <button className="primary" disabled={!ready || busy || !draft.trim()} onClick={send}>{busy ? "…" : "Send"}</button>
      </div>
      {msgs.length > 0 && <button className="link" onClick={() => setMsgs([])}>New conversation</button>}
    </div>
  );
}

function RequestLog({ block, log, good, onChanged, onMadeDataset }: { block: Block; log: any[]; good: number; onChanged: () => void; onMadeDataset: (b: Block) => void }) {
  const [err, setErr] = useState<string | null>(null);
  const make = (onlyGood: boolean) => api.endpointToDataset(block.id, onlyGood).then(onMadeDataset).catch((e) => setErr(e.message));
  return (
    <div className="reqlog">
      <div className="row">
        <button onClick={() => make(false)}>Make a dataset from these</button>
        <button disabled={!good} onClick={() => make(true)}>Only the {good} marked good</button>
      </div>
      <p className="note">Replies marked bad are always left out.</p>
      {err && <div className="issue error">{err}</div>}
      {log.map((r) => (
        <div key={r.id} className={`sample ${r.error ? "wrong" : ""}`}>
          <span className="prompt">
            {new Date(r.at * 1000).toLocaleTimeString()} · {(r.latency_ms / 1000).toFixed(1)}s · {r.completion_tokens ?? 0} tokens
            {r.rating > 0 ? " · marked good" : r.rating < 0 ? " · marked bad" : ""}
          </span>
          {r.messages?.flatMap((m: any) => m.images ?? []).slice(0, 4).map((p: string) => (
            <img key={p} className="said-picture" src={`/api/blocks/${block.id}/file?path=${encodeURIComponent(p)}`} alt="Picture sent" />
          ))}
          <span className="prompt">{r.messages ? r.messages.filter((m: any) => m.role !== "system").at(-1)?.content : r.prompt}</span>
          <span className="output">{r.error ?? r.output}</span>
          {!r.error && (
            <span className="rate">
              <button aria-pressed={r.rating === 1} onClick={() => api.rateRequest(block.id, r.id, r.rating === 1 ? 0 : 1).then(onChanged)}>Good</button>
              <button aria-pressed={r.rating === -1} onClick={() => api.rateRequest(block.id, r.id, r.rating === -1 ? 0 : -1).then(onChanged)}>Bad</button>
            </span>
          )}
        </div>
      ))}
    </div>
  );
}

function UseFromCode({ url, name, sees }: { url: string | null; name: string; sees?: boolean }) {
  if (!url) return <p className="note">Start the endpoint to see its address.</p>;
  const py = sees ? `import base64
from openai import OpenAI

client = OpenAI(base_url="${url}/v1", api_key="not-needed")
picture = base64.b64encode(open("photo.png", "rb").read()).decode()
reply = client.chat.completions.create(
    model="${name}",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture}"}},
        {"type": "text", "text": "What is in this picture?"},
    ]}],
)
print(reply.choices[0].message.content)` : `from openai import OpenAI

client = OpenAI(base_url="${url}/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="${name}",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)`;
  const curl = `curl ${url}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'`;
  return (
    <div className="grid1">
      <p className="note">It speaks the same API as OpenAI, so most tools and libraries work by changing the base address. Only this computer can reach it.</p>
      <b>Python</b>
      <pre className="log code-view">{py}</pre>
      <b>curl</b>
      <pre className="log code-view">{curl}</pre>
    </div>
  );
}
