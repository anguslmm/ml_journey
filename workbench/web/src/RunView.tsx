// Live view of one run: stage, progress, loss chart, samples, log and outputs.
import { useEffect, useRef, useState } from "react";
import { api, duration, human, type Block, type Run, type RunEvent } from "./api";
import LossChart from "./LossChart";

export default function RunView({ runId, blocks, onSelectBlock, onRunChanged }: {
  runId: string;
  blocks: Block[];
  onSelectBlock: (id: string) => void;
  onRunChanged: (run: Run) => void;
}) {
  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [showLog, setShowLog] = useState(false);
  const last = useRef(0);

  useEffect(() => {
    last.current = 0;
    setEvents([]);
    setRun(null);
    let alive = true;
    let timer: number;
    const tick = async () => {
      try {
        const [r, ev] = await Promise.all([api.run(runId), api.events(runId, last.current)]);
        if (!alive) return;
        if (ev.length) {
          last.current = ev[ev.length - 1].id;
          setEvents((old) => old.concat(ev));
        }
        setRun((old) => {
          if (!old || old.status !== r.status || old.outputs.length !== r.outputs.length) onRunChanged(r);
          return r;
        });
        const done = ["succeeded", "failed", "cancelled"].includes(r.status);
        if (!done) timer = window.setTimeout(tick, 1000);
      } catch {
        if (alive) timer = window.setTimeout(tick, 3000);
      }
    };
    tick();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [runId]);

  if (!run) return <p className="note">Loading run…</p>;

  const metrics = events.filter((e) => e.kind === "metric").map((e) => e.data);
  const info = events.findLast((e) => e.kind === "info")?.data;
  const stage = events.findLast((e) => e.kind === "stage")?.data?.name;
  const progress = events.findLast((e) => e.kind === "progress")?.data;
  const samples = events.filter((e) => e.kind === "sample");
  const logs = events.filter((e) => e.kind === "log" || e.kind === "stage");
  const lastM = metrics.findLast((m) => m.step > 0);
  const lastRate = metrics.findLast((m) => m.tokens_per_sec != null || m.images_per_sec != null);
  const running = run.status === "running" || run.status === "queued";

  return (
    <div className="runview">
      <div className="row between">
        <span className={`status ${run.status}`}>{statusLabel(run.status)}{running && stage ? `: ${stage}` : ""}</span>
        {running && <button onClick={() => api.cancel(run.id)}>Stop</button>}
      </div>
      {run.error && <div className="issue error">{run.error}</div>}

      {info && lastM && (
        <>
          <div className="bar" role="progressbar" aria-valuenow={lastM.step} aria-valuemax={info.steps}>
            <span style={{ width: `${Math.min(100, (lastM.step / info.steps) * 100)}%` }} />
          </div>
          <div className="facts">
            <span>Step <b>{lastM.step.toLocaleString()}</b> of {info.steps.toLocaleString()}</span>
            {running && lastRate?.eta_sec != null && <span>About <b>{duration(lastRate.eta_sec)}</b> left</span>}
            {lastRate?.tokens_per_sec != null && <span><b>{human(Math.round(lastRate.tokens_per_sec))}</b> tokens a second</span>}
            {lastRate?.images_per_sec != null && <span><b>{lastRate.images_per_sec.toFixed(1)}</b> images a second</span>}
            <span>Training <b>{human(info.trainable)}</b> of {human(info.params)} weights</span>
          </div>
        </>
      )}
      {progress && running && !info && (
        <p className="note">{progress.done.toLocaleString()}{progress.total ? ` of ${progress.total.toLocaleString()}` : ""} {progress.unit}</p>
      )}

      {metrics.length > 0 && <LossChart points={metrics} />}

      {samples.length > 0 && <Samples events={samples} />}

      {run.outputs.length > 0 && (
        <div className="outputs">
          <b>Made</b>
          {run.outputs.map((id) => {
            const b = blocks.find((x) => x.id === id);
            return (
              <button key={id} className="chip" onClick={() => onSelectBlock(id)}>
                {b ? b.name : id}
              </button>
            );
          })}
        </div>
      )}

      <button className="link" onClick={() => setShowLog(!showLog)}>{showLog ? "Hide log" : "Show log"}</button>
      {showLog && (
        <pre className="log">
          {logs.map((e) => (e.kind === "stage" ? `— ${e.data.name}` : e.data.message)).join("\n")}
        </pre>
      )}
    </div>
  );
}

function Samples({ events }: { events: RunEvent[] }) {
  const [i, setI] = useState<number | null>(null);
  const idx = i ?? events.length - 1;
  const ev = events[Math.min(idx, events.length - 1)];
  return (
    <div className="samples">
      <div className="row between">
        <b>Samples{ev.data.step ? ` at step ${ev.data.step}` : ""}</b>
        {events.length > 1 && (
          <input type="range" min={0} max={events.length - 1} value={idx} aria-label="Which step's samples"
            onChange={(e) => setI(+e.target.value === events.length - 1 ? null : +e.target.value)} />
        )}
      </div>
      {ev.data.images ? (
        <div className="thumbs big">
          {ev.data.images.map((src: string, k: number) => (
            <figure key={k}><img src={src} alt={ev.data.prompts?.[k] || `Sample ${k + 1}`} />{ev.data.prompts?.[k] && <figcaption>{ev.data.prompts[k]}</figcaption>}</figure>
          ))}
        </div>
      ) : ev.data.samples.map((s: any, k: number) => (
        <div key={k} className="sample">
          <span className="prompt">{s.prompt}</span>
          <span className="output">{s.output}</span>
        </div>
      ))}
    </div>
  );
}

export function statusLabel(s: Run["status"]): string {
  return { queued: "Starting", running: "Running", succeeded: "Done", failed: "Failed", cancelled: "Stopped" }[s];
}
