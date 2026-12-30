// Where runs can execute: this computer, machines over SSH, and rented GPUs.
import { useState } from "react";
import { api, type Backend } from "./api";

export default function ComputePanel({ backends, onChanged }: { backends: Backend[]; onChanged: () => void }) {
  const [adding, setAdding] = useState<"ssh" | "runpod" | null>(null);
  return (
    <div className="panel">
      <span className="kind">Settings</span>
      <h3>Compute</h3>
      <p className="note">Places your steps can run. Every step can run on any of them; pick one in the step's panel.</p>
      {backends.map((b) => <BackendCard key={b.id} b={b} onChanged={onChanged} />)}
      <h4>Add</h4>
      <div className="uses">
        <button onClick={() => setAdding("ssh")}>A machine I can SSH into<small>A desktop with a GPU, a lab server or a cloud VM. Nothing to set up there beyond Python.</small></button>
        <button onClick={() => setAdding("runpod")}>Rent GPUs on RunPod<small>A machine is rented for each run and returned when it ends, with limits on price and time.</small></button>
      </div>
      {adding === "ssh" && <SSHForm onDone={() => { setAdding(null); onChanged(); }} />}
      {adding === "runpod" && <RunPodForm onDone={() => { setAdding(null); onChanged(); }} />}
    </div>
  );
}

function BackendCard({ b, onChanged }: { b: Backend; onChanged: () => void }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [ok, setOk] = useState(false);
  return (
    <div className="card">
      <div className="row between"><b>{b.name}</b><span className="note">{b.kind === "local" ? "this computer" : b.kind === "ssh" ? "SSH" : "RunPod"}</span></div>
      <dl className="kv">
        <div><dt>Device</dt><dd>{b.device_name} ({b.device.toUpperCase()})</dd></div>
        <div><dt>Memory for training</dt><dd>about {Math.round(b.memory_gb)} GB</dd></div>
        {b.price_per_hour > 0 && <div><dt>Price</dt><dd>about ${b.price_per_hour.toFixed(2)} an hour</dd></div>}
        {b.config.host && <div><dt>Address</dt><dd>{b.config.user ? `${b.config.user}@` : ""}{b.config.host}{b.config.port && b.config.port !== 22 ? `:${b.config.port}` : ""}</dd></div>}
      </dl>
      {b.notes.map((n) => <p key={n} className="note">{n}</p>)}
      {b.kind === "runpod" && <RunPodLimits b={b} onChanged={onChanged} />}
      {err && <div className="issue error">{err}</div>}
      {ok && <div className="issue note">Connected.</div>}
      {b.kind !== "local" && (
        <div className="row">
          <button disabled={busy} onClick={() => {
            setBusy(true); setErr(null); setOk(false);
            api.testBackend(b.id).then(() => { setOk(true); onChanged(); }).catch((e) => setErr(e.message)).finally(() => setBusy(false));
          }}>{busy ? "Testing…" : "Test connection"}</button>
          <button className="danger" onClick={() => confirm(`Remove ${b.name}?`) && api.deleteBackend(b.id).then(onChanged)}>Remove</button>
        </div>
      )}
    </div>
  );
}

function RunPodLimits({ b, onChanged }: { b: Backend; onChanged: () => void }) {
  const c = b.config;
  return (
    <div className="grid2">
      <div className="field">
        <label htmlFor={`gpu-${b.id}`}>GPU</label>
        <select id={`gpu-${b.id}`} value={c.gpu ?? ""} onChange={(e) => api.updateBackend(b.id, "runpod", b.name, { gpu: e.target.value }).then(onChanged)}>
          {(c.gpus ?? []).map((g: any) => <option key={g.id} value={g.id}>{g.name}, {g.memory_gb} GB, ${g.price.toFixed(2)}/hr</option>)}
        </select>
      </div>
      <div className="field">
        <label htmlFor={`hrs-${b.id}`}>Stop runs after (hours)</label>
        <input id={`hrs-${b.id}`} defaultValue={c.max_hours} inputMode="decimal"
          onBlur={(e) => +e.target.value > 0 && api.updateBackend(b.id, "runpod", b.name, { max_hours: +e.target.value }).then(onChanged)} />
      </div>
    </div>
  );
}

function SSHForm({ onDone }: { onDone: () => void }) {
  const [f, setF] = useState({ name: "", host: "", user: "", port: "22", key_path: "~/.ssh/id_ed25519", python: "python3" });
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: string, v: string) => setF({ ...f, [k]: v });
  return (
    <div className="card">
      <b>SSH machine</b>
      <p className="note">Runs connect with SSH and tunnel back to this app, so the machine doesn't need to reach this computer. Packages install on the first run.</p>
      {([
        ["name", "Name", "Such as Lab GPU box"],
        ["host", "Address", "A host name or IP address"],
        ["user", "User", "Leave empty to use your SSH config"],
        ["port", "Port", ""],
        ["key_path", "Private key", "The key SSH should use"],
        ["python", "Python on that machine", "Such as python3, or the path to a virtual environment's python"],
      ] as const).map(([k, label, help]) => (
        <div className="field" key={k}>
          <label htmlFor={`ssh-${k}`}>{label}</label>
          <input id={`ssh-${k}`} value={(f as any)[k]} onChange={(e) => set(k, e.target.value)} />
          {help && <small className="help">{help}</small>}
        </div>
      ))}
      {err && <div className="issue error">{err}</div>}
      <button className="primary" disabled={!f.host || busy} onClick={async () => {
        setBusy(true); setErr(null);
        try {
          const b = await api.addBackend("ssh", f.name || f.host, { ...f, port: +f.port || 22 });
          await api.testBackend(b.id).catch((e) => { throw new Error(`Saved, but the test failed: ${e.message}`); });
          onDone();
        } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
      }}>{busy ? "Connecting…" : "Add and test"}</button>
    </div>
  );
}

function RunPodForm({ onDone }: { onDone: () => void }) {
  const [key, setKey] = useState("");
  const [gpus, setGpus] = useState<{ id: string; name: string; memory_gb: number; price: number }[]>([]);
  const [gpu, setGpu] = useState("");
  const [maxHours, setMaxHours] = useState("4");
  const [maxPrice, setMaxPrice] = useState("");
  const [keyPath, setKeyPath] = useState("~/.ssh/id_ed25519");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <div className="card">
      <b>RunPod</b>
      <p className="note">Make an API key in RunPod's settings. It's kept in this app's library on this computer. The SSH key's public half (the .pub file next to it) is given to each rented machine.</p>
      <div className="field">
        <label htmlFor="rp-key">API key</label>
        <input id="rp-key" type="password" value={key} onChange={(e) => setKey(e.target.value)}
          onBlur={() => key && api.runpodGpus(key).then((g) => { setGpus(g); setGpu(g[0]?.id ?? ""); setErr(null); }).catch((e) => setErr(e.message))} />
      </div>
      {gpus.length > 0 && (
        <div className="field">
          <label htmlFor="rp-gpu">GPU</label>
          <select id="rp-gpu" value={gpu} onChange={(e) => setGpu(e.target.value)}>
            {gpus.map((g) => <option key={g.id} value={g.id}>{g.name}, {g.memory_gb} GB, ${g.price.toFixed(2)}/hr</option>)}
          </select>
        </div>
      )}
      <div className="grid2">
        <div className="field">
          <label htmlFor="rp-hours">Stop runs after (hours)</label>
          <input id="rp-hours" value={maxHours} onChange={(e) => setMaxHours(e.target.value)} inputMode="decimal" />
        </div>
        <div className="field">
          <label htmlFor="rp-price">Most per hour ($)</label>
          <input id="rp-price" value={maxPrice} onChange={(e) => setMaxPrice(e.target.value)} placeholder="No limit" inputMode="decimal" />
        </div>
      </div>
      <div className="field">
        <label htmlFor="rp-sshkey">SSH private key</label>
        <input id="rp-sshkey" value={keyPath} onChange={(e) => setKeyPath(e.target.value)} />
      </div>
      {err && <div className="issue error">{err}</div>}
      <button className="primary" disabled={!key || busy} onClick={() => {
        setBusy(true);
        api.addBackend("runpod", "RunPod", { api_key: key, gpu: gpu || undefined, gpus: gpus.length ? gpus : undefined,
          max_hours: +maxHours || 4, max_price: maxPrice ? +maxPrice : undefined, key_path: keyPath })
          .then(onDone).catch((e) => setErr(e.message)).finally(() => setBusy(false));
      }}>Add RunPod</button>
    </div>
  );
}
