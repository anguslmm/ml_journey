// Thin typed wrappers around the control server's API.

export type Block = {
  id: string;
  type: string;
  name: string;
  family: string | null;
  attrs: Record<string, any>;
  source: Record<string, any>;
  path: string | null;
  created_at: string;
  summary: string;
};

export type Choice = { value: any; label: string; help: string };
export type Setting = {
  key: string;
  label: string;
  kind: "choice" | "int" | "float" | "bool" | "text" | "lines" | "code";
  default: any;
  help: string;
  choices: Choice[];
  min: number | null;
  max: number | null;
  advanced: boolean;
};
export type Slot = { name: string; label: string; accepts: string[]; help: string; optional: boolean };
export type StepInfo = { kind: string; label: string; summary: string; slots: Slot[]; settings: Setting[]; makes: string[] };
export type Issue = { level: "error" | "warning" | "note"; message: string; where: string | null };
export type Estimate = {
  params: number | null;
  trainable_params: number | null;
  memory_gb: number | null;
  seconds: number | null;
  tokens: number | null;
  cost: number | null;
  assumptions: string[];
};
export type Plan = { summary: string; issues: Issue[]; estimate: Estimate; settings: Record<string, any>; outputs: string[]; ok: boolean };
export type Run = {
  id: string;
  step: string;
  inputs: Record<string, string>;
  settings: Record<string, any>;
  backend: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  error: string | null;
  outputs: string[];
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
};
export type RunEvent = { id: number; kind: string; data: any; at: string };
export type Backend = {
  id: string;
  name: string;
  device: string;
  device_name: string;
  memory_gb: number;
  peak_tflops: number;
  capabilities: string[];
  price_per_hour: number;
  notes: string[];
  kind: string;
  config: Record<string, any>;
};
export type BlockUse = { step: string; label: string; slot: string; slot_label: string; summary: string; reason: string | null };
export type Workspace = { id: string; name: string; graph: Graph; updated_at: string };

// The saved shape of a workspace graph.
export type GraphNode =
  | { id: string; kind: "block"; blockId: string; x: number; y: number }
  | { id: string; kind: "step"; step: string; settings: Record<string, any>; runId?: string; backend?: string; x: number; y: number };
export type GraphEdge = { id: string; source: string; target: string; slot: string };
export type Graph = { nodes: GraphNode[]; edges: GraphEdge[] };

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      const d = j.detail;
      msg = typeof d === "string" ? d : d?.message ?? (Array.isArray(d) ? d.map((x: any) => x.msg).join("; ") : msg);
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return r.json();
}

export const api = {
  blocks: () => call<Block[]>("GET", "/api/blocks"),
  block: (id: string) => call<Block>("GET", `/api/blocks/${id}`),
  renameBlock: (id: string, name: string) => call<Block>("PATCH", `/api/blocks/${id}`, { name }),
  deleteBlock: (id: string) => call<{ ok: boolean }>("DELETE", `/api/blocks/${id}`),
  preview: (id: string) => call<{ rows?: any[]; samples?: any[]; files?: string[] }>("GET", `/api/blocks/${id}/preview`),
  uses: (id: string) => call<BlockUse[]>("GET", `/api/blocks/${id}/uses`),
  upload: (file: File, name: string) => {
    const f = new FormData();
    f.append("file", file);
    f.append("name", name);
    return call<Block>("POST", "/api/blocks/upload", f);
  },
  newArchitecture: (a: Record<string, any>) => call<Block>("POST", "/api/blocks/architecture", a),
  describeArchitecture: (a: Record<string, any>) => call<any>("POST", "/api/architecture/describe", a),
  steps: () => call<StepInfo[]>("GET", "/api/steps"),
  describeStep: (kind: string, inputs: Record<string, string>) => call<StepInfo>("POST", `/api/steps/${kind}/describe`, inputs),
  plan: (step: string, inputs: Record<string, string>, settings: Record<string, any>, backend = "local") =>
    call<Plan>("POST", "/api/plan", { step, inputs, settings, backend }),
  startRun: (step: string, inputs: Record<string, string>, settings: Record<string, any>, backend = "local") =>
    call<Run>("POST", "/api/runs", { step, inputs, settings, backend }),
  runs: () => call<Run[]>("GET", "/api/runs"),
  run: (id: string) => call<Run>("GET", `/api/runs/${id}`),
  events: (id: string, after: number) => call<RunEvent[]>("GET", `/api/runs/${id}/events?after=${after}`),
  cancel: (id: string) => call<{ ok: boolean }>("POST", `/api/runs/${id}/cancel`),
  newGrader: (name: string, code: string) => call<Block>("POST", "/api/blocks/grader", { name, code }),
  compare: (dataId: string) => call<Block[]>("GET", `/api/reports/compare?data_id=${dataId}`),
  meta: () => call<{ grader_example: string }>("GET", "/api/meta"),
  endpoint: (id: string) => call<any>("GET", `/api/endpoints/${id}`),
  endpointStart: (id: string) => call<any>("POST", `/api/endpoints/${id}/start`),
  endpointStop: (id: string) => call<any>("POST", `/api/endpoints/${id}/stop`),
  endpointChat: (id: string, messages: { role: string; content: string | any[] }[]) => call<any>("POST", `/api/endpoints/${id}/chat`, { messages }),
  endpointRequests: (id: string) => call<any[]>("GET", `/api/endpoints/${id}/requests`),
  rateRequest: (id: string, rid: string, rating: number) => call<any>("POST", `/api/endpoints/${id}/requests/${rid}/rating`, { rating }),
  endpointToDataset: (id: string, only_good: boolean) => call<Block>("POST", `/api/endpoints/${id}/to-dataset`, { only_good }),
  inspectOpen: (id: string) => call<any>("POST", `/api/inspect/${id}/open`),
  inspectStatus: (id: string) => call<any>("GET", `/api/inspect/${id}`),
  inspectClose: (id: string) => call<any>("POST", `/api/inspect/${id}/close`),
  feature: (id: string, n: number) => call<any>("GET", `/api/blocks/${id}/features/${n}`),
  inspect: (id: string, what: string, body: Record<string, any>) => call<any>("POST", `/api/endpoints/${id}/inspect/${what}`, body),
  backends: () => call<Backend[]>("GET", "/api/backends"),
  addBackend: (kind: string, name: string, config: Record<string, any>) => call<Backend>("POST", "/api/backends", { kind, name, config }),
  updateBackend: (id: string, kind: string, name: string, config: Record<string, any>) =>
    call<Backend>("PUT", `/api/backends/${id}`, { kind, name, config }),
  deleteBackend: (id: string) => call<{ ok: boolean }>("DELETE", `/api/backends/${id}`),
  testBackend: (id: string) => call<Backend>("POST", `/api/backends/${id}/test`),
  runpodGpus: (api_key: string) => call<{ id: string; name: string; memory_gb: number; price: number }[]>("POST", "/api/runpod/gpus", { api_key }),
  workspaces: () => call<{ id: string; name: string; updated_at: string }[]>("GET", "/api/workspaces"),
  workspace: (id: string) => call<Workspace>("GET", `/api/workspaces/${id}`),
  createWorkspace: (name: string, graph: Graph) => call<Workspace>("POST", "/api/workspaces", { name, graph }),
  saveWorkspace: (id: string, name: string, graph: Graph) => call<Workspace>("PUT", `/api/workspaces/${id}`, { name, graph }),
};

// ---- formatting ----

export function human(n: number | null | undefined): string {
  if (n == null) return "?";
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e7) return `${Math.round(n / 1e6)}M`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}K`;
  return `${n}`;
}

export function duration(sec: number | null | undefined): string {
  if (sec == null || !isFinite(sec)) return "?";
  if (sec < 60) return `${Math.max(1, Math.round(sec))} sec`;
  if (sec < 3600) return `${Math.round(sec / 60)} min`;
  if (sec < 86400) return `${(sec / 3600).toFixed(1)} hours`;
  return `${(sec / 86400).toFixed(1)} days`;
}

const LABELS: Record<string, string> = {
  sae: "Features",
  dataset: "Dataset",
  tokenizer: "Tokenizer",
  architecture: "Architecture",
  weights: "Weights",
  adapter: "Adapter",
  grader: "Grader",
  report: "Report",
  endpoint: "Endpoint",
  activations: "Activations",
  detector: "Detector",
};
// Any type without a label still reads sensibly, so a new block type never breaks the app.
export const TYPE_LABEL: Record<string, string> = new Proxy(LABELS, {
  get: (o, k: string) => o[k] ?? (k.charAt(0).toUpperCase() + k.slice(1)),
});
