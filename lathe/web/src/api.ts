export interface BackendInfo {
  id: string
  name: string
  driver: string
  available: boolean
  vram_gb: number
  hourly_usd: number
  status: string
  notes: string
}

export interface WorkerRecord {
  id: string
  name: string
  driver: string
  gpu_name: string
  vram_gb: number
  status: string
  current_run_id: string | null
  last_seen: string
}

export interface HardwareProfile {
  chip: string
  arch: string
  os_version: string
  total_memory_gb: number
  usable_metal_gb: number
  mlx_available: boolean
  mlx_device: string
  backends: BackendInfo[]
  connected_workers?: WorkerRecord[]
}

export interface CompatibleOp {
  op_id: string
  label: string
  modality?: string
  description: string
  produces: string
}

export interface Artifact {
  id: string
  name: string
  category: 'Architecture' | 'Weights' | 'Dataset' | 'Tokenizer' | 'Analysis' | 'Endpoint'
  subtype: string
  modality: string
  format: string
  uri: string
  size_bytes: number
  metadata: Record<string, any>
  parent_ids: string[]
  created_at: string
  compatible_ops?: CompatibleOp[]
}

export interface RunRecord {
  id: string
  name: string
  experiment: string
  notes: string
  starred: boolean
  tags: string[]
  operation: string
  status: string
  driver: string
  spec: Record<string, any>
  output_artifact_id: string | null
  error: string | null
  diagnostics: Array<{
    severity: string
    code: string
    title: string
    message: string
    recommended_step?: number
  }>
  summary?: {
    steps: number
    latest_train_loss: number | null
    best_eval_loss: number | null
    perplexity: number | null
    avg_tps: number | null
    peak_memory_gb: number | null
  }
  created_at: string
  updated_at: string
}

export interface ExperimentGroup {
  name: string
  run_count: number
  running_count: number
  best_eval_loss: number | null
  best_train_loss: number | null
  updated_at: string
  runs: RunRecord[]
}

export interface MetricPoint {
  run_id: string
  step: number
  train_loss: number | null
  eval_loss: number | null
  learning_rate: number | null
  grad_norm: number | null
  tokens_per_sec: number | null
  memory_gb: number | null
  sample_output: string | null
  created_at: string
}

export interface TraceRecord {
  id: string
  model_artifact_id: string
  prompt: string
  response: string
  ttft_ms: number
  latency_ms: number
  tokens_generated: number
  flagged: boolean
  flag_reason: string | null
  created_at: string
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: init?.body instanceof FormData ? undefined : { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body.detail) msg = String(body.detail)
    } catch {
      // ignore
    }
    throw new Error(msg)
  }
  return res.json()
}

export const api = {
  getHardware: () => req<HardwareProfile>('/api/hardware'),
  getModalities: () => req<any[]>('/api/modalities'),
  getAdvisor: () => req<Record<string, Record<string, string>>>('/api/advisor'),
  estimate: (body: Record<string, any>) =>
    req<Record<string, any>>('/api/estimate', { method: 'POST', body: JSON.stringify(body) }),
  listArtifacts: (category?: string) =>
    req<Artifact[]>(`/api/artifacts${category && category !== 'all' ? `?category=${encodeURIComponent(category)}` : ''}`),
  previewArtifact: (id: string) => req<Record<string, any>>(`/api/artifacts/${id}/preview`),
  createCorpus: (name: string, text: string) =>
    req<Artifact>('/api/artifacts/corpus', { method: 'POST', body: JSON.stringify({ name, text }) }),
  createSft: (name: string, jsonl_text: string) =>
    req<Artifact>('/api/artifacts/sft', { method: 'POST', body: JSON.stringify({ name, jsonl_text }) }),
  createPreferencePairs: (name: string, jsonl_text: string) =>
    req<Artifact>('/api/artifacts/preference-pairs', { method: 'POST', body: JSON.stringify({ name, jsonl_text }) }),
  createRlPrompts: (name: string, jsonl_text: string) =>
    req<Artifact>('/api/artifacts/rl-prompts', { method: 'POST', body: JSON.stringify({ name, jsonl_text }) }),
  importHfDataset: (body: Record<string, any>) =>
    req<Artifact>('/api/artifacts/hf-dataset', { method: 'POST', body: JSON.stringify(body) }),
  createSyntheticDataset: (body: Record<string, any>) =>
    req<Artifact>('/api/datasets/synthetic', { method: 'POST', body: JSON.stringify(body) }),
  generateSeedPrompts: (body: Record<string, any>) =>
    req<{ prompts: string[]; count: number }>('/api/datasets/generate-prompts', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  uploadDatasetFile: (name: string, subtype: string, file: File) => {
    const fd = new FormData()
    fd.append('name', name)
    fd.append('subtype', subtype)
    fd.append('file', file)
    return req<Artifact>('/api/artifacts/upload', { method: 'POST', body: fd })
  },
  createArchitecture: (cfg: Record<string, any>) =>
    req<Artifact>('/api/artifacts/architecture', { method: 'POST', body: JSON.stringify(cfg) }),
  registerHfModel: (body: Record<string, any>) =>
    req<Artifact>('/api/artifacts/hf-model', { method: 'POST', body: JSON.stringify(body) }),
  createTokenizer: (name: string, corpus_artifact_id: string, vocab_size: number) =>
    req<Artifact>('/api/artifacts/tokenizer', {
      method: 'POST',
      body: JSON.stringify({ name, corpus_artifact_id, vocab_size }),
    }),
  mergeWeights: (body: Record<string, any>) =>
    req<Artifact>('/api/weights/merge', { method: 'POST', body: JSON.stringify(body) }),
  getGraph: () => req<{ nodes: any[]; edges: any[] }>('/api/graph'),
  launchJob: (spec: Record<string, any>) =>
    req<RunRecord>('/api/jobs', { method: 'POST', body: JSON.stringify(spec) }),
  launchSweep: (base_spec: Record<string, any>, sweep_param: string, sweep_values: any[]) =>
    req<RunRecord[]>('/api/jobs/sweep', {
      method: 'POST',
      body: JSON.stringify({ base_spec, sweep_param, sweep_values }),
    }),
  renderYaml: (spec: Record<string, any>) =>
    req<{ yaml: string }>('/api/jobs/yaml', { method: 'POST', body: JSON.stringify(spec) }),
  listExperiments: () => req<ExperimentGroup[]>('/api/experiments'),
  compareRuns: (run_ids: string[]) =>
    req<{ runs: any[]; diff_keys: string[]; same_keys: string[] }>('/api/experiments/compare', {
      method: 'POST',
      body: JSON.stringify({ run_ids }),
    }),
  patchRun: (id: string, body: Record<string, any>) =>
    req<RunRecord>(`/api/runs/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  arenaCompare: (body: Record<string, any>) =>
    req<{ model_a: string; model_b: string; rows: any[] }>('/api/arena/compare', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  listRuns: () => req<RunRecord[]>('/api/runs'),
  getRun: (id: string) => req<{ run: RunRecord; metrics: MetricPoint[] }>(`/api/runs/${id}`),
  cancelRun: (id: string) => req<{ cancelled_requested: boolean }>(`/api/runs/${id}/cancel`, { method: 'POST' }),

  // Interpretability
  runLogitLens: (artifact_id: string, prompt: string, top_k = 5) =>
    req<Record<string, any>>('/api/interp/logit-lens', {
      method: 'POST',
      body: JSON.stringify({ artifact_id, prompt, top_k }),
    }),
  captureActivations: (weights_artifact_id: string, corpus_artifact_id: string, layer_idx: number) =>
    req<Artifact>('/api/interp/capture-activations', {
      method: 'POST',
      body: JSON.stringify({ weights_artifact_id, corpus_artifact_id, layer_idx }),
    }),
  runSteer: (weights_artifact_id: string, sae_artifact_id: string, prompt: string, clamps: Record<string, number>) =>
    req<Record<string, any>>('/api/interp/steer', {
      method: 'POST',
      body: JSON.stringify({ weights_artifact_id, sae_artifact_id, prompt, clamps }),
    }),
  synthesizeDpo: (
    weights_artifact_id: string,
    sae_artifact_id: string,
    dataset_name: string,
    prompts: string[],
    clamps: Record<string, number>
  ) =>
    req<Artifact>('/api/interp/synthesize-dpo', {
      method: 'POST',
      body: JSON.stringify({ weights_artifact_id, sae_artifact_id, dataset_name, prompts, clamps }),
    }),
  queryVlm: (artifact_id: string, question: string, sample_index = 0) =>
    req<Record<string, any>>('/api/interp/vlm-attribution', {
      method: 'POST',
      body: JSON.stringify({ artifact_id, question, sample_index }),
    }),

  // Eval, Serving, Export
  runEval: (weights_artifact_id: string, prompts: any[], corpus_artifact_id?: string | null) =>
    req<Artifact>('/api/evaluate', {
      method: 'POST',
      body: JSON.stringify({ weights_artifact_id, prompts, corpus_artifact_id: corpus_artifact_id || null }),
    }),
  exportWeights: (artifact_id: string, target_format: string) =>
    req<Record<string, any>>('/api/export', {
      method: 'POST',
      body: JSON.stringify({ artifact_id, target_format }),
    }),
  chatComplete: (
    model: string,
    messagesOrPrompt: string | Array<{ role: string; content: string }>,
    max_tokens = 80,
    temperature = 0.6,
    use_chat_template = false
  ) => {
    const messages =
      typeof messagesOrPrompt === 'string'
        ? [{ role: 'user', content: messagesOrPrompt }]
        : messagesOrPrompt
    return req<Record<string, any>>('/v1/chat/completions', {
      method: 'POST',
      body: JSON.stringify({ model, messages, max_tokens, temperature, use_chat_template }),
    })
  },
  generateImage: (model: string, prompt: string, num_steps = 16) =>
    req<Record<string, any>>('/v1/images/generations', {
      method: 'POST',
      body: JSON.stringify({ model, prompt, num_steps }),
    }),
  listTraces: () => req<TraceRecord[]>('/api/traces'),
  flagTrace: (id: string, flagged: boolean, reason?: string) =>
    req<Record<string, any>>(`/api/traces/${id}/flag`, {
      method: 'POST',
      body: JSON.stringify({ flagged, reason }),
    }),
  promoteTraces: (dataset_name: string) =>
    req<Artifact>('/api/traces/promote-to-dataset', {
      method: 'POST',
      body: JSON.stringify({ dataset_name }),
    }),

  // Remote Workers
  getWorkerToken: () => req<{ token: string }>('/api/workers/token'),
  listWorkers: () => req<WorkerRecord[]>('/api/workers'),
  getColabScript: (server_url: string, worker_name: string, connection_mode = 'tailscale_private') =>
    req<{ script: string }>('/api/workers/colab-script', {
      method: 'POST',
      body: JSON.stringify({ server_url, worker_name, connection_mode }),
    }),
  getModalScript: (spec: Record<string, any>, gpu: string, spend_cap_usd: number) =>
    req<{ script: string }>('/api/workers/modal-script', {
      method: 'POST',
      body: JSON.stringify({ spec, gpu, spend_cap_usd }),
    }),
}

export function formatBytes(bytes: number): string {
  if (!bytes) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  let val = bytes
  let i = 0
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024
    i++
  }
  return `${val.toFixed(i === 0 ? 0 : 1)} ${units[i]}`
}
