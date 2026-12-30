import { useEffect, useState } from 'react'
import { api, Artifact, WorkerRecord } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

export type TrainMode = 'pt' | 'chat_sft' | 'ft' | 'dpo' | 'grpo' | 'image_dit' | 'vlm'

interface Props {
  initialMode: TrainMode
  artifacts: Artifact[]
  advisor: Record<string, Record<string, string>>
  workers: WorkerRecord[]
  onRunLaunched: (runId: string) => void
  onToast: (msg: string) => void
}

export default function TrainStudio({ initialMode, artifacts, advisor, workers, onRunLaunched, onToast }: Props) {
  const [mode, setMode] = useState<TrainMode>(initialMode)
  useEffect(() => setMode(initialMode), [initialMode])

  const localCkpts = artifacts.filter((a) => a.category === 'Weights' && a.subtype === 'base_checkpoint')
  const hfRepos = artifacts.filter((a) => a.category === 'Weights' && (a.subtype === 'hf_repo' || a.subtype === 'base_checkpoint'))
  const archArts = artifacts.filter((a) => a.category === 'Architecture')
  const tokArts = artifacts.filter((a) => a.category === 'Tokenizer')
  const corpusArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'raw_corpus')
  const sftArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'sft_chat')
  const dpoArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'preference_pairs')
  const rlArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'rl_prompts')
  const imgArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'image_caption')
  const vlmArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'multimodal_vlm')

  const [runName, setRunName] = useState('nanochat-d6-pretrain')
  const [baseWeightsId, setBaseWeightsId] = useState('')
  const [archId, setArchId] = useState('')
  const [tokId, setTokId] = useState('')
  const [datasetId, setDatasetId] = useState('')

  const [optimizer, setOptimizer] = useState<'adamw' | 'muon'>('muon')
  const [method, setMethod] = useState<'qlora' | 'lora'>('qlora')
  const [loraRank, setLoraRank] = useState(16)
  const [beta, setBeta] = useState(0.15)
  const [groupSize, setGroupSize] = useState(4)
  const [lr, setLr] = useState(0.0008)
  const [steps, setSteps] = useState(60)
  const [batchSize, setBatchSize] = useState(8)
  const [seqLen, setSeqLen] = useState(128)
  const [backendId, setBackendId] = useState('local_mlx')
  const [advisorKey, setAdvisorKey] = useState<string>('pretrain')

  const [estimate, setEstimate] = useState<Record<string, any> | null>(null)
  const [yamlText, setYamlText] = useState('')
  const [showYaml, setShowYaml] = useState(false)
  const [preview, setPreview] = useState<Record<string, any> | null>(null)
  const [launching, setLaunching] = useState(false)

  useEffect(() => {
    setPreview(null)
    if (mode === 'pt') {
      const nc = archArts.find((a) => a.name.includes('nanochat')) || archArts[0]
      setArchId(nc?.id || '')
      setTokId(tokArts[0]?.id || '')
      setDatasetId(corpusArts[0]?.id || '')
      setLr(0.0008); setSteps(60); setBatchSize(8); setSeqLen(128); setAdvisorKey('pretrain'); setRunName('nanochat-d6-pretrain')
    } else if (mode === 'chat_sft') {
      setBaseWeightsId(localCkpts[0]?.id || '')
      setDatasetId(sftArts[0]?.id || '')
      setLr(0.0002); setSteps(40); setAdvisorKey('pretrain'); setRunName('nanochat-stage2-chat')
    } else if (mode === 'ft') {
      setBaseWeightsId(hfRepos[0]?.id || '')
      setDatasetId(sftArts[0]?.id || '')
      setLr(0.0002); setSteps(40); setBatchSize(2); setSeqLen(256); setAdvisorKey(method); setRunName('qwen-lora-01')
    } else if (mode === 'dpo') {
      setBaseWeightsId(localCkpts[0]?.id || '')
      setDatasetId(dpoArts[0]?.id || '')
      setLr(0.0001); setSteps(24); setAdvisorKey('dpo'); setRunName('aligned-dpo-01')
    } else if (mode === 'grpo') {
      setBaseWeightsId(localCkpts[0]?.id || '')
      setDatasetId(rlArts[0]?.id || '')
      setLr(0.0001); setSteps(20); setAdvisorKey('grpo'); setRunName('verifiable-grpo-01')
    } else if (mode === 'image_dit') {
      setDatasetId(imgArts[0]?.id || '')
      setLr(0.002); setSteps(80); setBatchSize(16); setAdvisorKey('image_dit'); setRunName('icons-flow-01')
    } else if (mode === 'vlm') {
      setDatasetId(vlmArts[0]?.id || '')
      setLr(0.003); setSteps(60); setBatchSize(16); setAdvisorKey('vlm'); setRunName('shapes-vlm-01')
    }
  }, [mode, artifacts.length])

  function buildJobSpec() {
    const compute = { driver: backendId }
    if (mode === 'pt') {
      return {
        api_version: 'lathe/v1', operation: 'pretrain', name: runName,
        inputs: { architecture: archId, dataset: datasetId, tokenizer: tokId },
        hyperparams: { steps, batch_size: batchSize, seq_len: seqLen, learning_rate: lr, optimizer, eval_every: Math.max(10, Math.floor(steps / 4)), sample_prompt: 'Machine learning models' },
        compute, outputs: { format: ['safetensors'] },
      }
    }
    if (mode === 'chat_sft') {
      return {
        api_version: 'lathe/v1', operation: 'chat_sft', name: runName,
        inputs: { base_weights: baseWeightsId, dataset: datasetId },
        hyperparams: { steps, learning_rate: lr, optimizer, eval_every: Math.max(5, Math.floor(steps / 4)) },
        compute, outputs: { format: ['safetensors'] },
      }
    }
    if (mode === 'ft') {
      return {
        api_version: 'lathe/v1', operation: 'finetune_lora', name: runName,
        inputs: { base_weights: baseWeightsId, dataset: datasetId },
        hyperparams: { method, lora_rank: loraRank, steps, batch_size: batchSize, max_seq_length: seqLen, learning_rate: lr, num_layers: 8, eval_every: Math.max(10, Math.floor(steps / 4)) },
        compute, outputs: { format: ['safetensors'] },
      }
    }
    if (mode === 'dpo') {
      return {
        api_version: 'lathe/v1', operation: 'dpo_align', name: runName,
        inputs: { base_weights: baseWeightsId, dataset: datasetId },
        hyperparams: { steps, beta, learning_rate: lr },
        compute, outputs: { format: ['safetensors'] },
      }
    }
    if (mode === 'grpo') {
      return {
        api_version: 'lathe/v1', operation: 'grpo_rlvr', name: runName,
        inputs: { base_weights: baseWeightsId, dataset: datasetId },
        hyperparams: { steps, group_size: groupSize, kl_beta: 0.04, learning_rate: lr },
        compute, outputs: { format: ['safetensors'] },
      }
    }
    if (mode === 'image_dit') {
      return {
        api_version: 'lathe/v1', operation: 'train_image_dit', name: runName,
        inputs: { dataset: datasetId },
        hyperparams: { steps, batch_size: batchSize, learning_rate: lr, hidden_dim: 384 },
        compute, outputs: { format: ['safetensors'] },
      }
    }
    return {
      api_version: 'lathe/v1', operation: 'train_vlm', name: runName,
      inputs: { dataset: datasetId },
      hyperparams: { steps, batch_size: batchSize, learning_rate: lr },
      compute, outputs: { format: ['safetensors'] },
    }
  }

  useEffect(() => {
    const selW = hfRepos.find((a) => a.id === baseWeightsId)
    const paramsM = mode === 'ft' ? selW?.metadata?.param_count_millions || 1500 : mode === 'image_dit' || mode === 'vlm' ? 1.5 : 8.0
    api.estimate({
      operation: mode === 'ft' ? 'finetune_lora' : 'pretrain',
      param_count_millions: paramsM, method, lora_rank: loraRank, batch_size: batchSize, seq_len: seqLen, steps, backend_id: backendId,
    }).then(setEstimate).catch(() => {})
    api.renderYaml(buildJobSpec()).then((r) => setYamlText(r.yaml)).catch(() => {})
  }, [mode, baseWeightsId, archId, tokId, datasetId, optimizer, method, loraRank, beta, groupSize, lr, steps, batchSize, seqLen, backendId, runName])

  async function togglePreview() {
    if (preview) { setPreview(null); return }
    if (!datasetId) return
    try { setPreview(await api.previewArtifact(datasetId)) } catch (e: any) { onToast(e.message) }
  }

  async function launch() {
    if ((mode === 'chat_sft' || mode === 'dpo' || mode === 'grpo') && !baseWeightsId) {
      onToast('Run LLM Pretrain first (takes ~5 seconds on M2 Max) so you have a base checkpoint to Chat-SFT or align!')
      return
    }
    setLaunching(true)
    try {
      const run = await api.launchJob(buildJobSpec())
      onToast(
        run.status === 'queued_remote'
          ? `Queued remote run "${run.name}" for ${backendId}! Your connected Tailscale/Colab worker will claim it automatically.`
          : `Started real MLX ${run.operation} run "${run.name}"!`
      )
      onRunLaunched(run.id)
    } catch (e: any) {
      onToast(`Launch failed: ${e.message}`)
    } finally {
      setLaunching(false)
    }
  }

  const activeAdvice = advisor[advisorKey] || advisor['pretrain'] || {}
  const activeDatasetList =
    mode === 'pt' ? corpusArts : mode === 'chat_sft' || mode === 'ft' ? sftArts : mode === 'dpo' ? dpoArts : mode === 'grpo' ? rlArts : mode === 'image_dit' ? imgArts : vlmArts

  return (
    <div className="space-y-4">
      <TabGuide
        title="Train Studio"
        summary="Run real training on your Apple M2 Max via MLX, or dispatch to a remote Colab/CUDA worker."
        bullets={[
          'Nanochat Recipe: (1) Run "LLM Pretrain" with nanochat-d6-mini + Muon optimizer → (2) Run "Chat SFT (Lathe)" on your pretrained checkpoint with an SFT or Synthetic dataset → (3) Chat with it in Tab 5!',
          'Open Models: Use "HF LoRA/QLoRA" to fine-tune Qwen2.5/Llama-3.2 locally.',
          'Post-Training: Use DPO (chosen vs. rejected pairs) or GRPO/RLVR (automatic verifiable rewards) to sharpen behavior.',
        ]}
      />

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-base">Train Studio — All Modalities &amp; Nanochat Stages</h2>
            <p className="text-xs text-zinc-400">Click any `?` for plain-English explanations before launching.</p>
          </div>
          <button onClick={() => setShowYaml(!showYaml)} className="px-3 py-1.5 rounded-lg border bg-zinc-950 text-zinc-300 border-zinc-800 text-xs cursor-pointer">
            {showYaml ? 'Hide lathe.yaml' : 'View lathe.yaml'}
          </button>
        </div>

        <div className="flex flex-wrap gap-1.5 text-xs">
          {(
            [
              ['pt', '1. LLM Pretrain', 'pretrain'],
              ['chat_sft', '2. Chat SFT (Lathe)', 'chat_sft'],
              ['ft', 'HF LoRA / QLoRA', 'lora'],
              ['dpo', 'DPO Align', 'dpo'],
              ['grpo', 'GRPO / RLVR', 'grpo'],
              ['image_dit', 'Image Flow', 'image_dit'],
              ['vlm', 'Multimodal VLM', 'vlm'],
            ] as const
          ).map(([k, lbl, tip]) => (
            <div key={k} className="inline-flex items-center">
              <button
                onClick={() => setMode(k)}
                className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer ${
                  mode === k ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800 hover:bg-zinc-800'
                }`}
              >
                {lbl}
              </button>
              {mode === k && <HelpTip term={tip} />}
            </div>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 text-xs">
        <div className="lg:col-span-7 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="font-medium">Run Name</span>
              <input value={runName} onChange={(e) => setRunName(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            </label>
            <label className="space-y-1">
              <span className="font-medium">Training Steps</span>
              <input type="number" min={5} max={5000} value={steps} onChange={(e) => setSteps(Number(e.target.value))} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            </label>
          </div>

          {mode === 'pt' && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
              <label className="space-y-1">
                <span className="font-medium">Architecture Blueprint</span>
                <select value={archId} onChange={(e) => setArchId(e.target.value)} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800">
                  {archArts.map((a) => <option key={a.id} value={a.id}>{a.name} ({a.metadata.n_layers}L / {a.metadata.mlp_type || 'swiglu'})</option>)}
                </select>
              </label>
              <label className="space-y-1">
                <span className="font-medium">Tokenizer (BPE) <HelpTip term="bpe" /></span>
                <select value={tokId} onChange={(e) => setTokId(e.target.value)} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800">
                  {tokArts.map((a) => <option key={a.id} value={a.id}>{a.name} (vocab {a.metadata.vocab_size})</option>)}
                </select>
              </label>
            </div>
          )}

          {(mode === 'chat_sft' || mode === 'ft' || mode === 'dpo' || mode === 'grpo') && (
            <div className="space-y-2 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
              <span className="font-medium">Starting Base Checkpoint</span>
              <select value={baseWeightsId} onChange={(e) => setBaseWeightsId(e.target.value)} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800 font-mono">
                {(mode === 'ft' ? hfRepos : localCkpts).map((a) => (
                  <option key={a.id} value={a.id}>{a.name} ({a.subtype})</option>
                ))}
                {(mode === 'chat_sft' || mode === 'dpo' || mode === 'grpo') && localCkpts.length === 0 && (
                  <option value="">No local pretrained checkpoint yet — run LLM Pretrain first!</option>
                )}
              </select>
              {mode === 'ft' && (
                <div className="flex gap-2 pt-1">
                  {(['qlora', 'lora'] as const).map((m) => (
                    <button key={m} type="button" onClick={() => { setMethod(m); setAdvisorKey(m) }} className={`flex-1 py-1.5 rounded-lg border font-medium cursor-pointer ${method === m ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-900 text-zinc-300 border-zinc-800'}`}>
                      {m === 'qlora' ? 'QLoRA 4-bit' : 'LoRA 16-bit'}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Dataset Selector */}
          <div className="space-y-2 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
            <div className="flex items-center justify-between">
              <span className="font-medium">Dataset Artifact</span>
              <button type="button" onClick={togglePreview} className="text-indigo-400 hover:underline cursor-pointer">
                {preview ? 'Hide preview' : 'Preview samples'}
              </button>
            </div>
            <select value={datasetId} onChange={(e) => { setDatasetId(e.target.value); setPreview(null) }} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800">
              {activeDatasetList.map((a) => <option key={a.id} value={a.id}>{a.name} ({a.metadata.num_rows} rows)</option>)}
            </select>
            {preview && (
              <div className="p-2.5 rounded-lg bg-zinc-900 border border-zinc-800 space-y-2">
                {preview.is_visual ? (
                  <div className="flex flex-wrap gap-2">
                    {(preview.rows || []).map((r: any, idx: number) => (
                      <div key={idx} className="p-1.5 rounded bg-zinc-950 border border-zinc-800 text-center space-y-1">
                        <img src={`data:image/png;base64,${r.b64}`} alt={r.caption || r.answer} className="w-14 h-14 mx-auto rounded" style={{ imageRendering: 'pixelated' }} />
                        <div className="text-[10px] text-zinc-300 max-w-[90px] truncate">{r.caption || `${r.question} → ${r.answer}`}</div>
                      </div>
                    ))}
                  </div>
                ) : (
                  (preview.rows || []).slice(0, 2).map((row: any, idx: number) => (
                    <pre key={idx} className="p-2 rounded bg-zinc-950 text-zinc-300 overflow-x-auto font-mono text-[11px]">{JSON.stringify(row, null, 2)}</pre>
                  ))
                )}
              </div>
            )}
          </div>

          {/* Optimizer & Hyperparams */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
            <label className="space-y-1">
              <span>Learning Rate</span>
              <input type="number" step="0.0001" value={lr} onChange={(e) => setLr(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" />
            </label>
            {(mode === 'pt' || mode === 'chat_sft') && (
              <label className="space-y-1">
                <span>Optimizer <HelpTip term="muon" /></span>
                <select value={optimizer} onChange={(e) => setOptimizer(e.target.value as any)} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800">
                  <option value="muon">Muon + AdamW (Nanochat)</option>
                  <option value="adamw">AdamW (Standard)</option>
                </select>
              </label>
            )}
            {mode === 'ft' && (
              <label className="space-y-1">
                <span>LoRA Rank (r) <HelpTip term="lora" /></span>
                <select value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono">
                  {[8, 16, 32, 64].map((r) => <option key={r} value={r}>r = {r}</option>)}
                </select>
              </label>
            )}
            {mode === 'dpo' && (
              <label className="space-y-1">
                <span>DPO Beta (β) <HelpTip term="dpo" /></span>
                <input type="number" step="0.05" value={beta} onChange={(e) => setBeta(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" />
              </label>
            )}
            {mode === 'grpo' && (
              <label className="space-y-1">
                <span>Group Size (G) <HelpTip term="grpo" /></span>
                <input type="number" min={2} max={16} value={groupSize} onChange={(e) => setGroupSize(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" />
              </label>
            )}
            {(mode === 'pt' || mode === 'ft' || mode === 'image_dit' || mode === 'vlm') && (
              <label className="space-y-1">
                <span>Batch Size</span>
                <input type="number" min={1} max={64} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" />
              </label>
            )}
          </div>

          {/* Compute Backend */}
          <div className="space-y-2 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
            <span className="font-medium">Compute Backend <HelpTip term="tailscale" /></span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <button type="button" onClick={() => setBackendId('local_mlx')} className={`p-2.5 rounded-lg border text-left cursor-pointer ${backendId === 'local_mlx' ? 'bg-indigo-600/20 border-indigo-500' : 'bg-zinc-900 border-zinc-800 text-zinc-400'}`}>
                <div className="font-semibold text-zinc-100">Local Apple Silicon (MLX)</div>
                <div className="text-zinc-400">Runs immediately on M2 Max · $0</div>
              </button>
              <button type="button" onClick={() => setBackendId('colab_worker')} className={`p-2.5 rounded-lg border text-left cursor-pointer ${backendId === 'colab_worker' ? 'bg-indigo-600/20 border-indigo-500' : 'bg-zinc-900 border-zinc-800 text-zinc-400'}`}>
                <div className="font-semibold text-zinc-100">Remote Tailscale / Colab Worker ({workers.length} online)</div>
                <div className="text-zinc-400">Queues job for your Colab / CUDA GPU</div>
              </button>
            </div>
          </div>
        </div>

        {/* Right: Pre-Flight + Advisor + YAML */}
        <div className="lg:col-span-5 space-y-4">
          {estimate && (
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-semibold text-sm">Pre-Flight Hardware Check</h3>
                <span className={`px-2 py-0.5 rounded font-medium ${estimate.fits ? 'bg-emerald-500/20 text-emerald-300' : 'bg-red-500/20 text-red-300'}`}>
                  {estimate.fits ? 'Fits Memory' : 'Exceeds Memory'}
                </span>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between">
                  <span className="text-zinc-400">Est. GPU / Metal Memory</span>
                  <span className="font-mono">{estimate.estimated_memory_gb} / {estimate.budget_memory_gb} GB</span>
                </div>
                <div className="w-full h-2.5 rounded-full bg-zinc-950 border border-zinc-800 overflow-hidden">
                  <div className={`h-full rounded-full ${estimate.fits ? 'bg-emerald-500' : 'bg-red-500'}`} style={{ width: `${Math.min(100, estimate.utilization_pct)}%` }} />
                </div>
                <p className="text-zinc-400 pt-1">{estimate.recommendation}</p>
              </div>
              <button disabled={launching} onClick={launch} className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
                {launching ? 'Launching...' : backendId === 'colab_worker' ? 'Queue Job for Remote Worker →' : 'Launch Real Training Run →'}
              </button>
            </div>
          )}

          <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-2">
            <h3 className="font-semibold text-sm text-indigo-300">Plain-English Advisor: {activeAdvice.title || advisorKey}</h3>
            <p className="text-zinc-200 leading-relaxed">{activeAdvice.detail || activeAdvice.summary}</p>
            {activeAdvice.when_to_change && (
              <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 text-zinc-300">
                <strong className="text-zinc-400">When to change: </strong>{activeAdvice.when_to_change}
              </div>
            )}
            {activeAdvice.code_hint && (
              <pre className="p-2 rounded bg-zinc-950 border border-zinc-800 font-mono text-[11px] text-emerald-300 overflow-x-auto">{activeAdvice.code_hint}</pre>
            )}
          </div>

          {showYaml && (
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-2">
              <div className="flex justify-between">
                <h3 className="font-semibold text-sm">Escape Hatch: <code>lathe.yaml</code></h3>
                <button onClick={() => { navigator.clipboard?.writeText(yamlText); onToast('Copied lathe.yaml!') }} className="text-indigo-400 cursor-pointer">Copy</button>
              </div>
              <pre className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 font-mono text-[11px] text-zinc-300 overflow-x-auto">{yamlText}</pre>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
