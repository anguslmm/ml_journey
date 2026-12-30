import { useEffect, useState } from 'react'
import { api, Artifact, ExperimentGroup, WorkerRecord } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

export type TrainMode = 'pt' | 'chat_sft' | 'ft' | 'dpo' | 'grpo' | 'image_dit' | 'vlm'

interface Props {
  initialMode: TrainMode
  clonedSpec?: Record<string, any> | null
  artifacts: Artifact[]
  advisor: Record<string, Record<string, string>>
  workers: WorkerRecord[]
  experiments: ExperimentGroup[]
  onRunLaunched: (runId: string) => void
  onToast: (msg: string) => void
}

export default function TrainStudio({
  initialMode,
  clonedSpec,
  artifacts,
  advisor,
  workers,
  experiments,
  onRunLaunched,
  onToast,
}: Props) {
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

  const [experiment, setExperiment] = useState('qwen-synthetic-exp')
  const [notes, setNotes] = useState('')
  const [runName, setRunName] = useState('run-01')
  const [baseWeightsId, setBaseWeightsId] = useState('')
  const [archId, setArchId] = useState('')
  const [tokId, setTokId] = useState('')
  const [datasetId, setDatasetId] = useState('')

  const [optimizer, setOptimizer] = useState<'adamw' | 'muon'>('muon')
  const [method, setMethod] = useState<'qlora' | 'lora'>('qlora')
  const [loraRank, setLoraRank] = useState(16)
  const [beta, setBeta] = useState(0.15)
  const [groupSize, setGroupSize] = useState(4)
  const [lr, setLr] = useState(0.0002)
  const [steps, setSteps] = useState(60)
  const [batchSize, setBatchSize] = useState(4)
  const [seqLen, setSeqLen] = useState(256)
  const [backendId, setBackendId] = useState('local_mlx')
  const [advisorKey, setAdvisorKey] = useState<string>('qlora')

  // Quick Sweep state
  const [sweepEnabled, setSweepEnabled] = useState(false)
  const [sweepParam, setSweepParam] = useState('learning_rate')
  const [sweepValuesText, setSweepValuesText] = useState('1e-4, 3e-4, 8e-4')

  const [estimate, setEstimate] = useState<Record<string, any> | null>(null)
  const [yamlText, setYamlText] = useState('')
  const [showYaml, setShowYaml] = useState(false)
  const [preview, setPreview] = useState<Record<string, any> | null>(null)
  const [launching, setLaunching] = useState(false)

  // Hydrate when user clicked "Clone & Tweak" from Experiments!
  useEffect(() => {
    if (!clonedSpec) return
    const op = clonedSpec.operation
    const opToMode: Record<string, TrainMode> = {
      pretrain: 'pt', chat_sft: 'chat_sft', finetune_lora: 'ft', dpo_align: 'dpo',
      grpo_rlvr: 'grpo', train_image_dit: 'image_dit', train_vlm: 'vlm',
    }
    if (opToMode[op]) setMode(opToMode[op])
    setExperiment(clonedSpec.experiment || 'default')
    setRunName(`${clonedSpec.name || 'run'}-v2`)
    setNotes(clonedSpec.notes || '')
    const inp = clonedSpec.inputs || {}
    if (inp.base_weights) setBaseWeightsId(inp.base_weights)
    if (inp.architecture) setArchId(inp.architecture)
    if (inp.tokenizer) setTokId(inp.tokenizer)
    if (inp.dataset) setDatasetId(inp.dataset)
    const hp = clonedSpec.hyperparams || {}
    if (hp.learning_rate) setLr(Number(hp.learning_rate))
    if (hp.steps) setSteps(Number(hp.steps))
    if (hp.batch_size) setBatchSize(Number(hp.batch_size))
    if (hp.lora_rank) setLoraRank(Number(hp.lora_rank))
    if (hp.optimizer) setOptimizer(hp.optimizer)
    if (hp.beta) setBeta(Number(hp.beta))
    if (hp.group_size) setGroupSize(Number(hp.group_size))
  }, [clonedSpec])

  useEffect(() => {
    if (clonedSpec) return
    setPreview(null)
    if (mode === 'pt') {
      const nc = archArts.find((a) => a.name.includes('nanochat')) || archArts[0]
      setArchId(nc?.id || ''); setTokId(tokArts[0]?.id || ''); setDatasetId(corpusArts[0]?.id || '')
      setLr(0.0008); setSteps(60); setBatchSize(8); setSeqLen(128); setAdvisorKey('pretrain'); setRunName('nanochat-d6-01'); setExperiment('nanochat-pretrain')
    } else if (mode === 'chat_sft') {
      setBaseWeightsId(localCkpts[0]?.id || ''); setDatasetId(sftArts[0]?.id || '')
      setLr(0.0002); setSteps(40); setAdvisorKey('pretrain'); setRunName('nanochat-chat-01'); setExperiment('nanochat-chat')
    } else if (mode === 'ft') {
      setBaseWeightsId(hfRepos[0]?.id || ''); setDatasetId(sftArts[0]?.id || '')
      setLr(0.0002); setSteps(40); setBatchSize(2); setSeqLen(256); setAdvisorKey(method); setRunName('qwen-lora-01'); setExperiment('qwen-synthetic-exp')
    } else if (mode === 'dpo') {
      setBaseWeightsId(localCkpts[0]?.id || ''); setDatasetId(dpoArts[0]?.id || '')
      setLr(0.0001); setSteps(24); setAdvisorKey('dpo'); setRunName('dpo-01'); setExperiment('dpo-alignment')
    } else if (mode === 'grpo') {
      setBaseWeightsId(localCkpts[0]?.id || ''); setDatasetId(rlArts[0]?.id || '')
      setLr(0.0001); setSteps(20); setAdvisorKey('grpo'); setRunName('grpo-01'); setExperiment('grpo-rlvr')
    } else if (mode === 'image_dit') {
      setDatasetId(imgArts[0]?.id || ''); setLr(0.002); setSteps(80); setBatchSize(16); setAdvisorKey('image_dit'); setRunName('icons-flow-01'); setExperiment('image-gen')
    } else if (mode === 'vlm') {
      setDatasetId(vlmArts[0]?.id || ''); setLr(0.003); setSteps(60); setBatchSize(16); setAdvisorKey('vlm'); setRunName('shapes-vlm-01'); setExperiment('multimodal-vlm')
    }
  }, [mode, artifacts.length])

  function buildJobSpec() {
    const compute = { driver: backendId }
    const common = { api_version: 'lathe/v1', name: runName, experiment: experiment || 'default', notes, compute, outputs: { format: ['safetensors'] } }
    if (mode === 'pt') {
      return { ...common, operation: 'pretrain', inputs: { architecture: archId, dataset: datasetId, tokenizer: tokId }, hyperparams: { steps, batch_size: batchSize, seq_len: seqLen, learning_rate: lr, optimizer, eval_every: Math.max(10, Math.floor(steps / 4)), sample_prompt: 'Machine learning models' } }
    }
    if (mode === 'chat_sft') {
      return { ...common, operation: 'chat_sft', inputs: { base_weights: baseWeightsId, dataset: datasetId }, hyperparams: { steps, learning_rate: lr, optimizer, eval_every: Math.max(5, Math.floor(steps / 4)) } }
    }
    if (mode === 'ft') {
      return { ...common, operation: 'finetune_lora', inputs: { base_weights: baseWeightsId, dataset: datasetId }, hyperparams: { method, lora_rank: loraRank, steps, batch_size: batchSize, max_seq_length: seqLen, learning_rate: lr, num_layers: 8, eval_every: Math.max(10, Math.floor(steps / 4)) } }
    }
    if (mode === 'dpo') {
      return { ...common, operation: 'dpo_align', inputs: { base_weights: baseWeightsId, dataset: datasetId }, hyperparams: { steps, beta, learning_rate: lr } }
    }
    if (mode === 'grpo') {
      return { ...common, operation: 'grpo_rlvr', inputs: { base_weights: baseWeightsId, dataset: datasetId }, hyperparams: { steps, group_size: groupSize, kl_beta: 0.04, learning_rate: lr } }
    }
    if (mode === 'image_dit') {
      return { ...common, operation: 'train_image_dit', inputs: { dataset: datasetId }, hyperparams: { steps, batch_size: batchSize, learning_rate: lr, hidden_dim: 384 } }
    }
    return { ...common, operation: 'train_vlm', inputs: { dataset: datasetId }, hyperparams: { steps, batch_size: batchSize, learning_rate: lr } }
  }

  useEffect(() => {
    const selW = hfRepos.find((a) => a.id === baseWeightsId)
    const paramsM = mode === 'ft' ? selW?.metadata?.param_count_millions || 1500 : mode === 'image_dit' || mode === 'vlm' ? 1.5 : 8.0
    api.estimate({
      operation: mode === 'ft' ? 'finetune_lora' : 'pretrain',
      param_count_millions: paramsM, method, lora_rank: loraRank, batch_size: batchSize, seq_len: seqLen, steps, backend_id: backendId,
    }).then(setEstimate).catch(() => {})
    api.renderYaml(buildJobSpec()).then((r) => setYamlText(r.yaml)).catch(() => {})
  }, [mode, baseWeightsId, archId, tokId, datasetId, optimizer, method, loraRank, beta, groupSize, lr, steps, batchSize, seqLen, backendId, runName, experiment, notes])

  async function launch() {
    if ((mode === 'chat_sft' || mode === 'dpo' || mode === 'grpo') && !baseWeightsId) {
      onToast('Run LLM Pretrain first so you have a base checkpoint to Chat-SFT or align!')
      return
    }
    setLaunching(true)
    try {
      const spec = buildJobSpec()
      if (sweepEnabled) {
        const vals = sweepValuesText.split(',').map((s) => s.trim()).filter(Boolean)
        const runs = await api.launchSweep(spec, sweepParam, vals)
        onToast(`Queued ${runs.length}-run sweep on "${sweepParam}" inside experiment "${spec.experiment}"!`)
        if (runs[0]) onRunLaunched(runs[0].id)
      } else {
        const run = await api.launchJob(spec)
        onToast(`Started "${run.name}" in experiment "${run.experiment}"!`)
        onRunLaunched(run.id)
      }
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
    <div className="space-y-4 text-xs">
      <TabGuide
        title="New Training Run or Quick Sweep"
        summary="Pick a training mode, group runs under an Experiment name, and optionally sweep one knob (e.g. learning rate or optimizer) sequentially."
        bullets={[
          'All runs with the same Experiment name group together in the Experiments Cockpit for instant curve overlays and auto-diff tables.',
          'Quick Sweep runs values sequentially on your M2 Max so jobs never collide in Metal memory.',
        ]}
      />

      {/* Clean Segmented Control for Training Mode */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex flex-wrap rounded-lg bg-zinc-900 border border-zinc-800 p-0.5">
          {(
            [
              ['ft', 'HF LoRA / QLoRA'],
              ['pt', 'Pretrain LLM'],
              ['chat_sft', 'Chat SFT (Lathe)'],
              ['dpo', 'DPO'],
              ['grpo', 'GRPO'],
              ['image_dit', 'Image Flow'],
              ['vlm', 'VLM'],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setMode(k)}
              className={`px-3 py-1.5 rounded-md font-medium cursor-pointer transition ${
                mode === k ? 'bg-zinc-800 text-white' : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
        <button onClick={() => setShowYaml(!showYaml)} className="text-indigo-400 hover:underline cursor-pointer">
          {showYaml ? 'Hide lathe.yaml' : 'View lathe.yaml'}
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
          {/* Experiment Metadata Row */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="space-y-1">
              <span className="text-zinc-400">Experiment Group</span>
              <input list="exp-list" value={experiment} onChange={(e) => setExperiment(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
              <datalist id="exp-list">{experiments.map((e) => <option key={e.name} value={e.name} />)}</datalist>
            </label>
            <label className="space-y-1">
              <span className="text-zinc-400">Run Name</span>
              <input value={runName} onChange={(e) => setRunName(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            </label>
            <label className="space-y-1">
              <span className="text-zinc-400">Steps</span>
              <input type="number" min={5} max={5000} value={steps} onChange={(e) => setSteps(Number(e.target.value))} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            </label>
          </div>

          <input
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Hypothesis / note for this run (optional — e.g. 'Testing Muon vs AdamW at lr=8e-4')"
            className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800"
          />

          {/* Inputs */}
          {mode === 'pt' && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
              <label className="space-y-1">
                <span className="text-zinc-400">Architecture Blueprint</span>
                <select value={archId} onChange={(e) => setArchId(e.target.value)} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800">
                  {archArts.map((a) => <option key={a.id} value={a.id}>{a.name} ({a.metadata.n_layers}L / {a.metadata.mlp_type || 'swiglu'})</option>)}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">BPE Tokenizer <HelpTip term="bpe" /></span>
                <select value={tokId} onChange={(e) => setTokId(e.target.value)} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800">
                  {tokArts.map((a) => <option key={a.id} value={a.id}>{a.name} (vocab {a.metadata.vocab_size})</option>)}
                </select>
              </label>
            </div>
          )}

          {(mode === 'chat_sft' || mode === 'ft' || mode === 'dpo' || mode === 'grpo') && (
            <div className="space-y-2 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
              <span className="text-zinc-400">Starting Base Checkpoint</span>
              <select value={baseWeightsId} onChange={(e) => setBaseWeightsId(e.target.value)} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800 font-mono">
                {(mode === 'ft' ? hfRepos : localCkpts).map((a) => <option key={a.id} value={a.id}>{a.name} ({a.subtype})</option>)}
                {(mode === 'chat_sft' || mode === 'dpo' || mode === 'grpo') && localCkpts.length === 0 && (
                  <option value="">No local pretrained checkpoint yet — run Pretrain LLM first</option>
                )}
              </select>
              {mode === 'ft' && (
                <div className="inline-flex rounded-lg bg-zinc-900 border border-zinc-800 p-0.5 mt-1">
                  {(['qlora', 'lora'] as const).map((m) => (
                    <button key={m} type="button" onClick={() => { setMethod(m); setAdvisorKey(m) }} className={`px-3 py-1 rounded-md font-medium cursor-pointer ${method === m ? 'bg-zinc-800 text-white' : 'text-zinc-400'}`}>
                      {m === 'qlora' ? 'QLoRA 4-bit' : 'LoRA 16-bit'}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Dataset */}
          <div className="space-y-2 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
            <div className="flex items-center justify-between">
              <span className="text-zinc-400">Dataset Artifact</span>
              <button type="button" onClick={async () => { if (preview) setPreview(null); else if (datasetId) setPreview(await api.previewArtifact(datasetId)) }} className="text-indigo-400 hover:underline cursor-pointer">
                {preview ? 'Hide samples' : 'Preview samples'}
              </button>
            </div>
            <select value={datasetId} onChange={(e) => { setDatasetId(e.target.value); setPreview(null) }} className="w-full px-2.5 py-2 rounded-lg bg-zinc-900 border border-zinc-800">
              {activeDatasetList.map((a) => <option key={a.id} value={a.id}>{a.name} ({a.metadata.num_rows} rows)</option>)}
            </select>
            {preview && (
              <div className="p-2 rounded bg-zinc-900 border border-zinc-800 space-y-1.5">
                {(preview.rows || []).slice(0, 2).map((row: any, i: number) => (
                  <pre key={i} className="text-[11px] font-mono text-zinc-300 overflow-x-auto">{JSON.stringify(row)}</pre>
                ))}
              </div>
            )}
          </div>

          {/* Knobs */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 p-3 rounded-lg bg-zinc-950 border border-zinc-800">
            <label className="space-y-1">
              <span className="text-zinc-400">Learning Rate</span>
              <input type="number" step="0.0001" value={lr} onChange={(e) => setLr(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" />
            </label>
            {(mode === 'pt' || mode === 'chat_sft') && (
              <label className="space-y-1">
                <span className="text-zinc-400">Optimizer <HelpTip term="muon" /></span>
                <select value={optimizer} onChange={(e) => setOptimizer(e.target.value as any)} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800">
                  <option value="muon">Muon + AdamW</option>
                  <option value="adamw">AdamW</option>
                </select>
              </label>
            )}
            {mode === 'ft' && (
              <label className="space-y-1">
                <span className="text-zinc-400">LoRA Rank <HelpTip term="lora" /></span>
                <select value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono">
                  {[8, 16, 32, 64].map((r) => <option key={r} value={r}>r = {r}</option>)}
                </select>
              </label>
            )}
            {mode === 'dpo' && (
              <label className="space-y-1"><span className="text-zinc-400">DPO Beta <HelpTip term="dpo" /></span><input type="number" step="0.05" value={beta} onChange={(e) => setBeta(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" /></label>
            )}
            {mode === 'grpo' && (
              <label className="space-y-1"><span className="text-zinc-400">Group Size <HelpTip term="grpo" /></span><input type="number" min={2} max={16} value={groupSize} onChange={(e) => setGroupSize(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" /></label>
            )}
            {(mode === 'pt' || mode === 'ft' || mode === 'image_dit' || mode === 'vlm') && (
              <label className="space-y-1"><span className="text-zinc-400">Batch Size</span><input type="number" min={1} max={64} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono" /></label>
            )}
          </div>

          {/* Quick Sweep Toggle */}
          <div className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 space-y-2">
            <label className="flex items-center gap-2 cursor-pointer font-medium text-zinc-200">
              <input type="checkbox" checked={sweepEnabled} onChange={(e) => setSweepEnabled(e.target.checked)} className="accent-indigo-500" />
              <span>Run as Mini-Sweep (test multiple values sequentially in this Experiment)</span>
            </label>
            {sweepEnabled && (
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 pt-1">
                <select value={sweepParam} onChange={(e) => setSweepParam(e.target.value)} className="sm:col-span-4 px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono">
                  <option value="learning_rate">learning_rate</option>
                  <option value="optimizer">optimizer</option>
                  <option value="lora_rank">lora_rank</option>
                  <option value="batch_size">batch_size</option>
                  <option value="beta">beta</option>
                </select>
                <input
                  value={sweepValuesText}
                  onChange={(e) => setSweepValuesText(e.target.value)}
                  placeholder="Comma-separated values (e.g. 1e-4, 3e-4, 8e-4 or adamw, muon)"
                  className="sm:col-span-8 px-2.5 py-1.5 rounded bg-zinc-900 border border-zinc-800 font-mono"
                />
              </div>
            )}
          </div>

          {/* Compute Backend */}
          <div className="inline-flex rounded-lg bg-zinc-950 border border-zinc-800 p-0.5">
            <button type="button" onClick={() => setBackendId('local_mlx')} className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${backendId === 'local_mlx' ? 'bg-zinc-800 text-white' : 'text-zinc-400'}`}>
              Local Apple Silicon (MLX · $0)
            </button>
            <button type="button" onClick={() => setBackendId('colab_worker')} className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${backendId === 'colab_worker' ? 'bg-zinc-800 text-white' : 'text-zinc-400'}`}>
              Remote Tailscale / Colab Worker ({workers.length})
            </button>
          </div>
        </div>

        {/* Right: Pre-Flight + Advisor + YAML */}
        <div className="lg:col-span-5 space-y-4">
          {estimate && (
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-semibold text-sm">Pre-Flight Check</h3>
                <span className={`px-2 py-0.5 rounded font-medium ${estimate.fits ? 'bg-emerald-500/20 text-emerald-300' : 'bg-red-500/20 text-red-300'}`}>
                  {estimate.fits ? 'Fits Memory' : 'Exceeds Memory'}
                </span>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between">
                  <span className="text-zinc-400">Est. GPU / Metal Memory</span>
                  <span className="font-mono">{estimate.estimated_memory_gb} / {estimate.budget_memory_gb} GB</span>
                </div>
                <div className="w-full h-2 rounded-full bg-zinc-950 border border-zinc-800 overflow-hidden">
                  <div className={`h-full rounded-full ${estimate.fits ? 'bg-emerald-500' : 'bg-red-500'}`} style={{ width: `${Math.min(100, estimate.utilization_pct)}%` }} />
                </div>
                <p className="text-zinc-400 pt-1">{estimate.recommendation}</p>
              </div>
              <button disabled={launching} onClick={launch} className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
                {launching ? 'Launching...' : sweepEnabled ? `Launch Mini-Sweep (${sweepValuesText.split(',').filter((x) => x.trim()).length} Runs) →` : 'Launch Training Run →'}
              </button>
            </div>
          )}

          <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-2">
            <h3 className="font-semibold text-sm text-indigo-300">Advisor: {activeAdvice.title || advisorKey}</h3>
            <p className="text-zinc-200 leading-relaxed">{activeAdvice.detail || activeAdvice.summary}</p>
            {activeAdvice.when_to_change && (
              <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 text-zinc-300">
                <strong className="text-zinc-400">When to change: </strong>{activeAdvice.when_to_change}
              </div>
            )}
          </div>

          {showYaml && (
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-2">
              <div className="flex justify-between">
                <h3 className="font-semibold text-sm"><code>lathe.yaml</code></h3>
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
