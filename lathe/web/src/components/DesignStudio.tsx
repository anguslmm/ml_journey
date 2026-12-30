import { useState } from 'react'
import { api, Artifact } from '../api'
import { HelpTip, TabGuide } from './HelpTip'
import NetworkDiagram, { ArchPart } from './NetworkDiagram'

interface Props {
  artifacts: Artifact[]
  onRefresh: () => Promise<void>
  onToast: (msg: string) => void
}

interface ArchConfig {
  name: string
  vocab_size: number
  d_model: number
  n_layers: number
  n_heads: number
  n_kv_heads: number
  d_ff: number
  max_seq_len: number
  tie_embeddings: boolean
  norm_type: 'rmsnorm' | 'rmsnorm_nofit' | 'layernorm'
  qk_norm: boolean
  mlp_type: 'swiglu' | 'relu_sq' | 'gelu' | 'moe'
  n_experts: number
  moe_top_k: number
  sliding_window: number | null
}

const ARCH_PRESETS: Array<{ label: string; cfg: ArchConfig }> = [
  {
    label: 'Nanochat d=6 (M2 Max)',
    cfg: {
      name: 'nanochat-d6-local',
      vocab_size: 512,
      d_model: 384,
      n_layers: 6,
      n_heads: 6,
      n_kv_heads: 6,
      d_ff: 1536,
      max_seq_len: 256,
      tie_embeddings: false,
      norm_type: 'rmsnorm_nofit' as const,
      qk_norm: true,
      mlp_type: 'relu_sq' as const,
      n_experts: 4,
      moe_top_k: 2,
      sliding_window: null as number | null,
    },
  },
  {
    label: 'Nanochat d=20 (561M Cloud)',
    cfg: {
      name: 'nanochat-d20-561m',
      vocab_size: 65536,
      d_model: 1280,
      n_layers: 20,
      n_heads: 10,
      n_kv_heads: 10,
      d_ff: 5120,
      max_seq_len: 2048,
      tie_embeddings: false,
      norm_type: 'rmsnorm_nofit' as const,
      qk_norm: true,
      mlp_type: 'relu_sq' as const,
      n_experts: 4,
      moe_top_k: 2,
      sliding_window: null as number | null,
    },
  },
  {
    label: 'Llama / Qwen (GQA+SwiGLU)',
    cfg: {
      name: 'llama-mini-gqa',
      vocab_size: 512,
      d_model: 256,
      n_layers: 6,
      n_heads: 8,
      n_kv_heads: 2,
      d_ff: 768,
      max_seq_len: 256,
      tie_embeddings: true,
      norm_type: 'rmsnorm' as const,
      qk_norm: false,
      mlp_type: 'swiglu' as const,
      n_experts: 4,
      moe_top_k: 2,
      sliding_window: null as number | null,
    },
  },
  {
    label: 'GPT-2 Classic',
    cfg: {
      name: 'gpt2-mini',
      vocab_size: 512,
      d_model: 256,
      n_layers: 6,
      n_heads: 4,
      n_kv_heads: 4,
      d_ff: 1024,
      max_seq_len: 256,
      tie_embeddings: true,
      norm_type: 'layernorm' as const,
      qk_norm: false,
      mlp_type: 'gelu' as const,
      n_experts: 4,
      moe_top_k: 2,
      sliding_window: null as number | null,
    },
  },
  {
    label: 'Mini-MoE (Top-2 Experts)',
    cfg: {
      name: 'mini-moe-4x2',
      vocab_size: 512,
      d_model: 256,
      n_layers: 4,
      n_heads: 4,
      n_kv_heads: 2,
      d_ff: 512,
      max_seq_len: 256,
      tie_embeddings: false,
      norm_type: 'rmsnorm_nofit' as const,
      qk_norm: true,
      mlp_type: 'moe' as const,
      n_experts: 4,
      moe_top_k: 2,
      sliding_window: 128 as number | null,
    },
  },
]

export default function DesignStudio({ artifacts, onRefresh, onToast }: Props) {
  const [subTab, setSubTab] = useState<'arch' | 'data' | 'tok'>('arch')
  const [busy, setBusy] = useState(false)

  // Visual Architecture Designer state
  const [cfg, setCfg] = useState<ArchConfig>(ARCH_PRESETS[0].cfg)
  const [selectedPart, setSelectedPart] = useState<ArchPart>('attn')

  const headDim = Math.floor(cfg.d_model / Math.max(cfg.n_heads, 1))
  const embParams = cfg.vocab_size * cfg.d_model
  const attnParams = cfg.d_model * (cfg.n_heads * headDim + 2 * cfg.n_kv_heads * headDim + cfg.d_model)
  const mlpParams =
    cfg.mlp_type === 'swiglu'
      ? 3 * cfg.d_model * cfg.d_ff
      : cfg.mlp_type === 'moe'
      ? cfg.d_model * cfg.n_experts + cfg.n_experts * (2 * cfg.d_model * cfg.d_ff)
      : 2 * cfg.d_model * cfg.d_ff
  const normParams = cfg.norm_type === 'rmsnorm_nofit' ? 0 : cfg.norm_type === 'layernorm' ? 4 * cfg.d_model : 2 * cfg.d_model
  const totalParams =
    embParams + cfg.n_layers * (attnParams + mlpParams + normParams) + (cfg.tie_embeddings ? 0 : embParams)
  const kvCache1kMB = (cfg.n_layers * 2 * cfg.n_kv_heads * headDim * 1024 * 2) / (1024 * 1024)

  // Dataset Studio state
  const [dsMode, setDsMode] = useState<'corpus' | 'sft' | 'synthetic' | 'dpo' | 'rlvr' | 'hf' | 'upload'>('synthetic')
  const [dsName, setDsName] = useState('')
  const [dsText, setDsText] = useState('')
  const [hfRepo, setHfRepo] = useState('roneneldan/TinyStories')
  const [hfSplit, setHfSplit] = useState('train')
  const [hfRows, setHfRows] = useState(100)
  const [hfSubtype, setHfSubtype] = useState('raw_corpus')
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadSubtype, setUploadSubtype] = useState('raw_corpus')

  // Synthetic Data Generator state
  const [synUrl, setSynUrl] = useState('http://localhost:11434/v1')
  const [synKey, setSynKey] = useState('')
  const [synModel, setSynModel] = useState('qwen2.5:7b')
  const [synSystem, setSynSystem] = useState('You are a concise, friendly AI tutor explaining software and ML concepts clearly.')
  const [synSeeds, setSynSeeds] = useState(
    'Explain gradient descent in two sentences.\nWhat is the difference between pretraining and fine-tuning?\nWhy does QK-Norm help stabilize attention?\nHow does a BPE tokenizer split rare words?'
  )
  const [synTarget, setSynTarget] = useState<'sft_chat' | 'preference_pairs'>('sft_chat')

  // Tokenizer state
  const corpora = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'raw_corpus')
  const [tokCorpusId, setTokCorpusId] = useState(corpora[0]?.id || '')
  const [tokName, setTokName] = useState('nanochat-bpe-1024')
  const [tokVocab, setTokVocab] = useState(1024)

  async function saveArch() {
    setBusy(true)
    try {
      const a = await api.createArchitecture(cfg)
      onToast(`Saved Architecture "${a.name}" (${(a.metadata.estimated_params / 1e6).toFixed(2)}M params)!`)
      await onRefresh()
    } catch (e: any) {
      onToast(`Error: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  async function saveDataset() {
    setBusy(true)
    try {
      let a: Artifact
      if (dsMode === 'corpus') a = await api.createCorpus(dsName || 'custom-corpus', dsText)
      else if (dsMode === 'sft') a = await api.createSft(dsName || 'custom-sft', dsText)
      else if (dsMode === 'dpo') a = await api.createPreferencePairs(dsName || 'custom-dpo', dsText)
      else if (dsMode === 'rlvr') a = await api.createRlPrompts(dsName || 'custom-rlvr', dsText)
      else if (dsMode === 'hf')
        a = await api.importHfDataset({ repo_id: hfRepo, split: hfSplit, max_rows: hfRows, target_subtype: hfSubtype })
      else if (dsMode === 'synthetic')
        a = await api.createSyntheticDataset({
          name: dsName || `synthetic-${synTarget}`,
          api_base_url: synUrl,
          api_key: synKey,
          model_name: synModel,
          system_prompt: synSystem,
          seed_prompts: synSeeds.split('\n').filter((s) => s.trim()),
          target_subtype: synTarget,
        })
      else {
        if (!uploadFile) throw new Error('Choose a file first.')
        a = await api.uploadDatasetFile(dsName || uploadFile.name.replace(/\.\w+$/, ''), uploadSubtype, uploadFile)
      }
      onToast(`Registered Dataset "${a.name}" (${a.subtype}, ${a.metadata.num_rows} rows)!`)
      setDsName('')
      setDsText('')
      await onRefresh()
    } catch (e: any) {
      onToast(`Error: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  async function trainTok() {
    if (!tokCorpusId) return
    setBusy(true)
    try {
      const a = await api.createTokenizer(tokName, tokCorpusId, tokVocab)
      onToast(`Trained real BPE Tokenizer "${a.name}" (vocab ${a.metadata.vocab_size})!`)
      await onRefresh()
    } catch (e: any) {
      onToast(`Error: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-4">
      <TabGuide
        title="Design & Data Studio"
        summary="Build the blueprint of your neural network, prepare or generate datasets, and train a custom tokenizer."
        bullets={[
          'Model Architecture: Click presets (like Nanochat vs. Llama vs. GPT-2 vs. MoE) and click any box inside the SVG diagram to see & edit how modern Transformers differ internally.',
          'Dataset Studio: Ingest raw text for pretraining, chat JSONL for SFT, or generate synthetic training data from any larger teacher model (Ollama, OpenAI, Gemini).',
          'BPE Tokenizer: Only needed when pretraining from scratch; fine-tuning reuses the base model’s tokenizer.',
        ]}
      />

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-semibold text-base">Visual Architecture Designer &amp; Dataset Studio</h2>
          <p className="text-xs text-zinc-400">Click any block in the network diagram to inspect and modify real MLX Transformer components.</p>
        </div>
        <div className="flex gap-1.5 text-xs">
          {(
            [
              ['arch', '1. Visual Architecture'],
              ['data', '2. Dataset & Synthetic Data'],
              ['tok', '3. BPE Tokenizer'],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setSubTab(k)}
              className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer ${
                subTab === k ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {subTab === 'arch' && (
        <div className="space-y-4 text-xs">
          {/* 1-Click Architecture Presets */}
          <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-3.5 flex flex-wrap items-center gap-2">
            <span className="font-semibold text-zinc-300 mr-1">Compare Real Presets:</span>
            {ARCH_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setCfg({ ...p.cfg })}
                className={`px-2.5 py-1.5 rounded-lg border cursor-pointer ${
                  cfg.name === p.cfg.name
                    ? 'bg-indigo-600 text-white border-indigo-500'
                    : 'bg-zinc-950 text-zinc-300 border-zinc-800 hover:border-indigo-500'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          {/* Interactive SVG Network Diagram */}
          <NetworkDiagram cfg={cfg} selectedPart={selectedPart} onSelectPart={setSelectedPart} />

          {/* Clicked-Component Visual Inspector + Global Dimensions */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-7 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-2">
                <h3 className="font-semibold text-sm text-indigo-300">
                  Editing Selected Block:{' '}
                  {selectedPart === 'embed' && 'Token Embedding & Scale'}
                  {selectedPart === 'norm' && 'Normalization Layers'}
                  {selectedPart === 'attn' && 'Attention Block (Token Mixing)'}
                  {selectedPart === 'mlp' && 'MLP / MoE Block (Nonlinear Compute)'}
                  {selectedPart === 'head' && 'LM Head (Unembedding)'}
                </h3>
                <div className="flex gap-1">
                  {(['embed', 'norm', 'attn', 'mlp', 'head'] as ArchPart[]).map((pt) => (
                    <button
                      key={pt}
                      onClick={() => setSelectedPart(pt)}
                      className={`px-2 py-0.5 rounded border capitalize cursor-pointer ${
                        selectedPart === pt ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-400 border-zinc-800'
                      }`}
                    >
                      {pt}
                    </button>
                  ))}
                </div>
              </div>

              {selectedPart === 'attn' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <label className="space-y-1">
                      <span>Query Heads (n_heads) <HelpTip term="n_heads" /></span>
                      <input type="number" min={1} max={32} value={cfg.n_heads} onChange={(e) => setCfg({ ...cfg, n_heads: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                    </label>
                    <label className="space-y-1">
                      <span>KV Heads (GQA) <HelpTip term="n_kv_heads" /></span>
                      <input type="number" min={1} max={cfg.n_heads} value={cfg.n_kv_heads} onChange={(e) => setCfg({ ...cfg, n_kv_heads: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                    </label>
                    <label className="space-y-1">
                      <span>Sliding Window <HelpTip term="sliding_window" /></span>
                      <input
                        type="number"
                        min={0}
                        placeholder="Full causal"
                        value={cfg.sliding_window ?? ''}
                        onChange={(e) => setCfg({ ...cfg, sliding_window: e.target.value ? Number(e.target.value) : null })}
                        className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono"
                      />
                    </label>
                  </div>
                  <label className="flex items-center gap-2 p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 cursor-pointer">
                    <input type="checkbox" checked={cfg.qk_norm} onChange={(e) => setCfg({ ...cfg, qk_norm: e.target.checked })} className="accent-indigo-500" />
                    <span className="font-medium">Enable QK-Norm (Nanochat / Gemma / Qwen3 stability)</span>
                    <HelpTip term="qk_norm" />
                  </label>
                </div>
              )}

              {selectedPart === 'mlp' && (
                <div className="space-y-3">
                  <div className="space-y-1">
                    <span>MLP Variant <HelpTip term="mlp_type" /></span>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
                      {(
                        [
                          ['relu_sq', 'ReLU² (Nanochat)'],
                          ['swiglu', 'SwiGLU (Llama)'],
                          ['gelu', 'GELU (GPT-2)'],
                          ['moe', 'Sparse MoE'],
                        ] as const
                      ).map(([k, lbl]) => (
                        <button
                          key={k}
                          type="button"
                          onClick={() => setCfg({ ...cfg, mlp_type: k })}
                          className={`py-2 px-2 rounded-lg border font-medium cursor-pointer ${
                            cfg.mlp_type === k ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'
                          }`}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <label className="space-y-1">
                      <span>d_ff (MLP Width) <HelpTip term="d_ff" /></span>
                      <input type="number" step={64} min={128} value={cfg.d_ff} onChange={(e) => setCfg({ ...cfg, d_ff: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                    </label>
                    {cfg.mlp_type === 'moe' && (
                      <>
                        <label className="space-y-1">
                          <span>Total Experts</span>
                          <input type="number" min={2} max={16} value={cfg.n_experts} onChange={(e) => setCfg({ ...cfg, n_experts: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                        </label>
                        <label className="space-y-1">
                          <span>Active Top-K</span>
                          <input type="number" min={1} max={cfg.n_experts} value={cfg.moe_top_k} onChange={(e) => setCfg({ ...cfg, moe_top_k: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                        </label>
                      </>
                    )}
                  </div>
                </div>
              )}

              {selectedPart === 'norm' && (
                <div className="space-y-2">
                  <span>Normalization Type <HelpTip term="norm_type" /></span>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    {(
                      [
                        ['rmsnorm_nofit', 'Param-Free RMSNorm (Nanochat)'],
                        ['rmsnorm', 'Learnable RMSNorm (Llama)'],
                        ['layernorm', 'LayerNorm (GPT-2)'],
                      ] as const
                    ).map(([k, lbl]) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setCfg({ ...cfg, norm_type: k })}
                        className={`py-2 px-2 rounded-lg border font-medium cursor-pointer ${
                          cfg.norm_type === k ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {(selectedPart === 'embed' || selectedPart === 'head') && (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <label className="space-y-1">
                      <span>Vocab Size <HelpTip term="bpe" /></span>
                      <input type="number" step={256} min={256} value={cfg.vocab_size} onChange={(e) => setCfg({ ...cfg, vocab_size: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                    </label>
                    <label className="space-y-1">
                      <span>Context Window (max_seq_len)</span>
                      <select value={cfg.max_seq_len} onChange={(e) => setCfg({ ...cfg, max_seq_len: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono">
                        {[64, 128, 256, 512, 1024, 2048].map((v) => <option key={v} value={v}>{v} tokens</option>)}
                      </select>
                    </label>
                  </div>
                  <label className="flex items-center gap-2 p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 cursor-pointer">
                    <input type="checkbox" checked={cfg.tie_embeddings} onChange={(e) => setCfg({ ...cfg, tie_embeddings: e.target.checked })} className="accent-indigo-500" />
                    <span>Tie input Token Embeddings and output LM Head weights</span>
                    <HelpTip term="tie_embeddings" />
                  </label>
                </div>
              )}

              {/* Always-visible Macro Dimensions */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 border-t border-zinc-800">
                <label className="space-y-1">
                  <span>Blueprint Name</span>
                  <input value={cfg.name} onChange={(e) => setCfg({ ...cfg, name: e.target.value })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                </label>
                <label className="space-y-1">
                  <span>d_model (Width) <HelpTip term="d_model" /></span>
                  <input type="number" step={64} min={64} value={cfg.d_model} onChange={(e) => setCfg({ ...cfg, d_model: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                </label>
                <label className="space-y-1">
                  <span>n_layers (Depth) <HelpTip term="n_layers" /></span>
                  <input type="number" min={1} max={32} value={cfg.n_layers} onChange={(e) => setCfg({ ...cfg, n_layers: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                </label>
              </div>
            </div>

            {/* Right: Live Math + Save */}
            <div className="lg:col-span-5 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3 flex flex-col justify-between">
              <div className="space-y-3">
                <div className="grid grid-cols-3 gap-2">
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800">
                    <div className="text-zinc-400">Total Params</div>
                    <div className="font-mono font-semibold text-sm text-indigo-300">{(totalParams / 1e6).toFixed(2)}M</div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800">
                    <div className="text-zinc-400">Head Dim</div>
                    <div className="font-mono font-semibold text-sm">{headDim}</div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800">
                    <div className="text-zinc-400">KV / 1k tok</div>
                    <div className="font-mono font-semibold text-sm">{kvCache1kMB.toFixed(1)} MB</div>
                  </div>
                </div>

                <pre className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 font-mono text-[11px] text-emerald-300 overflow-x-auto">
{`LatheTransformer(
  name="${cfg.name}",
  d_model=${cfg.d_model}, n_layers=${cfg.n_layers},
  heads=${cfg.n_heads}Q/${cfg.n_kv_heads}KV, qk_norm=${cfg.qk_norm ? 'True' : 'False'},
  norm="${cfg.norm_type}", mlp="${cfg.mlp_type}",
  d_ff=${cfg.d_ff}, tied=${cfg.tie_embeddings ? 'True' : 'False'}
) # ${(totalParams / 1e6).toFixed(2)}M params`}
                </pre>
              </div>

              <button disabled={busy} onClick={saveArch} className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer">
                {busy ? 'Saving...' : 'Save Architecture Artifact →'}
              </button>
            </div>
          </div>
        </div>
      )}

      {subTab === 'data' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4 text-xs">
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ['synthetic', 'Synthetic Data (Teacher LLM)'],
                ['corpus', 'Raw Corpus'],
                ['sft', 'SFT Chat JSONL'],
                ['dpo', 'DPO Pairs'],
                ['rlvr', 'RLVR / GRPO Prompts'],
                ['hf', 'Pull Hugging Face Hub'],
                ['upload', 'Upload Local File'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setDsMode(k)}
                className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer ${
                  dsMode === k ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          {dsMode === 'synthetic' ? (
            <div className="space-y-3">
              <div className="flex items-center gap-1 font-medium text-indigo-300">
                <span>Generate Synthetic SFT or DPO Data from a Larger Teacher Model</span>
                <HelpTip term="synthetic_data" />
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <label className="space-y-1">
                  <span>Dataset Name</span>
                  <input value={dsName} onChange={(e) => setDsName(e.target.value)} placeholder="nanochat-synth-sft-v1" className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
                </label>
                <label className="space-y-1">
                  <span>OpenAI-Compatible Base URL</span>
                  <input value={synUrl} onChange={(e) => setSynUrl(e.target.value)} placeholder="https://api.openai.com/v1 or http://localhost:11434/v1" className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
                </label>
                <label className="space-y-1">
                  <span>Teacher Model Name</span>
                  <input value={synModel} onChange={(e) => setSynModel(e.target.value)} placeholder="qwen2.5:7b / gpt-4o-mini" className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
                </label>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="space-y-1">
                  <span>API Key (leave blank for local Ollama / Lathe)</span>
                  <input type="password" value={synKey} onChange={(e) => setSynKey(e.target.value)} placeholder="sk-..." className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
                </label>
                <label className="space-y-1">
                  <span>Output Dataset Type</span>
                  <select value={synTarget} onChange={(e) => setSynTarget(e.target.value as any)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                    <option value="sft_chat">sft_chat (for Chat SFT / LoRA)</option>
                    <option value="preference_pairs">preference_pairs (chosen + rejected for DPO)</option>
                  </select>
                </label>
              </div>
              <label className="space-y-1 block">
                <span>Teacher System Prompt (defines the style/persona to distill)</span>
                <input value={synSystem} onChange={(e) => setSynSystem(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800" />
              </label>
              <label className="space-y-1 block">
                <span>Seed User Prompts (1 per line — teacher generates answers for each)</span>
                <textarea rows={4} value={synSeeds} onChange={(e) => setSynSeeds(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
              </label>
            </div>
          ) : dsMode === 'hf' ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="space-y-1"><span>Hugging Face Dataset Repo ID</span><input value={hfRepo} onChange={(e) => setHfRepo(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
              <label className="space-y-1"><span>Split</span><input value={hfSplit} onChange={(e) => setHfSplit(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
              <label className="space-y-1"><span>Max Rows</span><input type="number" min={10} max={2000} value={hfRows} onChange={(e) => setHfRows(Number(e.target.value))} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
              <label className="space-y-1"><span>Target Type</span><select value={hfSubtype} onChange={(e) => setHfSubtype(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800"><option value="raw_corpus">raw_corpus (Pretraining)</option><option value="sft_chat">sft_chat (Chat SFT / LoRA)</option></select></label>
            </div>
          ) : dsMode === 'upload' ? (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <input value={dsName} onChange={(e) => setDsName(e.target.value)} placeholder="Dataset name (optional)" className="px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800" />
                <select value={uploadSubtype} onChange={(e) => setUploadSubtype(e.target.value)} className="px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                  <option value="raw_corpus">raw_corpus (.txt / .md)</option>
                  <option value="sft_chat">sft_chat (.jsonl)</option>
                  <option value="preference_pairs">preference_pairs (.jsonl)</option>
                  <option value="rl_prompts">rl_prompts (.jsonl)</option>
                </select>
              </div>
              <input type="file" onChange={(e) => setUploadFile(e.target.files?.[0] || null)} className="block w-full text-zinc-300 file:mr-3 file:px-3 file:py-1.5 file:rounded-lg file:border-0 file:bg-zinc-800 file:text-zinc-100 cursor-pointer" />
            </div>
          ) : (
            <div className="space-y-3">
              <input value={dsName} onChange={(e) => setDsName(e.target.value)} placeholder="Dataset artifact name" className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800" />
              <textarea rows={5} value={dsText} onChange={(e) => setDsText(e.target.value)} placeholder="Paste text or JSONL rows..." className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            </div>
          )}

          <button disabled={busy} onClick={saveDataset} className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
            {busy ? 'Working...' : dsMode === 'synthetic' ? 'Generate Synthetic Parquet Dataset →' : 'Ingest & Register Parquet Dataset →'}
          </button>
        </div>
      )}

      {subTab === 'tok' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3 text-xs max-w-2xl">
          <h3 className="font-semibold text-sm flex items-center">Train Custom BPE Tokenizer <HelpTip term="bpe" /></h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1"><span>Tokenizer Name</span><input value={tokName} onChange={(e) => setTokName(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
            <label className="space-y-1"><span>Vocab Size</span><input type="number" min={128} max={65536} step={128} value={tokVocab} onChange={(e) => setTokVocab(Number(e.target.value))} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
          </div>
          <label className="space-y-1 block">
            <span>Source Corpus</span>
            <select value={tokCorpusId} onChange={(e) => setTokCorpusId(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
              {corpora.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </label>
          <button disabled={busy || !tokCorpusId} onClick={trainTok} className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer">
            {busy ? 'Training BPE...' : 'Train BPE Tokenizer →'}
          </button>
        </div>
      )}
    </div>
  )
}
