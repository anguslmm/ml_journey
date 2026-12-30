import { useState } from 'react'
import { api } from '../api'
import { HelpTip, TabGuide } from './HelpTip'
import NetworkDiagram, { ArchPart } from './NetworkDiagram'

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
      name: 'nanochat-d6-local', vocab_size: 512, d_model: 384, n_layers: 6, n_heads: 6, n_kv_heads: 6,
      d_ff: 1536, max_seq_len: 256, tie_embeddings: false, norm_type: 'rmsnorm_nofit', qk_norm: true,
      mlp_type: 'relu_sq', n_experts: 4, moe_top_k: 2, sliding_window: null,
    },
  },
  {
    label: 'Nanochat d=20 (561M)',
    cfg: {
      name: 'nanochat-d20-561m', vocab_size: 65536, d_model: 1280, n_layers: 20, n_heads: 10, n_kv_heads: 10,
      d_ff: 5120, max_seq_len: 2048, tie_embeddings: false, norm_type: 'rmsnorm_nofit', qk_norm: true,
      mlp_type: 'relu_sq', n_experts: 4, moe_top_k: 2, sliding_window: null,
    },
  },
  {
    label: 'Llama / Qwen',
    cfg: {
      name: 'llama-mini-gqa', vocab_size: 512, d_model: 256, n_layers: 6, n_heads: 8, n_kv_heads: 2,
      d_ff: 768, max_seq_len: 256, tie_embeddings: true, norm_type: 'rmsnorm', qk_norm: false,
      mlp_type: 'swiglu', n_experts: 4, moe_top_k: 2, sliding_window: null,
    },
  },
  {
    label: 'GPT-2 Classic',
    cfg: {
      name: 'gpt2-mini', vocab_size: 512, d_model: 256, n_layers: 6, n_heads: 4, n_kv_heads: 4,
      d_ff: 1024, max_seq_len: 256, tie_embeddings: true, norm_type: 'layernorm', qk_norm: false,
      mlp_type: 'gelu', n_experts: 4, moe_top_k: 2, sliding_window: null,
    },
  },
  {
    label: 'Mini-MoE (Top-2)',
    cfg: {
      name: 'mini-moe-4x2', vocab_size: 512, d_model: 256, n_layers: 4, n_heads: 4, n_kv_heads: 2,
      d_ff: 512, max_seq_len: 256, tie_embeddings: false, norm_type: 'rmsnorm_nofit', qk_norm: true,
      mlp_type: 'moe', n_experts: 4, moe_top_k: 2, sliding_window: 128,
    },
  },
]

interface Props {
  onRefresh: () => Promise<void>
  onToast: (msg: string) => void
}

export default function ArchitecturesView({ onRefresh, onToast }: Props) {
  const [cfg, setCfg] = useState<ArchConfig>(ARCH_PRESETS[0].cfg)
  const [selectedPart, setSelectedPart] = useState<ArchPart>('attn')
  const [busy, setBusy] = useState(false)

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
  const totalParams = embParams + cfg.n_layers * (attnParams + mlpParams + normParams) + (cfg.tie_embeddings ? 0 : embParams)
  const kvCache1kMB = (cfg.n_layers * 2 * cfg.n_kv_heads * headDim * 1024 * 2) / (1024 * 1024)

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

  return (
    <div className="space-y-4 text-xs">
      <TabGuide
        title="Visual Architecture Designer"
        summary="Click presets to compare real model families visually, or click any block inside the SVG diagram to edit its MLX implementation."
        bullets={[
          'Macro stack stays similar across LLMs, but real differences live inside each block: QK-Norm, ReLU² vs. SwiGLU vs. MoE, GQA, and parameter-free RMSNorm.',
          'Every change updates exact parameter count, KV-cache footprint, and MLX code live.',
        ]}
      />

      {/* Preset Segmented Strip */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-zinc-400 font-medium">Presets:</span>
        <div className="inline-flex flex-wrap rounded-lg bg-zinc-900 border border-zinc-800 p-0.5">
          {ARCH_PRESETS.map((p) => (
            <button
              key={p.label}
              onClick={() => setCfg({ ...p.cfg })}
              className={`px-3 py-1.5 rounded-md font-medium cursor-pointer transition ${
                cfg.name === p.cfg.name ? 'bg-zinc-800 text-white' : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      <NetworkDiagram cfg={cfg} selectedPart={selectedPart} onSelectPart={setSelectedPart} />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
          <div className="border-b border-zinc-800 flex items-center gap-5">
            {(['attn', 'mlp', 'norm', 'embed', 'head'] as ArchPart[]).map((pt) => (
              <button
                key={pt}
                onClick={() => setSelectedPart(pt)}
                className={`pb-2 font-medium capitalize border-b-2 cursor-pointer ${
                  selectedPart === pt ? 'border-indigo-400 text-white' : 'border-transparent text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {pt === 'attn' ? 'Attention' : pt === 'mlp' ? 'MLP / MoE' : pt === 'norm' ? 'Norm' : pt === 'embed' ? 'Embedding' : 'LM Head'}
              </button>
            ))}
          </div>

          {selectedPart === 'attn' && (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <label className="space-y-1"><span>Query Heads <HelpTip term="n_heads" /></span><input type="number" min={1} max={32} value={cfg.n_heads} onChange={(e) => setCfg({ ...cfg, n_heads: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
                <label className="space-y-1"><span>KV Heads (GQA) <HelpTip term="n_kv_heads" /></span><input type="number" min={1} max={cfg.n_heads} value={cfg.n_kv_heads} onChange={(e) => setCfg({ ...cfg, n_kv_heads: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
                <label className="space-y-1"><span>Sliding Window <HelpTip term="sliding_window" /></span><input type="number" min={0} placeholder="Full causal" value={cfg.sliding_window ?? ''} onChange={(e) => setCfg({ ...cfg, sliding_window: e.target.value ? Number(e.target.value) : null })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
              </div>
              <label className="flex items-center gap-2 p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 cursor-pointer">
                <input type="checkbox" checked={cfg.qk_norm} onChange={(e) => setCfg({ ...cfg, qk_norm: e.target.checked })} className="accent-indigo-500" />
                <span>Enable QK-Norm (Nanochat / Gemma stability)</span>
                <HelpTip term="qk_norm" />
              </label>
            </div>
          )}

          {selectedPart === 'mlp' && (
            <div className="space-y-3">
              <div className="inline-flex flex-wrap rounded-lg bg-zinc-950 border border-zinc-800 p-0.5">
                {([['relu_sq', 'ReLU²'], ['swiglu', 'SwiGLU'], ['gelu', 'GELU'], ['moe', 'Sparse MoE']] as const).map(([k, lbl]) => (
                  <button key={k} onClick={() => setCfg({ ...cfg, mlp_type: k })} className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${cfg.mlp_type === k ? 'bg-zinc-800 text-white' : 'text-zinc-400'}`}>
                    {lbl}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <label className="space-y-1"><span>d_ff <HelpTip term="d_ff" /></span><input type="number" step={64} min={128} value={cfg.d_ff} onChange={(e) => setCfg({ ...cfg, d_ff: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
                {cfg.mlp_type === 'moe' && (
                  <>
                    <label className="space-y-1"><span>Experts</span><input type="number" min={2} max={16} value={cfg.n_experts} onChange={(e) => setCfg({ ...cfg, n_experts: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
                    <label className="space-y-1"><span>Top-K</span><input type="number" min={1} max={cfg.n_experts} value={cfg.moe_top_k} onChange={(e) => setCfg({ ...cfg, moe_top_k: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
                  </>
                )}
              </div>
            </div>
          )}

          {selectedPart === 'norm' && (
            <div className="space-y-2">
              <span className="text-zinc-400">Normalization Type <HelpTip term="norm_type" /></span>
              <div className="inline-flex flex-wrap rounded-lg bg-zinc-950 border border-zinc-800 p-0.5">
                {([['rmsnorm_nofit', 'Param-Free RMSNorm'], ['rmsnorm', 'Learnable RMSNorm'], ['layernorm', 'LayerNorm']] as const).map(([k, lbl]) => (
                  <button key={k} onClick={() => setCfg({ ...cfg, norm_type: k })} className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${cfg.norm_type === k ? 'bg-zinc-800 text-white' : 'text-zinc-400'}`}>
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          )}

          {(selectedPart === 'embed' || selectedPart === 'head') && (
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <label className="space-y-1"><span>Vocab Size <HelpTip term="bpe" /></span><input type="number" step={256} min={256} value={cfg.vocab_size} onChange={(e) => setCfg({ ...cfg, vocab_size: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
                <label className="space-y-1"><span>Context Window</span><select value={cfg.max_seq_len} onChange={(e) => setCfg({ ...cfg, max_seq_len: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono">{[64, 128, 256, 512, 1024, 2048].map((v) => <option key={v} value={v}>{v} tokens</option>)}</select></label>
              </div>
              <label className="flex items-center gap-2 p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 cursor-pointer">
                <input type="checkbox" checked={cfg.tie_embeddings} onChange={(e) => setCfg({ ...cfg, tie_embeddings: e.target.checked })} className="accent-indigo-500" />
                <span>Tie Embedding &amp; LM Head weights</span>
                <HelpTip term="tie_embeddings" />
              </label>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 border-t border-zinc-800">
            <label className="space-y-1"><span>Name</span><input value={cfg.name} onChange={(e) => setCfg({ ...cfg, name: e.target.value })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
            <label className="space-y-1"><span>d_model <HelpTip term="d_model" /></span><input type="number" step={64} min={64} value={cfg.d_model} onChange={(e) => setCfg({ ...cfg, d_model: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
            <label className="space-y-1"><span>n_layers <HelpTip term="n_layers" /></span><input type="number" min={1} max={32} value={cfg.n_layers} onChange={(e) => setCfg({ ...cfg, n_layers: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" /></label>
          </div>
        </div>

        <div className="lg:col-span-5 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3 flex flex-col justify-between">
          <div className="space-y-3">
            <div className="grid grid-cols-3 gap-2">
              <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Params</div><div className="font-mono font-semibold text-sm text-indigo-300">{(totalParams / 1e6).toFixed(2)}M</div></div>
              <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Head Dim</div><div className="font-mono font-semibold text-sm">{headDim}</div></div>
              <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">KV / 1k tok</div><div className="font-mono font-semibold text-sm">{kvCache1kMB.toFixed(1)} MB</div></div>
            </div>
            <pre className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 font-mono text-[11px] text-emerald-300 overflow-x-auto">
{`LatheTransformer(
  name="${cfg.name}", d_model=${cfg.d_model}, n_layers=${cfg.n_layers},
  heads=${cfg.n_heads}Q/${cfg.n_kv_heads}KV, qk_norm=${cfg.qk_norm ? 'True' : 'False'},
  norm="${cfg.norm_type}", mlp="${cfg.mlp_type}", d_ff=${cfg.d_ff}
) # ${(totalParams / 1e6).toFixed(2)}M params`}
            </pre>
          </div>
          <button disabled={busy} onClick={saveArch} className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer">
            {busy ? 'Saving...' : 'Save Architecture Artifact →'}
          </button>
        </div>
      </div>
    </div>
  )
}
