import React from 'react'

export type ArchPart = 'embed' | 'norm' | 'attn' | 'mlp' | 'head'

export interface ArchVisualProps {
  cfg: {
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
  selectedPart: ArchPart
  onSelectPart: (part: ArchPart) => void
}

export default function NetworkDiagram({ cfg, selectedPart, onSelectPart }: ArchVisualProps) {
  const headDim = Math.floor(cfg.d_model / Math.max(cfg.n_heads, 1))
  const attnLabel =
    cfg.n_kv_heads === cfg.n_heads
      ? `MHA (${cfg.n_heads}Q / ${cfg.n_kv_heads}KV)`
      : cfg.n_kv_heads === 1
      ? `MQA (${cfg.n_heads}Q / 1KV)`
      : `GQA (${cfg.n_heads}Q / ${cfg.n_kv_heads}KV)`

  const normLabel =
    cfg.norm_type === 'rmsnorm_nofit'
      ? 'RMSNorm (No-Param)'
      : cfg.norm_type === 'layernorm'
      ? 'LayerNorm'
      : 'RMSNorm (Learnable)'

  const mlpTitle =
    cfg.mlp_type === 'swiglu'
      ? 'SwiGLU MLP (3 mats)'
      : cfg.mlp_type === 'relu_sq'
      ? 'ReLU² MLP (Nanochat)'
      : cfg.mlp_type === 'gelu'
      ? 'GELU MLP (GPT-2)'
      : `Sparse MoE (Top-${cfg.moe_top_k} of ${cfg.n_experts})`

  const boxStyle = (part: ArchPart) => ({
    fill: selectedPart === part ? '#312e81' : '#18181b',
    stroke: selectedPart === part ? '#818cf8' : '#3f3f46',
    strokeWidth: selectedPart === part ? 2.2 : 1.2,
    cursor: 'pointer' as const,
  })

  return (
    <div className="bg-zinc-950 border border-zinc-800 rounded-xl p-3 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-semibold text-zinc-200">Interactive Network &amp; Block Diagram</span>
        <span className="text-zinc-400">Click any box to inspect &amp; edit that architectural component</span>
      </div>

      <div className="overflow-x-auto">
        <svg viewBox="0 0 760 365" className="w-full min-w-[620px] h-auto select-none">
          <defs>
            <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a" />
            </marker>
            <marker id="arrow-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#818cf8" />
            </marker>
          </defs>

          {/* ================= LEFT: MACRO MODEL STACK ================= */}
          <text x="145" y="20" textAnchor="middle" fill="#a1a1aa" fontSize="12" fontWeight="600">
            MACRO PIPELINE (Tensor Shapes)
          </text>

          {/* Input Tokens */}
          <rect x="45" y="34" width="200" height="34" rx="8" fill="#09090b" stroke="#27272a" />
          <text x="145" y="55" textAnchor="middle" fill="#d4d4d8" fontSize="12">
            Token IDs [B, T≤{cfg.max_seq_len}]
          </text>
          <line x1="145" y1="68" x2="145" y2="88" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />

          {/* Embedding */}
          <g onClick={() => onSelectPart('embed')}>
            <rect x="35" y="90" width="220" height="44" rx="8" {...boxStyle('embed')} />
            <text x="145" y="109" textAnchor="middle" fill="#f4f4f5" fontSize="12" fontWeight="600">
              Token Embedding
            </text>
            <text x="145" y="125" textAnchor="middle" fill="#a1a1aa" fontSize="11">
              [{cfg.vocab_size} × {cfg.d_model}] → [B, T, {cfg.d_model}]
            </text>
          </g>
          <line x1="145" y1="134" x2="145" y2="156" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />

          {/* Repeated Transformer Blocks */}
          <rect x="25" y="158" width="240" height="74" rx="10" fill="#1e1b4b" fillOpacity="0.45" stroke="#6366f1" strokeDasharray="5 3" strokeWidth="1.5" />
          <text x="145" y="182" textAnchor="middle" fill="#c7d2fe" fontSize="13" fontWeight="700">
            {cfg.n_layers}× Transformer Block
          </text>
          <text x="145" y="200" textAnchor="middle" fill="#a5b4fc" fontSize="11">
            Residual Stream [B, T, {cfg.d_model}]
          </text>
          <text x="145" y="217" textAnchor="middle" fill="#818cf8" fontSize="11">
            (Zoomed in on right →)
          </text>

          {/* Zoom connector dashed lines */}
          <line x1="265" y1="168" x2="328" y2="38" stroke="#6366f1" strokeDasharray="4 4" strokeWidth="1.2" opacity="0.6" />
          <line x1="265" y1="224" x2="328" y2="342" stroke="#6366f1" strokeDasharray="4 4" strokeWidth="1.2" opacity="0.6" />

          <line x1="145" y1="232" x2="145" y2="254" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />

          {/* Final Norm */}
          <g onClick={() => onSelectPart('norm')}>
            <rect x="45" y="256" width="200" height="34" rx="8" {...boxStyle('norm')} />
            <text x="145" y="277" textAnchor="middle" fill="#f4f4f5" fontSize="12" fontWeight="600">
              Final {normLabel}
            </text>
          </g>
          <line x1="145" y1="290" x2="145" y2="310" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />

          {/* LM Head / Unembedding */}
          <g onClick={() => onSelectPart('head')}>
            <rect x="35" y="312" width="220" height="44" rx="8" {...boxStyle('head')} />
            <text x="145" y="331" textAnchor="middle" fill="#f4f4f5" fontSize="12" fontWeight="600">
              LM Head ({cfg.tie_embeddings ? 'Tied' : 'Untied'})
            </text>
            <text x="145" y="347" textAnchor="middle" fill="#a1a1aa" fontSize="11">
              Logits [B, T, {cfg.vocab_size}] → Softmax
            </text>
          </g>

          {/* ================= RIGHT: ZOOMED TRANSFORMER BLOCK ================= */}
          <rect x="328" y="28" width="415" height="328" rx="12" fill="#09090b" stroke="#3f3f46" strokeWidth="1.3" />
          <text x="535" y="48" textAnchor="middle" fill="#c7d2fe" fontSize="12" fontWeight="600">
            INSIDE 1 TRANSFORMER BLOCK (Residual Stream Flow)
          </text>

          {/* Main Residual Stream vertical highway on left of zoomed box */}
          <line x1="366" y1="60" x2="366" y2="342" stroke="#818cf8" strokeWidth="2.5" markerEnd="url(#arrow-indigo)" />
          <text x="347" y="195" textAnchor="middle" fill="#818cf8" fontSize="11" transform="rotate(-90 347 195)">
            Residual Stream x [B, T, {cfg.d_model}]
          </text>

          {/* Branch 1: Pre-Norm 1 -> Attention -> + */}
          <path d="M 366 78 L 410 78" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />
          <g onClick={() => onSelectPart('norm')}>
            <rect x="414" y="62" width="115" height="32" rx="7" {...boxStyle('norm')} />
            <text x="471" y="82" textAnchor="middle" fill="#f4f4f5" fontSize="11" fontWeight="600">
              {normLabel.split(' ')[0]}
            </text>
          </g>
          <path d="M 529 78 L 548 78" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />

          {/* Attention Box */}
          <g onClick={() => onSelectPart('attn')}>
            <rect x="552" y="58" width="174" height="90" rx="9" {...boxStyle('attn')} />
            <text x="639" y="77" textAnchor="middle" fill="#f4f4f5" fontSize="12" fontWeight="700">
              {attnLabel}
            </text>
            <text x="639" y="93" textAnchor="middle" fill="#a1a1aa" fontSize="11">
              RoPE · head_dim={headDim}
            </text>
            {/* Badges inside Attention */}
            <rect x="564" y="103" width="68" height="20" rx="5" fill={cfg.qk_norm ? '#065f46' : '#27272a'} />
            <text x="598" y="117" textAnchor="middle" fill={cfg.qk_norm ? '#6ee7b7' : '#71717a'} fontSize="10" fontWeight="600">
              {cfg.qk_norm ? 'QK-Norm ✓' : 'No QK-Norm'}
            </text>
            <rect x="638" y="103" width="78" height="20" rx="5" fill={cfg.sliding_window ? '#78350f' : '#27272a'} />
            <text x="677" y="117" textAnchor="middle" fill={cfg.sliding_window ? '#fcd34d' : '#a1a1aa'} fontSize="10" fontWeight="600">
              {cfg.sliding_window ? `Win=${cfg.sliding_window}` : 'Full Causal'}
            </text>
            <text x="639" y="139" textAnchor="middle" fill="#71717a" fontSize="10">
              Mixes info across tokens
            </text>
          </g>

          {/* Return wire to Residual Add #1 */}
          <path d="M 639 148 L 639 168 L 382 168" fill="none" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />
          <circle cx="366" cy="168" r="11" fill="#312e81" stroke="#818cf8" strokeWidth="1.8" />
          <text x="366" y="172" textAnchor="middle" fill="#ffffff" fontSize="14" fontWeight="700">+</text>

          {/* Branch 2: Pre-Norm 2 -> MLP / MoE -> + */}
          <path d="M 366 206 L 410 206" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />
          <g onClick={() => onSelectPart('norm')}>
            <rect x="414" y="190" width="115" height="32" rx="7" {...boxStyle('norm')} />
            <text x="471" y="210" textAnchor="middle" fill="#f4f4f5" fontSize="11" fontWeight="600">
              {normLabel.split(' ')[0]}
            </text>
          </g>
          <path d="M 529 206 L 548 206" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />

          {/* MLP / MoE Box */}
          <g onClick={() => onSelectPart('mlp')}>
            <rect x="552" y="186" width="174" height="96" rx="9" {...boxStyle('mlp')} />
            <text x="639" y="206" textAnchor="middle" fill="#f4f4f5" fontSize="12" fontWeight="700">
              {mlpTitle}
            </text>
            <text x="639" y="223" textAnchor="middle" fill="#a1a1aa" fontSize="11">
              {cfg.d_model} → {cfg.d_ff} → {cfg.d_model}
            </text>
            {cfg.mlp_type === 'moe' ? (
              <>
                <rect x="566" y="232" width="146" height="20" rx="5" fill="#4c1d95" />
                <text x="639" y="246" textAnchor="middle" fill="#ddd6fe" fontSize="10" fontWeight="600">
                  Router → Top-{cfg.moe_top_k} of {cfg.n_experts} Experts
                </text>
              </>
            ) : (
              <rect x="572" y="232" width="134" height="20" rx="5" fill="#27272a" />
            )}
            {cfg.mlp_type !== 'moe' && (
              <text x="639" y="246" textAnchor="middle" fill="#a5b4fc" fontSize="10">
                {cfg.mlp_type === 'relu_sq'
                  ? 'down(ReLU(up(x))²)'
                  : cfg.mlp_type === 'swiglu'
                  ? 'down(SiLU(gate)·up)'
                  : 'down(GELU(up(x)))'}
              </text>
            )}
            <text x="639" y="271" textAnchor="middle" fill="#71717a" fontSize="10">
              Per-token nonlinear compute
            </text>
          </g>

          {/* Return wire to Residual Add #2 */}
          <path d="M 639 282 L 639 306 L 382 306" fill="none" stroke="#71717a" strokeWidth="1.5" markerEnd="url(#arrow)" />
          <circle cx="366" cy="306" r="11" fill="#312e81" stroke="#818cf8" strokeWidth="1.8" />
          <text x="366" y="310" textAnchor="middle" fill="#ffffff" fontSize="14" fontWeight="700">+</text>
        </svg>
      </div>
    </div>
  )
}
