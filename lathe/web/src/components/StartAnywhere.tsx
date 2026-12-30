import { useState } from 'react'
import { Artifact, formatBytes } from '../api'
import { TabGuide } from './HelpTip'

interface Props {
  artifacts: Artifact[]
  onJump: (view: string, opts?: Record<string, any>) => void
}

export default function StartAnywhere({ artifacts, onJump }: Props) {
  const [filter, setFilter] = useState<string>('all')
  const filtered = filter === 'all' ? artifacts : artifacts.filter((a) => a.category === filter)

  return (
    <div className="space-y-5">
      <TabGuide
        title="Start Anywhere — Home & Artifact Registry"
        summary="Launch any common workflow in one click, or pick any existing dataset/model artifact below to branch off from."
        bullets={[
          'To build your own mini-nanochat: (1) Pretrain LLM with nanochat-d6-mini → (2) Chat SFT on synthetic or starter chat data → (3) Open Tab 5 Chat Playground to talk to it!',
          'Everything in Lathe is a typed, portable Artifact (Parquet datasets, Safetensors weights, Hugging Face tokenizers) saved locally in .lathe/.',
        ]}
      />
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-semibold text-base">Start Anywhere — Common &amp; Research Paths</h2>
              <p className="text-xs text-zinc-400">Every recipe reads and writes standard typed artifacts (Parquet, Safetensors, tokenizer.json) in one unified DAG.</p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <button onClick={() => onJump('studio', { mode: 'pt' })} className="text-left p-3 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-indigo-500 cursor-pointer space-y-1">
              <div className="font-semibold text-zinc-100">1. Pretrain Nanochat (MLX)</div>
              <p className="text-zinc-400">ReLU², QK-Norm, RoPE &amp; Muon optimizer from scratch on M2 Max.</p>
            </button>
            <button onClick={() => onJump('studio', { mode: 'chat_sft' })} className="text-left p-3 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-indigo-500 cursor-pointer space-y-1">
              <div className="font-semibold text-zinc-100">2. Chat SFT (Nanochat Stage 2)</div>
              <p className="text-zinc-400">Teach your pretrained model to chat on starter or synthetic data.</p>
            </button>
            <button onClick={() => onJump('studio', { mode: 'ft' })} className="text-left p-3 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-indigo-500 cursor-pointer space-y-1">
              <div className="font-semibold text-zinc-100">Fine-Tune Open LLM (LoRA)</div>
              <p className="text-zinc-400">Real mlx-lm QLoRA adapters for Qwen, Llama, and Gemma.</p>
            </button>
            <button onClick={() => onJump('studio', { mode: 'image_dit' })} className="text-left p-3 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-indigo-500 cursor-pointer space-y-1">
              <div className="font-semibold text-zinc-100">Image Flow-Matching</div>
              <p className="text-zinc-400">Train real conditioned image generation + denoising trajectories.</p>
            </button>
            <button onClick={() => onJump('studio', { mode: 'vlm' })} className="text-left p-3 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-indigo-500 cursor-pointer space-y-1">
              <div className="font-semibold text-zinc-100">Multimodal VLM</div>
              <p className="text-zinc-400">Vision patches + language decoder + patch attribution.</p>
            </button>
            <button onClick={() => onJump('interp')} className="text-left p-3 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-indigo-500 cursor-pointer space-y-1">
              <div className="font-semibold text-zinc-100">Interpret &amp; Steer</div>
              <p className="text-zinc-400">Logit Lens, Attention, real SAEs &amp; Steered→DPO loop.</p>
            </button>
          </div>
        </div>

        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 flex flex-col justify-between gap-3">
          <div className="space-y-2">
            <h2 className="font-semibold text-base">Not on Rails: Workbench</h2>
            <p className="text-xs text-zinc-400">
              Combine any compatible artifacts across LLM, Image Gen, and Multimodal plugins—or merge checkpoints with SLERP.
            </p>
            <div className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 text-xs text-zinc-300 space-y-1">
              <div className="font-medium">Workspace Summary</div>
              <div className="text-zinc-400">
                {artifacts.length} artifacts · {artifacts.filter((a) => a.category === 'Weights').length} weights ·{' '}
                {artifacts.filter((a) => a.category === 'Dataset').length} datasets
              </div>
            </div>
          </div>
          <div className="flex gap-2 text-xs">
            <button onClick={() => onJump('workbench')} className="flex-1 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium cursor-pointer">
              Workbench DAG →
            </button>
            <button onClick={() => onJump('design')} className="px-3 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 font-medium cursor-pointer">
              + Data / Arch
            </button>
          </div>
        </div>
      </div>

      {/* Typed Artifact Registry */}
      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-base">Typed Artifact Registry</h2>
            <p className="text-xs text-zinc-400">All local artifacts in <code className="text-zinc-300">.lathe/</code> across LLM, Image Gen, and Multimodal plugins.</p>
          </div>
          <div className="flex flex-wrap gap-1.5 text-xs">
            {['all', 'Weights', 'Dataset', 'Architecture', 'Tokenizer', 'Analysis'].map((cat) => (
              <button
                key={cat}
                onClick={() => setFilter(cat)}
                className={`px-2.5 py-1 rounded-md border cursor-pointer ${
                  filter === cat ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'
                }`}
              >
                {cat === 'all' ? `All (${artifacts.length})` : cat}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-zinc-800 text-zinc-400">
                <th className="py-2 pr-3 font-medium">Artifact</th>
                <th className="py-2 pr-3 font-medium">Type &amp; Modality</th>
                <th className="py-2 pr-3 font-medium">Format</th>
                <th className="py-2 pr-3 font-medium">Size</th>
                <th className="py-2 font-medium">Compatible Next Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {filtered.map((a) => (
                <tr key={a.id} className="hover:bg-zinc-950/60">
                  <td className="py-2 pr-3">
                    <div className="font-mono font-medium text-zinc-100">{a.name}</div>
                    <div className="font-mono text-zinc-500">{a.id}</div>
                  </td>
                  <td className="py-2 pr-3">
                    <span className="px-2 py-0.5 rounded bg-zinc-800 text-zinc-200">{a.category}</span>{' '}
                    <span className="font-mono text-zinc-400">{a.subtype}</span>{' '}
                    <span className="px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-mono text-[10px]">{a.modality}</span>
                  </td>
                  <td className="py-2 pr-3 text-zinc-400">{a.format}</td>
                  <td className="py-2 pr-3 font-mono text-zinc-300">{formatBytes(a.size_bytes)}</td>
                  <td className="py-2">
                    <div className="flex flex-wrap gap-1">
                      {(a.compatible_ops || []).slice(0, 3).map((op) => (
                        <button
                          key={op.op_id}
                          onClick={() => {
                            if (op.op_id === 'pretrain') onJump('studio', { mode: 'pt' })
                            else if (op.op_id === 'chat_sft') onJump('studio', { mode: 'chat_sft' })
                            else if (op.op_id === 'finetune_lora') onJump('studio', { mode: 'ft' })
                            else if (op.op_id === 'dpo_align') onJump('studio', { mode: 'dpo' })
                            else if (op.op_id === 'grpo_rlvr') onJump('studio', { mode: 'grpo' })
                            else if (op.op_id === 'train_image_dit') onJump('studio', { mode: 'image_dit' })
                            else if (op.op_id === 'train_vlm') onJump('studio', { mode: 'vlm' })
                            else if (op.op_id === 'logit_lens' || op.op_id === 'train_sae') onJump('interp', { artifactId: a.id })
                            else if (op.op_id === 'serve_local' || op.op_id === 'export_weights' || op.op_id === 'evaluate')
                              onJump('observability', { tab: 'serve', artifactId: a.id })
                            else onJump('workbench', { nodeId: a.id })
                          }}
                          className="px-2 py-0.5 rounded border border-zinc-700 bg-zinc-900 hover:border-indigo-500 cursor-pointer text-zinc-200"
                        >
                          {op.label}
                        </button>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
