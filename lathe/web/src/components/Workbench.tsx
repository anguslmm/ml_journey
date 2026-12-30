import { useEffect, useState } from 'react'
import { api, Artifact, formatBytes } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

interface Props {
  initialNodeId?: string
  artifacts: Artifact[]
  onRefresh: () => Promise<void>
  onJump: (view: string, opts?: Record<string, any>) => void
  onToast: (msg: string) => void
}

export default function Workbench({ initialNodeId, artifacts, onRefresh, onJump, onToast }: Props) {
  const [graph, setGraph] = useState<{ nodes: any[]; edges: any[] }>({ nodes: [], edges: [] })
  const [selectedId, setSelectedId] = useState<string>(initialNodeId || '')
  const [busy, setBusy] = useState(false)

  // Weight Merge panel
  const localCkpts = artifacts.filter((a) => a.category === 'Weights' && a.subtype === 'base_checkpoint')
  const [showMerge, setShowMerge] = useState(false)
  const [mergeA, setMergeA] = useState(localCkpts[0]?.id || '')
  const [mergeB, setMergeB] = useState(localCkpts[1]?.id || localCkpts[0]?.id || '')
  const [mergeAlpha, setMergeAlpha] = useState(0.5)
  const [mergeMethod, setMergeMethod] = useState<'slerp' | 'linear'>('slerp')
  const [mergeName, setMergeName] = useState('merged-slerp-ckpt')

  async function loadGraph() {
    const g = await api.getGraph()
    setGraph(g)
    if (!selectedId && g.nodes[0]) setSelectedId(g.nodes[0].id)
  }

  useEffect(() => { loadGraph() }, [artifacts.length])
  useEffect(() => { if (initialNodeId) setSelectedId(initialNodeId) }, [initialNodeId])

  const selected = graph.nodes.find((n) => n.id === selectedId) || graph.nodes[0]

  async function executeQuickOp(opId: string) {
    if (!selected) return
    if (opId === 'pretrain') return onJump('studio', { mode: 'pt' })
    if (opId === 'chat_sft') return onJump('studio', { mode: 'chat_sft' })
    if (opId === 'finetune_lora') return onJump('studio', { mode: 'ft' })
    if (opId === 'dpo_align') return onJump('studio', { mode: 'dpo' })
    if (opId === 'grpo_rlvr') return onJump('studio', { mode: 'grpo' })
    if (opId === 'train_image_dit') return onJump('studio', { mode: 'image_dit' })
    if (opId === 'train_vlm') return onJump('studio', { mode: 'vlm' })
    if (opId === 'merge_weights') { setShowMerge(true); return }
    if (opId === 'logit_lens' || opId === 'capture_activations' || opId === 'train_sae') {
      return onJump('interp', { artifactId: selected.id })
    }
    if (opId === 'serve_local' || opId === 'export_weights' || opId === 'evaluate') {
      return onJump('observability', { tab: 'serve', artifactId: selected.id })
    }
    if (opId === 'train_tokenizer') {
      setBusy(true)
      try {
        const tok = await api.createTokenizer(`${selected.name}-bpe-1024`, selected.id, 1024)
        onToast(`Trained new BPE tokenizer "${tok.name}" (vocab ${tok.metadata.vocab_size})!`)
        await onRefresh()
        await loadGraph()
        setSelectedId(tok.id)
      } catch (e: any) {
        onToast(`Error: ${e.message}`)
      } finally {
        setBusy(false)
      }
    }
  }

  async function doMerge() {
    if (!mergeA || !mergeB) return onToast('Select two local checkpoints to merge.')
    setBusy(true)
    try {
      const m = await api.mergeWeights({
        artifact_a_id: mergeA, artifact_b_id: mergeB, name: mergeName, alpha: mergeAlpha, method: mergeMethod,
      })
      onToast(`Merged weights via ${mergeMethod.toUpperCase()} → "${m.name}"!`)
      setShowMerge(false)
      await onRefresh()
      await loadGraph()
      setSelectedId(m.id)
    } catch (e: any) {
      onToast(`Merge failed: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  const stages = [
    { label: '1. Blueprints, Data & Tokenizers', cats: ['Architecture', 'Dataset', 'Tokenizer'] },
    { label: '2. Weights, LoRAs, SAEs & DiT/VLM', cats: ['Weights'] },
    { label: '3. Activations, Evals & Endpoints', cats: ['Analysis', 'Endpoint'] },
  ]

  return (
    <div className="space-y-4">
      <TabGuide
        title="Composable Workbench (Artifact Lineage DAG)"
        summary="See how every artifact connects—no forced linear wizard. Click any node to see valid next steps and type guards."
        bullets={[
          'Type Guards prevent mistakes (like feeding raw text directly into DPO) while letting you chain any valid research combination.',
          'Use "Merge Checkpoints (SLERP)" to blend two compatible checkpoints together without extra training.',
        ]}
      />
      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-semibold text-base">Composable Workbench (Multi-Modality Artifact DAG)</h2>
          <p className="text-xs text-zinc-400">
            Not on rails: connect any compatible LLM, Image Gen, or Multimodal artifact in any order, or merge checkpoints with SLERP/Linear interpolation.
          </p>
        </div>
        <div className="flex gap-2 text-xs">
          <button onClick={() => setShowMerge(!showMerge)} className="px-3 py-1.5 rounded-lg bg-indigo-600/20 border border-indigo-500/60 text-indigo-200 cursor-pointer">
            {showMerge ? 'Close Weight Merge' : 'Merge Checkpoints (SLERP)'}
          </button>
          <button onClick={loadGraph} className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 cursor-pointer">
            Refresh ({graph.nodes.length} nodes · {graph.edges.length} edges)
          </button>
        </div>
      </div>

      {showMerge && (
        <div className="bg-zinc-900 border border-indigo-500/60 rounded-xl p-4 space-y-3 text-xs">
          <h3 className="font-semibold text-sm flex items-center">Weight Merger (Linear / SLERP Interpolation) <HelpTip term="slerp" /></h3>
          <div className="grid grid-cols-1 sm:grid-cols-5 gap-2">
            <select value={mergeA} onChange={(e) => setMergeA(e.target.value)} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono">
              {localCkpts.map((c) => <option key={c.id} value={c.id}>A: {c.name}</option>)}
            </select>
            <select value={mergeB} onChange={(e) => setMergeB(e.target.value)} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono">
              {localCkpts.map((c) => <option key={c.id} value={c.id}>B: {c.name}</option>)}
            </select>
            <select value={mergeMethod} onChange={(e) => setMergeMethod(e.target.value as any)} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800">
              <option value="slerp">SLERP (Spherical)</option>
              <option value="linear">Linear Blend</option>
            </select>
            <input type="number" step="0.1" min={0} max={1} value={mergeAlpha} onChange={(e) => setMergeAlpha(Number(e.target.value))} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
            <input value={mergeName} onChange={(e) => setMergeName(e.target.value)} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" placeholder="Output name" />
          </div>
          <button disabled={busy || localCkpts.length < 1} onClick={doMerge} className="px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium cursor-pointer disabled:opacity-50">
            {busy ? 'Merging...' : 'Merge Checkpoints → New Weights Artifact'}
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-8 bg-zinc-900 border border-zinc-800 rounded-xl p-4">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {stages.map((st) => {
              const items = graph.nodes.filter((n) => st.cats.includes(n.category))
              return (
                <div key={st.label} className="space-y-2.5">
                  <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wider">{st.label}</div>
                  {items.length === 0 && (
                    <div className="p-3 rounded-lg bg-zinc-950 border border-dashed border-zinc-800 text-xs text-zinc-500">
                      None yet — run a training, SAE, or eval step.
                    </div>
                  )}
                  {items.map((n) => {
                    const parents = graph.edges.filter((e) => e.target === n.id)
                    const isSel = selected?.id === n.id
                    return (
                      <button
                        key={n.id}
                        onClick={() => setSelectedId(n.id)}
                        className={`w-full text-left p-3 rounded-xl bg-zinc-950 border transition cursor-pointer space-y-1 ${
                          isSel ? 'border-indigo-500 ring-1 ring-indigo-500' : 'border-zinc-800 hover:border-zinc-600'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1 text-[11px]">
                          <span className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-200">{n.category}</span>
                          <span className="px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-mono">{n.modality}</span>
                        </div>
                        <div className="font-mono font-semibold text-xs text-zinc-100 break-all">{n.name}</div>
                        <div className="text-[11px] text-zinc-500 flex items-center justify-between">
                          <span className="font-mono">{n.subtype} · {formatBytes(n.size_bytes)}</span>
                          {parents.length > 0 && <span className="text-emerald-400">← {parents.length}</span>}
                        </div>
                      </button>
                    )
                  })}
                </div>
              )
            })}
          </div>
        </div>

        {/* Node Inspector */}
        <div className="lg:col-span-4 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3 text-xs">
          {selected ? (
            <>
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-semibold text-sm break-all">{selected.name}</h3>
                <span className="px-2 py-0.5 rounded bg-zinc-800 text-zinc-200 shrink-0">{selected.category}</span>
              </div>
              <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 space-y-1 font-mono text-[11px]">
                <div className="flex justify-between"><span className="text-zinc-400">Modality:</span><span className="text-indigo-300">{selected.modality}</span></div>
                <div className="flex justify-between"><span className="text-zinc-400">Subtype:</span><span>{selected.subtype}</span></div>
                <div className="flex justify-between"><span className="text-zinc-400">Format:</span><span className="text-right">{selected.format}</span></div>
                <div className="flex justify-between"><span className="text-zinc-400">Size:</span><span>{formatBytes(selected.size_bytes)}</span></div>
              </div>

              <div className="space-y-1.5">
                <div className="font-semibold text-emerald-400">Compatible Next Operations</div>
                {(selected.valid_ops || []).map((op: any) => (
                  <button
                    key={op.op_id}
                    disabled={busy}
                    onClick={() => executeQuickOp(op.op_id)}
                    className="w-full text-left p-2 rounded-lg bg-zinc-950 border border-zinc-800 hover:border-emerald-500 cursor-pointer space-y-0.5"
                  >
                    <div className="font-medium text-zinc-100">✓ {op.label}</div>
                    <div className="text-zinc-400 text-[11px]">{op.description}</div>
                    <div className="text-[11px] font-mono text-indigo-400">Produces: {op.produces}</div>
                  </button>
                ))}
              </div>

              <div className="space-y-1 pt-1">
                <div className="font-semibold text-zinc-400">Type Guards (Blocked)</div>
                {(selected.blocked_ops || []).slice(0, 3).map((b: any) => (
                  <div key={b.op_id} className="p-2 rounded bg-zinc-950 border border-zinc-800/70 text-[11px] text-zinc-400">
                    <span className="text-red-400 font-medium">✗ {b.label}:</span> {b.reason}
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div className="text-zinc-400">Select an artifact node to inspect it.</div>
          )}
        </div>
      </div>
    </div>
  )
}
