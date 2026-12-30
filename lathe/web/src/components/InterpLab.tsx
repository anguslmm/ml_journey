import { useEffect, useState } from 'react'
import { api, Artifact } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

interface Props {
  initialArtifactId?: string
  artifacts: Artifact[]
  onRefresh: () => Promise<void>
  onRunLaunched: (runId: string) => void
  onToast: (msg: string) => void
}

export default function InterpLab({ initialArtifactId, artifacts, onRefresh, onRunLaunched, onToast }: Props) {
  const [subTab, setSubTab] = useState<'logit' | 'sae' | 'vlm'>('logit')

  const llmWeights = artifacts.filter((a) => a.category === 'Weights' && a.modality === 'llm' && a.subtype !== 'sae_weights')
  const localCkpts = llmWeights.filter((a) => a.subtype === 'base_checkpoint')
  const saeWeights = artifacts.filter((a) => a.category === 'Weights' && a.subtype === 'sae_weights')
  const vlmWeights = artifacts.filter((a) => a.category === 'Weights' && a.subtype === 'vlm_checkpoint')
  const corpora = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'raw_corpus')

  // Logit Lens state
  const [artifactId, setArtifactId] = useState(initialArtifactId || llmWeights[0]?.id || '')
  const [prompt, setPrompt] = useState('Machine learning models learn')
  const [data, setData] = useState<Record<string, any> | null>(null)
  const [selectedPos, setSelectedPos] = useState(0)
  const [attnLayerIdx, setAttnLayerIdx] = useState(0)
  const [attnHeadIdx, setAttnHeadIdx] = useState(0)

  // SAE & Live Steering state
  const [saeBaseId, setSaeBaseId] = useState(localCkpts[0]?.id || '')
  const [saeCorpusId, setSaeCorpusId] = useState(corpora[0]?.id || '')
  const [saeLayer, setSaeLayer] = useState(1)
  const [activeSaeId, setActiveSaeId] = useState(saeWeights[0]?.id || '')
  const [steerPrompt, setSteerPrompt] = useState('Machine learning models')
  const [clamps, setClamps] = useState<Record<string, number>>({})
  const [steerResult, setSteerResult] = useState<Record<string, any> | null>(null)

  // VLM Patch Attribution state
  const [vlmId, setVlmId] = useState(vlmWeights[0]?.id || '')
  const [vlmQuestion, setVlmQuestion] = useState('What color and shape is this?')
  const [vlmSampleIdx, setVlmSampleIdx] = useState(0)
  const [vlmRes, setVlmRes] = useState<Record<string, any> | null>(null)

  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (initialArtifactId) {
      const a = artifacts.find((x) => x.id === initialArtifactId)
      if (a?.subtype === 'sae_weights') { setActiveSaeId(a.id); setSubTab('sae') }
      else if (a?.subtype === 'vlm_checkpoint') { setVlmId(a.id); setSubTab('vlm') }
      else setArtifactId(initialArtifactId)
    }
    if (!saeBaseId && localCkpts[0]) setSaeBaseId(localCkpts[0].id)
    if (!saeCorpusId && corpora[0]) setSaeCorpusId(corpora[0].id)
    if (!activeSaeId && saeWeights[0]) setActiveSaeId(saeWeights[0].id)
    if (!vlmId && vlmWeights[0]) setVlmId(vlmWeights[0].id)
  }, [initialArtifactId, artifacts.length])

  async function runLogitProbe() {
    if (!artifactId) return
    setBusy(true)
    try {
      const res = await api.runLogitLens(artifactId, prompt, 5)
      setData(res)
      setSelectedPos(Math.max(0, (res.tokens?.length || 1) - 1))
      setAttnLayerIdx(0); setAttnHeadIdx(0)
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function launchSaeTrain() {
    if (!saeBaseId || !saeCorpusId) return onToast('Pretrain a local MLX checkpoint first so we can capture activations and train an SAE!')
    setBusy(true)
    try {
      const run = await api.launchJob({
        api_version: 'lathe/v1',
        operation: 'train_sae',
        name: `sae-L${saeLayer}`,
        inputs: { base_weights: saeBaseId, dataset: saeCorpusId },
        hyperparams: { layer_idx: saeLayer, expansion_factor: 4, l1_coeff: 0.05, steps: 60 },
        compute: { driver: 'local_mlx' },
      })
      onToast(`Started real MLX Sparse Autoencoder training on Layer ${saeLayer}!`)
      onRunLaunched(run.id)
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function runSteering() {
    const sae = saeWeights.find((a) => a.id === activeSaeId)
    const targetWeightsId = sae?.metadata?.weights_artifact_id || saeBaseId
    if (!sae || !targetWeightsId) return onToast('Train an SAE first!')
    setBusy(true)
    try {
      const res = await api.runSteer(targetWeightsId, sae.id, steerPrompt, clamps)
      setSteerResult(res)
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function makeSteeredDpo() {
    const sae = saeWeights.find((a) => a.id === activeSaeId)
    const targetWeightsId = sae?.metadata?.weights_artifact_id || saeBaseId
    if (!sae || !targetWeightsId) return
    setBusy(true)
    try {
      const ds = await api.synthesizeDpo(
        targetWeightsId,
        sae.id,
        `steered-dpo-${Date.now().toString().slice(-4)}`,
        ['Machine learning models', 'A transformer processes', 'Sparse autoencoders', 'Grouped-query attention'],
        clamps
      )
      onToast(`Synthesized real DPO preference dataset "${ds.name}" (chosen=steered, rejected=baseline)! Go to Train Studio → DPO Alignment!`)
      await onRefresh()
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function runVlmProbe() {
    if (!vlmId) return onToast('Train a Multimodal VLM in Train Studio first!')
    setBusy(true)
    try {
      setVlmRes(await api.queryVlm(vlmId, vlmQuestion, vlmSampleIdx))
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  const activeSae = saeWeights.find((a) => a.id === activeSaeId)
  const saeFeatures: any[] = activeSae?.metadata?.features || []
  const tokenEntry = data?.logit_lens?.[selectedPos]
  const attnLayer = data?.attention_maps?.[attnLayerIdx]
  const attnHead = attnLayer?.heads?.[attnHeadIdx]

  return (
    <div className="space-y-4 text-xs">
      <TabGuide
        title="Interpretability Lab — Looking Inside Your Models"
        summary="Instead of treating neural nets as black boxes, inspect intermediate predictions, attention patterns, sparse features, and visual patch attribution."
        bullets={[
          'Logit Lens: Shows what the model would predict if you stopped early at Layer 1, Layer 2, etc.—click any prompt token to trace how its answer forms.',
          'Attention Q \\ K: Shows which earlier tokens each token looked back at inside every head.',
          'SAE & Live Steering: Trains a Sparse Autoencoder on a layer’s activations to isolate clean features, lets you clamp them live during generation, and synthesizes a DPO dataset from the steered behavior!',
          'VLM Patch Attribution: Shows which 4×4 image patches a Multimodal VLM attended to when answering a visual question.',
        ]}
      />
      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-semibold text-base">Interpretability Lab — Mechanistic &amp; Multimodal</h2>
          <p className="text-zinc-400">Look inside real trained weights: Logit Lens, Attention Heads, Sparse Autoencoders + Live Steering, and VLM Patch Attribution.</p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {(
            [
              ['logit', '1. Logit Lens & Attention'],
              ['sae', `2. SAE & Live Steering (${saeWeights.length})`],
              ['vlm', `3. VLM Patch Attribution (${vlmWeights.length})`],
            ] as const
          ).map(([k, lbl]) => (
            <button key={k} onClick={() => setSubTab(k)} className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer ${subTab === k ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'}`}>
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: LOGIT LENS + ATTENTION */}
      {subTab === 'logit' && (
        <div className="space-y-4">
          <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 grid grid-cols-1 md:grid-cols-12 gap-2.5">
            <select value={artifactId} onChange={(e) => setArtifactId(e.target.value)} className="md:col-span-4 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
              {llmWeights.map((w) => <option key={w.id} value={w.id}>{w.name} ({w.subtype})</option>)}
            </select>
            <input value={prompt} onChange={(e) => setPrompt(e.target.value)} className="md:col-span-6 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            <button disabled={busy || !artifactId} onClick={runLogitProbe} className="md:col-span-2 px-3 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer">
              {busy ? 'Probing...' : 'Run Probe'}
            </button>
          </div>

          {data && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-6 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
                <h3 className="font-semibold text-sm flex items-center">Logit Lens — Click a Token <HelpTip term="logit_lens" /></h3>
                <div className="flex flex-wrap gap-1.5">
                  {(data.tokens || []).map((tok: string, idx: number) => (
                    <button key={idx} onClick={() => setSelectedPos(idx)} className={`px-2 py-1 rounded border font-mono cursor-pointer ${idx === selectedPos ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-200 border-zinc-800'}`}>
                      {JSON.stringify(tok)}
                    </button>
                  ))}
                </div>
                {tokenEntry && (
                  <table className="w-full text-left border-collapse">
                    <thead><tr className="border-b border-zinc-800 text-zinc-400"><th className="py-1.5">Layer</th><th className="py-1.5">Top Next</th><th className="py-1.5">Prob</th><th className="py-1.5">Runner-ups</th></tr></thead>
                    <tbody className="divide-y divide-zinc-800/70">
                      {tokenEntry.layers.map((l: any) => (
                        <tr key={l.layer}>
                          <td className="py-1.5 font-mono text-zinc-400">{l.layer}</td>
                          <td className="py-1.5 font-mono font-semibold">{JSON.stringify(l.top_predictions[0]?.token)}</td>
                          <td className="py-1.5 font-mono">{l.top_predictions[0]?.prob}%</td>
                          <td className="py-1.5 font-mono text-zinc-400">{l.top_predictions.slice(1, 3).map((r: any) => `${JSON.stringify(r.token)} (${r.prob}%)`).join(', ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              <div className="lg:col-span-6 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="font-semibold text-sm flex items-center">Causal Attention Head Heatmap <HelpTip term="attention_qk" /></h3>
                  {data.attention_maps?.length > 0 && (
                    <div className="flex gap-2">
                      <select value={attnLayerIdx} onChange={(e) => setAttnLayerIdx(Number(e.target.value))} className="px-2 py-1 rounded bg-zinc-950 border border-zinc-800 font-mono">
                        {data.attention_maps.map((m: any, i: number) => <option key={m.layer} value={i}>{m.layer}</option>)}
                      </select>
                      <select value={attnHeadIdx} onChange={(e) => setAttnHeadIdx(Number(e.target.value))} className="px-2 py-1 rounded bg-zinc-950 border border-zinc-800 font-mono">
                        {(attnLayer?.heads || []).map((h: any, i: number) => <option key={h.head} value={i}>Head {h.head}</option>)}
                      </select>
                    </div>
                  )}
                </div>
                {attnHead ? (
                  <div className="overflow-x-auto">
                    <table className="border-collapse font-mono text-[11px]">
                      <thead><tr><th className="p-1 text-zinc-500">Q\K</th>{(data.tokens || []).map((t: string, c: number) => <th key={c} className="p-1 text-zinc-400 font-normal">{t.trim() || '␣'}</th>)}</tr></thead>
                      <tbody>
                        {attnHead.matrix.map((row: number[], r: number) => (
                          <tr key={r}>
                            <td className="p-1 text-zinc-400 pr-2">{data.tokens[r]?.trim() || '␣'}</td>
                            {row.map((val: number, c: number) => (
                              <td key={c} className="w-8 h-7 text-center border border-zinc-900" style={{ backgroundColor: `rgba(99, 102, 241, ${Math.min(1, val * 1.15)})`, color: val > 0.45 ? '#fff' : '#a1a1aa' }}>
                                {val > 0.01 ? val.toFixed(2) : ''}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="text-zinc-400">Attention matrices are captured natively for Lathe MLX pretrained checkpoints.</div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 2: REAL SAE TRAINING + LIVE ACTIVATION STEERING + STEERED-TO-DPO */}
      {subTab === 'sae' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-5 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
            <h3 className="font-semibold text-sm flex items-center">Step A: Train a Real Sparse Autoencoder (MLX) <HelpTip term="sae" /></h3>
            <p className="text-zinc-400">Automatically captures Layer residual activations from any pretrained checkpoint and trains a 4× overcomplete L1 SAE.</p>
            <select value={saeBaseId} onChange={(e) => setSaeBaseId(e.target.value)} className="w-full px-2.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
              {localCkpts.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              {localCkpts.length === 0 && <option value="">Pretrain a local MLX model first</option>}
            </select>
            <div className="grid grid-cols-2 gap-2">
              <select value={saeCorpusId} onChange={(e) => setSaeCorpusId(e.target.value)} className="px-2.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                {corpora.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              </select>
              <input type="number" min={1} max={16} value={saeLayer} onChange={(e) => setSaeLayer(Number(e.target.value))} className="px-2.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" placeholder="Layer idx" />
            </div>
            <button disabled={busy || !saeBaseId} onClick={launchSaeTrain} className="w-full py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
              Capture Activations &amp; Train Real SAE →
            </button>
          </div>

          <div className="lg:col-span-7 bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-semibold text-sm">Step B: Explore Discovered Features &amp; Live Activation Steering</h3>
              <select value={activeSaeId} onChange={(e) => { setActiveSaeId(e.target.value); setClamps({}) }} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono">
                {saeWeights.map((s) => <option key={s.id} value={s.id}>{s.name} (L{s.metadata.layer_idx})</option>)}
                {saeWeights.length === 0 && <option value="">No trained SAE yet</option>}
              </select>
            </div>

            {activeSae && saeFeatures.length > 0 ? (
              <>
                <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                  {saeFeatures.slice(0, 8).map((f) => {
                    const val = clamps[String(f.feature_id)] || 0
                    return (
                      <div key={f.feature_id} className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 space-y-1">
                        <div className="flex justify-between items-center">
                          <span className="font-mono font-semibold text-indigo-300">{f.label}</span>
                          <span className="font-mono text-zinc-400">alpha = {val.toFixed(1)} · fires {f.fire_rate_pct}%</span>
                        </div>
                        <input
                          type="range" min={-4} max={6} step={0.5} value={val}
                          onChange={(e) => setClamps((prev) => ({ ...prev, [String(f.feature_id)]: Number(e.target.value) }))}
                          className="w-full accent-indigo-500"
                        />
                        <div className="text-[11px] text-zinc-500 truncate">
                          Top context: "{f.top_examples?.[0]?.context}"
                        </div>
                      </div>
                    )
                  })}
                </div>

                <div className="flex gap-2">
                  <input value={steerPrompt} onChange={(e) => setSteerPrompt(e.target.value)} className="flex-1 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
                  <button disabled={busy} onClick={runSteering} className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer">
                    Run Live Steering
                  </button>
                </div>

                {steerResult && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    <div className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 space-y-1">
                      <div className="text-zinc-400 font-medium">Baseline (Unsteered)</div>
                      <div className="font-mono text-zinc-300 whitespace-pre-wrap">{steerResult.prompt}{steerResult.baseline_output}</div>
                    </div>
                    <div className="p-3 rounded-lg bg-zinc-950 border border-indigo-500 space-y-1">
                      <div className="text-indigo-300 font-medium">Steered (Layer {steerResult.layer_idx})</div>
                      <div className="font-mono text-emerald-300 whitespace-pre-wrap">{steerResult.prompt}{steerResult.steered_output}</div>
                    </div>
                  </div>
                )}

                <div className="pt-1 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800">
                  <span className="text-zinc-400">Unusual Research Path: bake this steering direction permanently via DPO →</span>
                  <button disabled={busy} onClick={makeSteeredDpo} className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-medium cursor-pointer">
                    Synthesize Steered DPO Dataset
                  </button>
                </div>
              </>
            ) : (
              <div className="p-4 rounded-lg bg-zinc-950 border border-dashed border-zinc-800 text-zinc-400">
                Train a real MLX SAE on the left (~3 seconds!) to inspect monosemantic features and clamp them live here.
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 3: MULTIMODAL VLM PATCH ATTRIBUTION */}
      {subTab === 'vlm' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
            <select value={vlmId} onChange={(e) => setVlmId(e.target.value)} className="md:col-span-4 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
              {vlmWeights.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
              {vlmWeights.length === 0 && <option value="">Train a Multimodal VLM in Train Studio first</option>}
            </select>
            <input value={vlmQuestion} onChange={(e) => setVlmQuestion(e.target.value)} className="md:col-span-4 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            <input type="number" min={0} max={90} value={vlmSampleIdx} onChange={(e) => setVlmSampleIdx(Number(e.target.value))} className="md:col-span-2 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" placeholder="Sample #" />
            <button disabled={busy || !vlmId} onClick={runVlmProbe} className="md:col-span-2 px-3 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
              Inspect VLM
            </button>
          </div>

          {vlmRes && (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 items-start">
              <div className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 text-center space-y-2">
                <div className="text-zinc-400">Input Visual Sample</div>
                <img src={`data:image/png;base64,${vlmRes.image_b64}`} alt="VLM input" className="w-28 h-28 mx-auto rounded" style={{ imageRendering: 'pixelated' }} />
              </div>
              <div className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 space-y-2">
                <div className="text-zinc-400">Cross-Modal 4×4 Patch Attribution</div>
                <div className="grid grid-cols-4 gap-1 max-w-[160px] mx-auto">
                  {(vlmRes.patch_attribution_grid || []).flat().map((v: number, idx: number) => (
                    <div key={idx} className="h-9 rounded flex items-center justify-center font-mono text-[10px]" style={{ backgroundColor: `rgba(245, 158, 11, ${Math.min(1, v * 8)})`, color: v > 0.08 ? '#000' : '#a1a1aa' }}>
                      {(v * 100).toFixed(0)}%
                    </div>
                  ))}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 space-y-2">
                <div className="text-zinc-400">Predicted Answer</div>
                <div className="text-lg font-mono font-bold text-emerald-300">{vlmRes.answer} ({vlmRes.confidence_pct}%)</div>
                <div className="space-y-1">
                  {(vlmRes.top_answers || []).map((t: any) => (
                    <div key={t.answer} className="flex justify-between font-mono text-zinc-400"><span>{t.answer}</span><span>{t.prob_pct}%</span></div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
