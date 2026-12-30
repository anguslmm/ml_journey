import { useEffect, useState } from 'react'
import { api, Artifact, MetricPoint, RunRecord, TraceRecord } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

interface Props {
  initialTab?: 'train' | 'serve'
  activeRunId?: string
  initialArtifactId?: string
  artifacts: Artifact[]
  onRefresh: () => Promise<void>
  onJump: (view: string, opts?: Record<string, any>) => void
  onToast: (msg: string) => void
}

export default function Observability({
  initialTab = 'train',
  activeRunId,
  initialArtifactId,
  artifacts,
  onRefresh,
  onJump,
  onToast,
}: Props) {
  const [tab, setTab] = useState<'train' | 'serve'>(initialTab)
  useEffect(() => setTab(initialTab), [initialTab])

  const [runs, setRuns] = useState<RunRecord[]>([])
  const [selectedRunId, setSelectedRunId] = useState<string>(activeRunId || '')
  const [compareRunId, setCompareRunId] = useState<string>('')
  const [compareMetrics, setCompareMetrics] = useState<MetricPoint[]>([])
  const [runDetail, setRunDetail] = useState<RunRecord | null>(null)
  const [metrics, setMetrics] = useState<MetricPoint[]>([])

  // Multi-turn Chat Playground + Image Gen + Eval + Export
  const llmWeights = artifacts.filter((a) => a.category === 'Weights' && a.modality === 'llm' && a.subtype !== 'sae_weights')
  const imgWeights = artifacts.filter((a) => a.category === 'Weights' && a.subtype === 'dit_checkpoint')
  const corpusArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'raw_corpus')

  const [serveModelId, setServeModelId] = useState(initialArtifactId || llmWeights[0]?.id || '')
  const [chatHistory, setChatHistory] = useState<Array<{ role: 'user' | 'assistant'; content: string; meta?: string }>>([])
  const [chatInput, setChatInput] = useState('Explain gradient descent.')
  const [useChatTemplate, setUseChatTemplate] = useState(true)
  const [temp, setTemp] = useState(0.5)

  const [imgModelId, setImgModelId] = useState(imgWeights[0]?.id || '')
  const [imgPrompt, setImgPrompt] = useState('red circle')
  const [imgGenRes, setImgGenRes] = useState<Record<string, any> | null>(null)

  const [traces, setTraces] = useState<TraceRecord[]>([])
  const [evalResult, setEvalResult] = useState<Record<string, any> | null>(null)
  const [exportResult, setExportResult] = useState<Record<string, any> | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (initialArtifactId) setServeModelId(initialArtifactId)
    else if (!serveModelId && llmWeights[0]) setServeModelId(llmWeights[0].id)
    if (!imgModelId && imgWeights[0]) setImgModelId(imgWeights[0].id)
  }, [initialArtifactId, artifacts.length])

  async function loadRuns() {
    const r = await api.listRuns()
    setRuns(r)
    if (!selectedRunId && r[0]) setSelectedRunId(r[0].id)
  }

  async function loadTraces() {
    setTraces(await api.listTraces())
  }

  useEffect(() => { loadRuns(); loadTraces() }, [])
  useEffect(() => { if (activeRunId) { setSelectedRunId(activeRunId); loadRuns() } }, [activeRunId])

  useEffect(() => {
    if (!compareRunId) { setCompareMetrics([]); return }
    api.getRun(compareRunId).then((r) => setCompareMetrics(r.metrics)).catch(() => setCompareMetrics([]))
  }, [compareRunId])

  useEffect(() => {
    if (!selectedRunId) return
    setMetrics([])
    const es = new EventSource(`/api/runs/${selectedRunId}/stream`)
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'run') setRunDetail(msg.data)
        else if (msg.type === 'status') setRunDetail((prev) => (prev ? { ...prev, status: msg.status } : prev))
        else if (msg.type === 'metric') setMetrics((prev) => [...prev, msg.data])
        else if (msg.type === 'diagnostics') setRunDetail((prev) => (prev ? { ...prev, diagnostics: msg.data } : prev))
        else if (msg.type === 'done') {
          setRunDetail((prev) =>
            prev
              ? { ...prev, status: msg.status, output_artifact_id: msg.output_artifact_id ?? prev.output_artifact_id, error: msg.error ?? prev.error, diagnostics: msg.diagnostics ?? prev.diagnostics }
              : prev
          )
          loadRuns(); onRefresh(); es.close()
        }
      } catch {
        // ignore keepalives
      }
    }
    return () => es.close()
  }, [selectedRunId])

  async function sendChatMessage() {
    if (!serveModelId || !chatInput.trim()) return
    const userMsg = chatInput.trim()
    const nextHist = [...chatHistory, { role: 'user' as const, content: userMsg }]
    setChatHistory(nextHist)
    setChatInput('')
    setBusy(true)
    try {
      const apiMsgs = useChatTemplate
        ? nextHist.map((m) => ({ role: m.role, content: m.content }))
        : [{ role: 'user', content: userMsg }]
      const res = await api.chatComplete(serveModelId, apiMsgs, 64, temp, useChatTemplate)
      const reply = res.choices?.[0]?.message?.content || ''
      const tel = res.lathe_telemetry
      setChatHistory([
        ...nextHist,
        { role: 'assistant', content: reply, meta: `TTFT ${tel?.ttft_ms}ms · ${tel?.tokens_per_sec} tok/s` },
      ])
      await loadTraces()
    } catch (e: any) {
      onToast(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function runImageGen() {
    if (!imgModelId) return onToast('Train an Image Flow-Matching model in Train Studio first!')
    setBusy(true)
    try { setImgGenRes(await api.generateImage(imgModelId, imgPrompt, 16)) } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function runEvalSuite() {
    if (!serveModelId) return
    setBusy(true)
    try {
      const evArt = await api.runEval(
        serveModelId,
        [
          { prompt: 'Machine learning models', expect_contains: '' },
          { prompt: 'A transformer processes', expect_contains: '' },
        ],
        corpusArts[0]?.id || null
      )
      setEvalResult(evArt.metadata)
      await onRefresh()
      onToast(`Saved Eval Report "${evArt.name}"!`)
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function doExport(fmt: string) {
    if (!serveModelId) return
    setBusy(true)
    try {
      const res = await api.exportWeights(serveModelId, fmt)
      setExportResult(res)
      await onRefresh()
      onToast(`Exported ${fmt} bundle to ${res.export_path}`)
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function toggleFlag(tr: TraceRecord) {
    await api.flagTrace(tr.id, !tr.flagged, !tr.flagged ? 'Flagged for fine-tuning' : undefined)
    await loadTraces()
  }

  async function promoteFlagged() {
    try {
      const art = await api.promoteTraces(`prod-traces-sft-${Date.now().toString().slice(-4)}`)
      onToast(`Created SFT dataset "${art.name}" from flagged production traces!`)
      await onRefresh()
    } catch (e: any) { onToast(e.message) }
  }

  const latestMetric = metrics[metrics.length - 1]
  const samples = metrics.filter((m) => m.sample_output)
  const trainPts = metrics.filter((m) => m.train_loss !== null)
  const evalPts = metrics.filter((m) => m.eval_loss !== null)
  const cmpPts = compareMetrics.filter((m) => m.train_loss !== null)
  const maxStep = Math.max(10, ...metrics.map((m) => m.step), ...cmpPts.map((m) => m.step))
  const allLosses = [
    ...trainPts.map((m) => m.train_loss as number),
    ...evalPts.map((m) => m.eval_loss as number),
    ...cmpPts.map((m) => m.train_loss as number),
  ].filter((v) => v >= 0)
  const maxLoss = Math.max(1.0, ...(allLosses.length ? allLosses : [3.0])) * 1.1
  const xOf = (s: number) => 48 + (s / maxStep) * 490
  const yOf = (v: number) => 18 + (1 - Math.min(Math.max(v, 0), maxLoss) / maxLoss) * 165

  return (
    <div className="space-y-4">
      <TabGuide
        title="Observability, Multi-Turn Chat & Portable Export"
        summary="Watch live training curves, compare runs side-by-side (e.g. Muon vs. AdamW), chat with your hosted model, and export weights anywhere."
        bullets={[
          'Training Runs: Watch Train Loss (indigo) vs. Eval Loss (amber) stream live. Use "Overlay Compare Run" to plot a second experiment on the exact same chart.',
          'Chat & Serve: Talk to your pretrained/Chat-SFT mini-nanochat in a multi-turn chat UI. Every message is logged in the Trace Table so you can flag weak answers and turn them into your next SFT dataset!',
          'Export Weights: Download portable Safetensors, MLX 4-bit, or GGUF bundles anytime.',
        ]}
      />

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-semibold text-base">Observability, Chat Playground &amp; Portable Export</h2>
          <p className="text-xs text-zinc-400">Live SSE metrics, multi-run overlay, multi-turn chat serving, image trajectories, and exports.</p>
        </div>
        <div className="flex gap-1.5 text-xs">
          <button onClick={() => setTab('train')} className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer ${tab === 'train' ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'}`}>
            Training Runs ({runs.length})
          </button>
          <button onClick={() => setTab('serve')} className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer ${tab === 'serve' ? 'bg-indigo-600 text-white border-indigo-500' : 'bg-zinc-950 text-zinc-300 border-zinc-800'}`}>
            Chat Playground, Eval &amp; Export
          </button>
        </div>
      </div>

      {tab === 'train' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-3 bg-zinc-900 border border-zinc-800 rounded-xl p-3 space-y-2 text-xs">
            <div className="font-semibold text-zinc-300 px-1">All Runs</div>
            {runs.length === 0 && <div className="text-zinc-500 px-1">No runs yet. Launch one from Train Studio!</div>}
            {runs.map((r) => (
              <button
                key={r.id}
                onClick={() => setSelectedRunId(r.id)}
                className={`w-full text-left p-2.5 rounded-lg border cursor-pointer space-y-1 ${
                  selectedRunId === r.id ? 'bg-indigo-600/20 border-indigo-500 text-zinc-100' : 'bg-zinc-950 border-zinc-800 text-zinc-300'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="font-mono font-semibold truncate">{r.name}</span>
                  <span className={`px-1.5 py-0.5 rounded text-[10px] uppercase ${r.status === 'completed' ? 'bg-emerald-500/20 text-emerald-300' : r.status === 'running' ? 'bg-indigo-500/20 text-indigo-300' : r.status === 'queued_remote' ? 'bg-amber-500/20 text-amber-300' : 'bg-red-500/20 text-red-300'}`}>
                    {r.status}
                  </span>
                </div>
                <div className="text-zinc-500 font-mono">{r.operation} · {r.driver}</div>
              </button>
            ))}
          </div>

          <div className="lg:col-span-9 space-y-4">
            {runDetail ? (
              <>
                {runDetail.diagnostics?.map((d, i) => (
                  <div key={i} className="p-3.5 rounded-xl bg-zinc-900 border border-amber-500/60 text-xs space-y-1">
                    <div className="font-semibold text-amber-300">Plain-English Diagnostic: {d.title}</div>
                    <p className="text-zinc-300">{d.message}</p>
                  </div>
                ))}
                {runDetail.error && (
                  <div className="p-3.5 rounded-xl bg-zinc-900 border border-red-500/60 text-xs text-red-300 font-mono whitespace-pre-wrap">
                    Error: {runDetail.error}
                  </div>
                )}

                <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="font-semibold text-sm font-mono">{runDetail.name} ({runDetail.status})</h3>
                      <p className="text-xs text-zinc-400">Operation: {runDetail.operation} · Driver: {runDetail.driver} · Points: {metrics.length}</p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <select value={compareRunId} onChange={(e) => setCompareRunId(e.target.value)} className="px-2 py-1 rounded bg-zinc-950 border border-zinc-800 font-mono">
                        <option value="">Overlay Compare Run…</option>
                        {runs.filter((r) => r.id !== selectedRunId).map((r) => (
                          <option key={r.id} value={r.id}>Compare: {r.name}</option>
                        ))}
                      </select>
                      {(runDetail.status === 'running' || runDetail.status === 'queued_remote') && (
                        <button onClick={() => api.cancelRun(runDetail.id)} className="px-3 py-1 rounded bg-red-600/80 text-white cursor-pointer">Cancel</button>
                      )}
                      {runDetail.output_artifact_id && (
                        <>
                          <button onClick={() => { setServeModelId(runDetail.output_artifact_id!); setTab('serve') }} className="px-3 py-1 rounded bg-emerald-600 text-white cursor-pointer">
                            Chat / Serve →
                          </button>
                          <button onClick={() => onJump('interp', { artifactId: runDetail.output_artifact_id })} className="px-3 py-1 rounded bg-indigo-600 text-white cursor-pointer">
                            Inspect Internals →
                          </button>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs">
                    <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Step</div><div className="font-mono font-semibold text-sm">{latestMetric?.step ?? '-'}</div></div>
                    <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400 flex items-center">Train Loss <HelpTip term="loss" /></div><div className="font-mono font-semibold text-sm text-indigo-300">{latestMetric?.train_loss ?? '-'}</div></div>
                    <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Eval / Margin</div><div className="font-mono font-semibold text-sm text-amber-300">{evalPts[evalPts.length - 1]?.eval_loss ?? '-'}</div></div>
                    <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400 flex items-center">Grad Norm <HelpTip term="grad_norm" /></div><div className="font-mono font-semibold text-sm">{latestMetric?.grad_norm ?? '-'}</div></div>
                    <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Peak Metal Mem</div><div className="font-mono font-semibold text-sm">{latestMetric?.memory_gb ?? '-'} GB</div></div>
                  </div>

                  <div className="w-full overflow-x-auto bg-zinc-950 border border-zinc-800 rounded-lg p-2">
                    <svg viewBox="0 0 560 215" className="w-full min-w-[320px] h-auto">
                      {[0.25, 0.5, 0.75, 1.0].map((frac) => {
                        const v = maxLoss * frac
                        return (
                          <g key={frac}>
                            <line x1={48} y1={yOf(v)} x2={538} y2={yOf(v)} stroke="#27272a" strokeDasharray="3 3" />
                            <text x={42} y={yOf(v) + 4} textAnchor="end" fill="#a1a1aa" fontSize="12">{v.toFixed(1)}</text>
                          </g>
                        )
                      })}
                      {cmpPts.length > 1 && (
                        <polyline fill="none" stroke="#10b981" strokeDasharray="5 3" strokeWidth="2" points={cmpPts.map((p) => `${xOf(p.step)},${yOf(p.train_loss as number)}`).join(' ')} />
                      )}
                      {trainPts.length > 1 && (
                        <polyline fill="none" stroke="#818cf8" strokeWidth="2.5" points={trainPts.map((p) => `${xOf(p.step)},${yOf(p.train_loss as number)}`).join(' ')} />
                      )}
                      {evalPts.length > 1 && (
                        <polyline fill="none" stroke="#f59e0b" strokeWidth="2.5" points={evalPts.map((p) => `${xOf(p.step)},${yOf(p.eval_loss as number)}`).join(' ')} />
                      )}
                      <text x={48} y={205} fill="#a1a1aa" fontSize="12">Step 0</text>
                      <text x={538} y={205} textAnchor="end" fill="#a1a1aa" fontSize="12">Step {maxStep}</text>
                    </svg>
                  </div>

                  {samples.length > 0 && (
                    <div className="space-y-2 text-xs">
                      <div className="font-semibold text-zinc-300">Sample Outputs Across Steps</div>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                        {samples.slice(-4).map((s) => (
                          <div key={s.step} className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 space-y-1">
                            <div className="flex justify-between text-zinc-400 font-mono"><span>Step {s.step}</span><span>loss: {s.train_loss}</span></div>
                            <div className="font-mono text-zinc-200 whitespace-pre-wrap">{s.sample_output}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-6 text-xs text-zinc-400">
                No training runs yet. Go to <strong>Train Studio</strong> to launch a real MLX job!
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 text-xs">
          {/* Multi-Turn Chat Playground + Eval + Export */}
          <div className="lg:col-span-6 space-y-4">
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-semibold text-sm flex items-center">Multi-Turn Chat Playground <HelpTip term="ttft" /></h3>
                <button onClick={() => setChatHistory([])} className="text-zinc-400 hover:text-zinc-200 cursor-pointer">Clear Chat</button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-12 gap-2">
                <select value={serveModelId} onChange={(e) => setServeModelId(e.target.value)} className="sm:col-span-8 px-2.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
                  {llmWeights.map((w) => <option key={w.id} value={w.id}>{w.name} ({w.subtype})</option>)}
                </select>
                <label className="sm:col-span-4 flex items-center gap-1.5 px-2 rounded-lg bg-zinc-950 border border-zinc-800">
                  <span className="text-zinc-400">Temp</span>
                  <input type="number" step="0.1" min={0} max={1.5} value={temp} onChange={(e) => setTemp(Number(e.target.value))} className="w-full bg-transparent font-mono outline-none" />
                </label>
              </div>

              <label className="flex items-center gap-2 text-zinc-400 cursor-pointer">
                <input type="checkbox" checked={useChatTemplate} onChange={(e) => setUseChatTemplate(e.target.checked)} className="accent-indigo-500" />
                <span>Use Nanochat / Chat template (&lt;|user|&gt; / &lt;|assistant|&gt;). Uncheck for raw base-model text completion.</span>
              </label>

              {/* Conversation Thread */}
              <div className="h-60 overflow-y-auto p-3 rounded-lg bg-zinc-950 border border-zinc-800 space-y-2.5">
                {chatHistory.length === 0 && (
                  <div className="text-zinc-500">Send a message below to test your hosted model via <code>/v1/chat/completions</code>.</div>
                )}
                {chatHistory.map((m, idx) => (
                  <div key={idx} className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}>
                    <div className={`max-w-[85%] px-3 py-2 rounded-xl whitespace-pre-wrap font-mono ${m.role === 'user' ? 'bg-indigo-600 text-white' : 'bg-zinc-900 border border-zinc-800 text-emerald-300'}`}>
                      {m.content}
                    </div>
                    {m.meta && <span className="text-[10px] text-zinc-500 mt-0.5 font-mono">{m.meta}</span>}
                  </div>
                ))}
              </div>

              <div className="flex gap-2">
                <input
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && sendChatMessage()}
                  placeholder="Type a message..."
                  className="flex-1 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono"
                />
                <button disabled={busy} onClick={sendChatMessage} className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
                  Send
                </button>
                <button disabled={busy} onClick={runEvalSuite} className="px-3 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 font-medium cursor-pointer">
                  Eval <HelpTip term="perplexity" />
                </button>
              </div>

              {evalResult && (
                <div className="p-2.5 rounded-lg bg-zinc-950 border border-indigo-500/50 text-indigo-200">
                  Perplexity: <strong>{evalResult.perplexity ?? 'N/A'}</strong> · Pass Rate: <strong>{evalResult.pass_rate_pct}%</strong>
                </div>
              )}
            </div>

            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-2.5">
              <h3 className="font-semibold text-sm flex items-center">Export Portable Weights <HelpTip term="exports" /></h3>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                {[['safetensors', 'Safetensors'], ['mlx_4bit', 'MLX 4-bit'], ['lora_adapter', 'LoRA Adapter'], ['gguf', 'GGUF Bundle']].map(([fmt, title]) => (
                  <button key={fmt} disabled={busy} onClick={() => doExport(fmt)} className="p-2 rounded-lg bg-zinc-950 border border-zinc-800 hover:border-indigo-500 text-center cursor-pointer font-medium">
                    {title}
                  </button>
                ))}
              </div>
              {exportResult && <div className="p-2 rounded bg-zinc-950 border border-emerald-500/40 text-emerald-300 font-mono break-all">{exportResult.export_path}</div>}
            </div>
          </div>

          {/* Right: Image Gen + Trace Flywheel */}
          <div className="lg:col-span-6 space-y-4">
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <h3 className="font-semibold text-sm">Image Serving (/v1/images/generations) &amp; Denoising Trajectory</h3>
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-2">
                <select value={imgModelId} onChange={(e) => setImgModelId(e.target.value)} className="sm:col-span-5 px-2.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
                  {imgWeights.map((w) => <option key={w.id} value={w.id}>{w.name}</option>)}
                  {imgWeights.length === 0 && <option value="">Train Image Flow in Train Studio first</option>}
                </select>
                <input value={imgPrompt} onChange={(e) => setImgPrompt(e.target.value)} className="sm:col-span-5 px-2.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
                <button disabled={busy || !imgModelId} onClick={runImageGen} className="sm:col-span-2 py-2 rounded-lg bg-indigo-600 text-white font-medium cursor-pointer disabled:opacity-50">Gen</button>
              </div>
              {imgGenRes && (
                <div className="flex flex-wrap gap-2">
                  {(imgGenRes.lathe_trajectory || []).map((fr: any) => (
                    <div key={fr.step} className="p-1.5 rounded-lg bg-zinc-950 border border-zinc-800 text-center space-y-1">
                      <img src={`data:image/png;base64,${fr.image_b64}`} alt={`t=${fr.t}`} className="w-16 h-16 rounded" style={{ imageRendering: 'pixelated' }} />
                      <div className="font-mono text-[10px] text-zinc-400">t={fr.t}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="font-semibold text-sm">Trace Log &amp; Data Flywheel</h3>
                  <p className="text-zinc-400">Flag weak chat replies and turn them into a new SFT dataset.</p>
                </div>
                <button onClick={promoteFlagged} className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium cursor-pointer">
                  Promote Flagged → SFT Dataset
                </button>
              </div>
              <div className="overflow-x-auto max-h-60 overflow-y-auto">
                <table className="w-full text-left border-collapse">
                  <thead><tr className="border-b border-zinc-800 text-zinc-400"><th className="py-1.5 pr-2">Prompt</th><th className="py-1.5 pr-2">Response</th><th className="py-1.5 pr-2">Latency</th><th className="py-1.5">Flag</th></tr></thead>
                  <tbody className="divide-y divide-zinc-800/70">
                    {traces.length === 0 && <tr><td colSpan={4} className="py-3 text-zinc-500">Chat on the left to capture traces.</td></tr>}
                    {traces.map((tr) => (
                      <tr key={tr.id}>
                        <td className="py-1.5 pr-2 max-w-[130px] truncate">{tr.prompt}</td>
                        <td className="py-1.5 pr-2 max-w-[160px] truncate font-mono text-zinc-300">{tr.response}</td>
                        <td className="py-1.5 pr-2 font-mono text-zinc-400">{tr.latency_ms}ms</td>
                        <td className="py-1.5">
                          <button onClick={() => toggleFlag(tr)} className={`px-2 py-0.5 rounded border cursor-pointer ${tr.flagged ? 'bg-amber-500/20 border-amber-500 text-amber-300' : 'bg-zinc-950 border-zinc-700 text-zinc-400'}`}>
                            {tr.flagged ? 'Flagged ★' : 'Flag'}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
