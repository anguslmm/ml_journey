import { useEffect, useState } from 'react'
import { api, Artifact, TraceRecord } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

interface Props {
  initialArtifactId?: string
  artifacts: Artifact[]
  onRefresh: () => Promise<void>
  onToast: (msg: string) => void
}

export default function ChatEvalView({ initialArtifactId, artifacts, onRefresh, onToast }: Props) {
  const [subTab, setSubTab] = useState<'chat' | 'traces' | 'image' | 'export'>('chat')

  const llmWeights = artifacts.filter((a) => a.category === 'Weights' && a.modality === 'llm' && a.subtype !== 'sae_weights')
  const imgWeights = artifacts.filter((a) => a.category === 'Weights' && a.subtype === 'dit_checkpoint')
  const corpusArts = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'raw_corpus')

  const [modelId, setModelId] = useState(initialArtifactId || llmWeights[0]?.id || '')
  const [chatHistory, setChatHistory] = useState<Array<{ role: 'user' | 'assistant'; content: string; meta?: string }>>([])
  const [chatInput, setChatInput] = useState('Explain gradient descent in two sentences.')
  const [useChatTemplate, setUseChatTemplate] = useState(true)
  const [temp, setTemp] = useState(0.5)
  const [evalResult, setEvalResult] = useState<Record<string, any> | null>(null)

  const [imgModelId, setImgModelId] = useState(imgWeights[0]?.id || '')
  const [imgPrompt, setImgPrompt] = useState('red circle')
  const [imgGenRes, setImgGenRes] = useState<Record<string, any> | null>(null)

  const [traces, setTraces] = useState<TraceRecord[]>([])
  const [exportResult, setExportResult] = useState<Record<string, any> | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (initialArtifactId) setModelId(initialArtifactId)
    else if (!modelId && llmWeights[0]) setModelId(llmWeights[0].id)
    if (!imgModelId && imgWeights[0]) setImgModelId(imgWeights[0].id)
  }, [initialArtifactId, artifacts.length])

  async function loadTraces() {
    setTraces(await api.listTraces())
  }
  useEffect(() => { loadTraces() }, [])

  async function sendChat() {
    if (!modelId || !chatInput.trim()) return
    const msg = chatInput.trim()
    const next = [...chatHistory, { role: 'user' as const, content: msg }]
    setChatHistory(next)
    setChatInput('')
    setBusy(true)
    try {
      const apiMsgs = useChatTemplate ? next.map((m) => ({ role: m.role, content: m.content })) : [{ role: 'user', content: msg }]
      const res = await api.chatComplete(modelId, apiMsgs, 80, temp, useChatTemplate)
      const tel = res.lathe_telemetry
      setChatHistory([
        ...next,
        { role: 'assistant', content: res.choices?.[0]?.message?.content || '', meta: `TTFT ${tel?.ttft_ms}ms · ${tel?.tokens_per_sec} tok/s` },
      ])
      await loadTraces()
    } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function runEval() {
    if (!modelId) return
    setBusy(true)
    try {
      const evArt = await api.runEval(
        modelId,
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

  async function runImgGen() {
    if (!imgModelId) return
    setBusy(true)
    try { setImgGenRes(await api.generateImage(imgModelId, imgPrompt, 16)) } catch (e: any) { onToast(e.message) } finally { setBusy(false) }
  }

  async function doExport(fmt: string) {
    if (!modelId) return
    setBusy(true)
    try {
      const res = await api.exportWeights(modelId, fmt)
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
      onToast(`Created SFT dataset "${art.name}" from flagged traces!`)
      await onRefresh()
    } catch (e: any) { onToast(e.message) }
  }

  return (
    <div className="space-y-4 text-xs">
      <TabGuide
        title="Chat Playground, Eval & Portable Export"
        summary="Talk to any trained or HF checkpoint via Lathe’s local OpenAI API, score perplexity, capture bad replies into new datasets, or export portable weights."
        bullets={[
          'Chat Playground: Uncheck "Chat Template" when testing raw pretrained base models; keep it checked for Chat-SFT or Instruct models.',
          'Trace Flywheel: Every chat reply is logged in Trace Flywheel—flag mistakes and click Promote to build your next training dataset.',
        ]}
      />

      {/* Clean Underline Tabs */}
      <div className="border-b border-zinc-800 flex items-center gap-6 overflow-x-auto whitespace-nowrap">
        {(
          [
            ['chat', 'Chat & Eval'],
            ['traces', `Trace Flywheel (${traces.length})`],
            ['image', 'Image Gen Serving'],
            ['export', 'Export Portable Weights'],
          ] as const
        ).map(([k, lbl]) => (
          <button
            key={k}
            onClick={() => setSubTab(k)}
            className={`pb-2.5 text-sm font-medium border-b-2 transition cursor-pointer ${
              subTab === k ? 'border-indigo-400 text-white' : 'border-transparent text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {lbl}
          </button>
        ))}
      </div>

      {subTab === 'chat' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-5 space-y-4 max-w-4xl">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 flex-1 min-w-[240px]">
              <select value={modelId} onChange={(e) => setModelId(e.target.value)} className="flex-1 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
                {llmWeights.map((w) => <option key={w.id} value={w.id}>{w.name} ({w.subtype})</option>)}
              </select>
              <label className="flex items-center gap-1.5 px-2.5 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                <span className="text-zinc-400">Temp</span>
                <input type="number" step="0.1" min={0} max={1.5} value={temp} onChange={(e) => setTemp(Number(e.target.value))} className="w-12 bg-transparent font-mono outline-none" />
              </label>
            </div>
            <div className="flex items-center gap-2">
              <button disabled={busy} onClick={runEval} className="px-3 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 font-medium cursor-pointer flex items-center">
                Run Eval <HelpTip term="perplexity" />
              </button>
              <button onClick={() => setChatHistory([])} className="px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 text-zinc-400 hover:text-zinc-200 cursor-pointer">
                Clear
              </button>
            </div>
          </div>

          <label className="flex items-center gap-2 text-zinc-400 cursor-pointer">
            <input type="checkbox" checked={useChatTemplate} onChange={(e) => setUseChatTemplate(e.target.checked)} className="accent-indigo-500" />
            <span>Use Chat Template (&lt;|user|&gt; / &lt;|assistant|&gt;). Uncheck for raw base-model text completion.</span>
            <HelpTip term="ttft" />
          </label>

          <div className="h-80 overflow-y-auto p-4 rounded-xl bg-zinc-950 border border-zinc-800 space-y-3">
            {chatHistory.length === 0 && (
              <div className="text-zinc-500">Send a prompt below to query <code>/v1/chat/completions</code> locally.</div>
            )}
            {chatHistory.map((m, i) => (
              <div key={i} className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}>
                <div className={`max-w-[82%] px-3.5 py-2.5 rounded-xl whitespace-pre-wrap font-mono ${m.role === 'user' ? 'bg-indigo-600 text-white' : 'bg-zinc-900 border border-zinc-800 text-emerald-300'}`}>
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
              onKeyDown={(e) => e.key === 'Enter' && sendChat()}
              placeholder="Message your model..."
              className="flex-1 px-3.5 py-2.5 rounded-lg bg-zinc-950 border border-zinc-800 font-mono"
            />
            <button disabled={busy} onClick={sendChat} className="px-5 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
              {busy ? 'Generating...' : 'Send'}
            </button>
          </div>

          {evalResult && (
            <div className="p-3 rounded-lg bg-zinc-950 border border-indigo-500/50 text-indigo-200">
              Eval Report — Perplexity: <strong>{evalResult.perplexity ?? 'N/A'}</strong> · Pass Rate: <strong>{evalResult.pass_rate_pct}%</strong>
            </div>
          )}
        </div>
      )}

      {subTab === 'traces' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-semibold text-sm">Serving Trace Log &amp; Data Flywheel</h3>
              <p className="text-zinc-400">Flag weak replies and turn them straight into a new SFT dataset.</p>
            </div>
            <button onClick={promoteFlagged} className="px-3.5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer">
              Promote Flagged → SFT Dataset
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead><tr className="border-b border-zinc-800 text-zinc-400"><th className="py-2 pr-2">Trace</th><th className="py-2 pr-2">Prompt</th><th className="py-2 pr-2">Response</th><th className="py-2 pr-2">Latency</th><th className="py-2">Flag</th></tr></thead>
              <tbody className="divide-y divide-zinc-800/70">
                {traces.length === 0 && <tr><td colSpan={5} className="py-5 text-zinc-500">No traces yet — send a chat message first.</td></tr>}
                {traces.map((tr) => (
                  <tr key={tr.id}>
                    <td className="py-2 pr-2 font-mono text-zinc-400">{tr.id}</td>
                    <td className="py-2 pr-2 max-w-[200px] truncate">{tr.prompt}</td>
                    <td className="py-2 pr-2 max-w-[260px] truncate font-mono text-zinc-300">{tr.response}</td>
                    <td className="py-2 pr-2 font-mono text-zinc-400">{tr.latency_ms}ms</td>
                    <td className="py-2">
                      <button onClick={() => toggleFlag(tr)} className={`px-2.5 py-1 rounded border cursor-pointer ${tr.flagged ? 'bg-amber-500/20 border-amber-500 text-amber-300' : 'bg-zinc-950 border-zinc-700 text-zinc-400'}`}>
                        {tr.flagged ? 'Flagged ★' : 'Flag'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subTab === 'image' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-5 space-y-4 max-w-3xl">
          <h3 className="font-semibold text-sm">Image Flow-Matching Serving (/v1/images/generations)</h3>
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-2">
            <select value={imgModelId} onChange={(e) => setImgModelId(e.target.value)} className="sm:col-span-5 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
              {imgWeights.map((w) => <option key={w.id} value={w.id}>{w.name}</option>)}
              {imgWeights.length === 0 && <option value="">Train Image Flow in New Run first</option>}
            </select>
            <input value={imgPrompt} onChange={(e) => setImgPrompt(e.target.value)} className="sm:col-span-5 px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            <button disabled={busy || !imgModelId} onClick={runImgGen} className="sm:col-span-2 py-2 rounded-lg bg-indigo-600 text-white font-semibold cursor-pointer disabled:opacity-50">Generate</button>
          </div>
          {imgGenRes && (
            <div className="space-y-2">
              <div className="text-zinc-400">Euler ODE Denoising Trajectory (noise t=0 → image t=1):</div>
              <div className="flex flex-wrap gap-2.5">
                {(imgGenRes.lathe_trajectory || []).map((fr: any) => (
                  <div key={fr.step} className="p-2 rounded-lg bg-zinc-950 border border-zinc-800 text-center space-y-1">
                    <img src={`data:image/png;base64,${fr.image_b64}`} alt={`t=${fr.t}`} className="w-20 h-20 rounded" style={{ imageRendering: 'pixelated' }} />
                    <div className="font-mono text-[11px] text-zinc-400">t = {fr.t}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {subTab === 'export' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-5 space-y-4 max-w-3xl">
          <h3 className="font-semibold text-sm flex items-center">Export Portable Weights (Zero Lock-In) <HelpTip term="exports" /></h3>
          <select value={modelId} onChange={(e) => setModelId(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
            {llmWeights.map((w) => <option key={w.id} value={w.id}>{w.name} ({w.subtype})</option>)}
          </select>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {[
              ['safetensors', 'Safetensors', 'PyTorch / HF / MLX'],
              ['mlx_4bit', 'MLX 4-bit', 'Apple Silicon fused'],
              ['lora_adapter', 'LoRA Adapter', 'Lightweight diff'],
              ['gguf', 'GGUF Bundle', 'llama.cpp / Ollama'],
            ].map(([fmt, title, sub]) => (
              <button key={fmt} disabled={busy} onClick={() => doExport(fmt)} className="p-3 rounded-xl bg-zinc-950 border border-zinc-800 hover:border-indigo-500 text-left cursor-pointer space-y-0.5">
                <div className="font-semibold text-zinc-100">{title}</div>
                <div className="text-zinc-400">{sub}</div>
              </button>
            ))}
          </div>
          {exportResult && (
            <div className="p-3 rounded-lg bg-zinc-950 border border-emerald-500/40 text-emerald-300 font-mono break-all space-y-1">
              <div>Saved: {exportResult.export_path}</div>
              <div className="text-zinc-400 font-sans">{exportResult.notes}</div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
