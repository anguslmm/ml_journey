import { useEffect, useState } from 'react'
import { Copy, Play, Star, Swords } from 'lucide-react'
import { api, Artifact, ExperimentGroup, MetricPoint, RunRecord } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

const SERIES_COLORS = ['#818cf8', '#10b981', '#f59e0b', '#f43f5e', '#38bdf8']

interface Props {
  activeRunId?: string
  artifacts: Artifact[]
  onRefresh: () => Promise<void>
  onCloneSpec: (spec: Record<string, any>) => void
  onJump: (view: string, opts?: Record<string, any>) => void
  onToast: (msg: string) => void
}

export default function ExperimentsView({
  activeRunId,
  artifacts,
  onRefresh,
  onCloneSpec,
  onJump,
  onToast,
}: Props) {
  const [subTab, setSubTab] = useState<'compare' | 'live' | 'arena'>(activeRunId ? 'live' : 'compare')
  const [experiments, setExperiments] = useState<ExperimentGroup[]>([])
  const [activeExp, setActiveExp] = useState<string>('ALL')
  const [checkedIds, setCheckedIds] = useState<string[]>([])
  const [compareData, setCompareData] = useState<{ runs: any[]; diff_keys: string[]; same_keys: string[] } | null>(null)

  // Live Run Inspector
  const [selectedRunId, setSelectedRunId] = useState<string>(activeRunId || '')
  const [runDetail, setRunDetail] = useState<RunRecord | null>(null)
  const [metrics, setMetrics] = useState<MetricPoint[]>([])
  const [editExp, setEditExp] = useState('')
  const [editNotes, setEditNotes] = useState('')

  // Checkpoint Arena (A vs B)
  const llmWeights = artifacts.filter((a) => a.category === 'Weights' && a.modality === 'llm' && a.subtype !== 'sae_weights')
  const [modelA, setModelA] = useState(llmWeights[0]?.id || '')
  const [modelB, setModelB] = useState(llmWeights[1]?.id || llmWeights[0]?.id || '')
  const [arenaPrompts, setArenaPrompts] = useState(
    'Explain gradient descent in one sentence.\nWhat does QK-Norm do in a Transformer?\nClassify HTTP 502 error in JSON.'
  )
  const [arenaChatTpl, setArenaChatTpl] = useState(true)
  const [arenaResult, setArenaResult] = useState<{ model_a: string; model_b: string; rows: any[] } | null>(null)
  const [arenaBusy, setArenaBusy] = useState(false)

  async function loadExperiments() {
    const exps = await api.listExperiments()
    setExperiments(exps)
    const allRuns = exps.flatMap((e) => e.runs)
    if (!selectedRunId && allRuns[0]) setSelectedRunId(allRuns[0].id)
  }

  useEffect(() => {
    loadExperiments()
  }, [])

  useEffect(() => {
    if (activeRunId) {
      setSelectedRunId(activeRunId)
      setSubTab('live')
      loadExperiments()
    }
  }, [activeRunId])

  useEffect(() => {
    if (!modelA && llmWeights[0]) setModelA(llmWeights[0].id)
    if (!modelB && (llmWeights[1] || llmWeights[0])) setModelB((llmWeights[1] || llmWeights[0]).id)
  }, [artifacts.length])

  // Auto-fetch diff & overlaid series when 2+ runs are checked
  useEffect(() => {
    if (checkedIds.length < 2) {
      setCompareData(null)
      return
    }
    api.compareRuns(checkedIds).then(setCompareData).catch(() => {})
  }, [checkedIds])

  // SSE stream for Live Run Inspector
  useEffect(() => {
    if (!selectedRunId) return
    setMetrics([])
    const es = new EventSource(`/api/runs/${selectedRunId}/stream`)
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'run') {
          setRunDetail(msg.data)
          setEditExp(msg.data.experiment || 'default')
          setEditNotes(msg.data.notes || '')
        } else if (msg.type === 'status') {
          setRunDetail((prev) => (prev ? { ...prev, status: msg.status } : prev))
        } else if (msg.type === 'metric') {
          setMetrics((prev) => [...prev, msg.data])
        } else if (msg.type === 'diagnostics') {
          setRunDetail((prev) => (prev ? { ...prev, diagnostics: msg.data } : prev))
        } else if (msg.type === 'done') {
          setRunDetail((prev) =>
            prev
              ? {
                  ...prev,
                  status: msg.status,
                  output_artifact_id: msg.output_artifact_id ?? prev.output_artifact_id,
                  error: msg.error ?? prev.error,
                  diagnostics: msg.diagnostics ?? prev.diagnostics,
                }
              : prev
          )
          loadExperiments()
          onRefresh()
          es.close()
        }
      } catch {
        // ignore keepalives
      }
    }
    return () => es.close()
  }, [selectedRunId])

  const allRuns = experiments.flatMap((e) => e.runs)
  const visibleRuns = activeExp === 'ALL' ? allRuns : experiments.find((e) => e.name === activeExp)?.runs || []

  function toggleCheck(id: string) {
    setCheckedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev.slice(-3), id]))
  }

  async function toggleStar(r: RunRecord) {
    await api.patchRun(r.id, { starred: !r.starred })
    await loadExperiments()
  }

  async function saveRunMeta() {
    if (!runDetail) return
    const updated = await api.patchRun(runDetail.id, { experiment: editExp, notes: editNotes })
    setRunDetail(updated)
    await loadExperiments()
    onToast('Saved experiment group & notes.')
  }

  async function runArena() {
    if (!modelA || !modelB) return
    setArenaBusy(true)
    try {
      const res = await api.arenaCompare({
        model_a_id: modelA,
        model_b_id: modelB,
        prompts: arenaPrompts.split('\n').filter((p) => p.trim()),
        use_chat_template: arenaChatTpl,
        max_tokens: 64,
        temperature: 0.4,
      })
      setArenaResult(res)
    } catch (e: any) {
      onToast(e.message)
    } finally {
      setArenaBusy(false)
    }
  }

  // Geometry for single live run chart
  const trainPts = metrics.filter((m) => m.train_loss !== null)
  const evalPts = metrics.filter((m) => m.eval_loss !== null)
  const maxStep = Math.max(10, ...metrics.map((m) => m.step))
  const maxLoss = Math.max(1.0, ...trainPts.map((m) => m.train_loss || 0), ...evalPts.map((m) => m.eval_loss || 0)) * 1.1
  const xOf = (s: number) => 48 + (s / maxStep) * 490
  const yOf = (v: number) => 18 + (1 - Math.min(Math.max(v, 0), maxLoss) / maxLoss) * 165

  // Geometry for multi-run overlaid compare chart
  const cmpMaxStep = Math.max(
    10,
    ...(compareData?.runs.flatMap((r) => (r.metrics || []).map((m: any) => m.step)) || [10])
  )
  const cmpMaxLoss =
    Math.max(
      1.0,
      ...(compareData?.runs.flatMap((r) => (r.metrics || []).map((m: any) => m.train_loss || 0)) || [2.0])
    ) * 1.1

  return (
    <div className="space-y-4 text-xs">
      <TabGuide
        title="Experiments Cockpit"
        summary="Group runs, compare what changed automatically, clone & tweak any run in 1 click, and pit checkpoints head-to-head."
        bullets={[
          'Experiments & Diff: Check 2–4 runs in the table to overlay their loss curves and see ONLY the hyperparams that differed.',
          'Clone & Tweak: Click the copy icon on any run to pre-fill New Run with its exact setup so you change just one variable.',
          'Checkpoint Arena: Run identical test prompts against Model A vs. Model B side-by-side to verify real quality gains.',
        ]}
      />

      {/* Clean Underline Sub-Tabs */}
      <div className="border-b border-zinc-800 flex items-center gap-6">
        {(
          [
            ['compare', `Experiments & Diff (${allRuns.length})`],
            ['live', 'Live Run Inspector'],
            ['arena', 'Checkpoint Arena (A vs B)'],
          ] as const
        ).map(([k, lbl]) => (
          <button
            key={k}
            onClick={() => setSubTab(k)}
            className={`pb-2.5 text-sm font-medium border-b-2 transition cursor-pointer ${
              subTab === k
                ? 'border-indigo-400 text-white'
                : 'border-transparent text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {lbl}
          </button>
        ))}
      </div>

      {/* TAB 1: EXPERIMENTS TABLE + AUTO-DIFF + OVERLAID CURVES */}
      {subTab === 'compare' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Experiment Folders */}
          <div className="lg:col-span-3 bg-zinc-900 border border-zinc-800 rounded-xl p-3 space-y-1.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 px-2 pb-1">
              Experiment Groups
            </div>
            <button
              onClick={() => setActiveExp('ALL')}
              className={`w-full text-left px-2.5 py-2 rounded-lg flex justify-between items-center cursor-pointer ${
                activeExp === 'ALL' ? 'bg-indigo-500/15 text-white font-medium' : 'text-zinc-300 hover:bg-zinc-800/60'
              }`}
            >
              <span>All Runs</span>
              <span className="font-mono text-zinc-400">{allRuns.length}</span>
            </button>
            {experiments.map((exp) => (
              <button
                key={exp.name}
                onClick={() => setActiveExp(exp.name)}
                className={`w-full text-left px-2.5 py-2 rounded-lg space-y-0.5 cursor-pointer ${
                  activeExp === exp.name ? 'bg-indigo-500/15 text-white font-medium' : 'text-zinc-300 hover:bg-zinc-800/60'
                }`}
              >
                <div className="flex justify-between items-center gap-1">
                  <span className="truncate">{exp.name}</span>
                  <span className="font-mono text-zinc-400">{exp.run_count}</span>
                </div>
                {exp.best_eval_loss !== null && (
                  <div className="text-[11px] text-zinc-500 font-mono">best eval: {exp.best_eval_loss}</div>
                )}
              </button>
            ))}
          </div>

          {/* Runs Table + Diff Panel */}
          <div className="lg:col-span-9 space-y-4">
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="font-semibold text-sm">
                    {activeExp === 'ALL' ? 'All Runs' : `Experiment: ${activeExp}`}
                  </h3>
                  <p className="text-zinc-400">Check 2–4 runs to auto-diff their hyperparams and overlay loss curves.</p>
                </div>
                <button
                  onClick={() => onJump('new_run')}
                  className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium flex items-center gap-1.5 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" /> New Run / Sweep
                </button>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-zinc-800 text-zinc-400">
                      <th className="py-2 pr-2 w-8">Cmp</th>
                      <th className="py-2 pr-2 w-7">★</th>
                      <th className="py-2 pr-3">Run</th>
                      <th className="py-2 pr-3">Op / Status</th>
                      <th className="py-2 pr-3">Train Loss <HelpTip term="loss" /></th>
                      <th className="py-2 pr-3">Best Eval</th>
                      <th className="py-2 pr-3">Tok/s · Mem</th>
                      <th className="py-2 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/70">
                    {visibleRuns.length === 0 && (
                      <tr>
                        <td colSpan={8} className="py-6 text-center text-zinc-500">
                          No runs yet. Click <strong>New Run / Sweep</strong> to start an experiment!
                        </td>
                      </tr>
                    )}
                    {visibleRuns.map((r) => (
                      <tr key={r.id} className="hover:bg-zinc-950/60">
                        <td className="py-2 pr-2">
                          <input
                            type="checkbox"
                            checked={checkedIds.includes(r.id)}
                            onChange={() => toggleCheck(r.id)}
                            className="accent-indigo-500 cursor-pointer"
                          />
                        </td>
                        <td className="py-2 pr-2">
                          <button onClick={() => toggleStar(r)} className="cursor-pointer" title="Mark as baseline/winner">
                            <Star className={`w-3.5 h-3.5 ${r.starred ? 'fill-amber-400 text-amber-400' : 'text-zinc-600 hover:text-zinc-400'}`} />
                          </button>
                        </td>
                        <td className="py-2 pr-3">
                          <button
                            onClick={() => {
                              setSelectedRunId(r.id)
                              setSubTab('live')
                            }}
                            className="font-mono font-semibold text-zinc-100 hover:text-indigo-300 cursor-pointer text-left"
                          >
                            {r.name}
                          </button>
                          <div className="text-[11px] text-zinc-500 truncate max-w-[180px]">{r.experiment} {r.notes ? `· ${r.notes}` : ''}</div>
                        </td>
                        <td className="py-2 pr-3">
                          <span className="font-mono text-zinc-300">{r.operation}</span>{' '}
                          <span className={`px-1.5 py-0.5 rounded text-[10px] uppercase ${r.status === 'completed' ? 'bg-emerald-500/20 text-emerald-300' : r.status === 'running' ? 'bg-indigo-500/20 text-indigo-300' : 'bg-zinc-800 text-zinc-400'}`}>
                            {r.status}
                          </span>
                        </td>
                        <td className="py-2 pr-3 font-mono text-indigo-300">{r.summary?.latest_train_loss ?? '-'}</td>
                        <td className="py-2 pr-3 font-mono text-amber-300">{r.summary?.best_eval_loss ?? '-'}</td>
                        <td className="py-2 pr-3 font-mono text-zinc-400">
                          {r.summary?.avg_tps ?? '-'} · {r.summary?.peak_memory_gb ?? '-'} GB
                        </td>
                        <td className="py-2 text-right whitespace-nowrap space-x-1.5">
                          <button
                            onClick={() => {
                              onCloneSpec(r.spec)
                              onToast(`Cloned "${r.name}" into New Run — tweak one knob and launch!`)
                            }}
                            title="Clone & Tweak"
                            className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-200 inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Copy className="w-3 h-3" /> Clone
                          </button>
                          <button
                            onClick={() => {
                              setSelectedRunId(r.id)
                              setSubTab('live')
                            }}
                            className="px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-200 cursor-pointer"
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Auto-Diff + Overlaid Loss Chart */}
            {compareData && compareData.runs.length >= 2 && (
              <div className="bg-zinc-900 border border-indigo-500/50 rounded-xl p-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-semibold text-sm text-indigo-300">
                    Side-by-Side Comparison ({compareData.runs.length} runs)
                  </h3>
                  <div className="flex flex-wrap gap-3">
                    {compareData.runs.map((r, i) => (
                      <span key={r.id} className="flex items-center gap-1.5 font-mono">
                        <span className="w-3 h-1 rounded inline-block" style={{ backgroundColor: SERIES_COLORS[i % SERIES_COLORS.length] }} />
                        {r.name}
                      </span>
                    ))}
                  </div>
                </div>

                {/* Overlaid SVG Curves */}
                <div className="bg-zinc-950 border border-zinc-800 rounded-lg p-2 overflow-x-auto">
                  <svg viewBox="0 0 560 205" className="w-full min-w-[320px] h-auto">
                    {[0.25, 0.5, 0.75, 1.0].map((frac) => {
                      const v = cmpMaxLoss * frac
                      const y = 16 + (1 - frac) * 155
                      return (
                        <g key={frac}>
                          <line x1={48} y1={y} x2={538} y2={y} stroke="#27272a" strokeDasharray="3 3" />
                          <text x={42} y={y + 4} textAnchor="end" fill="#a1a1aa" fontSize="12">{v.toFixed(1)}</text>
                        </g>
                      )
                    })}
                    {compareData.runs.map((r, i) => {
                      const pts = (r.metrics || []).filter((m: any) => m.train_loss !== null)
                      if (pts.length < 2) return null
                      const poly = pts
                        .map((p: any) => {
                          const x = 48 + (p.step / cmpMaxStep) * 490
                          const y = 16 + (1 - Math.min(Math.max(p.train_loss, 0), cmpMaxLoss) / cmpMaxLoss) * 155
                          return `${x},${y}`
                        })
                        .join(' ')
                      return <polyline key={r.id} fill="none" stroke={SERIES_COLORS[i % SERIES_COLORS.length]} strokeWidth="2.5" points={poly} />
                    })}
                    <text x={48} y={195} fill="#a1a1aa" fontSize="12">Step 0</text>
                    <text x={538} y={195} textAnchor="end" fill="#a1a1aa" fontSize="12">Step {cmpMaxStep}</text>
                  </svg>
                </div>

                {/* Auto-Diff Hyperparameter Table */}
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-zinc-800 text-zinc-400">
                        <th className="py-1.5 pr-3">Changed Knob / Metric</th>
                        {compareData.runs.map((r, i) => (
                          <th key={r.id} className="py-1.5 pr-3 font-mono" style={{ color: SERIES_COLORS[i % SERIES_COLORS.length] }}>
                            {r.name}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-800/70">
                      <tr className="bg-zinc-950/60">
                        <td className="py-1.5 pr-3 font-semibold text-zinc-200">Latest Train Loss</td>
                        {compareData.runs.map((r) => <td key={r.id} className="py-1.5 pr-3 font-mono">{r.summary?.latest_train_loss ?? '-'}</td>)}
                      </tr>
                      <tr className="bg-zinc-950/60">
                        <td className="py-1.5 pr-3 font-semibold text-zinc-200">Best Eval Loss (PPL)</td>
                        {compareData.runs.map((r) => (
                          <td key={r.id} className="py-1.5 pr-3 font-mono">
                            {r.summary?.best_eval_loss ?? '-'} {r.summary?.perplexity ? `(${r.summary.perplexity})` : ''}
                          </td>
                        ))}
                      </tr>
                      {compareData.diff_keys.length === 0 ? (
                        <tr><td colSpan={compareData.runs.length + 1} className="py-2 text-zinc-500">All recorded hyperparams were identical across selected runs.</td></tr>
                      ) : (
                        compareData.diff_keys.map((k) => (
                          <tr key={k}>
                            <td className="py-1.5 pr-3 font-mono text-amber-300">{k}</td>
                            {compareData.runs.map((r) => (
                              <td key={r.id} className="py-1.5 pr-3 font-mono text-zinc-100">
                                {String(r.flat_config?.[k] ?? '—')}
                              </td>
                            ))}
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: LIVE RUN INSPECTOR */}
      {subTab === 'live' && (
        <div className="space-y-4">
          {runDetail ? (
            <>
              {runDetail.diagnostics?.map((d, i) => (
                <div key={i} className="p-3.5 rounded-xl bg-zinc-900 border border-amber-500/60 space-y-1">
                  <div className="font-semibold text-amber-300">Diagnostic: {d.title}</div>
                  <p className="text-zinc-300">{d.message}</p>
                </div>
              ))}
              {runDetail.error && (
                <div className="p-3.5 rounded-xl bg-zinc-900 border border-red-500/60 text-red-300 font-mono whitespace-pre-wrap">
                  Error: {runDetail.error}
                </div>
              )}

              <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <select
                        value={selectedRunId}
                        onChange={(e) => setSelectedRunId(e.target.value)}
                        className="px-2.5 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 font-mono font-semibold text-sm"
                      >
                        {allRuns.map((r) => <option key={r.id} value={r.id}>{r.name} ({r.status})</option>)}
                      </select>
                      <span className="px-2 py-0.5 rounded bg-zinc-800 font-mono">{runDetail.operation}</span>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button onClick={() => onCloneSpec(runDetail.spec)} className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 cursor-pointer flex items-center gap-1">
                      <Copy className="w-3.5 h-3.5" /> Clone &amp; Tweak
                    </button>
                    {(runDetail.status === 'running' || runDetail.status === 'queued_remote') && (
                      <button onClick={() => api.cancelRun(runDetail.id)} className="px-3 py-1.5 rounded-lg bg-red-600/80 text-white cursor-pointer">Cancel</button>
                    )}
                    {runDetail.output_artifact_id && (
                      <>
                        <button onClick={() => onJump('chat', { artifactId: runDetail.output_artifact_id })} className="px-3 py-1.5 rounded-lg bg-emerald-600 text-white cursor-pointer">
                          Chat / Export →
                        </button>
                        <button onClick={() => onJump('interp', { artifactId: runDetail.output_artifact_id })} className="px-3 py-1.5 rounded-lg bg-indigo-600 text-white cursor-pointer">
                          Inspect Internals →
                        </button>
                      </>
                    )}
                  </div>
                </div>

                {/* KPIs */}
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Step</div><div className="font-mono font-semibold text-sm">{metrics[metrics.length - 1]?.step ?? '-'}</div></div>
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400 flex items-center">Train Loss <HelpTip term="loss" /></div><div className="font-mono font-semibold text-sm text-indigo-300">{metrics[metrics.length - 1]?.train_loss ?? '-'}</div></div>
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Latest Eval</div><div className="font-mono font-semibold text-sm text-amber-300">{evalPts[evalPts.length - 1]?.eval_loss ?? '-'}</div></div>
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400 flex items-center">Grad Norm <HelpTip term="grad_norm" /></div><div className="font-mono font-semibold text-sm">{metrics[metrics.length - 1]?.grad_norm ?? '-'}</div></div>
                  <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800"><div className="text-zinc-400">Peak Metal</div><div className="font-mono font-semibold text-sm">{metrics[metrics.length - 1]?.memory_gb ?? '-'} GB</div></div>
                </div>

                {/* Loss SVG */}
                <div className="bg-zinc-950 border border-zinc-800 rounded-lg p-2 overflow-x-auto">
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
                    {trainPts.length > 1 && <polyline fill="none" stroke="#818cf8" strokeWidth="2.5" points={trainPts.map((p) => `${xOf(p.step)},${yOf(p.train_loss as number)}`).join(' ')} />}
                    {evalPts.length > 1 && <polyline fill="none" stroke="#f59e0b" strokeWidth="2.5" points={evalPts.map((p) => `${xOf(p.step)},${yOf(p.eval_loss as number)}`).join(' ')} />}
                    <text x={48} y={205} fill="#a1a1aa" fontSize="12">Step 0</text>
                    <text x={538} y={205} textAnchor="end" fill="#a1a1aa" fontSize="12">Step {maxStep}</text>
                  </svg>
                </div>

                {/* Experiment Group & Research Notes */}
                <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 pt-2 border-t border-zinc-800">
                  <input value={editExp} onChange={(e) => setEditExp(e.target.value)} placeholder="Experiment group" className="sm:col-span-3 px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
                  <input value={editNotes} onChange={(e) => setEditNotes(e.target.value)} placeholder="Research notes (what did you learn from this run?)" className="sm:col-span-7 px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800" />
                  <button onClick={saveRunMeta} className="sm:col-span-2 px-3 py-1.5 rounded bg-zinc-800 hover:bg-zinc-700 font-medium cursor-pointer">Save Notes</button>
                </div>

                {/* Sample Outputs */}
                {metrics.some((m) => m.sample_output) && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {metrics.filter((m) => m.sample_output).slice(-4).map((s) => (
                      <div key={s.step} className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 space-y-1">
                        <div className="flex justify-between text-zinc-400 font-mono"><span>Step {s.step}</span><span>loss: {s.train_loss}</span></div>
                        <div className="font-mono text-zinc-200 whitespace-pre-wrap">{s.sample_output}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-6 text-zinc-400">Select or launch a run first.</div>
          )}
        </div>
      )}

      {/* TAB 3: CHECKPOINT ARENA (A vs B) */}
      {subTab === 'arena' && (
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-4">
          <div className="flex items-center gap-2">
            <Swords className="w-4 h-4 text-indigo-400" />
            <h3 className="font-semibold text-sm">Side-by-Side Checkpoint Arena (Model A vs. Model B)</h3>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="text-indigo-300 font-medium">Model A (Baseline)</span>
              <select value={modelA} onChange={(e) => setModelA(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
                {llmWeights.map((w) => <option key={w.id} value={w.id}>{w.name} ({w.subtype})</option>)}
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-emerald-300 font-medium">Model B (Candidate)</span>
              <select value={modelB} onChange={(e) => setModelB(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono">
                {llmWeights.map((w) => <option key={w.id} value={w.id}>{w.name} ({w.subtype})</option>)}
              </select>
            </label>
          </div>

          <textarea
            rows={3}
            value={arenaPrompts}
            onChange={(e) => setArenaPrompts(e.target.value)}
            placeholder="Enter test prompts (1 per line)..."
            className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono"
          />

          <div className="flex flex-wrap items-center justify-between gap-2">
            <label className="flex items-center gap-2 text-zinc-400 cursor-pointer">
              <input type="checkbox" checked={arenaChatTpl} onChange={(e) => setArenaChatTpl(e.target.checked)} className="accent-indigo-500" />
              <span>Format with Chat Template</span>
            </label>
            <button disabled={arenaBusy} onClick={runArena} className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
              {arenaBusy ? 'Running Both Models...' : 'Run Side-by-Side Arena →'}
            </button>
          </div>

          {arenaResult && (
            <div className="space-y-3 pt-2 border-t border-zinc-800">
              {arenaResult.rows.map((row, idx) => (
                <div key={idx} className="p-3 rounded-xl bg-zinc-950 border border-zinc-800 space-y-2">
                  <div className="font-medium text-zinc-200">Prompt: <span className="font-mono text-zinc-300">{row.prompt}</span></div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    <div className="p-2.5 rounded-lg bg-zinc-900 border border-indigo-500/40 space-y-1">
                      <div className="flex justify-between text-[11px] text-indigo-300 font-mono">
                        <span>A: {arenaResult.model_a}</span>
                        <span>{row.a.ttft_ms}ms · {row.a.tps} tok/s</span>
                      </div>
                      <div className="font-mono text-zinc-200 whitespace-pre-wrap">{row.a.text}</div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-zinc-900 border border-emerald-500/40 space-y-1">
                      <div className="flex justify-between text-[11px] text-emerald-300 font-mono">
                        <span>B: {arenaResult.model_b}</span>
                        <span>{row.b.ttft_ms}ms · {row.b.tps} tok/s</span>
                      </div>
                      <div className="font-mono text-zinc-200 whitespace-pre-wrap">{row.b.text}</div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
