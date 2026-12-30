import { useEffect, useState } from 'react'
import {
  Cloud,
  Cpu,
  Database,
  FlaskConical,
  GitBranch,
  Home,
  MessageSquare,
  Play,
  ScanEye,
} from 'lucide-react'
import { api, Artifact, ExperimentGroup, HardwareProfile, WorkerRecord } from './api'
import StartAnywhere from './components/StartAnywhere'
import DataView from './components/DataView'
import ArchitecturesView from './components/ArchitecturesView'
import TrainStudio, { TrainMode } from './components/TrainStudio'
import ExperimentsView from './components/ExperimentsView'
import ChatEvalView from './components/ChatEvalView'
import InterpLab from './components/InterpLab'
import Workbench from './components/Workbench'
import WorkersView from './components/WorkersView'

type View = 'home' | 'data' | 'arch' | 'new_run' | 'experiments' | 'chat' | 'interp' | 'workbench' | 'workers'

const NAV_GROUPS: Array<{
  section: string
  items: Array<{ id: View; label: string; icon: any }>
}> = [
  {
    section: 'Build',
    items: [
      { id: 'home', label: 'Home', icon: Home },
      { id: 'data', label: 'Data & Synthetic', icon: Database },
      { id: 'arch', label: 'Architectures', icon: Cpu },
    ],
  },
  {
    section: 'Train',
    items: [
      { id: 'new_run', label: 'New Run / Sweep', icon: Play },
      { id: 'experiments', label: 'Experiments', icon: FlaskConical },
    ],
  },
  {
    section: 'Inspect',
    items: [
      { id: 'chat', label: 'Chat & Eval', icon: MessageSquare },
      { id: 'interp', label: 'Interpretability', icon: ScanEye },
    ],
  },
  {
    section: 'System',
    items: [
      { id: 'workbench', label: 'Artifacts & DAG', icon: GitBranch },
      { id: 'workers', label: 'Workers (Tailscale)', icon: Cloud },
    ],
  },
]

export default function App() {
  const [view, setView] = useState<View>('home')
  const [hardware, setHardware] = useState<HardwareProfile | null>(null)
  const [artifacts, setArtifacts] = useState<Artifact[]>([])
  const [experiments, setExperiments] = useState<ExperimentGroup[]>([])
  const [workers, setWorkers] = useState<WorkerRecord[]>([])
  const [advisor, setAdvisor] = useState<Record<string, Record<string, string>>>({})
  const [toast, setToast] = useState<string | null>(null)

  const [studioMode, setStudioMode] = useState<TrainMode>('ft')
  const [clonedSpec, setClonedSpec] = useState<Record<string, any> | null>(null)
  const [activeRunId, setActiveRunId] = useState<string | undefined>(undefined)
  const [focusArtifactId, setFocusArtifactId] = useState<string | undefined>(undefined)

  async function refreshAll() {
    const [hw, arts, adv, wrks, exps] = await Promise.all([
      api.getHardware(),
      api.listArtifacts(),
      api.getAdvisor(),
      api.listWorkers(),
      api.listExperiments(),
    ])
    setHardware(hw)
    setArtifacts(arts)
    setAdvisor(adv)
    setWorkers(wrks)
    setExperiments(exps)
  }

  useEffect(() => {
    refreshAll().catch((e) => setToast(`Failed to reach Lathe backend: ${e.message}`))
  }, [])

  function handleJump(target: string, opts?: Record<string, any>) {
    // Map legacy jump targets cleanly to new sidebar views
    const map: Record<string, View> = {
      home: 'home',
      design: 'data',
      data: 'data',
      arch: 'arch',
      studio: 'new_run',
      new_run: 'new_run',
      observability: opts?.tab === 'serve' ? 'chat' : 'experiments',
      experiments: 'experiments',
      chat: 'chat',
      interp: 'interp',
      workbench: 'workbench',
      workers: 'workers',
    }
    if (opts?.mode) {
      setClonedSpec(null)
      setStudioMode(opts.mode)
    }
    if (opts?.artifactId) setFocusArtifactId(opts.artifactId)
    if (opts?.nodeId) setFocusArtifactId(opts.nodeId)
    setView(map[target] || 'home')
  }

  function handleCloneSpec(spec: Record<string, any>) {
    setClonedSpec({ ...spec })
    setView('new_run')
  }

  function handleRunLaunched(runId: string) {
    setActiveRunId(runId)
    setClonedSpec(null)
    refreshAll()
    setView('experiments')
  }

  const runningRuns = experiments.flatMap((e) => e.runs).filter((r) => r.status === 'running' || r.status === 'queued')
  const activeMeta = NAV_GROUPS.flatMap((g) => g.items.map((it) => ({ ...it, section: g.section }))).find((x) => x.id === view)

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex">
      {/* Persistent Left Sidebar */}
      <aside className="w-56 shrink-0 border-r border-zinc-800 bg-zinc-900/50 hidden md:flex flex-col justify-between p-3">
        <div className="space-y-5">
          <div className="flex items-center gap-2.5 px-2 pt-1">
            <div className="w-7 h-7 rounded-lg bg-indigo-600 text-white font-bold flex items-center justify-center text-sm">L</div>
            <div>
              <div className="font-semibold text-sm leading-tight">Lathe</div>
              <div className="text-[11px] text-zinc-500">ML Studio v0.3</div>
            </div>
          </div>

          <nav className="space-y-4">
            {NAV_GROUPS.map((group) => (
              <div key={group.section} className="space-y-0.5">
                <div className="px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  {group.section}
                </div>
                {group.items.map((item) => {
                  const Icon = item.icon
                  const isActive = view === item.id
                  return (
                    <button
                      key={item.id}
                      onClick={() => setView(item.id)}
                      className={`w-full flex items-center justify-between px-2.5 py-2 rounded-lg text-xs font-medium cursor-pointer transition border-l-2 ${
                        isActive
                          ? 'border-indigo-400 bg-indigo-500/15 text-white'
                          : 'border-transparent text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/50'
                      }`}
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon className={`w-4 h-4 ${isActive ? 'text-indigo-400' : 'text-zinc-500'}`} />
                        {item.label}
                      </span>
                      {item.id === 'experiments' && runningRuns.length > 0 && (
                        <span className="px-1.5 py-0.5 rounded-full bg-indigo-600 text-[10px] text-white font-mono">
                          {runningRuns.length}
                        </span>
                      )}
                    </button>
                  )
                })}
              </div>
            ))}
          </nav>
        </div>

        {/* Sidebar Footer Hardware Info */}
        {hardware && (
          <div className="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 text-[11px] space-y-1">
            <div className="flex items-center gap-1.5 text-zinc-200 font-medium">
              <span className={`w-2 h-2 rounded-full ${hardware.mlx_available ? 'bg-emerald-400' : 'bg-amber-400'}`} />
              {hardware.chip}
            </div>
            <div className="text-zinc-500 font-mono">
              {hardware.usable_metal_gb} GB Metal · {workers.length} remote
            </div>
          </div>
        )}
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Compact Top Breadcrumb + Mobile Nav + Live Status Strip */}
        <header className="h-12 border-b border-zinc-800 bg-zinc-900/40 px-4 flex items-center justify-between gap-3 sticky top-0 z-20 backdrop-blur">
          <div className="flex items-center gap-2 text-xs min-w-0">
            <span className="text-zinc-500">{activeMeta?.section}</span>
            <span className="text-zinc-600">/</span>
            <span className="font-semibold text-zinc-100 truncate">{activeMeta?.label}</span>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {runningRuns.length > 0 && (
              <button
                onClick={() => { setActiveRunId(runningRuns[0].id); setView('experiments') }}
                className="px-2.5 py-1 rounded-full bg-indigo-500/20 border border-indigo-500/50 text-indigo-300 flex items-center gap-1.5 cursor-pointer"
              >
                <span className="w-2 h-2 rounded-full bg-indigo-400 animate-pulse" />
                Running: {runningRuns[0].name}
              </button>
            )}
            {/* Mobile view switcher */}
            <select
              value={view}
              onChange={(e) => setView(e.target.value as View)}
              className="md:hidden px-2 py-1 rounded bg-zinc-900 border border-zinc-800 text-xs"
            >
              {NAV_GROUPS.flatMap((g) => g.items).map((it) => (
                <option key={it.id} value={it.id}>{it.label}</option>
              ))}
            </select>
          </div>
        </header>

        <main className="p-4 sm:p-6 max-w-6xl w-full mx-auto space-y-4">
          {toast && (
            <div className="bg-zinc-900 border border-indigo-500 rounded-lg px-4 py-2.5 text-xs flex items-center justify-between gap-3">
              <span>{toast}</span>
              <button onClick={() => setToast(null)} className="text-zinc-400 hover:text-zinc-100 cursor-pointer">Dismiss</button>
            </div>
          )}

          {view === 'home' && <StartAnywhere artifacts={artifacts} onJump={handleJump} />}
          {view === 'data' && <DataView artifacts={artifacts} onRefresh={refreshAll} onToast={setToast} />}
          {view === 'arch' && <ArchitecturesView onRefresh={refreshAll} onToast={setToast} />}
          {view === 'new_run' && (
            <TrainStudio
              initialMode={studioMode}
              clonedSpec={clonedSpec}
              artifacts={artifacts}
              advisor={advisor}
              workers={workers}
              experiments={experiments}
              onRunLaunched={handleRunLaunched}
              onToast={setToast}
            />
          )}
          {view === 'experiments' && (
            <ExperimentsView
              activeRunId={activeRunId}
              artifacts={artifacts}
              onRefresh={refreshAll}
              onCloneSpec={handleCloneSpec}
              onJump={handleJump}
              onToast={setToast}
            />
          )}
          {view === 'chat' && (
            <ChatEvalView
              initialArtifactId={focusArtifactId}
              artifacts={artifacts}
              onRefresh={refreshAll}
              onToast={setToast}
            />
          )}
          {view === 'interp' && (
            <InterpLab
              initialArtifactId={focusArtifactId}
              artifacts={artifacts}
              onRefresh={refreshAll}
              onRunLaunched={handleRunLaunched}
              onToast={setToast}
            />
          )}
          {view === 'workbench' && (
            <Workbench
              initialNodeId={focusArtifactId}
              artifacts={artifacts}
              onRefresh={refreshAll}
              onJump={handleJump}
              onToast={setToast}
            />
          )}
          {view === 'workers' && <WorkersView workers={workers} onRefresh={refreshAll} onToast={setToast} />}
        </main>
      </div>
    </div>
  )
}
