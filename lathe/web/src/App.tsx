import { useEffect, useState } from 'react'
import { api, Artifact, HardwareProfile, WorkerRecord } from './api'
import StartAnywhere from './components/StartAnywhere'
import DesignStudio from './components/DesignStudio'
import TrainStudio, { TrainMode } from './components/TrainStudio'
import Workbench from './components/Workbench'
import Observability from './components/Observability'
import InterpLab from './components/InterpLab'
import WorkersView from './components/WorkersView'

type View = 'home' | 'design' | 'studio' | 'workbench' | 'observability' | 'interp' | 'workers'

export default function App() {
  const [view, setView] = useState<View>('home')
  const [hardware, setHardware] = useState<HardwareProfile | null>(null)
  const [artifacts, setArtifacts] = useState<Artifact[]>([])
  const [workers, setWorkers] = useState<WorkerRecord[]>([])
  const [advisor, setAdvisor] = useState<Record<string, Record<string, string>>>({})
  const [toast, setToast] = useState<string | null>(null)

  const [studioMode, setStudioMode] = useState<TrainMode>('pt')
  const [obsTab, setObsTab] = useState<'train' | 'serve'>('train')
  const [activeRunId, setActiveRunId] = useState<string | undefined>(undefined)
  const [focusArtifactId, setFocusArtifactId] = useState<string | undefined>(undefined)

  async function refreshAll() {
    const [hw, arts, adv, wrks] = await Promise.all([
      api.getHardware(),
      api.listArtifacts(),
      api.getAdvisor(),
      api.listWorkers(),
    ])
    setHardware(hw)
    setArtifacts(arts)
    setAdvisor(adv)
    setWorkers(wrks)
  }

  useEffect(() => {
    refreshAll().catch((e) => setToast(`Failed to reach Lathe backend: ${e.message}`))
  }, [])

  function handleJump(target: string, opts?: Record<string, any>) {
    if (opts?.mode) setStudioMode(opts.mode)
    if (opts?.tab) setObsTab(opts.tab)
    if (opts?.artifactId) setFocusArtifactId(opts.artifactId)
    if (opts?.nodeId) setFocusArtifactId(opts.nodeId)
    setView(target as View)
  }

  function handleRunLaunched(runId: string) {
    setActiveRunId(runId)
    setObsTab('train')
    setView('observability')
  }

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="max-w-7xl mx-auto px-4 py-4 space-y-4">
        <header className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white font-bold flex items-center justify-center">L</div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="font-semibold text-base">Lathe</h1>
                  <span className="text-xs px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-300">Full ML Studio v0.2</span>
                </div>
                <p className="text-xs text-zinc-400">Design → data → pretrain / LoRA / DPO / GRPO / DiT / VLM → SAE interp → serve &amp; export</p>
              </div>
            </div>

            {hardware && (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <div className="px-2.5 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 flex items-center gap-1.5">
                  <span className={`w-2 h-2 rounded-full ${hardware.mlx_available ? 'bg-emerald-400' : 'bg-amber-400'}`} />
                  <span className="font-medium">{hardware.chip}</span>
                  <span className="text-zinc-400">{hardware.total_memory_gb} GB (~{hardware.usable_metal_gb} GB Metal)</span>
                </div>
                <button onClick={() => setView('workers')} className="px-2.5 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 hover:border-indigo-500 flex items-center gap-1.5 cursor-pointer">
                  <span className={`w-2 h-2 rounded-full ${workers.length > 0 ? 'bg-emerald-400' : 'bg-zinc-500'}`} />
                  <span>Remote Workers: {workers.length}</span>
                </button>
              </div>
            )}
          </div>

          <nav className="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap">
            {(
              [
                ['home', '1. Start Anywhere'],
                ['design', '2. Design & Data'],
                ['studio', '3. Train Studio'],
                ['workbench', '4. Workbench DAG'],
                ['observability', '5. Observability & Serve'],
                ['interp', '6. Interpretability Lab'],
                ['workers', '7. Colab / Cloud Workers'],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                onClick={() => setView(k)}
                className={`px-3 py-1.5 rounded-lg border text-xs font-medium cursor-pointer transition ${
                  view === k
                    ? 'bg-indigo-600 text-white border-indigo-500'
                    : 'bg-zinc-950 text-zinc-300 border-zinc-800 hover:bg-zinc-800'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </header>

        {toast && (
          <div className="bg-zinc-900 border border-indigo-500 rounded-lg px-4 py-2.5 text-xs flex items-center justify-between gap-3">
            <span>{toast}</span>
            <button onClick={() => setToast(null)} className="text-zinc-400 hover:text-zinc-100 cursor-pointer">Dismiss</button>
          </div>
        )}

        {view === 'home' && <StartAnywhere artifacts={artifacts} onJump={handleJump} />}
        {view === 'design' && <DesignStudio artifacts={artifacts} onRefresh={refreshAll} onToast={setToast} />}
        {view === 'studio' && (
          <TrainStudio
            initialMode={studioMode}
            artifacts={artifacts}
            advisor={advisor}
            workers={workers}
            onRunLaunched={handleRunLaunched}
            onToast={setToast}
          />
        )}
        {view === 'workbench' && (
          <Workbench initialNodeId={focusArtifactId} artifacts={artifacts} onRefresh={refreshAll} onJump={handleJump} onToast={setToast} />
        )}
        {view === 'observability' && (
          <Observability
            initialTab={obsTab}
            activeRunId={activeRunId}
            initialArtifactId={focusArtifactId}
            artifacts={artifacts}
            onRefresh={refreshAll}
            onJump={handleJump}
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
        {view === 'workers' && <WorkersView workers={workers} onRefresh={refreshAll} onToast={setToast} />}
      </div>
    </div>
  )
}
