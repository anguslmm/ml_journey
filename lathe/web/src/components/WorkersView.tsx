import { useEffect, useState } from 'react'
import { api, WorkerRecord } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

interface Props {
  workers: WorkerRecord[]
  onRefresh: () => Promise<void>
  onToast: (msg: string) => void
}

export default function WorkersView({ workers, onRefresh, onToast }: Props) {
  const [connMode, setConnMode] = useState<'tailscale_private' | 'tailscale_funnel' | 'cloudflare'>('tailscale_private')
  const [serverUrl, setServerUrl] = useState('http://100.x.y.z:8420')
  const [workerName, setWorkerName] = useState('colab-a100')
  const [token, setToken] = useState('')
  const [colabScript, setColabScript] = useState('')
  const [modalGpu, setModalGpu] = useState('H100')
  const [spendCap, setSpendCap] = useState(5)
  const [modalScript, setModalScript] = useState('')

  useEffect(() => {
    api.getWorkerToken().then((r) => setToken(r.token)).catch(() => {})
  }, [])

  useEffect(() => {
    if (connMode === 'tailscale_private') setServerUrl('http://100.x.y.z:8420')
    else if (connMode === 'tailscale_funnel') setServerUrl('https://YOUR-MAC.YOUR-TAILNET.ts.net')
    else setServerUrl('https://YOUR-TUNNEL.trycloudflare.com')
  }, [connMode])

  useEffect(() => {
    api.getColabScript(serverUrl, workerName, connMode).then((r) => setColabScript(r.script)).catch(() => {})
  }, [serverUrl, workerName, connMode])

  useEffect(() => {
    api
      .getModalScript(
        { api_version: 'lathe/v1', operation: 'pretrain', name: 'nanochat-modal-burst', inputs: {}, hyperparams: { steps: 500 } },
        modalGpu,
        spendCap
      )
      .then((r) => setModalScript(r.script))
      .catch(() => {})
  }, [modalGpu, spendCap])

  return (
    <div className="space-y-4 text-xs">
      <TabGuide
        title="Remote Compute Workers (Tailscale-First)"
        summary="Scale beyond your M2 Max by attaching a Google Colab GPU, Linux GPU workstation, or Modal burst container."
        bullets={[
          'Tailscale Private Tailnet (Recommended): Connects Colab or RunPod directly to your Mac’s private 100.x.y.z Tailscale IP—end-to-end encrypted with zero public internet exposure.',
          'Tailscale Funnel: 1-liner (`tailscale funnel 8420`) if you don’t want to run tailscaled inside Colab, still locked down by Lathe’s Bearer Token.',
          'When you queue a job in Train Studio with Backend = Remote Worker, your connected Colab GPU pulls the dataset zip, trains, streams live loss curves to Tab 5, and uploads Safetensors back automatically.',
        ]}
      />

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-semibold text-base flex items-center">Remote Workers (Tailscale · Colab · Modal) <HelpTip term="tailscale" /></h2>
          <p className="text-zinc-400">
            All remote worker &amp; artifact download endpoints require Bearer Token authentication.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="px-2.5 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 font-mono text-zinc-300 flex items-center gap-2">
            <span className="text-zinc-500">Token:</span>
            <span>{token ? `${token.slice(0, 14)}…` : 'loading'}</span>
            <button onClick={() => { navigator.clipboard?.writeText(token); onToast('Copied LATHE_WORKER_TOKEN!') }} className="text-indigo-400 hover:underline cursor-pointer">Copy</button>
          </div>
          <button onClick={onRefresh} className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 cursor-pointer">
            Refresh ({workers.length})
          </button>
        </div>
      </div>

      {/* Connected Workers */}
      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-2">
        <h3 className="font-semibold text-sm">Connected Remote Workers</h3>
        {workers.length === 0 ? (
          <div className="p-3 rounded-lg bg-zinc-950 border border-dashed border-zinc-800 text-zinc-400">
            No remote workers online yet. Start a Colab cell below, or run on any Tailscale-connected Linux GPU machine:{' '}
            <code className="text-emerald-300">uv run lathe worker --server http://100.x.y.z:8420 --token {token || 'TOKEN'}</code>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {workers.map((w) => (
              <div key={w.id} className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 space-y-1">
                <div className="flex justify-between items-center">
                  <span className="font-semibold text-zinc-100">{w.name}</span>
                  <span className={`px-2 py-0.5 rounded text-[10px] uppercase ${w.status === 'busy' ? 'bg-amber-500/20 text-amber-300' : 'bg-emerald-500/20 text-emerald-300'}`}>
                    {w.status}
                  </span>
                </div>
                <div className="font-mono text-zinc-400">{w.gpu_name} · {w.vram_gb} GB VRAM</div>
                <div className="font-mono text-[11px] text-zinc-500">{w.driver} · {w.id}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Google Colab Worker (Tailscale-First) */}
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-sm text-emerald-300">1. Google Colab GPU Worker (Tailscale-First)</h3>
            <button onClick={() => { navigator.clipboard?.writeText(colabScript); onToast('Copied authenticated Colab worker cell!') }} className="px-2.5 py-1 rounded bg-indigo-600 text-white cursor-pointer">
              Copy Colab Cell
            </button>
          </div>

          <div className="border-b border-zinc-800 flex items-center gap-5">
            {(
              [
                ['tailscale_private', 'Tailscale Private'],
                ['tailscale_funnel', 'Tailscale Funnel'],
                ['cloudflare', 'Cloudflare (Fallback)'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setConnMode(k)}
                className={`pb-2 font-medium border-b-2 transition cursor-pointer ${
                  connMode === k ? 'border-indigo-400 text-white' : 'border-transparent text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            <input value={serverUrl} onChange={(e) => setServerUrl(e.target.value)} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" placeholder="Server URL" />
            <input value={workerName} onChange={(e) => setWorkerName(e.target.value)} className="px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" placeholder="Worker name" />
          </div>
          <pre className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 font-mono text-[11px] text-emerald-300 overflow-x-auto max-h-72 overflow-y-auto">
            {colabScript}
          </pre>
        </div>

        {/* Modal Serverless Burst */}
        <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold text-sm text-indigo-300">2. Modal Serverless GPU Burst (Hard Spend Cap)</h3>
            <button onClick={() => { navigator.clipboard?.writeText(modalScript); onToast('Copied Modal script!') }} className="px-2.5 py-1 rounded bg-indigo-600 text-white cursor-pointer">
              Copy Modal Script
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <label className="space-y-1">
              <span className="text-zinc-400">GPU Target</span>
              <select value={modalGpu} onChange={(e) => setModalGpu(e.target.value)} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono">
                <option value="L4">1× L4 (~$0.80/hr)</option>
                <option value="A100">1× A100 (~$2.40/hr)</option>
                <option value="H100">1× H100 (~$3.80/hr)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-zinc-400">Hard Spend Cap ($)</span>
              <input type="number" min={1} max={200} value={spendCap} onChange={(e) => setSpendCap(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded bg-zinc-950 border border-zinc-800 font-mono" />
            </label>
          </div>
          <pre className="p-3 rounded-lg bg-zinc-950 border border-zinc-800 font-mono text-[11px] text-indigo-200 overflow-x-auto max-h-72 overflow-y-auto">
            {modalScript}
          </pre>
        </div>
      </div>
    </div>
  )
}
