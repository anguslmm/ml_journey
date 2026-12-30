import { useState } from 'react'
import { Sparkles } from 'lucide-react'
import { api, Artifact } from '../api'
import { HelpTip, TabGuide } from './HelpTip'

interface Props {
  artifacts: Artifact[]
  onRefresh: () => Promise<void>
  onToast: (msg: string) => void
}

export default function DataView({ artifacts, onRefresh, onToast }: Props) {
  const [tab, setTab] = useState<'synthetic' | 'hf' | 'upload' | 'paste' | 'tokenizer'>('synthetic')
  const [busy, setBusy] = useState(false)

  // Synthetic Data state
  const [synName, setSynName] = useState('qwen-synth-sft-v1')
  const [synUrl, setSynUrl] = useState('https://generativelanguage.googleapis.com/v1beta/openai')
  const [synKey, setSynKey] = useState('')
  const [synModel, setSynModel] = useState('gemini-2.5-flash')
  const [synSystem, setSynSystem] = useState('You are a concise, clear software & ML mentor who answers in 2–4 crisp sentences.')
  const [synTopic, setSynTopic] = useState('practical machine learning, PyTorch, transformers, and debugging training runs')
  const [synCount, setSynCount] = useState(25)
  const [synSeeds, setSynSeeds] = useState(
    'Explain gradient descent in two sentences.\nWhat is the difference between pretraining and fine-tuning?\nWhy does QK-Norm help stabilize attention?\nHow does a BPE tokenizer split rare words?'
  )
  const [synTarget, setSynTarget] = useState<'sft_chat' | 'preference_pairs'>('sft_chat')
  const [genPromptBusy, setGenPromptBusy] = useState(false)

  // HF Hub
  const [hfRepo, setHfRepo] = useState('roneneldan/TinyStories')
  const [hfSplit, setHfSplit] = useState('train')
  const [hfRows, setHfRows] = useState(500)
  const [hfSubtype, setHfSubtype] = useState('raw_corpus')

  // Upload & Paste
  const [dsName, setDsName] = useState('')
  const [dsText, setDsText] = useState('')
  const [pasteSubtype, setPasteSubtype] = useState<'raw_corpus' | 'sft_chat' | 'preference_pairs' | 'rl_prompts'>('sft_chat')
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadSubtype, setUploadSubtype] = useState('sft_chat')

  // Tokenizer
  const corpora = artifacts.filter((a) => a.category === 'Dataset' && a.subtype === 'raw_corpus')
  const [tokCorpusId, setTokCorpusId] = useState(corpora[0]?.id || '')
  const [tokName, setTokName] = useState('bpe-2048')
  const [tokVocab, setTokVocab] = useState(2048)

  async function autoGeneratePrompts() {
    setGenPromptBusy(true)
    try {
      const res = await api.generateSeedPrompts({
        api_base_url: synUrl,
        api_key: synKey,
        model_name: synModel,
        topic: synTopic,
        count: synCount,
      })
      setSynSeeds(res.prompts.join('\n'))
      onToast(`Generated ${res.count} diverse seed prompts! Review them, then click Generate Dataset.`)
    } catch (e: any) {
      onToast(`Prompt generation failed: ${e.message}`)
    } finally {
      setGenPromptBusy(false)
    }
  }

  async function runCreate() {
    setBusy(true)
    try {
      let a: Artifact
      if (tab === 'synthetic') {
        a = await api.createSyntheticDataset({
          name: synName || 'synthetic-sft',
          api_base_url: synUrl,
          api_key: synKey,
          model_name: synModel,
          system_prompt: synSystem,
          seed_prompts: synSeeds.split('\n').filter((s) => s.trim()),
          target_subtype: synTarget,
        })
      } else if (tab === 'hf') {
        a = await api.importHfDataset({ repo_id: hfRepo, split: hfSplit, max_rows: hfRows, target_subtype: hfSubtype })
      } else if (tab === 'upload') {
        if (!uploadFile) throw new Error('Select a file first.')
        a = await api.uploadDatasetFile(dsName || uploadFile.name.replace(/\.\w+$/, ''), uploadSubtype, uploadFile)
      } else if (tab === 'paste') {
        if (pasteSubtype === 'raw_corpus') a = await api.createCorpus(dsName || 'pasted-corpus', dsText)
        else if (pasteSubtype === 'sft_chat') a = await api.createSft(dsName || 'pasted-sft', dsText)
        else if (pasteSubtype === 'preference_pairs') a = await api.createPreferencePairs(dsName || 'pasted-dpo', dsText)
        else a = await api.createRlPrompts(dsName || 'pasted-rlvr', dsText)
      } else {
        a = await api.createTokenizer(tokName, tokCorpusId, tokVocab)
        onToast(`Trained BPE Tokenizer "${a.name}" (vocab ${a.metadata.vocab_size})!`)
        await onRefresh()
        setBusy(false)
        return
      }
      onToast(`Registered Dataset "${a.name}" (${a.subtype}, ${a.metadata.num_rows} rows)!`)
      await onRefresh()
    } catch (e: any) {
      onToast(`Error: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-4 text-xs">
      <TabGuide
        title="Data & Tokenizer Studio"
        summary="Generate synthetic training sets from a teacher LLM, pull Hugging Face datasets, upload local files, or train a BPE tokenizer."
        bullets={[
          'Synthetic Data: Point at Gemini, OpenAI, or local Ollama → click "Auto-Generate N Prompts" → click "Generate Dataset" to create ready-to-train Parquet + JSONL.',
          'Hugging Face Hub: Pull real corpora like roneneldan/TinyStories directly into local Parquet.',
          'BPE Tokenizer: Only needed for from-scratch pretraining; LoRA fine-tuning uses the base model’s tokenizer.',
        ]}
      />

      {/* Clean Underline Tabs */}
      <div className="border-b border-zinc-800 flex items-center gap-6 overflow-x-auto whitespace-nowrap">
        {(
          [
            ['synthetic', 'Synthetic Data (Teacher LLM)'],
            ['hf', 'Hugging Face Hub'],
            ['upload', 'Upload File'],
            ['paste', 'Paste Raw / JSONL'],
            ['tokenizer', 'BPE Tokenizer'],
          ] as const
        ).map(([k, lbl]) => (
          <button
            key={k}
            onClick={() => setTab(k)}
            className={`pb-2.5 text-sm font-medium border-b-2 transition cursor-pointer ${
              tab === k ? 'border-indigo-400 text-white' : 'border-transparent text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {lbl}
          </button>
        ))}
      </div>

      <div className="bg-zinc-900 border border-zinc-800 rounded-xl p-5 space-y-4 max-w-4xl">
        {tab === 'synthetic' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-semibold text-sm flex items-center">Teacher LLM Connection <HelpTip term="synthetic_data" /></div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => { setSynUrl('https://generativelanguage.googleapis.com/v1beta/openai'); setSynModel('gemini-2.5-flash') }}
                  className="text-indigo-400 hover:underline cursor-pointer"
                >
                  Use Gemini Preset
                </button>
                <span className="text-zinc-600">·</span>
                <button
                  type="button"
                  onClick={() => { setSynUrl('https://api.openai.com/v1'); setSynModel('gpt-4o-mini') }}
                  className="text-indigo-400 hover:underline cursor-pointer"
                >
                  Use OpenAI Preset
                </button>
                <span className="text-zinc-600">·</span>
                <button
                  type="button"
                  onClick={() => { setSynUrl('http://localhost:11434/v1'); setSynModel('qwen2.5:14b'); setSynKey('') }}
                  className="text-indigo-400 hover:underline cursor-pointer"
                >
                  Use Local Ollama
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <label className="space-y-1">
                <span className="text-zinc-400">OpenAI-Compatible Base URL</span>
                <input value={synUrl} onChange={(e) => setSynUrl(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">Teacher Model</span>
                <input value={synModel} onChange={(e) => setSynModel(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">API Key (blank for Ollama)</span>
                <input type="password" value={synKey} onChange={(e) => setSynKey(e.target.value)} placeholder="AIza... or sk-..." className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
              </label>
            </div>

            {/* Step 1: Auto-Generate Diverse Prompts */}
            <div className="p-3.5 rounded-xl bg-zinc-950 border border-zinc-800 space-y-2.5">
              <div className="font-medium text-zinc-200 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-indigo-400" /> Step 1: Auto-Generate Diverse Seed Prompts (Optional)
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-2">
                <input value={synTopic} onChange={(e) => setSynTopic(e.target.value)} placeholder="Topic or domain..." className="sm:col-span-7 px-3 py-2 rounded-lg bg-zinc-900 border border-zinc-800" />
                <input type="number" min={5} max={200} value={synCount} onChange={(e) => setSynCount(Number(e.target.value))} className="sm:col-span-2 px-3 py-2 rounded-lg bg-zinc-900 border border-zinc-800 font-mono" />
                <button
                  type="button"
                  disabled={genPromptBusy}
                  onClick={autoGeneratePrompts}
                  className="sm:col-span-3 px-3 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-100 font-medium cursor-pointer disabled:opacity-50"
                >
                  {genPromptBusy ? 'Generating...' : `Generate ${synCount} Prompts`}
                </button>
              </div>
            </div>

            {/* Step 2: Generate Answers & Save Dataset */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-zinc-400">Output Dataset Name</span>
                <input value={synName} onChange={(e) => setSynName(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">Output Dataset Format</span>
                <select value={synTarget} onChange={(e) => setSynTarget(e.target.value as any)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                  <option value="sft_chat">sft_chat (for LoRA &amp; Chat SFT)</option>
                  <option value="preference_pairs">preference_pairs (chosen + rejected for DPO)</option>
                </select>
              </label>
            </div>

            <label className="space-y-1 block">
              <span className="text-zinc-400">Teacher System Prompt (defines the voice/behavior your student model will learn)</span>
              <input value={synSystem} onChange={(e) => setSynSystem(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800" />
            </label>

            <label className="space-y-1 block">
              <span className="text-zinc-400">Seed Prompts ({synSeeds.split('\n').filter((s) => s.trim()).length} lines)</span>
              <textarea rows={6} value={synSeeds} onChange={(e) => setSynSeeds(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
            </label>
          </div>
        )}

        {tab === 'hf' && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1"><span className="text-zinc-400">Hugging Face Dataset Repo ID</span><input value={hfRepo} onChange={(e) => setHfRepo(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
            <label className="space-y-1"><span className="text-zinc-400">Split</span><input value={hfSplit} onChange={(e) => setHfSplit(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
            <label className="space-y-1"><span className="text-zinc-400">Max Rows</span><input type="number" min={10} max={2000} value={hfRows} onChange={(e) => setHfRows(Number(e.target.value))} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
            <label className="space-y-1"><span className="text-zinc-400">Target Type</span><select value={hfSubtype} onChange={(e) => setHfSubtype(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800"><option value="raw_corpus">raw_corpus (Pretraining)</option><option value="sft_chat">sft_chat (Fine-Tuning)</option></select></label>
          </div>
        )}

        {tab === 'upload' && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input value={dsName} onChange={(e) => setDsName(e.target.value)} placeholder="Dataset name (optional)" className="px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800" />
              <select value={uploadSubtype} onChange={(e) => setUploadSubtype(e.target.value)} className="px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                <option value="sft_chat">sft_chat (.jsonl)</option>
                <option value="raw_corpus">raw_corpus (.txt / .md)</option>
                <option value="preference_pairs">preference_pairs (.jsonl)</option>
                <option value="rl_prompts">rl_prompts (.jsonl)</option>
              </select>
            </div>
            <input type="file" onChange={(e) => setUploadFile(e.target.files?.[0] || null)} className="block w-full text-zinc-300 file:mr-3 file:px-3 file:py-1.5 file:rounded-lg file:border-0 file:bg-zinc-800 file:text-zinc-100 cursor-pointer" />
          </div>
        )}

        {tab === 'paste' && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input value={dsName} onChange={(e) => setDsName(e.target.value)} placeholder="Dataset name" className="px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800" />
              <select value={pasteSubtype} onChange={(e) => setPasteSubtype(e.target.value as any)} className="px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                <option value="sft_chat">sft_chat (JSONL)</option>
                <option value="raw_corpus">raw_corpus (Plain Text)</option>
                <option value="preference_pairs">preference_pairs (DPO JSONL)</option>
                <option value="rl_prompts">rl_prompts (GRPO JSONL)</option>
              </select>
            </div>
            <textarea rows={6} value={dsText} onChange={(e) => setDsText(e.target.value)} placeholder='{"prompt":"...","completion":"..."}' className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" />
          </div>
        )}

        {tab === 'tokenizer' && (
          <div className="space-y-3">
            <div className="font-semibold text-sm flex items-center">Train Byte-Level BPE Tokenizer <HelpTip term="bpe" /></div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="space-y-1"><span className="text-zinc-400">Tokenizer Name</span><input value={tokName} onChange={(e) => setTokName(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
              <label className="space-y-1"><span className="text-zinc-400">Vocab Size</span><input type="number" min={128} max={65536} step={128} value={tokVocab} onChange={(e) => setTokVocab(Number(e.target.value))} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800 font-mono" /></label>
            </div>
            <label className="space-y-1 block">
              <span className="text-zinc-400">Source Raw Corpus</span>
              <select value={tokCorpusId} onChange={(e) => setTokCorpusId(e.target.value)} className="w-full px-3 py-2 rounded-lg bg-zinc-950 border border-zinc-800">
                {corpora.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              </select>
            </label>
          </div>
        )}

        <button disabled={busy} onClick={runCreate} className="px-5 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold cursor-pointer disabled:opacity-50">
          {busy
            ? 'Working...'
            : tab === 'synthetic'
            ? 'Generate Synthetic Dataset →'
            : tab === 'tokenizer'
            ? 'Train BPE Tokenizer →'
            : 'Save Dataset Artifact →'}
        </button>
      </div>
    </div>
  )
}
