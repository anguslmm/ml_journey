import { useState } from 'react'

export interface GlossaryEntry {
  title: string
  what: string
  why: string
  tip: string
}

export const GLOSSARY: Record<string, GlossaryEntry> = {
  d_model: {
    title: 'd_model (Model Width / Hidden Size)',
    what: 'The length of the vector representing every single token as it flows through the network.',
    why: 'Wider vectors let the model store more concepts and facts simultaneously, but memory and compute grow quadratically (~d_model²).',
    tip: 'Nanochat rule of thumb: d_model = n_layers × 64 (e.g., 384 for 6 layers, 1280 for 20 layers).',
  },
  n_layers: {
    title: 'n_layers (Depth)',
    what: 'How many Transformer blocks are stacked sequentially from input to output.',
    why: 'More layers give the model more sequential "thinking steps" to build syntax, recall facts, and compose reasoning.',
    tip: 'Use 4–8 layers for fast local M2 Max pretraining; 16–24 layers for a full nanochat on Colab/Cloud GPUs.',
  },
  n_heads: {
    title: 'n_heads (Query Attention Heads)',
    what: 'Splits d_model into parallel attention "spotlights" so different heads can track grammar, pronouns, punctuation, or copying at the same time.',
    why: 'Must divide d_model evenly. Each head gets head_dim = d_model / n_heads.',
    tip: 'Modern models target head_dim = 64 or 128 (so d_model=384 → 6 heads of dim 64).',
  },
  n_kv_heads: {
    title: 'n_kv_heads (GQA / MHA / MQA)',
    what: 'How many Key/Value heads are stored. Equal to n_heads = MHA; smaller = Grouped-Query Attention (GQA); 1 = MQA.',
    why: 'During generation, the model caches Keys & Values for every past token (KV Cache). Sharing KV heads shrinks memory dramatically with almost zero quality drop.',
    tip: 'Use n_kv_heads = n_heads (MHA) for small nanochat models, or n_heads / 2 (GQA) for larger models.',
  },
  d_ff: {
    title: 'd_ff (MLP / Feed-Forward Width)',
    what: 'The expanded hidden dimension inside each layer’s MLP block, where most factual knowledge is stored.',
    why: 'After attention mixes information across tokens, the MLP transforms each token individually.',
    tip: 'Standard is 4 × d_model for ReLU²/GELU, or ~2.7 × d_model for SwiGLU (since SwiGLU has 3 weight matrices instead of 2).',
  },
  norm_type: {
    title: 'Normalization (RMSNorm vs. Param-Free RMSNorm vs. LayerNorm)',
    what: 'Rescales each token vector before Attention and MLP so numbers stay in a healthy range instead of exploding or vanishing.',
    why: 'RMSNorm skips mean-centering (faster than LayerNorm). Nanochat uses parameter-free RMSNorm (no learnable scale γ), which is even simpler and very stable.',
    tip: 'Pick Parameter-free RMSNorm for authentic nanochat; Learnable RMSNorm for Llama/Qwen.',
  },
  qk_norm: {
    title: 'QK-Norm (Query-Key Normalization)',
    what: 'Applies RMSNorm to Query (Q) and Key (K) vectors right after RoPE and before computing attention dot products.',
    why: 'Prevents attention scores from blowing up into extreme spikes when training at high learning rates (used in nanochat, Gemma 2/3, and Qwen3).',
    tip: 'Turn ON for modern stability, especially when using the Muon optimizer or higher learning rates.',
  },
  mlp_type: {
    title: 'MLP Type (SwiGLU, ReLU², GELU, Sparse MoE)',
    what: 'The nonlinear feed-forward network inside every Transformer block.',
    why: 'SwiGLU (Llama/Qwen) is strong per-layer; ReLU² (nanochat) is sparse and fast with 2 matrices instead of 3; MoE (Mixture-of-Experts) uses a learned router to activate only top-k experts per token—more total knowledge without more FLOPs per token.',
    tip: 'Pick ReLU² for nanochat, SwiGLU for Llama/Qwen, or MoE to experiment with sparse routing.',
  },
  sliding_window: {
    title: 'Sliding-Window Attention',
    what: 'Restricts each token to only attend to the most recent W tokens instead of the entire context.',
    why: 'Cuts attention memory/compute from O(T²) to O(T·W) on long contexts (used in Mistral and Gemma).',
    tip: 'Leave empty (Full Causal) for short contexts ≤ 512; try 64 or 128 to see how local windows behave.',
  },
  tie_embeddings: {
    title: 'Tied vs. Untied Embeddings (LM Head)',
    what: 'Whether the final output layer (LM Head) reuses the exact same weight matrix as the input Token Embedding.',
    why: 'Tying saves vocab_size × d_model parameters (helpful for tiny models), while untying (nanochat default) gives output logits more freedom to specialize.',
    tip: 'Untied for nanochat; Tied for very small parameter budgets.',
  },
  rope: {
    title: 'RoPE (Rotary Position Embeddings)',
    what: 'Rotates Query and Key vectors by an angle proportional to token position.',
    why: 'Lets attention naturally measure relative distance between two tokens ("3 words ago") instead of memorizing rigid absolute positions.',
    tip: 'Base theta = 10,000 is standard for contexts up to 2–4k tokens.',
  },
  bpe: {
    title: 'BPE Tokenizer (Byte-Pair Encoding)',
    what: 'Learns frequent character chunks ("ing", "transform", " the") from your text corpus and maps text ↔ integer IDs.',
    why: 'Neural nets only see numbers. Better tokenizers pack more meaning into fewer tokens so your context window goes further.',
    tip: '512–4096 vocab for tiny local experiments; 32k–65k for real nanochat / FineWeb-Edu runs.',
  },
  muon: {
    title: 'Muon + AdamW Hybrid Optimizer (Nanochat)',
    what: 'Uses Muon (orthogonalized momentum via Newton-Schulz iterations) on 2D hidden matrices, and AdamW on embeddings/1D params.',
    why: 'Prevents gradient updates from collapsing along a few dominant directions—often reaching the same loss in ~30–50% fewer steps than plain AdamW.',
    tip: 'Pair Muon with QK-Norm for best stability, then overlay a Muon run vs. an AdamW run in Observability!',
  },
  pretrain: {
    title: 'Pretraining (Next-Token Prediction)',
    what: 'Starts from random weights and trains the model to predict the next token across raw text.',
    why: 'Builds language fluency, grammar, and world knowledge—but a raw pretrained model only completes text; it does not yet know how to chat.',
    tip: 'Follow Pretraining with Chat SFT to turn your base model into an assistant.',
  },
  chat_sft: {
    title: 'Native Chat SFT (Supervised Fine-Tuning)',
    what: 'Trains your pretrained model on <|user|> / <|assistant|> pairs while masking the loss so it is ONLY graded on assistant replies.',
    why: 'Stage 2 of nanochat: teaches a document-completing base model how to answer questions and stop cleanly at <|end|>.',
    tip: 'Great target for synthetic datasets generated by a larger teacher model!',
  },
  lora: {
    title: 'LoRA / QLoRA Fine-Tuning',
    what: 'Freezes a large pretrained Hugging Face model and trains tiny rank-r adapter matrices attached to its layers.',
    why: 'QLoRA compresses the frozen base model to 4-bit so 1.5B–8B models fine-tune easily inside your Mac’s ~24 GB Metal memory.',
    tip: 'Start with r=16, lr=2e-4.',
  },
  dpo: {
    title: 'DPO (Direct Preference Optimization)',
    what: 'Trains on (prompt, chosen, rejected) triplets to make chosen answers more likely and rejected answers less likely than a frozen reference copy.',
    why: 'Shapes tone, accuracy, and conciseness without needing a separate reward model. Beta (β) controls how tightly the model stays near its starting weights.',
    tip: 'Default β = 0.1–0.2, LR = 5e-5 to 1e-4.',
  },
  grpo: {
    title: 'GRPO / RLVR (Verifiable Reward RL)',
    what: 'Samples G candidate answers per prompt, grades each with an automatic verifier (e.g. valid JSON, keyword, regex), and reinforces winners relative to the group average.',
    why: 'Used by DeepSeek-R1 and modern reasoning models—no human labels needed when an answer can be checked automatically.',
    tip: 'Keep KL penalty > 0.02 so the model stays coherent while chasing rewards.',
  },
  loss: {
    title: 'Train Loss vs. Eval Loss',
    what: 'Cross-entropy error measuring how surprised the model is by the true next token (lower = better).',
    why: 'Train loss is measured on seen batches; Eval loss is on unseen held-out data. If train loss drops while eval loss climbs, the model is overfitting (memorizing).',
    tip: 'Random guessing over V tokens starts at ln(V) (e.g. ~6.2 for vocab=512).',
  },
  perplexity: {
    title: 'Perplexity = exp(eval_loss)',
    what: 'Intuitively, the effective number of equally likely next tokens the model is choosing between.',
    why: 'Easier to interpret than raw log-loss: Perplexity 10 means the model narrowed the next word down to ~10 plausible candidates; 1.0 is perfect certainty.',
    tip: 'Lower is always better on held-out data.',
  },
  grad_norm: {
    title: 'Gradient Norm',
    what: 'The overall magnitude (L2 length) of all parameter gradients on a training step.',
    why: 'Sudden spikes (>5–10) warn that learning rate is too high or a weird batch hit the model. Lathe clips gradients at 1.0 to protect training.',
    tip: 'Steady values between 0.3 and 2.0 mean smooth, healthy learning.',
  },
  ttft: {
    title: 'TTFT (Time to First Token)',
    what: 'Milliseconds from sending a prompt until the first generated token comes back.',
    why: 'Measures prompt-processing ("prefill") responsiveness—the main thing users feel in a live chat UI.',
    tip: 'Under 200ms feels instantaneous in chat.',
  },
  logit_lens: {
    title: 'Logit Lens',
    what: 'Applies the final Norm + LM Head directly to every intermediate layer’s hidden state instead of waiting for the last layer.',
    why: 'Lets you watch the model "make up its mind" layer by layer—e.g. syntax in early layers, factual recall crystallizing in middle/late layers.',
    tip: 'Click different prompt tokens to see what the model thinks comes next at every depth.',
  },
  attention_qk: {
    title: 'Causal Attention Matrix (Q \\ K)',
    what: 'Each row Q is a token asking "who should I pay attention to?", and each column K is an earlier token offering information.',
    why: 'Upper-right triangle is blank because causal models cannot peek at future tokens. Bright squares show information routing (e.g. pronoun → subject).',
    tip: 'Try switching layers & heads—early heads often attend to the previous token, deeper heads track meaning.',
  },
  sae: {
    title: 'Sparse Autoencoder (SAE) & Activation Steering',
    what: 'Untangles dense, overlapping neuron activations into a wider set of sparse, single-concept "features" (low L0 = only a few fire per token).',
    why: 'Once features are separated, you can clamp (add/subtract) a feature vector live during generation ("Steering") to test if it causally controls behavior—then synthesize DPO pairs to make it permanent!',
    tip: 'Start steering alpha between +1.0 and +3.0.',
  },
  slerp: {
    title: 'SLERP / Linear Weight Merging',
    what: 'Blends weights of two checkpoints with the same architecture into one model without any extra training.',
    why: 'SLERP interpolates along a sphere so weight magnitudes don’t shrink like naive averaging—great for blending a base model with a specialized fine-tune.',
    tip: 'alpha=0.5 blends 50/50; alpha=0.2 keeps 80% of model A + 20% of model B.',
  },
  exports: {
    title: 'Portable Weight Formats',
    what: 'Safetensors = universal safe weight format for PyTorch/HF/MLX; MLX 4-bit = fast Apple Silicon bundle; GGUF = single-file format for Ollama/llama.cpp.',
    why: 'Your trained models never stay trapped inside Lathe—download and run them anywhere.',
    tip: 'Safetensors is the canonical lossless master copy; export GGUF/MLX 4-bit for fast local chat.',
  },
  tailscale: {
    title: 'Tailscale Private Tailnet vs. Funnel',
    what: 'Private Tailnet creates an encrypted WireGuard link directly between Colab/Linux GPUs and your Mac with ZERO public internet exposure.',
    why: 'Much safer than open public tunnels. Tailscale Funnel is a 1-line fallback if you don’t want to run tailscaled inside Colab—still protected by Lathe’s Bearer Token.',
    tip: 'Generate a 1-time ephemeral auth key in Tailscale Admin → Keys so dead Colab VMs auto-clean up.',
  },
  synthetic_data: {
    title: 'Synthetic Data Distillation',
    what: 'Uses a larger teacher model (OpenAI, Gemini, Ollama, etc.) to generate clean training conversations or chosen/rejected preference pairs.',
    why: 'Lets a tiny model you pretrained yourself acquire sharp instruction-following, persona, or domain reasoning without hand-writing thousands of rows.',
    tip: 'Works with ANY OpenAI-compatible URL (including local Ollama at http://localhost:11434/v1).',
  },
}

export function HelpTip({ term, label }: { term: string; label?: string }) {
  const [open, setOpen] = useState(false)
  const entry = GLOSSARY[term]
  if (!entry) return null

  return (
    <span className="relative inline-flex items-center">
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation()
          setOpen(!open)
        }}
        title={`Explain: ${entry.title}`}
        className="ml-1 inline-flex items-center justify-center w-4 h-4 rounded-full bg-zinc-800 hover:bg-indigo-600 text-zinc-300 hover:text-white text-[10px] font-bold cursor-pointer border border-zinc-700"
      >
        ?
      </button>
      {label && <span className="ml-1 text-[11px] text-zinc-400">{label}</span>}
      {open && (
        <div
          onClick={(e) => e.stopPropagation()}
          className="fixed sm:absolute z-50 left-3 right-3 sm:left-0 sm:right-auto top-20 sm:top-6 sm:w-80 p-3 rounded-xl bg-zinc-900 border border-indigo-500 shadow-2xl text-xs space-y-1.5 text-left"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="font-semibold text-indigo-300">{entry.title}</div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="text-zinc-400 hover:text-white font-bold px-1 cursor-pointer"
            >
              ×
            </button>
          </div>
          <p className="text-zinc-200 leading-relaxed">
            <strong className="text-zinc-400">What: </strong>
            {entry.what}
          </p>
          <p className="text-zinc-300 leading-relaxed">
            <strong className="text-zinc-400">Why it matters: </strong>
            {entry.why}
          </p>
          <div className="p-2 rounded bg-zinc-950 border border-zinc-800 text-emerald-300">
            <strong>Rule of thumb: </strong>
            {entry.tip}
          </div>
        </div>
      )}
    </span>
  )
}

export function TabGuide({
  title,
  summary,
  bullets,
}: {
  title: string
  summary: string
  bullets: string[]
}) {
  const [open, setOpen] = useState(false)
  return (
    <div className="bg-indigo-950/30 border border-indigo-500/30 rounded-xl px-3.5 py-2.5 text-xs">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-semibold shrink-0">Guide</span>
          <span className="text-zinc-200 font-medium truncate">{title}</span>
          <span className="text-zinc-400 hidden md:inline truncate">— {summary}</span>
        </div>
        <button
          type="button"
          onClick={() => setOpen(!open)}
          className="text-indigo-300 hover:text-indigo-200 font-medium shrink-0 cursor-pointer"
        >
          {open ? 'Hide explanation ▲' : 'Explain this screen ▼'}
        </button>
      </div>
      {open && (
        <div className="mt-2.5 pt-2.5 border-t border-indigo-500/20 space-y-1.5 text-zinc-300">
          <p className="text-zinc-200">{summary}</p>
          <ul className="list-disc pl-5 space-y-1 text-zinc-400">
            {bullets.map((b, i) => (
              <li key={i}>{b}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
