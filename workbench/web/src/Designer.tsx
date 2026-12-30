// The architecture designer: shape a model, see where its size goes and what it costs to run.
import { useEffect, useState } from "react";
import { api, human, type Block } from "./api";
import { NumberInput } from "./Inspector";

type TextShape = { layers: number; width: number; heads: number; kv_heads: number; context: number; ffn: number | null; tied: boolean; rope_theta: number; vocab: number };
type ImageShape = { resolution: number; width: number; levels: number; layers_per_block: number; attention: boolean };
type Described = { ok: boolean; problem?: string; params?: number; parts?: Record<string, number>; per_layer?: number; head_dim?: number; ffn?: number; memory?: { run_gb: number; train_gb: number; cache_gb: number }; channels?: number[]; blocks?: string[] };

// Categorical slots in fixed order, one per part of the model.
const PARTS: [string, string, string][] = [
  ["embedding", "Token table", "var(--cat-1)"],
  ["attention", "Attention", "var(--cat-2)"],
  ["feed_forward", "Feed-forward", "var(--cat-3)"],
  ["norms", "Norms", "var(--cat-4)"],
  ["output", "Output table", "var(--cat-5)"],
];

const TEXT_PRESETS: [string, Partial<TextShape>][] = [
  ["Tiny, minutes on a laptop", { layers: 4, width: 256, heads: 4, kv_heads: 4, context: 256, ffn: null }],
  ["Small, about 30M", { layers: 8, width: 512, heads: 8, kv_heads: 8, context: 512, ffn: null }],
  ["GPT-2 small size", { layers: 12, width: 768, heads: 12, kv_heads: 12, context: 1024, ffn: null }],
  ["SmolLM2 135M shape", { layers: 30, width: 576, heads: 9, kv_heads: 3, context: 2048, ffn: 1536, vocab: 49152 }],
];
const IMAGE_PRESETS: [string, Partial<ImageShape>][] = [
  ["Icons, 16px", { resolution: 16, width: 32, levels: 2, layers_per_block: 1 }],
  ["Small pictures, 32px", { resolution: 32, width: 64, levels: 3, layers_per_block: 2 }],
  ["64px, like CIFAR models", { resolution: 64, width: 128, levels: 4, layers_per_block: 2 }],
];

const gb = (x: number) => (x < 0.1 ? `${Math.round(x * 1000)} MB` : `${x.toFixed(x < 10 ? 1 : 0)} GB`);

export default function Designer({ onMade }: { onMade: (b: Block) => void }) {
  const [family, setFamily] = useState<"text" | "image">("text");
  const [name, setName] = useState("My model");
  const [t, setT] = useState<TextShape>({ layers: 8, width: 512, heads: 8, kv_heads: 8, context: 512, ffn: null, tied: true, rope_theta: 10000, vocab: 8192 });
  const [im, setIm] = useState<ImageShape>({ resolution: 32, width: 64, levels: 3, layers_per_block: 2, attention: true });
  const [d, setD] = useState<Described | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const shape = family === "text" ? { family, ...t } : { family, ...im };

  useEffect(() => {
    const timer = setTimeout(() => api.describeArchitecture(shape).then(setD).catch((e) => setD({ ok: false, problem: e.message })), 150);
    return () => clearTimeout(timer);
  }, [JSON.stringify(shape)]);

  const make = () => api.newArchitecture({ name, ...shape }).then(onMade).catch((e) => setErr(e.message));

  return (
    <div className="panel">
      <span className="kind">New block</span>
      <h3>Architecture</h3>
      <div className="choices" role="radiogroup" aria-label="Kind of model">
        <button role="radio" aria-checked={family === "text"} onClick={() => { setD(null); setFamily("text"); }}>Writes text<small>A Llama-style transformer</small></button>
        <button role="radio" aria-checked={family === "image"} onClick={() => { setD(null); setFamily("image"); }}>Draws pictures<small>A diffusion U-Net</small></button>
      </div>
      <p className="note">
        {family === "text"
          ? "A model's shape without any weights. Train it on text to pretrain it from scratch. It uses the Llama layout, the most common open design, so most tools can read it."
          : "A U-Net that learns to remove noise from pictures. Trained from scratch it draws pictures like its training set, without prompts."}
      </p>
      <div className="uses">
        {(family === "text" ? TEXT_PRESETS : IMAGE_PRESETS).map(([label, p]) => (
          <button key={label} onClick={() => (family === "text" ? setT({ ...t, ...(p as Partial<TextShape>) }) : setIm({ ...im, ...(p as Partial<ImageShape>) }))}>{label}</button>
        ))}
      </div>
      <div className="field"><label htmlFor="a-name">Name</label><input id="a-name" value={name} onChange={(e) => setName(e.target.value)} /></div>

      {family === "text" ? <TextFields t={t} setT={setT} d={d} /> : <ImageFields im={im} setIm={setIm} />}

      {d && !d.ok && <div className="issue error">{d.problem}</div>}
      {d?.ok && family === "text" && d.parts && <TextPicture t={t} d={d} />}
      {d?.ok && family === "image" && d.channels && <UNetPicture im={im} d={d} />}
      {err && <div className="issue error">{err}</div>}
      <button className="primary" disabled={!d?.ok} onClick={make}>Make architecture</button>
    </div>
  );
}

function Field({ id, label, help, children }: { id: string; label: string; help: string; children: React.ReactNode }) {
  return <div className="field"><label htmlFor={id}>{label}</label>{children}<small className="help">{help}</small></div>;
}

function TextFields({ t, setT, d }: { t: TextShape; setT: (t: TextShape) => void; d: Described | null }) {
  const set = (k: keyof TextShape, v: any) => setT({ ...t, [k]: v, ...(k === "heads" && t.kv_heads === t.heads ? { kv_heads: v } : {}) });
  const [more, setMore] = useState(false);
  return (
    <>
      <div className="grid2">
        <Field id="a-layers" label="Layers" help="Processing steps each token goes through."><NumberInput id="a-layers" value={t.layers} integer onChange={(v) => set("layers", v)} /></Field>
        <Field id="a-width" label="Width" help="Numbers per token inside the model. The biggest driver of size."><NumberInput id="a-width" value={t.width} integer onChange={(v) => set("width", v)} /></Field>
        <Field id="a-heads" label="Attention heads" help={`Separate ways to look back. Each gets ${d?.head_dim ?? "?"} numbers.`}><NumberInput id="a-heads" value={t.heads} integer onChange={(v) => set("heads", v)} /></Field>
        <Field id="a-context" label="Context length" help="The most tokens it can look at once."><NumberInput id="a-context" value={t.context} integer onChange={(v) => set("context", v)} /></Field>
      </div>
      <button className="link" onClick={() => setMore(!more)}>{more ? "Fewer choices" : "More choices"}</button>
      {more && (
        <div className="grid2">
          <Field id="a-kv" label="Key-value heads" help="Fewer than the heads shares keys and values between them (grouped-query attention), which shrinks the memory used while writing."><NumberInput id="a-kv" value={t.kv_heads} integer onChange={(v) => set("kv_heads", v)} /></Field>
          <Field id="a-ffn" label="Feed-forward width" help={`Leave empty for the usual ${d?.ffn ?? "8/3 of the width"}.`}><NumberInput id="a-ffn" value={t.ffn ?? (null as any)} integer onChange={(v) => set("ffn", v || null)} /></Field>
          <Field id="a-rope" label="Position scale (RoPE base)" help="Larger values suit longer contexts. 10,000 is the classic choice."><NumberInput id="a-rope" value={t.rope_theta} onChange={(v) => set("rope_theta", v)} /></Field>
          <Field id="a-vocab" label="Tokenizer size, for the estimate" help="The real number comes from the tokenizer you train with."><NumberInput id="a-vocab" value={t.vocab} integer onChange={(v) => set("vocab", v)} /></Field>
          <label className="check"><input type="checkbox" checked={t.tied} onChange={(e) => set("tied", e.target.checked)} /> Share the input and output token tables</label>
        </div>
      )}
    </>
  );
}

function ImageFields({ im, setIm }: { im: ImageShape; setIm: (s: ImageShape) => void }) {
  const set = (k: keyof ImageShape, v: any) => setIm({ ...im, [k]: v });
  return (
    <div className="grid2">
      <Field id="i-res" label="Picture size" help="Square, in pixels. Training images are resized to this."><NumberInput id="i-res" value={im.resolution} integer onChange={(v) => set("resolution", v)} /></Field>
      <Field id="i-width" label="Starting width" help="Channels at full size. Each level down doubles it (up to 4×)."><NumberInput id="i-width" value={im.width} integer onChange={(v) => set("width", v)} /></Field>
      <Field id="i-levels" label="Levels" help="How many times the picture is halved. More levels see larger shapes."><NumberInput id="i-levels" value={im.levels} integer onChange={(v) => set("levels", v)} /></Field>
      <Field id="i-lpb" label="Blocks per level" help="Processing steps at each size."><NumberInput id="i-lpb" value={im.layers_per_block} integer onChange={(v) => set("layers_per_block", v)} /></Field>
      <label className="check"><input type="checkbox" checked={im.attention} onChange={(e) => set("attention", e.target.checked)} /> Attention at the two smallest levels</label>
    </div>
  );
}

function TextPicture({ t, d }: { t: TextShape; d: Described }) {
  const [hover, setHover] = useState<string | null>(null);
  const [table, setTable] = useState(false);
  const parts = PARTS.filter(([k]) => (d.parts?.[k] ?? 0) > 0);
  const total = d.params!;
  const label = (k: string) => PARTS.find((p) => p[0] === k)![1];
  return (
    <section className="design">
      <p className="say">About <b>{human(total)}</b> parameters.</p>
      <div className="stack" aria-label="The model, top to bottom">
        <div className="layer edge" style={{ borderColor: "var(--cat-1)" }}>Token table <small>{t.vocab.toLocaleString()} pieces × {t.width}</small></div>
        <div className="repeat">
          <span className="times">× {t.layers}</span>
          <div className="layer" style={{ borderColor: "var(--cat-2)" }}>Attention <small>{t.heads} heads{t.kv_heads !== t.heads ? `, sharing ${t.kv_heads} key-value sets` : ""}</small></div>
          <div className="layer" style={{ borderColor: "var(--cat-3)" }}>Feed-forward <small>{t.width} → {d.ffn} → {t.width}</small></div>
        </div>
        <div className="layer edge" style={{ borderColor: t.tied ? "var(--cat-1)" : "var(--cat-5)" }}>Output <small>{t.tied ? "reuses the token table" : `its own ${t.width} × ${t.vocab.toLocaleString()} table`}</small></div>
      </div>
      <div className="readout">{hover ? `${label(hover)}: ${human(d.parts![hover])} (${((d.parts![hover] / total) * 100).toFixed(1)}%)` : "Where the parameters go. Hover a part."}</div>
      <div className="partbar" onMouseLeave={() => setHover(null)}>
        {parts.map(([k, , color]) => (
          <span key={k} style={{ flexGrow: d.parts![k], background: color }} onMouseEnter={() => setHover(k)} aria-label={`${label(k)} ${human(d.parts![k])}`} />
        ))}
      </div>
      <div className="legend-row">{parts.map(([k, l, color]) => <span key={k}><span className="swatch" style={{ background: color }} /> {l}</span>)}</div>
      <button className="link" onClick={() => setTable(!table)}>{table ? "Hide numbers" : "Show numbers"}</button>
      {table && <table className="small"><tbody>{parts.map(([k, l]) => <tr key={k}><td>{l}</td><td>{d.parts![k].toLocaleString()}</td></tr>)}</tbody></table>}
      {d.memory && (
        <div className="tiles">
          <div className="tile"><span>To run</span><b>{gb(d.memory.run_gb)}</b><small>in 16-bit, with a full context</small></div>
          <div className="tile"><span>To train fully</span><b>{gb(d.memory.train_gb)}</b><small>weights, gradients, Adam, before activations</small></div>
        </div>
      )}
      {d.parts!.embedding > total * 0.5 && <p className="note">Over half the model is the token table. That's normal for tiny models; the layers are where learning happens, so consider more width or layers, or a smaller tokenizer.</p>}
    </section>
  );
}

function UNetPicture({ im, d }: { im: ImageShape; d: Described }) {
  const ch = d.channels!;
  const max = Math.max(...ch);
  return (
    <section className="design">
      <p className="say">About <b>{human(d.params!)}</b> parameters.</p>
      <p className="note">The picture goes down the left side, halving in size and gaining channels, then back up the right, with shortcuts across carrying fine detail.</p>
      <div className="unet" aria-label="U-Net levels">
        {ch.map((c, i) => {
          const res = im.resolution / 2 ** i;
          const attn = d.blocks![i].startsWith("Attn");
          return (
            <div key={i} className="ulevel" style={{ paddingInline: `${i * 18}px` }}>
              <div className="ubox" style={{ width: `${30 + (c / max) * 70}%` }}>
                <b>{res}×{res}</b> · {c} channels{attn ? " · attention" : ""} · {im.layers_per_block} block{im.layers_per_block > 1 ? "s" : ""}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
