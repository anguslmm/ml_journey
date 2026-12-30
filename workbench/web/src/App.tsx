import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ReactFlow, Background, Controls, Handle, Position, ReactFlowProvider, useReactFlow,
  type Connection, type Edge, type EdgeChangeset, type Node, type NodeChangeset, type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  api, TYPE_LABEL,
  type Backend, type Block, type BlockUse, type Graph, type GraphNode, type Run, type StepInfo,
} from "./api";
import Designer from "./Designer";
import { BlockPanel, StepPanel, UploadPanel } from "./Inspector";
import { GraderPanel } from "./Panels";
import InspectView from "./Inspect";
import { statusLabel } from "./RunView";
import ComputePanel from "./Compute";

type Selection =
  | { kind: "node"; id: string }
  | { kind: "block"; blockId: string }
  | { kind: "new"; what: "architecture" | "upload" | "grader" }
  | { kind: "compute" }
  | null;

const uid = (p: string) => `${p}_${Math.random().toString(36).slice(2, 10)}`;
const LIB_ORDER = ["dataset", "weights", "adapter", "architecture", "tokenizer", "report", "sae", "grader", "endpoint"];

// ---------------- graph nodes ----------------

type BlockData = { block?: Block; missing?: boolean };
type StepData = { info?: StepInfo; run?: Run; filled: Record<string, boolean> };

function BlockNode({ data, selected }: NodeProps<Node<BlockData>>) {
  const b = data.block;
  return (
    <div className={`gnode block ${b?.type ?? ""} ${selected ? "sel" : ""}`}>
      <Handle type="target" position={Position.Left} id="in" className="h-in" />
      <span className="gkind">{b ? TYPE_LABEL[b.type] : "Deleted block"}</span>
      <b>{b?.name ?? "This block no longer exists"}</b>
      {b && <small>{b.summary}</small>}
      <Handle type="source" position={Position.Right} id="out" />
    </div>
  );
}

function StepNode({ data, selected }: NodeProps<Node<StepData>>) {
  const info = data.info;
  const run = data.run;
  return (
    <div className={`gnode step ${selected ? "sel" : ""}`}>
      <b>{info?.label ?? "Unknown step"}</b>
      {run && <span className={`status ${run.status}`}>{statusLabel(run.status)}</span>}
      <div className="slots">
        {info?.slots.map((s) => (
          <div key={s.name} className={`slot ${data.filled[s.name] ? "filled" : ""} ${s.optional ? "opt" : ""}`}>
            <Handle type="target" position={Position.Left} id={s.name} />
            {s.label}
          </div>
        ))}
      </div>
      <Handle type="source" position={Position.Right} id="out" />
    </div>
  );
}

const nodeTypes = { block: BlockNode, step: StepNode };

// ---------------- app ----------------

export default function App() {
  return (
    <ReactFlowProvider>
      <Workbench />
    </ReactFlowProvider>
  );
}

function Workbench() {
  const [blocks, setBlocks] = useState<Block[]>([]);
  const [steps, setSteps] = useState<StepInfo[]>([]);
  const [backends, setBackends] = useState<Backend[]>([]);
  const backend = backends[0] ?? null;
  const refreshBackends = useCallback(() => api.backends().then(setBackends), []);
  const [ws, setWs] = useState<{ id: string; name: string } | null>(null);
  const [graph, setGraph] = useState<Graph>({ nodes: [], edges: [] });
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const [sel, setSel] = useState<Selection>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [sizes, setSizes] = useState<Record<string, { width: number; height: number }>>({});
  const [addOpen, setAddOpen] = useState(false);
  const loaded = useRef(false);
  const flow = useReactFlow();

  const refreshBlocks = useCallback(() => api.blocks().then(setBlocks), []);
  const [graderExample, setGraderExample] = useState("");
  const [inspecting, setInspecting] = useState<Block | null>(null);

  useEffect(() => {
    refreshBlocks();
    api.steps().then(setSteps);
    refreshBackends();
    api.meta().then((m) => setGraderExample(m.grader_example));
    (async () => {
      const list = await api.workspaces();
      const w = list.length ? await api.workspace(list[0].id) : await api.createWorkspace("My workspace", { nodes: [], edges: [] });
      setWs({ id: w.id, name: w.name });
      setGraph(w.graph);
      loaded.current = true;
      const ids = w.graph.nodes.flatMap((n) => (n.kind === "step" && n.runId ? [n.runId] : []));
      const fetched = await Promise.all(ids.map((id) => api.run(id).catch(() => null)));
      setRuns(Object.fromEntries(fetched.filter(Boolean).map((r) => [r!.id, r!])));
    })();
  }, []);

  // Save the workspace shortly after any change.
  useEffect(() => {
    if (!loaded.current || !ws) return;
    const t = setTimeout(() => api.saveWorkspace(ws.id, ws.name, graph), 600);
    return () => clearTimeout(t);
  }, [graph, ws]);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 6000);
    return () => clearTimeout(t);
  }, [toast]);

  // Keep run statuses fresh for step nodes whose runs aren't finished.
  useEffect(() => {
    const active = Object.values(runs).filter((r) => r.status === "queued" || r.status === "running");
    if (!active.length) return;
    const t = setInterval(async () => {
      for (const r of active) {
        const fresh = await api.run(r.id).catch(() => null);
        if (fresh && (fresh.status !== r.status || fresh.outputs.length !== r.outputs.length)) onRunChanged(fresh);
      }
    }, 1500);
    return () => clearInterval(t);
  }, [runs]);

  // Bring new nodes into view: steps' results and picked inputs can land outside the current view.
  const nodeCount = useRef(0);
  useEffect(() => {
    const n = graph.nodes.length;
    if (n > nodeCount.current) {
      const t = setTimeout(() => flow.fitView({ padding: 0.15, maxZoom: 1, duration: 300 }), 80);
      nodeCount.current = n;
      return () => clearTimeout(t);
    }
    nodeCount.current = n;
  }, [graph.nodes.length]);

  const blockById = useMemo(() => Object.fromEntries(blocks.map((b) => [b.id, b])), [blocks]);
  const stepByKind = useMemo(() => Object.fromEntries(steps.map((s) => [s.kind, s])), [steps]);

  const inputsOf = useCallback((stepNodeId: string, g: Graph = graph) => {
    const out: Record<string, string> = {};
    for (const e of g.edges) {
      if (e.target !== stepNodeId || e.slot === "out") continue;
      const src = g.nodes.find((n) => n.id === e.source);
      if (src?.kind === "block") out[e.slot] = src.blockId;
    }
    return out;
  }, [graph]);

  // When a run finishes, put what it made on the canvas, wired to the step.
  const onRunChanged = useCallback((run: Run) => {
    setRuns((old) => ({ ...old, [run.id]: run }));
    if (run.outputs.length) refreshBlocks();
    setGraph((g) => {
      const stepNode = g.nodes.find((n) => n.kind === "step" && n.runId === run.id);
      if (!stepNode || run.status !== "succeeded") return g;
      const nodes = [...g.nodes];
      const edges = [...g.edges];
      run.outputs.forEach((blockId, i) => {
        if (nodes.some((n) => n.kind === "block" && n.blockId === blockId)) return;
        const id = uid("n");
        nodes.push({ id, kind: "block", blockId, ...clear(nodes, { x: stepNode.x + 300, y: stepNode.y + i * 110 }) });
        edges.push({ id: uid("e"), source: stepNode.id, target: id, slot: "out" });
      });
      return nodes.length === g.nodes.length ? g : { nodes, edges };
    });
  }, [refreshBlocks]);

  // ---- graph editing ----

  const addBlockNode = (blockId: string, pos?: { x: number; y: number }): string => {
    const existing = graph.nodes.find((n) => n.kind === "block" && n.blockId === blockId);
    if (existing) return existing.id;
    const id = uid("n");
    const p = pos ?? freeSpot(graph, 40);
    setGraph((g) => ({ ...g, nodes: [...g.nodes, { id, kind: "block", blockId, x: p.x, y: p.y }] }));
    return id;
  };

  const addStepNode = (kind: string, wire?: { slot: string; blockId: string }) => {
    const id = uid("n");
    setGraph((g) => {
      let nodes = [...g.nodes];
      let edges = [...g.edges];
      let pos = freeSpot(g, 360);
      if (wire) {
        let src = nodes.find((n) => n.kind === "block" && n.blockId === wire.blockId);
        if (!src) {
          src = { id: uid("n"), kind: "block", blockId: wire.blockId, ...freeSpot(g, 40) };
          nodes.push(src);
        }
        pos = clear(nodes, { x: src.x + 300, y: src.y });
        edges.push({ id: uid("e"), source: src.id, target: id, slot: wire.slot });
      }
      nodes.push({ id, kind: "step", step: kind, settings: {}, x: pos.x, y: pos.y });
      return { nodes, edges };
    });
    setSel({ kind: "node", id });
  };

  const connect = (blockNodeId: string, stepNodeId: string, slot: string) => {
    const src = graph.nodes.find((n) => n.id === blockNodeId);
    const dst = graph.nodes.find((n) => n.id === stepNodeId);
    if (src?.kind !== "block" || dst?.kind !== "step") {
      setToast("Connect a block to one of a step's inputs.");
      return;
    }
    const block = blockById[src.blockId];
    const s = stepByKind[dst.step]?.slots.find((x) => x.name === slot);
    if (!block || !s) return;
    if (!s.accepts.includes(block.type)) {
      const wanted = s.accepts.map((t) => TYPE_LABEL[t].toLowerCase()).join(" or ");
      setToast(`${block.name} is ${article(TYPE_LABEL[block.type])}, but ${s.label.toLowerCase()} takes ${article(wanted)}.`);
      return;
    }
    setGraph((g) => ({
      ...g,
      edges: [...g.edges.filter((e) => !(e.target === stepNodeId && e.slot === slot)), { id: uid("e"), source: blockNodeId, target: stepNodeId, slot }],
    }));
  };

  const onConnect = (c: Connection) => {
    if (!c.source || !c.target) return;
    const src = graph.nodes.find((n) => n.id === c.source);
    // Dragging from a step's output onto a block isn't meaningful: outputs appear when the step runs.
    if (src?.kind === "step") {
      setToast("A step's results appear here on their own once it runs.");
      return;
    }
    connect(c.source, c.target, c.targetHandle ?? "");
  };

  const onNodesChange = (changes: NodeChangeset) => {
    let g = graph;
    let changed = false;
    const newSizes: Record<string, { width: number; height: number }> = {};
    for (const ch of changes) {
      if (ch.type === "position" && ch.position) {
        g = { ...g, nodes: g.nodes.map((n) => (n.id === ch.id ? { ...n, x: ch.position!.x, y: ch.position!.y } : n)) };
        changed = true;
      } else if (ch.type === "remove") {
        g = { nodes: g.nodes.filter((n) => n.id !== ch.id), edges: g.edges.filter((e) => e.source !== ch.id && e.target !== ch.id) };
        changed = true;
        if (sel?.kind === "node" && sel.id === ch.id) setSel(null);
      } else if (ch.type === "dimensions" && ch.dimensions) {
        newSizes[ch.id] = ch.dimensions;
      } else if (ch.type === "select" && ch.selected) {
        setSel({ kind: "node", id: ch.id });
      }
    }
    if (Object.keys(newSizes).length) setSizes((s) => ({ ...s, ...newSizes }));
    if (changed) setGraph(g);
  };

  const onEdgesChange = (changes: EdgeChangeset) => {
    const removed = new Set(changes.toArray().filter((c) => c.type === "remove").map((c) => c.id));
    if (removed.size) setGraph((g) => ({ ...g, edges: g.edges.filter((e) => !removed.has(e.id)) }));
  };

  const selectedNodeId = sel?.kind === "node" ? sel.id : null;
  const rfNodes: Node[] = useMemo(() => graph.nodes.map((n) => {
    const base = { id: n.id, position: { x: n.x, y: n.y }, selected: n.id === selectedNodeId, measured: sizes[n.id] };
    if (n.kind === "block") return { ...base, type: "block", data: { block: blockById[n.blockId] } };
    const ins = inputsOf(n.id);
    const filled = Object.fromEntries(Object.keys(ins).map((k) => [k, true]));
    return { ...base, type: "step", data: { info: stepByKind[n.step], run: n.runId ? runs[n.runId] : undefined, filled } };
  }), [graph, blockById, stepByKind, runs, sizes, selectedNodeId]);

  const rfEdges: Edge[] = useMemo(() => graph.edges.map((e) => ({
    id: e.id, source: e.source, target: e.target,
    sourceHandle: "out", targetHandle: e.slot === "out" ? "in" : e.slot,
    className: e.slot === "out" ? "made" : "",
    animated: e.slot === "out" ? false : undefined,
  })), [graph.edges]);

  const onDrop = (ev: React.DragEvent) => {
    ev.preventDefault();
    const blockId = ev.dataTransfer.getData("application/x-block");
    const step = ev.dataTransfer.getData("application/x-step");
    const pos = flow.screenToFlowPosition({ x: ev.clientX, y: ev.clientY });
    if (blockId) {
      const existing = graph.nodes.find((n) => n.kind === "block" && n.blockId === blockId);
      if (existing) {
        setSel({ kind: "node", id: existing.id });
        setToast("That block is already in this workspace, so it's selected instead.");
      } else addBlockNode(blockId, pos);
    } else if (step) {
      const id = uid("n");
      setGraph((g) => ({ ...g, nodes: [...g.nodes, { id, kind: "step", step, settings: {}, x: pos.x, y: pos.y }] }));
      setSel({ kind: "node", id });
    }
  };

  // ---- inspector ----

  const selectedNode = sel?.kind === "node" ? graph.nodes.find((n) => n.id === sel.id) : undefined;
  const selectedBlock = sel?.kind === "block" ? blockById[sel.blockId] : selectedNode?.kind === "block" ? blockById[selectedNode.blockId] : undefined;

  const updateStep = (id: string, f: (n: Extract<GraphNode, { kind: "step" }>) => Extract<GraphNode, { kind: "step" }>) =>
    setGraph((g) => ({ ...g, nodes: g.nodes.map((n) => (n.id === id && n.kind === "step" ? f(n) : n)) }));

  const pickInput = (stepNodeId: string, slot: string, blockId: string | null) => {
    if (!blockId) {
      setGraph((g) => ({ ...g, edges: g.edges.filter((e) => !(e.target === stepNodeId && e.slot === slot)) }));
      return;
    }
    setGraph((g) => {
      const step = g.nodes.find((n) => n.id === stepNodeId)!;
      let src = g.nodes.find((n) => n.kind === "block" && n.blockId === blockId);
      const nodes = [...g.nodes];
      if (!src) {
        const slotIdx = stepByKind[(step as any).step]?.slots.findIndex((s) => s.name === slot) ?? 0;
        src = { id: uid("n"), kind: "block", blockId, ...clear(nodes, { x: step.x - 300, y: step.y + slotIdx * 110 }) };
        nodes.push(src);
      }
      const edges = [...g.edges.filter((e) => !(e.target === stepNodeId && e.slot === slot)), { id: uid("e"), source: src.id, target: stepNodeId, slot }];
      return { nodes, edges };
    });
  };

  const useBlock = (u: BlockUse, blockId: string) => addStepNode(u.step, { slot: u.slot, blockId });
  const selectBlock = (id: string) => {
    const n = graph.nodes.find((x) => x.kind === "block" && x.blockId === id);
    setSel(n ? { kind: "node", id: n.id } : { kind: "block", blockId: id });
  };

  let inspector: React.ReactNode = <Welcome hasBlocks={blocks.length > 0} />;
  if (sel?.kind === "compute") {
    inspector = <ComputePanel backends={backends} onChanged={refreshBackends} />;
  } else if (sel?.kind === "new" && sel.what === "architecture") {
    inspector = <Designer onMade={(b) => { refreshBlocks(); addBlockNode(b.id); setSel({ kind: "block", blockId: b.id }); }} />;
  } else if (sel?.kind === "new" && sel.what === "grader") {
    inspector = <GraderPanel example={graderExample} onMade={(b) => { refreshBlocks(); addBlockNode(b.id); setSel({ kind: "block", blockId: b.id }); }} />;
  } else if (sel?.kind === "new" && sel.what === "upload") {
    inspector = <UploadPanel onMade={(b) => { refreshBlocks(); addBlockNode(b.id); setSel({ kind: "block", blockId: b.id }); }} />;
  } else if (selectedBlock) {
    const inWs = graph.nodes.some((n) => n.kind === "block" && n.blockId === selectedBlock.id);
    inspector = (
      <BlockPanel key={selectedBlock.id} block={selectedBlock} inWorkspace={inWs}
        onAdd={() => { const id = addBlockNode(selectedBlock.id); setSel({ kind: "node", id }); }}
        onUse={(u) => useBlock(u, selectedBlock.id)} onChanged={refreshBlocks}
        onSelectBlock={selectBlock}
        onInspect={() => setInspecting(selectedBlock)}
        onMade={(b) => { refreshBlocks().then(() => setSel({ kind: "block", blockId: b.id })); }}
        onDeleted={() => {
          setGraph((g) => {
            const gone = new Set(g.nodes.filter((n) => n.kind === "block" && n.blockId === selectedBlock.id).map((n) => n.id));
            return { nodes: g.nodes.filter((n) => !gone.has(n.id)), edges: g.edges.filter((e) => !gone.has(e.source) && !gone.has(e.target)) };
          });
          setSel(null);
          refreshBlocks();
        }} />
    );
  } else if (selectedNode?.kind === "step" && stepByKind[selectedNode.step]) {
    const node = selectedNode;
    inspector = (
      <StepPanel key={node.id} step={stepByKind[node.step]} inputs={inputsOf(node.id)} settings={node.settings}
        runId={node.runId} blocks={blocks} backends={backends} backendId={node.backend ?? "local"}
        onBackend={(id) => updateStep(node.id, (n) => ({ ...n, backend: id }))}
        onSetting={(k, v) => updateStep(node.id, (n) => ({ ...n, settings: { ...n.settings, [k]: v } }))}
        onPickInput={(slot, b) => pickInput(node.id, slot, b)}
        onRun={async (plan) => {
          const run = await api.startRun(node.step, inputsOf(node.id), plan.settings, node.backend ?? "local");
          setRuns((r) => ({ ...r, [run.id]: run }));
          updateStep(node.id, (n) => ({ ...n, runId: run.id }));
        }}
        onSelectBlock={(id) => { const n = graph.nodes.find((x) => x.kind === "block" && x.blockId === id); setSel(n ? { kind: "node", id: n.id } : { kind: "block", blockId: id }); }}
        onRunChanged={onRunChanged} />
    );
  } else if (selectedNode?.kind === "block") {
    inspector = <div className="panel"><h3>This block was deleted</h3><p className="note">Remove it from the workspace with the Delete key.</p></div>;
  }

  // Known types in a sensible order, then any other type, so no block is ever hidden.
  const types = [...LIB_ORDER, ...new Set(blocks.map((b) => b.type).filter((t) => !LIB_ORDER.includes(t)))];
  const grouped = types.map((t) => [t, blocks.filter((b) => b.type === t)] as const).filter(([, l]) => l.length);

  return (
    <div className="shell">
      <header className="top">
        <h1>Workbench</h1>
        {ws && (
          <input className="ws-name" value={ws.name} aria-label="Workspace name" onChange={(e) => setWs({ ...ws, name: e.target.value })} />
        )}
        <div className="spacer" />
        {backend && (
          <span className="backend" title={backend.notes.join(" ")}>
            {backend.name}: {backend.device_name}, {Math.round(backend.memory_gb)} GB usable
          </span>
        )}
        <button onClick={() => setSel({ kind: "compute" })}>Compute{backends.length > 1 ? ` (${backends.length})` : ""}</button>
      </header>

      <aside className="library">
        <div className="lib-actions">
          <button onClick={() => setSel({ kind: "new", what: "upload" })}>Upload data</button>
          <button onClick={() => addStepNode("import")}>Import from Hugging Face</button>
          <button onClick={() => setSel({ kind: "new", what: "architecture" })}>New architecture</button>
          <button onClick={() => setSel({ kind: "new", what: "grader" })}>New grader</button>
        </div>
        <h2>Library</h2>
        {!grouped.length && <p className="note">Nothing here yet. Upload some data, import a model, or design an architecture.</p>}
        {grouped.map(([t, list]) => (
          <section key={t}>
            <h3>{TYPE_LABEL[t]}</h3>
            {list.map((b) => (
              <button key={b.id} className={`lib-item ${selectedBlock?.id === b.id ? "sel" : ""}`} draggable
                onDragStart={(e) => e.dataTransfer.setData("application/x-block", b.id)}
                onClick={() => {
                  const n = graph.nodes.find((x) => x.kind === "block" && x.blockId === b.id);
                  setSel(n ? { kind: "node", id: n.id } : { kind: "block", blockId: b.id });
                }}>
                {b.name}<small>{b.summary}</small>
              </button>
            ))}
          </section>
        ))}
      </aside>

      <main className="canvas" onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
        <div className="canvas-tools">
          <div className="menu">
            <button className="primary" aria-expanded={addOpen} onClick={() => setAddOpen(!addOpen)}>Add step</button>
            {addOpen && (
              <div className="menu-list" role="menu">
                {steps.map((s) => (
                  <button key={s.kind} role="menuitem" draggable onDragStart={(e) => e.dataTransfer.setData("application/x-step", s.kind)}
                    onClick={() => { addStepNode(s.kind); setAddOpen(false); }}>
                    {s.label}<small>{s.summary}</small>
                  </button>
                ))}
              </div>
            )}
          </div>
          <span className="note">Drag blocks in from the library. Connect a block to a step's input, or pick inputs in the panel.</span>
        </div>
        <ReactFlow nodes={rfNodes} edges={rfEdges} nodeTypes={nodeTypes}
          onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} onConnect={onConnect}
          onPaneClick={() => { setSel(null); setAddOpen(false); }}
          deleteKeyCode={["Backspace", "Delete"]} fitView fitViewOptions={{ maxZoom: 1 }} minZoom={0.2}
          proOptions={{ hideAttribution: true }}>
          <Background gap={24} size={1} />
          <Controls showInteractive={false} />
        </ReactFlow>
        {toast && <div className="toast" role="status">{toast}</div>}
      </main>

      <aside className="inspector" aria-live="polite">{inspector}</aside>
      {inspecting && <InspectView block={inspecting} onClose={() => setInspecting(null)} />}
    </div>
  );
}

function Welcome({ hasBlocks }: { hasBlocks: boolean }) {
  return (
    <div className="panel">
      <h3>Start anywhere</h3>
      <p>Blocks are things you have: data, models, adapters, tokenizers. Steps take blocks in and make new ones. Any block can go into any step that accepts it.</p>
      <ul className="paths">
        <li><b>Fine-tune a model.</b> Import a model and some data, then connect both to a Train step.</li>
        <li><b>Pretrain from scratch.</b> Upload text, train a tokenizer on it, make an architecture, then Train with all three.</li>
        <li><b>Try a model.</b> Connect any model or adapter to a Generate step.</li>
      </ul>
      {!hasBlocks && <p className="note">Your library is empty. Start with Upload data or Import from Hugging Face on the left.</p>}
    </div>
  );
}

// Move a position down until it doesn't overlap another node.
function clear(g: Graph | GraphNode[], p: { x: number; y: number }): { x: number; y: number } {
  const nodes = Array.isArray(g) ? g : g.nodes;
  let y = p.y;
  while (nodes.some((n) => Math.abs(n.x - p.x) < 200 && Math.abs(n.y - y) < 100)) y += 120;
  return { x: p.x, y };
}

function freeSpot(g: Graph, x: number): { x: number; y: number } {
  const near = g.nodes.filter((n) => Math.abs(n.x - x) < 200);
  const y = near.length ? Math.max(...near.map((n) => n.y)) + 130 : 40;
  return { x, y };
}

function article(word: string): string {
  return /^[aeiou]/i.test(word) ? `an ${word.toLowerCase()}` : `a ${word.toLowerCase()}`;
}
