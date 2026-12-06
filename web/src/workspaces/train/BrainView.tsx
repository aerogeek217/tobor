// Live network diagram for champion replays: one column per layer, nodes
// coloured by the current frame's activation, the strongest connections drawn
// once to an offscreen layer, everything around a hovered node on demand.
// Hovering an input/output highlights its joint or sensor in the arena.
import { useEffect, useMemo, useRef, useState } from "react";
import type { BrainSnapshot } from "../../api/types";
import { theme } from "../../render/theme";
import { activationColor, brainGeometry, edgesOfNode, hitNode, type BrainEdge, type BrainGeometry } from "./brainLayout";
import { useArenaHandle } from "./arenaStore";

const POS = "255,138,61";
const NEG = "98,198,227";

function drawEdges(ctx: CanvasRenderingContext2D, geo: BrainGeometry, edges: BrainEdge[], alphaScale: number, widthScale: number) {
  for (const e of edges) {
    const a = geo.nodes[e.from];
    const b = geo.nodes[e.to];
    const s = e.strength;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    const mx = (a.x + b.x) / 2;
    ctx.bezierCurveTo(mx, a.y, mx, b.y, b.x, b.y);
    ctx.strokeStyle = `rgba(${e.w >= 0 ? POS : NEG},${(0.05 + 0.55 * s * s) * alphaScale})`;
    ctx.lineWidth = (0.5 + 1.8 * s) * widthScale;
    ctx.stroke();
  }
}

export function BrainView({ brain, height = 380 }: { brain: BrainSnapshot | null; height?: number }) {
  const { useArena, liveFrame } = useArenaHandle();
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(284);
  const [hover, setHover] = useState<{ node: number; x: number; y: number } | null>(null);
  const hoverRef = useRef<number>(-1);
  const dpr = typeof window === "undefined" ? 1 : window.devicePixelRatio || 1;

  useEffect(() => {
    const el = wrap.current!;
    const ro = new ResizeObserver(() => setW(Math.max(120, Math.round(el.getBoundingClientRect().width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const geo = useMemo(() => (brain ? brainGeometry(brain, { width: w, height, left: 100, right: 62, top: 8, bottom: 8 }, 3) : null), [brain, w, height]);

  // Static layer: edges, drawn once per brain/size.
  const edgeLayer = useMemo(() => {
    if (!geo || typeof document === "undefined") return null;
    const c = document.createElement("canvas");
    c.width = Math.round(w * dpr);
    c.height = Math.round(height * dpr);
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawEdges(ctx, geo, geo.edges, 1, 1);
    return c;
  }, [geo, w, height, dpr]);

  const hoverEdges = useMemo(() => (geo && brain && hover ? edgesOfNode(brain.params, geo, hover.node).slice(0, 40) : null), [geo, brain, hover]);

  useEffect(() => {
    hoverRef.current = hover?.node ?? -1;
  }, [hover]);

  // Render loop: nodes follow the live activations.
  useEffect(() => {
    const c = canvas.current;
    if (!c || !geo) return;
    c.width = Math.round(w * dpr);
    c.height = Math.round(height * dpr);
    const ctx = c.getContext("2d")!;
    let raf = 0;
    let lastVersion = -1;
    let lastHover = -2;
    const frame = () => {
      raf = requestAnimationFrame(frame);
      if (liveFrame.version === lastVersion && hoverRef.current === lastHover) return;
      lastVersion = liveFrame.version;
      lastHover = hoverRef.current;
      const acts = liveFrame.acts && liveFrame.acts.length >= geo.nActivations ? liveFrame.acts : null;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, height);
      const hn = hoverRef.current;
      if (edgeLayer) {
        ctx.globalAlpha = hn >= 0 ? 0.25 : 1;
        ctx.drawImage(edgeLayer, 0, 0, w, height);
        ctx.globalAlpha = 1;
      }
      if (hn >= 0 && hoverEdges) drawEdges(ctx, geo, hoverEdges, 1.4, 1.2);

      ctx.font = `9px ${theme.font}`;
      ctx.textBaseline = "middle";
      // Nodes.
      const r = geo.radius;
      geo.nodes.forEach((n, i) => {
        const v = acts ? acts[n.act] : 0;
        ctx.beginPath();
        ctx.arc(n.x, n.y, i === hn ? r + 1.5 : r, 0, Math.PI * 2);
        ctx.fillStyle = acts ? activationColor(v) : "#1c242a";
        ctx.fill();
        ctx.lineWidth = i === hn ? 1.5 : 0.75;
        ctx.strokeStyle = i === hn ? theme.ink : "rgba(13,17,20,0.9)";
        ctx.stroke();
      });
      // Labels: inputs left, outputs right.
      const inputs = geo.sizes[0];
      const hlTarget = hn >= 0 ? geo.nodes[hn].target : null;
      const outStart = geo.layerStart[geo.layerStart.length - 1];
      ctx.textAlign = "right";
      let prevGroup = "";
      let lastLabelY = -Infinity;
      for (let i = 0; i < inputs; i++) {
        const n = geo.nodes[i];
        const grp = geo.groups.find((g) => n.y >= g.y0 - 0.1 && n.y <= g.y1 + 0.1);
        const isFirst = grp && grp.label !== prevGroup;
        prevGroup = grp?.label ?? "";
        if (isFirst) {
          ctx.textAlign = "left";
          ctx.fillStyle = grp!.target && grp!.target === hlTarget ? theme.accent : theme.inkSoft;
          ctx.fillText(grp!.label, 0, n.y);
          ctx.textAlign = "right";
        }
        if (n.y - lastLabelY < 8.5 && i !== hn) continue;
        lastLabelY = n.y;
        ctx.fillStyle = i === hn ? theme.ink : theme.muted;
        ctx.fillText(n.short, n.x - r - 4, n.y);
      }
      ctx.textAlign = "left";
      for (let i = outStart; i < geo.nodes.length; i++) {
        const n = geo.nodes[i];
        ctx.fillStyle = i === hn ? theme.ink : theme.inkSoft;
        ctx.fillText(n.short, n.x + r + 5, n.y);
      }
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [geo, edgeLayer, hoverEdges, w, height, dpr]);

  const node = geo && hover ? geo.nodes[hover.node] : null;

  return (
    <div className="brain-view" ref={wrap} style={{ height }}>
      {!brain && <div className="chart-empty">The brain view shows the best brain's neurons as it moves. Choose “Best brain” in the arena.</div>}
      <canvas
        ref={canvas}
        style={{ width: "100%", height, display: brain ? "block" : "none" }}
        onPointerMove={(e) => {
          if (!geo) return;
          const rc = (e.target as HTMLElement).getBoundingClientRect();
          const x = e.clientX - rc.left;
          const y = e.clientY - rc.top;
          const i = hitNode(geo, x, y, Math.max(8, geo.radius + 4));
          if (i < 0) {
            if (hover) setHover(null);
            if (useArena.getState().highlight) useArena.getState().set({ highlight: null });
            return;
          }
          if (hover?.node !== i) setHover({ node: i, x, y });
          const target = geo.nodes[i].target;
          if (useArena.getState().highlight !== target) useArena.getState().set({ highlight: target });
        }}
        onPointerLeave={() => {
          setHover(null);
          useArena.getState().set({ highlight: null });
        }}
      />
      {node && hover && geo && <BrainTip x={node.x} y={node.y} w={w} label={node.label} act={node.act} nAct={geo.nActivations} />}
    </div>
  );
}

function BrainTip({ x, y, w, label, act, nAct }: { x: number; y: number; w: number; label: string; act: number; nAct: number }) {
  const { liveFrame } = useArenaHandle();
  // Re-render while hovering so the value stays live.
  const [, setN] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setN((n) => n + 1), 100);
    return () => clearInterval(id);
  }, []);
  const value = liveFrame.acts && liveFrame.acts.length >= nAct ? liveFrame.acts[act] : null;
  const left = x > w / 2;
  return (
    <div className="brain-tip" style={{ top: y - 10, left: left ? undefined : x + 12, right: left ? w - x + 12 : undefined }}>
      <span>{label}</span>
      <b className="mono">{value === null ? "—" : value.toFixed(3)}</b>
    </div>
  );
}
