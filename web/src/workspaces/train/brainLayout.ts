// Geometry and labelling for the brain view: one column per layer, inputs
// grouped by what they sense (from IoLayout), outputs labelled by motor, and
// the strongest connections per node picked from the BrainSnapshot params.
import type { BrainSnapshot, IoLabel } from "../../api/types";

export interface BrainNode {
  layer: number;
  index: number;
  x: number;
  y: number;
  /** Index into the activation (`extra`) block. */
  act: number;
  /** Full label for tooltips. */
  label: string;
  /** Short label drawn beside input/output nodes. */
  short: string;
  /** Robot element to highlight: "joint:ID" or "sensor:ID". */
  target: string | null;
}

export interface BrainGroup {
  label: string;
  y0: number;
  y1: number;
  target: string | null;
}

export interface BrainEdge {
  from: number; // node index (global)
  to: number;
  w: number;
  /** |w| relative to the largest |w| in its layer, 0..1. */
  strength: number;
}

export interface BrainGeometry {
  sizes: number[];
  nodes: BrainNode[];
  /** Global node index of the first node of each layer. */
  layerStart: number[];
  groups: BrainGroup[];
  edges: BrainEdge[];
  radius: number;
  /** Total activations expected (sum of sizes). */
  nActivations: number;
}

export interface BrainBox {
  width: number;
  height: number;
  /** Space reserved for labels on the left (inputs) and right (outputs). */
  left: number;
  right: number;
  top?: number;
  bottom?: number;
}

const GROUP_NAMES: Record<string, string> = {
  core: "core",
  goal: "goal",
  clock: "clock",
  joint: "joint",
  rangefinder: "ray",
  contact: "touch",
  motor: "motor",
};

export function targetKeyOf(l: IoLabel): string | null {
  if (l.target === null) return null;
  return l.group === "joint" || l.group === "motor" ? `joint:${l.target}` : `sensor:${l.target}`;
}

export function groupLabel(l: IoLabel): string {
  const g = GROUP_NAMES[l.group] ?? l.group;
  return l.target === null ? g : `${g} ${l.target}`;
}

export function inputLabel(l: IoLabel): string {
  return `${groupLabel(l)} · ${l.name}`;
}

export function outputShort(l: IoLabel): string {
  const what = l.name === "target_angle" ? "angle" : l.name === "target_speed" ? "speed" : l.name;
  return l.target === null ? what : `j${l.target} ${what}`;
}

/** Offset of layer l's weight matrix ([out][in] row-major) and bias in `params`. */
export function layerOffsets(sizes: number[]): Array<{ w: number; b: number }> {
  const out: Array<{ w: number; b: number }> = [];
  let o = 0;
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nIn = sizes[l];
    const nOut = sizes[l + 1];
    out.push({ w: o, b: o + nIn * nOut });
    o += nIn * nOut + nOut;
  }
  return out;
}

export function weight(params: ArrayLike<number>, sizes: number[], offsets: Array<{ w: number }>, l: number, out: number, inp: number): number {
  return params[offsets[l].w + out * sizes[l] + inp];
}

export function snapshotSizes(b: BrainSnapshot): number[] {
  return [b.layout.inputs.length, ...b.spec.hidden, b.layout.outputs.length];
}

/**
 * Lay out the network in `box`. `perNode` = strongest incoming connections
 * kept per node (the rest only appear when a node is hovered).
 */
export function brainGeometry(b: BrainSnapshot, box: BrainBox, perNode = 3): BrainGeometry {
  const sizes = snapshotSizes(b);
  const top = box.top ?? 10;
  const bottom = box.bottom ?? 10;
  const h = Math.max(10, box.height - top - bottom);
  const x0 = box.left;
  const x1 = box.width - box.right;
  const cols = sizes.length;
  const colX = (l: number) => (cols === 1 ? (x0 + x1) / 2 : x0 + ((x1 - x0) * l) / (cols - 1));

  // Input rows: a small gap between groups.
  const inputs = b.layout.inputs;
  const gapUnits = 0.8;
  let units = 0;
  const unitPos: number[] = [];
  inputs.forEach((l, i) => {
    if (i > 0 && groupLabel(l) !== groupLabel(inputs[i - 1])) units += gapUnits;
    unitPos.push(units);
    units += 1;
  });
  const maxRows = Math.max(units, ...sizes.slice(1));
  const pitch = h / Math.max(1, maxRows);
  const radius = Math.max(1.5, Math.min(6, pitch * 0.36));

  const nodes: BrainNode[] = [];
  const layerStart: number[] = [];
  let act = 0;
  for (let l = 0; l < cols; l++) {
    layerStart.push(nodes.length);
    const n = sizes[l];
    const span = l === 0 ? units : n;
    const offY = top + (h - span * pitch) / 2 + pitch / 2;
    for (let i = 0; i < n; i++) {
      const y = l === 0 ? offY + unitPos[i] * pitch : offY + i * pitch;
      let label = `hidden ${l}.${i}`;
      let short = "";
      let target: string | null = null;
      if (l === 0) {
        const lab = inputs[i];
        label = inputLabel(lab);
        short = lab.name;
        target = targetKeyOf(lab);
      } else if (l === cols - 1) {
        const lab = b.layout.outputs[i];
        if (lab) {
          label = `motor · ${outputShort(lab)}`;
          short = outputShort(lab);
          target = targetKeyOf(lab);
        } else label = `output ${i}`;
      }
      nodes.push({ layer: l, index: i, x: colX(l), y, act: act + i, label, short, target });
    }
    act += n;
  }

  // Input groups (for headers / brackets).
  const groups: BrainGroup[] = [];
  inputs.forEach((lab, i) => {
    const g = groupLabel(lab);
    const node = nodes[i];
    const last = groups[groups.length - 1];
    if (last && last.label === g) last.y1 = node.y;
    else groups.push({ label: g, y0: node.y, y1: node.y, target: targetKeyOf(lab) });
  });

  return { sizes, nodes, layerStart, groups, edges: strongestEdges(b.params, sizes, layerStart, perNode), radius, nActivations: act };
}

/** For every non-input node, its `perNode` strongest incoming connections. */
export function strongestEdges(params: ArrayLike<number>, sizes: number[], layerStart: number[], perNode: number): BrainEdge[] {
  const offsets = layerOffsets(sizes);
  const edges: BrainEdge[] = [];
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nIn = sizes[l];
    const nOut = sizes[l + 1];
    let maxAbs = 1e-9;
    for (let k = 0; k < nIn * nOut; k++) maxAbs = Math.max(maxAbs, Math.abs(params[offsets[l].w + k] ?? 0));
    for (let o = 0; o < nOut; o++) {
      const row: Array<{ i: number; w: number }> = [];
      for (let i = 0; i < nIn; i++) row.push({ i, w: params[offsets[l].w + o * nIn + i] ?? 0 });
      row.sort((a, c) => Math.abs(c.w) - Math.abs(a.w));
      for (const e of row.slice(0, perNode)) {
        edges.push({ from: layerStart[l] + e.i, to: layerStart[l + 1] + o, w: e.w, strength: Math.abs(e.w) / maxAbs });
      }
    }
  }
  return edges;
}

/** Every connection touching one node (for hover), strongest first. */
export function edgesOfNode(params: ArrayLike<number>, geo: BrainGeometry, node: number): BrainEdge[] {
  const n = geo.nodes[node];
  const sizes = geo.sizes;
  const offsets = layerOffsets(sizes);
  const out: BrainEdge[] = [];
  const norm = (l: number) => {
    let m = 1e-9;
    for (let k = 0; k < sizes[l] * sizes[l + 1]; k++) m = Math.max(m, Math.abs(params[offsets[l].w + k] ?? 0));
    return m;
  };
  if (n.layer > 0) {
    const l = n.layer - 1;
    const m = norm(l);
    for (let i = 0; i < sizes[l]; i++) {
      const w = weight(params, sizes, offsets, l, n.index, i);
      out.push({ from: geo.layerStart[l] + i, to: node, w, strength: Math.abs(w) / m });
    }
  }
  if (n.layer + 1 < sizes.length) {
    const l = n.layer;
    const m = norm(l);
    for (let o = 0; o < sizes[l + 1]; o++) {
      const w = weight(params, sizes, offsets, l, o, n.index);
      out.push({ from: node, to: geo.layerStart[l + 1] + o, w, strength: Math.abs(w) / m });
    }
  }
  return out.sort((a, b) => b.strength - a.strength);
}

/** Nearest node within `maxDist` pixels of (x, y), or -1. */
export function hitNode(geo: BrainGeometry, x: number, y: number, maxDist = 8): number {
  let best = -1;
  let bd = maxDist * maxDist;
  geo.nodes.forEach((n, i) => {
    const d = (n.x - x) ** 2 + (n.y - y) ** 2;
    if (d <= bd) {
      bd = d;
      best = i;
    }
  });
  return best;
}

/** Sensor id -> input value, from an activation block (inputs come first). */
export function sensorReadingsFromActivations(inputs: IoLabel[], acts: ArrayLike<number>): Map<number, number> {
  const m = new Map<number, number>();
  inputs.forEach((l, i) => {
    if ((l.group === "rangefinder" || l.group === "contact") && l.target !== null && i < acts.length) m.set(l.target, acts[i]);
  });
  return m;
}

/** Diverging colour for an activation in [−1, 1]: cyan (negative) – slate (0) – orange (positive). */
export function activationColor(v: number): string {
  const t = Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0));
  const mid = [43, 54, 62];
  const pos = [255, 138, 61];
  const neg = [98, 198, 227];
  const end = t >= 0 ? pos : neg;
  const a = Math.abs(t);
  const c = mid.map((m, k) => Math.round(m + (end[k] - m) * a));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
