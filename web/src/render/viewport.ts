// World (metres, +y up) <-> screen (CSS pixels, +y down) mapping. Pure
// functions over a plain value so views can live in stores and be tested.
import type { Vec2 } from "../api/types";
import type { Box } from "../model/geometry";

export interface Viewport {
  /** World point at the centre of the canvas. */
  cx: number;
  cy: number;
  /** Pixels per metre. */
  scale: number;
  /** Canvas size in CSS pixels. */
  width: number;
  height: number;
  /** Device pixel ratio the backing store is rendered at. */
  dpr: number;
}

export const MIN_SCALE = 4;
export const MAX_SCALE = 4000;

export const makeViewport = (p: Partial<Viewport> = {}): Viewport => ({
  cx: 0,
  cy: 0,
  scale: 200,
  width: 800,
  height: 600,
  dpr: 1,
  ...p,
});

export function worldToScreen(v: Viewport, p: Vec2): Vec2 {
  return { x: v.width / 2 + (p.x - v.cx) * v.scale, y: v.height / 2 - (p.y - v.cy) * v.scale };
}

export function screenToWorld(v: Viewport, p: Vec2): Vec2 {
  return { x: v.cx + (p.x - v.width / 2) / v.scale, y: v.cy - (p.y - v.height / 2) / v.scale };
}

/** Pan by a screen-space delta (dragging the world with the cursor). */
export function panBy(v: Viewport, dx: number, dy: number): Viewport {
  return { ...v, cx: v.cx - dx / v.scale, cy: v.cy + dy / v.scale };
}

/** Zoom by `factor` keeping the world point under `screen` fixed. */
export function zoomAt(v: Viewport, screen: Vec2, factor: number): Viewport {
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, v.scale * factor));
  const before = screenToWorld(v, screen);
  const next = { ...v, scale };
  const after = screenToWorld(next, screen);
  return { ...next, cx: next.cx + before.x - after.x, cy: next.cy + before.y - after.y };
}

/** Fit a world box into the view with `padding` CSS pixels on every side. */
export function fitBox(v: Viewport, box: Box, padding = 48, maxScale = 600): Viewport {
  const w = Math.max(box.maxX - box.minX, 1e-3);
  const h = Math.max(box.maxY - box.minY, 1e-3);
  const sx = (v.width - 2 * padding) / w;
  const sy = (v.height - 2 * padding) / h;
  const scale = Math.min(maxScale, MAX_SCALE, Math.max(MIN_SCALE, Math.min(sx, sy)));
  return { ...v, scale, cx: (box.minX + box.maxX) / 2, cy: (box.minY + box.maxY) / 2 };
}

/** Visible world rectangle. */
export function visibleBox(v: Viewport): Box {
  const a = screenToWorld(v, { x: 0, y: v.height });
  const b = screenToWorld(v, { x: v.width, y: 0 });
  return { minX: a.x, minY: a.y, maxX: b.x, maxY: b.y };
}

/**
 * Adaptive grid spacing: the smallest 1-2-5 × 10^k step (metres) whose screen
 * spacing is at least `minPx`. Returns the minor step and the major step
 * (every 5th or so line), used for labels.
 */
export function gridSteps(scale: number, minPx = 14): { minor: number; major: number } {
  const raw = minPx / scale;
  const exp = Math.floor(Math.log10(raw));
  const base = Math.pow(10, exp);
  let minor = base;
  for (const m of [1, 2, 5, 10]) {
    if (m * base >= raw - 1e-12) {
      minor = m * base;
      break;
    }
  }
  const lead = Math.round(minor / Math.pow(10, Math.floor(Math.log10(minor) + 1e-9)));
  const major = minor * (lead === 2 ? 5 : lead === 5 ? 2 : 5);
  return { minor, major };
}

/** A canvas transform that maps world coordinates to device pixels. */
export function worldTransform(v: Viewport): [number, number, number, number, number, number] {
  const s = v.scale * v.dpr;
  return [s, 0, 0, -s, (v.width / 2 - v.cx * v.scale) * v.dpr, (v.height / 2 + v.cy * v.scale) * v.dpr];
}

export const pxToWorld = (v: Viewport, px: number): number => px / v.scale;

/** Format a metre value for grid labels with sensible precision. */
export function formatMetres(m: number, step: number): string {
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const s = (Math.abs(m) < step / 1000 ? 0 : m).toFixed(Math.min(decimals, 4));
  return `${s}`;
}
