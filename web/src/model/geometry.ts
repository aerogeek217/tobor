// Small, allocation-light 2D geometry helpers used by the editors and renderer.
import type { Vec2 } from "../api/types";

export const v = (x: number, y: number): Vec2 => ({ x, y });
export const add = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x + b.x, y: a.y + b.y });
export const sub = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x - b.x, y: a.y - b.y });
export const scale = (a: Vec2, s: number): Vec2 => ({ x: a.x * s, y: a.y * s });
export const dot = (a: Vec2, b: Vec2): number => a.x * b.x + a.y * b.y;
export const cross = (a: Vec2, b: Vec2): number => a.x * b.y - a.y * b.x;
export const len = (a: Vec2): number => Math.hypot(a.x, a.y);
export const dist = (a: Vec2, b: Vec2): number => Math.hypot(a.x - b.x, a.y - b.y);
export const lerp = (a: Vec2, b: Vec2, t: number): Vec2 => ({
  x: a.x + (b.x - a.x) * t,
  y: a.y + (b.y - a.y) * t,
});
export const rotate = (p: Vec2, angle: number): Vec2 => {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return { x: p.x * c - p.y * s, y: p.x * s + p.y * c };
};
export const mirrorX = (p: Vec2, axis = 0): Vec2 => ({ x: 2 * axis - p.x, y: p.y });
export const fromAngle = (angle: number, length = 1): Vec2 => ({
  x: Math.cos(angle) * length,
  y: Math.sin(angle) * length,
});

/** Round to a tidy precision so saved JSON does not carry float noise. */
export const tidy = (n: number, step = 1e-4): number => {
  const r = Math.round(n / step) * step;
  // Round again in decimal space to drop artefacts like 0.30000000000000004.
  return Number(r.toFixed(6)) + 0; // `+ 0` turns -0 into 0
};
export const tidyV = (p: Vec2): Vec2 => ({ x: tidy(p.x), y: tidy(p.y) });

export const snapTo = (n: number, step: number): number => tidy(Math.round(n / step) * step);
export const snapV = (p: Vec2, step: number): Vec2 => ({ x: snapTo(p.x, step), y: snapTo(p.y, step) });

/** Wrap an angle to (−π, π]. */
export const wrapAngle = (a: number): number => {
  let r = a % (2 * Math.PI);
  if (r <= -Math.PI) r += 2 * Math.PI;
  if (r > Math.PI) r -= 2 * Math.PI;
  return r;
};

/** Closest point on segment ab to p, and its parameter t ∈ [0, 1]. */
export function closestOnSegment(p: Vec2, a: Vec2, b: Vec2): { point: Vec2; t: number } {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const l2 = abx * abx + aby * aby;
  let t = l2 > 0 ? ((p.x - a.x) * abx + (p.y - a.y) * aby) / l2 : 0;
  t = Math.max(0, Math.min(1, t));
  return { point: { x: a.x + abx * t, y: a.y + aby * t }, t };
}

export function pointSegmentDistance(p: Vec2, a: Vec2, b: Vec2): number {
  return dist(p, closestOnSegment(p, a, b).point);
}

/**
 * Signed distance from p to the surface of a capsule (segment ab thickened by
 * radius): negative inside, 0 on the surface, positive outside.
 */
export function pointCapsuleDistance(p: Vec2, a: Vec2, b: Vec2, radius: number): number {
  return pointSegmentDistance(p, a, b) - radius;
}

export function pointCircleDistance(p: Vec2, c: Vec2, radius: number): number {
  return dist(p, c) - radius;
}

/** Ramer–Douglas–Peucker polyline simplification (iterative, keeps endpoints). */
export function rdp(points: Vec2[], epsilon: number): Vec2[] {
  const n = points.length;
  if (n < 3) return points.slice();
  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;
  const stack: Array<[number, number]> = [[0, n - 1]];
  while (stack.length) {
    const [lo, hi] = stack.pop()!;
    let maxD = -1;
    let idx = -1;
    for (let i = lo + 1; i < hi; i++) {
      const d = pointSegmentDistance(points[i], points[lo], points[hi]);
      if (d > maxD) {
        maxD = d;
        idx = i;
      }
    }
    if (idx >= 0 && maxD > epsilon) {
      keep[idx] = 1;
      stack.push([lo, idx], [idx, hi]);
    }
  }
  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push(points[i]);
  return out;
}

export interface Box {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export const emptyBox = (): Box => ({ minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity });
export const boxIsEmpty = (b: Box): boolean => b.minX > b.maxX || b.minY > b.maxY;
export function boxInclude(b: Box, p: Vec2, pad = 0): Box {
  b.minX = Math.min(b.minX, p.x - pad);
  b.minY = Math.min(b.minY, p.y - pad);
  b.maxX = Math.max(b.maxX, p.x + pad);
  b.maxY = Math.max(b.maxY, p.y + pad);
  return b;
}
export function boxFromPoints(a: Vec2, b: Vec2): Box {
  return { minX: Math.min(a.x, b.x), minY: Math.min(a.y, b.y), maxX: Math.max(a.x, b.x), maxY: Math.max(a.y, b.y) };
}
export const boxContains = (b: Box, p: Vec2): boolean =>
  p.x >= b.minX && p.x <= b.maxX && p.y >= b.minY && p.y <= b.maxY;

/**
 * The pieces of segment ab that lie outside the circle (c, r), as parameter
 * intervals [t0, t1] in [0, 1]. Used by the course eraser.
 */
export function segmentOutsideCircle(a: Vec2, b: Vec2, c: Vec2, r: number): Array<[number, number]> {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const fx = a.x - c.x;
  const fy = a.y - c.y;
  const A = dx * dx + dy * dy;
  if (A === 0) return fx * fx + fy * fy <= r * r ? [] : [[0, 1]];
  const B = 2 * (fx * dx + fy * dy);
  const C = fx * fx + fy * fy - r * r;
  const disc = B * B - 4 * A * C;
  if (disc <= 0) return [[0, 1]];
  const sq = Math.sqrt(disc);
  const t1 = (-B - sq) / (2 * A);
  const t2 = (-B + sq) / (2 * A);
  if (t2 <= 0 || t1 >= 1) return [[0, 1]];
  const out: Array<[number, number]> = [];
  if (t1 > 0) out.push([0, t1]);
  if (t2 < 1) out.push([t2, 1]);
  return out;
}

/** True if the polyline never goes backwards in x (vertical segments allowed). */
export function isXMonotonic(points: Vec2[]): boolean {
  if (points.length < 2) return false;
  let dir = 0;
  for (let i = 1; i < points.length; i++) {
    const d = points[i].x - points[i - 1].x;
    if (d === 0) continue;
    const s = Math.sign(d);
    if (dir === 0) dir = s;
    else if (s !== dir) return false;
  }
  return dir !== 0;
}
