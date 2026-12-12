// Course geometry operations for the terrain editor. All functions are pure:
// they return new CourseSpec / point arrays and never mutate their inputs.
import type { CourseSpec, Polyline, Vec2 } from "../api/types";
import {
  closestOnSegment,
  dist,
  emptyBox,
  boxInclude,
  isXMonotonic,
  segmentOutsideCircle,
  lerp,
  tidyV,
  type Box,
} from "./geometry";
import { moversBounds } from "./movers";

export function courseBounds(c: CourseSpec): Box {
  const b = emptyBox();
  for (const pl of c.terrain) for (const p of pl.points) boxInclude(b, p);
  boxInclude(b, c.start);
  boxInclude(b, c.goal);
  return b;
}

/** courseBounds grown to hold every moving part wherever it can go (`bounds_with_movers`). */
export function courseBoundsWithMovers(c: CourseSpec): Box {
  const b = courseBounds(c);
  const m = moversBounds(c);
  if (Number.isFinite(m.minX)) {
    boxInclude(b, { x: m.minX, y: m.minY });
    boxInclude(b, { x: m.maxX, y: m.maxY });
  }
  return b;
}

export function emptyCourse(id: string, name: string): CourseSpec {
  return {
    id,
    name,
    terrain: [{ points: [{ x: -5, y: 0 }, { x: 25, y: 0 }] }],
    start: { x: 0, y: 0 },
    goal: { x: 20, y: 0 },
    goal_radius: 0.6,
    role: "train",
    movers: [],
  };
}

/** Surface heights of a polyline at x (one per non-vertical segment spanning x, plus vertical ones' tops). */
function heightsAt(points: Vec2[], x: number): number[] {
  const ys: number[] = [];
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1];
    const b = points[i];
    const lo = Math.min(a.x, b.x);
    const hi = Math.max(a.x, b.x);
    if (x < lo || x > hi) continue;
    if (a.x === b.x) ys.push(Math.max(a.y, b.y));
    else ys.push(a.y + ((x - a.x) / (b.x - a.x)) * (b.y - a.y));
  }
  return ys;
}

/** Highest surface on an x-monotonic polyline at x, or null if x is outside it. */
export function groundYOnLine(points: Vec2[], x: number): number | null {
  const ys = heightsAt(points, x);
  return ys.length ? Math.max(...ys) : null;
}

/**
 * Where a flag dropped at `p` lands: the highest terrain surface at p.x that is
 * not far above p (so you can place flags on a lower ledge), else the nearest
 * point on any terrain line, else p itself.
 */
export function snapToGround(c: CourseSpec, p: Vec2, above = 0.3): Vec2 {
  let best: number | null = null;
  let any: number | null = null;
  for (const pl of c.terrain) {
    for (const y of heightsAt(pl.points, p.x)) {
      if (any === null || Math.abs(y - p.y) < Math.abs(any - p.y)) any = y;
      if (y <= p.y + above && (best === null || y > best)) best = y;
    }
  }
  const y = best ?? any;
  if (y !== null) return tidyV({ x: p.x, y });
  let nearest: Vec2 | null = null;
  let nd = Infinity;
  for (const pl of c.terrain) {
    for (let i = 1; i < pl.points.length; i++) {
      const q = closestOnSegment(p, pl.points[i - 1], pl.points[i]).point;
      const d = dist(p, q);
      if (d < nd) {
        nd = d;
        nearest = q;
      }
    }
  }
  return nearest ? tidyV(nearest) : p;
}

export interface PointRef {
  line: number;
  index: number;
}

export function nearestPoint(c: CourseSpec, p: Vec2, maxDist: number): PointRef | null {
  let best: PointRef | null = null;
  let bd = maxDist;
  c.terrain.forEach((pl, line) =>
    pl.points.forEach((q, index) => {
      const d = dist(p, q);
      if (d <= bd) {
        bd = d;
        best = { line, index };
      }
    }),
  );
  return best;
}

export function nearestSegment(
  c: CourseSpec,
  p: Vec2,
  maxDist: number,
): { line: number; index: number; point: Vec2; t: number } | null {
  let best: { line: number; index: number; point: Vec2; t: number } | null = null;
  let bd = maxDist;
  c.terrain.forEach((pl, line) => {
    for (let i = 1; i < pl.points.length; i++) {
      const { point, t } = closestOnSegment(p, pl.points[i - 1], pl.points[i]);
      const d = dist(p, point);
      if (d <= bd) {
        bd = d;
        best = { line, index: i, point, t };
      }
    }
  });
  return best;
}

/**
 * True when `after` has the very same points as `before`, each at the same
 * place in the same line, except for the `selected` ones ("line:index"),
 * which may have been replaced (moved). False as soon as a point was added,
 * removed or reordered, or any other point changed: then "line:index" may
 * name a different point than it did.
 */
export function samePointsExcept(before: Polyline[], after: Polyline[], selected: ReadonlySet<string>): boolean {
  if (before.length !== after.length) return false;
  return before.every((pl, line) => {
    const now = after[line];
    if (now === pl || now.points === pl.points) return true;
    return now.points.length === pl.points.length && pl.points.every((p, index) => p === now.points[index] || selected.has(`${line}:${index}`));
  });
}

const withTerrain = (c: CourseSpec, terrain: Polyline[]): CourseSpec => ({ ...c, terrain });

export function movePoints(c: CourseSpec, refs: PointRef[], delta: Vec2, base: CourseSpec = c): CourseSpec {
  const terrain = c.terrain.map((pl) => ({ points: pl.points.slice() }));
  for (const r of refs) {
    const o = base.terrain[r.line]?.points[r.index];
    if (!o || !terrain[r.line]) continue;
    terrain[r.line].points[r.index] = tidyV({ x: o.x + delta.x, y: o.y + delta.y });
  }
  return withTerrain(c, terrain);
}

/** Insert `p` before point `index` of `line`. */
export function insertPoint(c: CourseSpec, line: number, index: number, p: Vec2): CourseSpec {
  return withTerrain(
    c,
    c.terrain.map((pl, i) =>
      i === line ? { points: [...pl.points.slice(0, index), tidyV(p), ...pl.points.slice(index)] } : pl,
    ),
  );
}

/** Delete points; lines left with fewer than two points are removed. */
export function deletePoints(c: CourseSpec, refs: PointRef[]): CourseSpec {
  const kill = new Set(refs.map((r) => `${r.line}:${r.index}`));
  const terrain = c.terrain
    .map((pl, line) => ({ points: pl.points.filter((_, index) => !kill.has(`${line}:${index}`)) }))
    .filter((pl) => pl.points.length >= 2);
  return withTerrain(c, terrain);
}

/** Erase everything within radius r of `center`, cutting lines where needed. */
export function eraseCircle(c: CourseSpec, center: Vec2, r: number): CourseSpec {
  const out: Polyline[] = [];
  let changed = false;
  for (const pl of c.terrain) {
    let cur: Vec2[] = [];
    const flush = () => {
      if (cur.length >= 2) out.push({ points: cur });
      cur = [];
    };
    for (let i = 1; i < pl.points.length; i++) {
      const a = pl.points[i - 1];
      const b = pl.points[i];
      const pieces = segmentOutsideCircle(a, b, center, r);
      if (pieces.length !== 1 || pieces[0][0] !== 0 || pieces[0][1] !== 1) changed = true;
      for (const [t0, t1] of pieces) {
        const p0 = t0 === 0 ? a : tidyV(lerp(a, b, t0));
        const p1 = t1 === 1 ? b : tidyV(lerp(a, b, t1));
        if (cur.length === 0 || t0 !== 0) {
          flush();
          cur.push(p0);
        }
        cur.push(p1);
        if (t1 !== 1) flush();
      }
      if (pieces.length === 0) flush();
    }
    flush();
  }
  return changed ? withTerrain(c, out) : c;
}

/**
 * Add a freshly drawn stroke. If it starts within `joinDist` of an end of an
 * existing line, that line is extended instead of a new one being created.
 */
export function addStroke(c: CourseSpec, stroke: Vec2[], joinDist: number): { course: CourseSpec; line: number } {
  const pts = stroke.map(tidyV);
  if (pts.length < 2) return { course: c, line: -1 };
  const first = pts[0];
  let best: { line: number; atEnd: boolean; d: number } | null = null;
  c.terrain.forEach((pl, line) => {
    const n = pl.points.length;
    if (n < 2) return;
    const dEnd = dist(first, pl.points[n - 1]);
    const dStart = dist(first, pl.points[0]);
    if (dEnd <= joinDist && (!best || dEnd < best.d)) best = { line, atEnd: true, d: dEnd };
    if (dStart <= joinDist && (!best || dStart < best.d)) best = { line, atEnd: false, d: dStart };
  });
  if (best) {
    const { line, atEnd } = best;
    const terrain = c.terrain.map((pl, i) => {
      if (i !== line) return pl;
      const rest = pts.slice(1);
      return { points: atEnd ? [...pl.points, ...rest] : [...rest.reverse(), ...pl.points] };
    });
    return { course: withTerrain(c, terrain), line };
  }
  return { course: withTerrain(c, [...c.terrain, { points: pts }]), line: c.terrain.length };
}

// ---------------------------------------------------------------------------
// Stamps

export type StampKind = "stairs_up" | "stairs_down" | "ramp_up" | "ramp_down" | "pit" | "gap" | "bumps";

export interface StampParams {
  width: number;
  height: number;
  count: number;
}

export const STAMP_LABELS: Record<StampKind, string> = {
  stairs_up: "Stairs up",
  stairs_down: "Stairs down",
  ramp_up: "Ramp up",
  ramp_down: "Ramp down",
  pit: "Pit",
  gap: "Gap (open)",
  bumps: "Bumps",
};

/** Stamp outline relative to its insertion point, starting at (0, 0). */
export function stampShape(kind: StampKind, p: StampParams): Vec2[] {
  const { width: w, height: h } = p;
  const n = Math.max(1, Math.round(p.count));
  const pts: Vec2[] = [{ x: 0, y: 0 }];
  switch (kind) {
    case "stairs_up":
    case "stairs_down": {
      const s = kind === "stairs_up" ? 1 : -1;
      for (let i = 0; i < n; i++) {
        const x = (w * i) / n;
        const y = (s * h * (i + 1)) / n;
        pts.push({ x, y }, { x: (w * (i + 1)) / n, y });
      }
      break;
    }
    case "ramp_up":
      pts.push({ x: w, y: h });
      break;
    case "ramp_down":
      pts.push({ x: w, y: -h });
      break;
    case "pit":
    case "gap":
      pts.push({ x: 0, y: -h }, { x: w, y: -h }, { x: w, y: 0 });
      break;
    case "bumps": {
      const per = 8;
      for (let i = 1; i <= n * per; i++) {
        const x = (w * i) / (n * per);
        pts.push({ x, y: h * Math.pow(Math.sin((Math.PI * i) / per), 2) });
      }
      break;
    }
  }
  return pts.map((q) => ({ x: q.x, y: q.y }));
}

/** Pick the x-monotonic line under `at` whose surface is nearest to it. */
export function groundLineAt(c: CourseSpec, at: Vec2): number {
  let best = -1;
  let bd = Infinity;
  c.terrain.forEach((pl, i) => {
    if (!isXMonotonic(pl.points)) return;
    const y = groundYOnLine(pl.points, at.x);
    if (y === null) return;
    const d = Math.abs(y - at.y);
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  return best;
}

/**
 * Insert a parametric shape into the ground line at `at.x`. The terrain from
 * at.x to at.x + width is replaced by the shape and everything after it is
 * shifted vertically so the line stays continuous (stairs up raise the rest
 * of the course). With no ground under the cursor the shape becomes a new
 * line with short flat run-ups.
 */
export function insertStamp(c: CourseSpec, kind: StampKind, params: StampParams, at: Vec2): CourseSpec {
  const shape = stampShape(kind, params);
  const w = params.width;
  const lineIdx = groundLineAt(c, at);
  if (lineIdx < 0) {
    const lead = Math.max(0.5, w * 0.5);
    const pts = [
      { x: at.x - lead, y: at.y },
      ...shape.map((q) => ({ x: at.x + q.x, y: at.y + q.y })),
    ];
    const last = pts[pts.length - 1];
    pts.push({ x: last.x + lead, y: last.y });
    if (kind === "gap") {
      const left = pts.slice(0, 3);
      const right = pts.slice(3);
      return withTerrain(c, [...c.terrain, { points: left.map(tidyV) }, { points: right.map(tidyV) }]);
    }
    return withTerrain(c, [...c.terrain, { points: pts.map(tidyV) }]);
  }

  const original = c.terrain[lineIdx].points;
  const reversed = original[original.length - 1].x < original[0].x;
  const pts = reversed ? original.slice().reverse() : original.slice();
  const x0 = at.x;
  const x1 = at.x + w;
  const y0 = groundYOnLine(pts, x0)!;
  const end = shape[shape.length - 1];
  const before = pts.filter((q) => q.x < x0);
  const placed = shape.map((q) => ({ x: x0 + q.x, y: y0 + q.y }));
  const after = pts.filter((q) => q.x > x1);
  const y1 = groundYOnLine(pts, x1);
  const shift = y1 === null ? 0 : y0 + end.y - y1;
  const shifted = after.map((q) => ({ x: q.x, y: q.y + shift }));

  let pieces: Vec2[][];
  if (kind === "gap") {
    pieces = [
      [...before, placed[0], placed[1]],
      [placed[2], placed[3], ...shifted],
    ];
  } else {
    pieces = [[...before, ...placed, ...shifted]];
  }
  const lines = pieces
    .map((ps) => dedupe(ps.map(tidyV)))
    .filter((ps) => ps.length >= 2)
    .map((ps) => ({ points: reversed ? ps.reverse() : ps }));
  const terrain = [...c.terrain.slice(0, lineIdx), ...lines, ...c.terrain.slice(lineIdx + 1)];
  return withTerrain(c, terrain);
}

function dedupe(ps: Vec2[]): Vec2[] {
  const out: Vec2[] = [];
  for (const p of ps) {
    const q = out[out.length - 1];
    if (!q || q.x !== p.x || q.y !== p.y) out.push(p);
  }
  return out;
}
