// Chart maths: linear scales, nice ticks, min/max decimation for drawing long
// series, and nearest-point lookup for hover. Pure and allocation-light.

export interface Scale {
  (v: number): number;
  domain: [number, number];
  range: [number, number];
  invert(px: number): number;
}

export function linearScale(domain: [number, number], range: [number, number]): Scale {
  let [d0, d1] = domain;
  if (d0 === d1) {
    // A degenerate domain (one point): centre it.
    d0 -= 0.5;
    d1 += 0.5;
  }
  const [r0, r1] = range;
  const k = (r1 - r0) / (d1 - d0);
  const f = ((v: number) => r0 + (v - d0) * k) as Scale;
  f.domain = [d0, d1];
  f.range = [r0, r1];
  f.invert = (px: number) => d0 + (px - r0) / k;
  return f;
}

/** "Nice" 1-2-5 ticks covering [lo, hi], about `count` of them. */
export function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (hi < lo) [lo, hi] = [hi, lo];
  if (hi === lo) return [lo];
  const raw = (hi - lo) / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const out: number[] = [];
  const start = Math.ceil(lo / step - 1e-9) * step;
  for (let v = start; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/** Integer ticks for a generation axis (never fractional). */
export function generationTicks(lo: number, hi: number, count = 5): number[] {
  const t = niceTicks(lo, hi, count).filter((v) => Number.isInteger(v));
  return t.length ? t : [Math.round(lo)];
}

/** x-extent of the shared generation axis. Always at least [0, 1] so two points read well. */
export function generationDomain(maxGen: number, minGen = 0): [number, number] {
  const hi = Math.max(minGen + 1, maxGen);
  return [minGen, hi];
}

/** y-extent with a little headroom, for unbounded measures (fitness). */
export function paddedExtent(values: Iterable<number>, pad = 0.08): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (lo === Infinity) return [0, 1];
  if (lo === hi) return [lo - 0.5, hi + 0.5];
  const p = (hi - lo) * pad;
  return [lo - p, hi + p];
}

export interface XY {
  x: number;
  y: number;
}

/**
 * Min/max decimation: keeps, for every pixel bucket, the first, min, max and
 * last points, so spikes survive and the line looks identical to the full
 * series. `xs` must be ascending. Returns indices into the series.
 * When there are fewer points than ~2 per pixel, returns every index.
 */
export function decimate(n: number, x: (i: number) => number, y: (i: number) => number, x0: number, x1: number, pixels: number): number[] {
  if (n === 0) return [];
  const buckets = Math.max(1, Math.floor(pixels));
  // Visible range: one point either side so lines run off the edges.
  let start = lowerBound(n, x, x0);
  let end = lowerBound(n, x, x1);
  start = Math.max(0, start - 1);
  end = Math.min(n - 1, end);
  const count = end - start + 1;
  if (count <= buckets * 4) {
    const all: number[] = [];
    for (let i = start; i <= end; i++) all.push(i);
    return all;
  }
  const out: number[] = [];
  const span = x1 - x0 || 1;
  let i = start;
  while (i <= end) {
    const b = Math.floor(((x(i) - x0) / span) * buckets);
    const first = i;
    let minI = i;
    let maxI = i;
    let last = i;
    i++;
    while (i <= end && Math.floor(((x(i) - x0) / span) * buckets) === b) {
      const v = y(i);
      if (v < y(minI)) minI = i;
      if (v > y(maxI)) maxI = i;
      last = i;
      i++;
    }
    const picks = [first, minI, maxI, last].sort((a, c) => a - c);
    for (const p of picks) if (out[out.length - 1] !== p) out.push(p);
  }
  return out;
}

/** First index whose x is >= v (n if none). */
export function lowerBound(n: number, x: (i: number) => number, v: number): number {
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (x(mid) < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Index of the point whose x is closest to v; -1 for an empty series. */
export function nearestIndex(n: number, x: (i: number) => number, v: number): number {
  if (n === 0) return -1;
  const i = lowerBound(n, x, v);
  if (i <= 0) return 0;
  if (i >= n) return n - 1;
  return v - x(i - 1) <= x(i) - v ? i - 1 : i;
}

/**
 * The settings change (`RunDetail::config_changes`, generations completed
 * when new settings took hold) nearest to `g`, if one lies within
 * `tolerance` generations of it; null otherwise.
 */
export function markNear(marks: readonly number[], g: number, tolerance: number): number | null {
  let best: number | null = null;
  for (const m of marks) if (Math.abs(m - g) <= tolerance && (best === null || Math.abs(m - g) < Math.abs(best - g))) best = m;
  return best;
}

/** What a chart says when its mark of a settings change is hovered. */
export const settingsChangedText = (g: number): string => `Settings changed after brain ${g}: scores before and after can be on different courses.`;
