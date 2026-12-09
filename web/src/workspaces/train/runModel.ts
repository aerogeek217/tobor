// Pure reducers over run data: the runs list, a run's full detail (history,
// evaluations, checkpoints) and how live Gen / Eval / RunUpdate messages and a
// re-fetched RunDetail are merged into it. The store (trainStore.ts) is a thin
// wrapper around these.
import type { EpisodeResult, EvalStats, GenStats, RunDetail, RunSummary, SetScore } from "../../api/types";
import { setTries } from "./tries";

/** Insert or replace by id; newest-created first. */
export function upsertSummary(list: RunSummary[], run: RunSummary): RunSummary[] {
  const i = list.findIndex((r) => r.id === run.id);
  const next = i >= 0 ? list.map((r, k) => (k === i ? run : r)) : [...list, run];
  return i >= 0 ? next : sortRuns(next);
}

export function sortRuns(list: RunSummary[]): RunSummary[] {
  return list.slice().sort((a, b) => b.created_at - a.created_at);
}

/** Merge two lists keyed by `generation`, sorted ascending; entries in `incoming` win. */
export function mergeByGeneration<T extends { generation: number }>(existing: T[], incoming: T[]): T[] {
  if (incoming.length === 0) return existing;
  if (existing.length === 0) return dedupeSorted(incoming.slice().sort((a, b) => a.generation - b.generation));
  // Fast path: strictly newer, already sorted.
  const last = existing[existing.length - 1].generation;
  let sortedNewer = true;
  for (let i = 0; i < incoming.length; i++) {
    if (incoming[i].generation <= (i === 0 ? last : incoming[i - 1].generation)) {
      sortedNewer = false;
      break;
    }
  }
  if (sortedNewer) return existing.concat(incoming);
  const map = new Map<number, T>();
  for (const e of existing) map.set(e.generation, e);
  for (const e of incoming) map.set(e.generation, e);
  return [...map.values()].sort((a, b) => a.generation - b.generation);
}

function dedupeSorted<T extends { generation: number }>(xs: T[]): T[] {
  const out: T[] = [];
  for (const x of xs) {
    if (out.length && out[out.length - 1].generation === x.generation) out[out.length - 1] = x;
    else out.push(x);
  }
  return out;
}

export function mergeCheckpoints(existing: number[], incoming: number[]): number[] {
  if (incoming.every((g) => existing.includes(g))) return existing;
  return [...new Set([...existing, ...incoming])].sort((a, b) => a - b);
}

/** A run's data as the UI holds it. */
export interface RunData {
  detail: RunDetail;
  /** Bumped on every change, so canvases can redraw without deep compares. */
  version: number;
}

export function fromDetail(detail: RunDetail): RunData {
  return {
    detail: {
      ...detail,
      gens: mergeByGeneration([], detail.gens),
      evals: mergeByGeneration([], detail.evals),
      checkpoints: mergeCheckpoints([], detail.checkpoints),
    },
    version: 1,
  };
}

/**
 * Adopt a freshly fetched RunDetail (on open, and after every reconnect). The
 * server is authoritative: after a crash it rolls a run back to its last
 * checkpoint and drops later history, so nothing local may outlive a fetch.
 * Live messages that arrived while the fetch was in flight are re-applied by
 * the caller on top of the result.
 */
export function mergeDetail(prev: RunData | null, fetched: RunDetail): RunData {
  const fresh = fromDetail(fetched);
  return { ...fresh, version: (prev?.version ?? 0) + 1 };
}

export function applyGen(data: RunData, stats: GenStats): RunData {
  if (stats.run_id !== data.detail.summary.id) return data;
  const d = data.detail;
  const summary =
    stats.generation > d.summary.generation || stats.elapsed_secs > d.summary.elapsed_secs
      ? {
          ...d.summary,
          generation: Math.max(d.summary.generation, stats.generation),
          elapsed_secs: Math.max(d.summary.elapsed_secs, stats.elapsed_secs),
          difficulty: stats.difficulty,
        }
      : d.summary;
  return { detail: { ...d, summary, gens: mergeByGeneration(d.gens, [stats]) }, version: data.version + 1 };
}

export function applyEval(data: RunData, stats: EvalStats): RunData {
  if (stats.run_id !== data.detail.summary.id) return data;
  const d = data.detail;
  return { detail: { ...d, evals: mergeByGeneration(d.evals, [stats]) }, version: data.version + 1 };
}

export function applyRunUpdate(data: RunData, run: RunSummary): RunData {
  if (run.id !== data.detail.summary.id) return data;
  const d = data.detail;
  const checkpoints = run.last_checkpoint === null ? d.checkpoints : mergeCheckpoints(d.checkpoints, [run.last_checkpoint]);
  return { detail: { ...d, summary: run, checkpoints }, version: data.version + 1 };
}

/** Nearest checkpoint to `g` (ties go to the earlier one); null if none. */
export function nearestCheckpoint(checkpoints: number[], g: number): number | null {
  if (checkpoints.length === 0) return null;
  let best = checkpoints[0];
  for (const c of checkpoints) if (Math.abs(c - g) < Math.abs(best - g)) best = c;
  return best;
}

export const latestEval = (d: RunDetail): EvalStats | null => (d.evals.length ? d.evals[d.evals.length - 1] : null);
export const latestGen = (d: RunDetail): GenStats | null => (d.gens.length ? d.gens[d.gens.length - 1] : null);

export function formatDuration(secs: number): string {
  if (!Number.isFinite(secs) || secs < 0) return "—";
  const s = Math.floor(secs);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(ss).padStart(2, "0")}` : `${m}:${String(ss).padStart(2, "0")}`;
}

export function formatRate(stepsPerSec: number): string {
  if (!Number.isFinite(stepsPerSec) || stepsPerSec <= 0) return "—";
  if (stepsPerSec >= 1e6) return `${(stepsPerSec / 1e6).toFixed(2)}M`;
  if (stepsPerSec >= 1e3) return `${Math.round(stepsPerSec / 1e3)}k`;
  return `${Math.round(stepsPerSec)}`;
}

export const pct = (v: number | null | undefined, digits = 0): string =>
  v === null || v === undefined || !Number.isFinite(v) ? "—" : `${(v * 100).toFixed(digits)}%`;

// ---------------------------------------------------------------- generalisation & gait readouts

/**
 * The headline "unseen" score of an evaluation: validation courses at or
 * below the difficulty the run had reached (`validation_trained`), falling
 * back to all validation courses for histories written before it existed.
 */
export function headlineValidation(ev: EvalStats): { score: SetScore; trainedRange: boolean } {
  const t = ev.validation_trained;
  if (t && t.n > 0) return { score: t, trainedRange: true };
  return { score: ev.validation, trainedRange: false };
}

export interface DifficultyBin {
  /** Inclusive-exclusive difficulty range of the bin. */
  lo: number;
  hi: number;
  /** Courses finished (with one try per course; with several see `completion`). */
  done: number;
  total: number;
  /** Share of the tries that finished (with one try: of the courses). */
  completion: number;
  /** Tries per course (1 for old histories). */
  tries: number;
}

/** A bin's figure: "3/8" courses with one try, the share of tries ("63%") with several. */
export function binLabel(b: DifficultyBin): string {
  return b.tries > 1 ? pct(b.completion) : `${b.done}/${b.total}`;
}

/**
 * The four difficulty bins of an evaluation (easiest first), or null when the
 * history predates them (or they are empty).
 */
export function difficultyBins(ev: EvalStats, maxDifficulty: number): DifficultyBin[] | null {
  const bins = ev.validation_bins ?? [];
  if (!bins.length || bins.every((b) => b.n === 0)) return null;
  const w = (maxDifficulty || 1) / bins.length;
  return bins.map((b, i) => ({ lo: i * w, hi: (i + 1) * w, done: Math.round(b.completion * b.n), total: b.n, completion: b.completion, tries: setTries(b) }));
}

/** The latest evaluation at or before `generation` (or the latest of all when null). */
export function evalAt(evals: EvalStats[], generation: number | null): EvalStats | null {
  if (!evals.length) return null;
  if (generation === null) return evals[evals.length - 1];
  let best: EvalStats | null = null;
  for (const e of evals) if (e.generation <= generation) best = e;
  return best ?? evals[0];
}

/**
 * Simulated seconds per wall-clock second over the last `window` generations
 * ("× real time"), or null when unknown (histories without `sim_secs`, or too
 * few generations).
 */
export function realTimeFactor(gens: GenStats[], window = 5): number | null {
  if (gens.length < 2) return null;
  const k = Math.min(window, gens.length - 1);
  const recent = gens.slice(gens.length - k);
  if (recent.some((g) => !(g.sim_secs > 0))) return null;
  const wall = gens[gens.length - 1].elapsed_secs - gens[gens.length - 1 - k].elapsed_secs;
  if (!(wall > 0)) return null;
  return recent.reduce((a, g) => a + g.sim_secs, 0) / wall;
}

export function formatFactor(f: number): string {
  if (f >= 1000) return `${(f / 1000).toFixed(1)}k×`;
  if (f >= 100) return `${Math.round(f)}×`;
  return `${f.toFixed(f >= 10 ? 0 : 1)}×`;
}

/** Gait quality as "higher is better" fractions (1 − each measure); null for data without them. */
export function gaitQuality(r: EpisodeResult): { upright: number; grip: number; smooth: number } | null {
  if (r.posture === undefined || r.slip === undefined || r.action_change === undefined) return null;
  const q = (v: number) => Math.max(0, Math.min(1, 1 - v));
  return { upright: q(r.posture), grip: q(r.slip), smooth: q(r.action_change) };
}
