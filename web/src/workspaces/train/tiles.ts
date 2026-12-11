// What a course tile in the course picker says about the brain on screen, at
// the generation on screen: its "Try them all" result when that was run for
// this brain and this generation (or, while following the newest, run while
// following), else the evaluation Lab's course tables show for that
// generation (practised or held out), else nothing.
import type { EpisodeResult, RunDetail } from "../../api/types";
import { evalAt } from "./runModel";
import { courseTally } from "./tries";

export interface BatchRow {
  courseId: string;
  name: string;
  result: EpisodeResult | null;
  error: string | null;
}

/** "Try them all": one try of one brain, at one generation, on every saved course. */
export interface Batch {
  running: boolean;
  rows: BatchRow[];
  generation: number | null;
  sessionId: string;
  /** Run while the arena followed the newest generation rather than holding one. */
  following: boolean;
}

export type TileResult =
  | { kind: "pending" }
  | { kind: "failed"; error: string }
  | { kind: "result"; result: EpisodeResult; source: "try" | "evaluation"; finished: number; tries: number; generation: number | null };

const SHORT_END: Record<EpisodeResult["end"], string> = { reached: "Goal", fell: "Fell", stalled: "Stuck", time_up: "Time", out_of_bounds: "Off" };

/** A result that always fits a tile: "Goal · 8.1 s", "Stuck · 66%", "Fell · 7%". */
export function shortOutcome(r: Pick<EpisodeResult, "end" | "reached" | "secs" | "progress">): string {
  if (r.reached) return `Goal · ${r.secs.toFixed(r.secs >= 100 ? 0 : 1)} s`;
  return `${SHORT_END[r.end] ?? "Ended"} · ${Math.round(r.progress * 100)}%`;
}

/** A tile's short line: "4/5 Goal · 8.1 s" when an evaluation made several tries. */
export function shortTileLine(t: TileResult): string {
  if (t.kind === "pending") return "…";
  if (t.kind === "failed") return "failed";
  return `${t.tries > 1 ? `${t.finished}/${t.tries} ` : ""}${shortOutcome(t.result)}`;
}

/**
 * The generation on screen as "Try them all" uses it: the generation held in
 * the arena, else the brain's newest saved one.
 */
export function generationOnScreen(run: Pick<RunDetail, "summary">, held: number | null): number | null {
  return held ?? run.summary.last_checkpoint;
}

/**
 * The batch when it belongs to this brain as shown. Holding a generation: the
 * batch run for that generation. Following the newest: the batch run while
 * following (it stays while training saves newer generations, and its
 * tooltip names its generation), or one run for the newest saved generation.
 */
export function batchFor(batch: Batch | null, run: Pick<RunDetail, "summary"> | null, held: number | null): Batch | null {
  if (!batch || !run || batch.sessionId !== run.summary.id) return null;
  if (held !== null) return batch.generation === held ? batch : null;
  return batch.following || batch.generation === run.summary.last_checkpoint ? batch : null;
}

/**
 * A tile's result for `courseId`. `held` is the generation held in the arena
 * (null: following the newest), the same choice Lab's course tables make.
 */
export function tileResult(courseId: string, run: Pick<RunDetail, "summary" | "evals"> | null, held: number | null, batch: Batch | null): TileResult | null {
  if (!run) return null;
  const b = batchFor(batch, run, held);
  const row = b?.rows.find((r) => r.courseId === courseId);
  if (b && row) {
    if (row.result) return { kind: "result", result: row.result, source: "try", finished: row.result.reached ? 1 : 0, tries: 1, generation: b.generation };
    if (row.error) return { kind: "failed", error: row.error };
    if (b.running) return { kind: "pending" };
  }
  const ev = evalAt(run.evals, held);
  if (!ev) return null;
  const score = [...ev.practice_courses, ...ev.test_courses].find((s) => s.course_id === courseId);
  if (!score) return null;
  const t = courseTally(score);
  return { kind: "result", result: score.result, source: "evaluation", finished: t.finished, tries: t.tries, generation: ev.generation };
}
