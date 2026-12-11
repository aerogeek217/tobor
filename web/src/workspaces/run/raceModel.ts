// What a course tile on Race says about the chosen brain: its "Try them all"
// result when there is one for this brain, else the brain's latest
// evaluation of that saved course (practised or held out), else nothing.
import type { EpisodeResult, RunDetail } from "../../api/types";
import { courseTally } from "../train/tries";
import type { RunTabState } from "./runStore";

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

export function tileResult(courseId: string, brainId: string | null, batch: RunTabState["batch"], detail: RunDetail | null): TileResult | null {
  if (brainId && batch && batch.sessionId === brainId) {
    const row = batch.rows.find((r) => r.courseId === courseId);
    if (row) {
      if (row.result) return { kind: "result", result: row.result, source: "try", finished: row.result.reached ? 1 : 0, tries: 1, generation: batch.generation };
      if (row.error) return { kind: "failed", error: row.error };
      if (batch.running) return { kind: "pending" };
    }
  }
  if (!brainId || !detail || detail.summary.id !== brainId) return null;
  const ev = detail.evals.at(-1);
  if (!ev) return null;
  const score = [...ev.practice_courses, ...ev.test_courses].find((s) => s.course_id === courseId);
  if (!score) return null;
  const t = courseTally(score);
  return { kind: "result", result: score.result, source: "evaluation", finished: t.finished, tries: t.tries, generation: ev.generation };
}
