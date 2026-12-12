// A robot's training status, derived from the training-sessions list by
// `robot_id`: shown wherever robots are listed (library, Run, Train's form).
import type { RunSummary } from "../../api/types";
import { isBrainRun } from "./searchModel";

export type RobotTraining =
  | { kind: "untrained" }
  /** A session for this body is training (or paused) right now. */
  | { kind: "training"; run: RunSummary }
  /** Its default brain is from a finished session for this exact body. */
  | { kind: "trained"; run: RunSummary }
  /** It has sessions, but all for an earlier version of its body. */
  | { kind: "stale"; run: RunSummary };

/** Old summaries lack `robot_current`: treat them as current. */
const isCurrent = (r: RunSummary) => r.robot_current !== false;
const isActive = (r: RunSummary) => r.status === "running" || r.status === "paused";

/**
 * The sessions (brains) for one robot, newest first. Body 0's run of its body
 * search is its brain; the runs of changed bodies are not: their search lists
 * them.
 */
export function sessionsFor(robotId: string, runs: RunSummary[]): RunSummary[] {
  return runs.filter((r) => r.robot_id === robotId && isBrainRun(r)).sort((a, b) => b.created_at - a.created_at);
}

/**
 * The robot's default brain: its most recent session for the current body,
 * a training one winning; null when it has none.
 */
export function defaultBrain(robotId: string, runs: RunSummary[]): RunSummary | null {
  const mine = sessionsFor(robotId, runs).filter(isCurrent);
  return mine.find(isActive) ?? mine[0] ?? null;
}

export function robotTraining(robotId: string, runs: RunSummary[]): RobotTraining {
  const all = sessionsFor(robotId, runs);
  if (!all.length) return { kind: "untrained" };
  const brain = defaultBrain(robotId, runs);
  if (!brain) return { kind: "stale", run: all[0] };
  return isActive(brain) ? { kind: "training", run: brain } : { kind: "trained", run: brain };
}

const pctText = (v: number) => `${Math.round(v * 100)}%`;

/** " by evolution" after the verb for a brain trained the earlier way (step by step is not called out). */
const how = (r: RunSummary) => (r.learner === "evolution" ? " by evolution" : "");

/** Full sentence, e.g. "Trained · 120 generations · reaches the goal in 84% of tries on new terrain". */
export function trainingText(t: RobotTraining): string {
  switch (t.kind) {
    case "untrained":
      return "Untrained";
    case "training":
      return `${t.run.status === "paused" ? "Training paused" : "Training now"}${how(t.run)} · generation ${t.run.generation}`;
    case "trained": {
      const v = t.run.validation_completion;
      return `Trained${how(t.run)} · ${t.run.generation} generations${v !== null && v !== undefined ? ` · reaches the goal in ${pctText(v)} of tries on new terrain` : ""}`;
    }
    case "stale":
      return "Trained on an earlier version of this body";
  }
}

/** Short form for narrow lists, e.g. "trained · 84% new terrain". */
export function trainingShort(t: RobotTraining): string {
  switch (t.kind) {
    case "untrained":
      return "untrained";
    case "training":
      return `training${how(t.run)} · gen ${t.run.generation}`;
    case "trained": {
      const v = t.run.validation_completion;
      return v !== null && v !== undefined ? `trained${how(t.run)} · ${pctText(v)} new terrain` : `trained${how(t.run)}`;
    }
    case "stale":
      return "trained on an earlier body";
  }
}

/** Courses in the standard test (`BENCHMARK_COURSES` in train.rs). */
export const BENCHMARK_COURSES = 32;

/** The standard test as courses out of 32, one decimal: "17.0 of 32"; null when not measured. */
export function benchmarkText(share: number | null | undefined): string | null {
  if (share === null || share === undefined || !Number.isFinite(share)) return null;
  return `${(Math.max(0, Math.min(1, share)) * BENCHMARK_COURSES).toFixed(1)} of ${BENCHMARK_COURSES}`;
}
