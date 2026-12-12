// One robot, one brain: a robot has at most one brain (an ordinary run, not a
// body of a search) and at most one body search. The server keeps that rule;
// these read a robot's brain and search from the lists, and stay graceful when
// a list holds more than one (an older server, or the mock): the one training
// wins, then the best standard-test score (measured above unmeasured), then the
// most generations, then the newest, as the server's own move under the rule.
// Also the words of the questions asked before something is deleted.
import type { RunSummary, SearchInfo } from "../../api/types";
import type { Question } from "../../state/ask";
import { isSearchRun } from "./searchModel";
import { BENCHMARK_COURSES } from "./robotStatus";

const isActive = (s: { status: RunSummary["status"] }) => s.status === "running" || s.status === "paused";
const measured = (b: number | null | undefined): b is number => b !== null && b !== undefined && Number.isFinite(b);

/** Which of two brains of one robot is its brain: negative when `a` is. */
function brainOrder(a: RunSummary, b: RunSummary): number {
  if (isActive(a) !== isActive(b)) return isActive(a) ? -1 : 1;
  const ma = measured(a.benchmark);
  const mb = measured(b.benchmark);
  if (ma !== mb) return ma ? -1 : 1;
  if (ma && mb && a.benchmark !== b.benchmark) return b.benchmark! - a.benchmark!;
  if (a.generation !== b.generation) return b.generation - a.generation;
  return b.created_at - a.created_at;
}

/** The robot's brain, or null when it has none. */
export function brainOf(robotId: string, runs: readonly RunSummary[]): RunSummary | null {
  let best: RunSummary | null = null;
  for (const r of runs) if (r.robot_id === robotId && !isSearchRun(r) && (best === null || brainOrder(r, best) < 0)) best = r;
  return best;
}

/** The robot's body search, or null when it has none (the one running, else the most rounds done, else the newest). */
export function searchOf(robotId: string, searches: readonly SearchInfo[]): SearchInfo | null {
  let best: SearchInfo | null = null;
  for (const s of searches) {
    if (s.robot_id !== robotId) continue;
    if (best === null) best = s;
    else if (isActive(s) !== isActive(best)) best = isActive(s) ? s : best;
    else if (s.round !== best.round) best = s.round > best.round ? s : best;
    else if (s.created_at > best.created_at) best = s;
  }
  return best;
}

// ---------------------------------------------------------------- words

const gens = (n: number) => `${n} generation${n === 1 ? "" : "s"}`;

/** "120 generations, 17.0 of 32 on the standard test" (the score only when measured). */
export function brainFacts(generation: number, benchmark: number | null | undefined): string {
  const score = measured(benchmark) ? `, ${(Math.max(0, Math.min(1, benchmark)) * BENCHMARK_COURSES).toFixed(1)} of ${BENCHMARK_COURSES} on the standard test` : "";
  return `${gens(generation)}${score}`;
}

/** Reset brain: names the robot and the brain's generations; it cannot be undone. */
export function resetQuestion(robotName: string, brain: Pick<RunSummary, "generation" | "benchmark">): Question {
  return {
    title: `Reset ${robotName}'s brain?`,
    lines: [`Its brain is deleted: ${brainFacts(brain.generation, brain.benchmark)}.`, "This cannot be undone."],
    choices: [{ key: "reset", label: "Reset brain", tone: "danger" }],
  };
}

/** Discard a body search: how many bodies go; saved robots stay. */
export function discardQuestion(robotName: string, bodies: number): Question {
  return {
    title: `Discard ${robotName}'s body search?`,
    lines: [`${bodies} ${bodies === 1 ? "body goes" : "bodies go"} with ${bodies === 1 ? "its brain" : "their brains"}. Robots saved from it stay.`, "This cannot be undone."],
    choices: [{ key: "discard", label: "Discard", tone: "danger" }],
  };
}

/** Save this brain over the robot's own: both brains, side by side. */
export function replaceQuestion(robotName: string, own: Pick<RunSummary, "generation" | "benchmark">, saved: { generation: number; benchmark: number | null | undefined }): Question {
  return {
    title: `Replace ${robotName}'s brain?`,
    lines: [`Its brain now: ${brainFacts(own.generation, own.benchmark)}.`, `This brain: ${brainFacts(saved.generation, saved.benchmark)}.`, "The brain it has now is deleted. This cannot be undone."],
    choices: [{ key: "replace", label: "Replace", tone: "danger" }],
  };
}

/** What a robot has, in a few words for a question: "its brain and its body search". */
export function whatItHas(brain: boolean, search: boolean): string | null {
  if (brain && search) return "its brain and its body search";
  if (brain) return "its brain";
  if (search) return "its body search";
  return null;
}

/** Saving a changed body of a robot that has a brain or a search (`has` from whatItHas). */
export function changedBodyQuestion(robotName: string, has: string, newName: string): Question {
  const both = has.includes(" and ");
  return {
    title: `Save ${robotName}'s changed body?`,
    lines: [`Save as a new robot: “${newName}”. ${robotName} keeps ${has}.`, `Save and reset: ${has} ${both ? "are" : "is"} deleted.`],
    choices: [
      { key: "new", label: "Save as a new robot", tone: "primary" },
      { key: "reset", label: "Save and reset", tone: "danger" },
    ],
  };
}

/** Deleting a robot (its brain and its search go with it) or a course (`has` null). */
export function deleteQuestion(name: string, has: string | null): Question {
  return {
    title: `Delete ${name}?`,
    lines: [has ? `It goes from the library with ${has}.` : "It goes from the library.", "This cannot be undone."],
    choices: [{ key: "delete", label: "Delete", tone: "danger" }],
  };
}
