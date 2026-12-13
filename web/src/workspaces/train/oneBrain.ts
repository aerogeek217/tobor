// One robot, one training: a robot has at most one brain and at most one body
// search, and the search is part of the brain's training. Body 0 of a search
// is the robot itself, so the robot's brain is its run whose `search` is null
// or names body 0. The server keeps that rule; these read a robot's brain and
// search from the lists, and stay graceful when a list holds more than one (an
// older server): the one training wins, then the best standard-test score
// (measured above unmeasured), then the most generations, then the newest, as
// the server's own move under the rule. "The robot's training" is its search
// when it has one, else its brain (`trainingOf`). Also what the app-wide
// "Body search" switch makes Train do, and the words of the
// questions asked before something is deleted.
import type { RunSummary, SearchInfo } from "../../api/types";
import type { Question } from "../../state/ask";
import { activeSearch, isBrainRun } from "./searchModel";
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

/** The robot's brain (body 0's run when it has a body search), or null when it has none. */
export function brainOf(robotId: string, runs: readonly RunSummary[]): RunSummary | null {
  let best: RunSummary | null = null;
  for (const r of runs) if (r.robot_id === robotId && isBrainRun(r) && (best === null || brainOrder(r, best) < 0)) best = r;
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

/** The robot's training: its body search when it has one, else its brain. */
export interface Training {
  brain: RunSummary | null;
  search: SearchInfo | null;
  /** The search's state when it has one, else the brain's ("stopped" with neither). */
  status: RunSummary["status"];
  /** What else trains now and is stopped first by "Train" (one thing trains at a time). */
  otherRun: RunSummary | null;
  otherSearch: SearchInfo | null;
  /** That other thing in words: "Dog's body search", "Rover's brain"; null when nothing else trains. */
  blocker: string | null;
  /** Whether "Train" can carry on: a search always can, a brain once it has a saved state. */
  resumable: boolean;
}

/** A robot's training from the lists (`activeRun` is passed in: the ordinary run that trains now, if any). */
export function trainingOf(robotId: string, runs: readonly RunSummary[], searches: readonly SearchInfo[], activeRun: RunSummary | undefined): Training {
  const brain = brainOf(robotId, runs);
  const search = searchOf(robotId, searches);
  const otherRun = activeRun && activeRun.id !== brain?.id ? activeRun : null;
  const otherSearch = activeSearch(searches.filter((s) => s.id !== search?.id)) ?? null;
  const blocker = otherSearch ? `${otherSearch.robot_name}'s evolution` : otherRun ? `${otherRun.robot_name}'s brain` : null;
  const status = search ? search.status : (brain?.status ?? "stopped");
  const resumable = search !== null || (brain !== null && brain.last_checkpoint !== null);
  return { brain, search, status, otherRun, otherSearch, blocker, resumable };
}

/**
 * Whether "Reset brain" is offered: while nothing trains. With a body search
 * that is while the search is stopped: the search is built on the brain and
 * goes with it.
 */
export function resetOffered(t: Pick<Training, "brain" | "search">): boolean {
  if (!t.brain) return false;
  if (t.search) return t.search.status === "stopped";
  return t.brain.status === "stopped";
}

// ---------------------------------------------------------------- the Body search switch

/** Whether a body search can start from a brain: not from one that tunes its body's proportions (the server refuses). */
export const searchCanStartFrom = (brain: Pick<RunSummary, "tunes_body">): boolean => !brain.tunes_body;

/**
 * What "Train" does, with the Body search switch `on`: a robot with a
 * search resumes it, first telling it the switch when it differs
 * ("evolve-and-resume"); a brain without a search asks the body search's
 * settings when the switch is on and a search can start from it
 * ("settings"), else it resumes.
 */
export function trainMoreStep(t: Pick<Training, "brain" | "search">, on: boolean): "resume" | "evolve-and-resume" | "settings" {
  if (t.search) return t.search.evolving !== on ? "evolve-and-resume" : "resume";
  if (t.brain && on && searchCanStartFrom(t.brain)) return "settings";
  return "resume";
}

/** "Train" on a robot without a brain: the settings dialog's mode (on, the search makes the brain). */
export const trainMode = (on: boolean): "train" | "search" => (on ? "search" : "train");

/** The searches told when the switch changes: the robot's own in any state, and the one training or paused anywhere if it is another. */
export function evolveTargets(robotSearch: SearchInfo | null, searches: readonly SearchInfo[]): string[] {
  const out = robotSearch ? [robotSearch.id] : [];
  const active = activeSearch([...searches]);
  if (active && !out.includes(active.id)) out.push(active.id);
  return out;
}

/**
 * Whether turning the switch on asks the body search's settings at once:
 * the robot on screen has a brain without a search that trains or is paused,
 * and a search can start from it. (A stopped brain waits for Train.)
 */
export function switchOpensSettings(on: boolean, t: Pick<Training, "brain" | "search">): boolean {
  return on && !t.search && !!t.brain && isActive(t.brain) && searchCanStartFrom(t.brain);
}

/**
 * Why the Body search switch does nothing for this robot, or null when it
 * applies: its brain tunes its body's proportions (an older setting of a
 * training), and a body search cannot start from such a brain. The switch is
 * then shown off and held on that robot, this as its tooltip.
 */
export function noSearchWhy(t: Pick<Training, "brain" | "search">): string | null {
  if (t.search || !t.brain || searchCanStartFrom(t.brain)) return null;
  return "Not with this brain: it tunes its body's proportions. Reset brain, then Train starts a body search.";
}

/** The switch's tooltip: its state and what a click does. */
export function evolveTip(on: boolean): string {
  return on
    ? "Body search is on: training also tries changed bodies, each with its own brain, and keeps the better ones. Click to keep the bodies as they are."
    : "Body search is off: training changes no body. Click to try changed bodies as well.";
}

// ---------------------------------------------------------------- words

const gens = (n: number) => `${n} generation${n === 1 ? "" : "s"}`;

/** Where a body search on a robot with a brain starts (its newest saved state): "Starts from its brain: 1500 generations". */
export function startsFromText(brain: Pick<RunSummary, "generation" | "last_checkpoint">): string {
  return `Starts from its brain: ${gens(brain.last_checkpoint ?? brain.generation)}`;
}

/** "120 generations, 17.0 of 32 on the standard test" (the score only when measured). */
export function brainFacts(generation: number, benchmark: number | null | undefined): string {
  const score = measured(benchmark) ? `, ${(Math.max(0, Math.min(1, benchmark)) * BENCHMARK_COURSES).toFixed(1)} of ${BENCHMARK_COURSES} on the standard test` : "";
  return `${gens(generation)}${score}`;
}

/**
 * Reset brain: names the robot and the brain's generations; with a body
 * search, that the search is deleted too (it is built on that brain). It
 * cannot be undone.
 */
export function resetQuestion(robotName: string, brain: Pick<RunSummary, "generation" | "benchmark">, withSearch = false): Question {
  const facts = brainFacts(brain.generation, brain.benchmark);
  return {
    title: `Reset ${robotName}'s brain?`,
    lines: withSearch
      ? [`Its brain and its body search are both deleted. The brain: ${facts}.`, "Robots saved from the search stay. This cannot be undone."]
      : [`Its brain is deleted: ${facts}.`, "This cannot be undone."],
    choices: [{ key: "reset", label: "Reset brain", tone: "danger" }],
  };
}

/**
 * Discard a body search: how many changed bodies go with their brains, that
 * the robot keeps its brain with its generations, that robots saved from it
 * stay, and that it cannot be undone.
 */
export function discardQuestion(robotName: string, changedBodies: number, brainGenerations: number): Question {
  const n = changedBodies;
  const going = n === 0 ? "No changed body goes." : `${n} changed ${n === 1 ? "body goes with its brain" : "bodies go with their brains"}.`;
  return {
    title: `Discard ${robotName}'s body search?`,
    lines: [going, `${robotName} keeps its brain, with its ${gens(brainGenerations)}. Robots saved from the search stay.`, "This cannot be undone."],
    choices: [{ key: "discard", label: "Discard", tone: "danger" }],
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
