// Body searches in plain words, and the pure parts of the search screens:
// which runs are ordinary brains, the lead of the best body over the
// starting design in courses, the round by round series, the family tree's
// layout, a body's progress through the round, the words for each change,
// and the search settings' defaults and checks. The contract
// is crates/model/src/search.rs.
import type { BodySearchConfig, BodySearchSummary, BodyVariant, RunSummary, SearchInfo, StructureChange, StructureChanges } from "../../api/types";
import { LIMITS } from "../../api/types";
import { MAX_BODY_BUDGET } from "../../model/body";
import { MAX_EVAL_TRIES } from "./tries";

/** `MAX_SEARCH_VARIANTS`, `MAX_STAGE_GENERATIONS`, `MAX_SEARCH_GRACE` (search.rs). */
export const MAX_SEARCH_VARIANTS = 16;
export const MAX_STAGE_GENERATIONS = 10_000;
export const MAX_SEARCH_GRACE = 20;

// ---------------------------------------------------------------- which runs are brains

/** A run that holds one body of a body search: trained, stopped and deleted by its search, never on its own. */
export const isSearchRun = (r: Pick<RunSummary, "search">): boolean => r.search !== null && r.search !== undefined;

/** The runs that are ordinary brains: the ones brain lists, robot status and the default brain use. */
export function ordinaryRuns<T extends Pick<RunSummary, "search">>(runs: T[]): T[] {
  return runs.filter((r) => !isSearchRun(r));
}

/** The search that is training or paused right now, if any (one thing trains at a time). */
export function activeSearch(searches: SearchInfo[]): SearchInfo | undefined {
  return searches.find((s) => s.status === "running" || s.status === "paused");
}

/** A robot's searches, newest first. */
export function searchesFor(robotId: string, searches: SearchInfo[]): SearchInfo[] {
  return searches.filter((s) => s.robot_id === robotId).sort((a, b) => b.created_at - a.created_at);
}

// ---------------------------------------------------------------- words

/** "Starting design" for body 0 (the design the search started from), else "Body 5". */
export const bodyName = (id: number): string => (id === 0 ? "Starting design" : `Body ${id}`);

/** The same in the middle of a sentence: "the starting design" / "body 5". */
export const bodyNameLower = (id: number): string => (id === 0 ? "the starting design" : `body ${id}`);

const factorWords = (f: number, up: string, down: string): string | null => {
  if (Math.abs(f - 1) <= 1e-4) return null;
  const p = Math.round(Math.abs(f - 1) * 100);
  return `${p === 0 ? "slightly" : `${p} %`} ${f > 1 ? up : down}`;
};

/** One change in plain words, as a sentence fragment (mirrors `change_words` in search_page.rs). */
export function changeWords(c: StructureChange): string {
  switch (c.type) {
    case "grow":
      return `grew a new bone (part ${c.part}) on part ${c.onto}, with a new motor`;
    case "remove":
      return `removed part ${c.part} with its hinge and its sensors`;
    case "split":
      return `cut bone ${c.part} in two, with a new motor between the halves`;
    case "copy_limb":
      return `copied the limb that starts at part ${c.from}`;
    case "wheel":
      return `added a wheel (part ${c.part}) on part ${c.onto}, on a new spinning motor`;
    case "add_sensor":
      return `added a sensor on part ${c.part}`;
    case "remove_sensor":
      return `removed sensor ${c.sensor}`;
    case "resize": {
      const w = [factorWords(c.length, "longer", "shorter"), factorWords(c.radius, "thicker", "thinner")].filter(Boolean);
      return `made part ${c.part} ${w.length ? w.join(" and ") : "a different size"}`;
    }
  }
}

/** What made a body from its parent, as one sentence: "Grew a new bone … ; removed …". */
export function changesSentence(changes: StructureChange[]): string {
  if (!changes.length) return "The design the search started from.";
  const s = changes.map(changeWords).join("; and ");
  return `${s.charAt(0).toUpperCase()}${s.slice(1)}.`;
}

const SHORT: Record<StructureChange["type"], string> = {
  grow: "new bone",
  remove: "part removed",
  split: "bone split",
  copy_limb: "limb copied",
  wheel: "new wheel",
  add_sensor: "sensor added",
  remove_sensor: "sensor removed",
  resize: "resized",
};

/** A few words for a small card: "new bone", "part removed, a pair". */
export function changesShort(changes: StructureChange[]): string {
  if (!changes.length) return "unchanged";
  const first = changes[0];
  let w = SHORT[first.type];
  if (first.type === "resize") {
    w = first.length > 1.0001 ? "longer" : first.length < 0.9999 ? "shorter" : first.radius > 1 ? "thicker" : "thinner";
    w = `part ${first.part} ${w}`;
  }
  if (changes.length === 2 && changes[1].type === first.type) return `${w}, a pair`;
  if (changes.length > 1) return `${w} and more`;
  return w;
}

/**
 * Live in a search: the body to move on to, when the search trains another
 * body than the one on screen. Null when there is nothing to move on to
 * (Live off, not searching, between two bodies, or that body is not among
 * the bodies loaded yet).
 */
export function bodyToFollow(p: { live: boolean; shown: number | null; info: Pick<SearchInfo, "status" | "training"> | null | undefined; known: readonly number[] }): number | null {
  if (!p.live || !p.info || p.info.status === "stopped") return null;
  const t = p.info.training;
  if (t === null || t === p.shown || !p.known.includes(t)) return null;
  return t;
}

/** The round being worked on (rounds completed + 1) while it runs; rounds completed when stopped. */
export function roundText(s: Pick<SearchInfo, "status" | "round">): string {
  if (s.status === "stopped") return s.round === 0 ? "no round finished yet" : `${s.round} round${s.round === 1 ? "" : "s"} done`;
  return `round ${s.round + 1}`;
}

/** The round limit in words: "stops after round 10", "stopped by itself after round 10"; null without a limit. */
export function stopAtText(s: Pick<SearchInfo, "status" | "round" | "stop_at_round">): string | null {
  if (s.stop_at_round === null || s.stop_at_round === undefined) return null;
  if (s.status === "stopped") return s.round >= s.stop_at_round ? `stopped by itself after round ${s.stop_at_round}` : `would stop after round ${s.stop_at_round}`;
  return `stops after round ${s.stop_at_round}`;
}

// ---------------------------------------------------------------- scores in courses

/** Courses out of the set's size: a share of tries times the number of courses (21.4 of 32). */
export const inCourses = (completion: number, n: number): number => completion * n;

/** "21.4" (one decimal; whole numbers stay whole). */
export function coursesText(v: number): string {
  const r = Math.round(v * 10) / 10;
  return Number.isInteger(r) ? String(r) : r.toFixed(1);
}

/** The validation set's size of a search, from its comparisons (null before the first). */
export function searchSetSize(summary: BodySearchSummary): number | null {
  for (const v of summary.variants) for (const s of v.scores) if (s.score.n > 0) return s.score.n;
  return null;
}

export interface RoundPoint {
  round: number;
  /** Training age of the design at this comparison. */
  generations: number;
  n: number;
  /** The best-ranked body of the round and its score in courses. */
  best: number;
  bestCourses: number;
  designCourses: number;
}

/** The best body against the starting design, round by round, from the comparisons. */
export function roundSeries(summary: BodySearchSummary): RoundPoint[] {
  const design = summary.variants.find((v) => v.id === 0);
  const out: RoundPoint[] = [];
  for (let r = 1; r <= summary.round; r++) {
    const d = design?.scores.find((s) => s.round === r);
    let best: { id: number; score: BodyVariant["scores"][number] } | null = null;
    for (const v of summary.variants) {
      const s = v.scores.find((x) => x.round === r);
      if (s && (best === null || s.rank < best.score.rank)) best = { id: v.id, score: s };
    }
    if (!d || !best) continue;
    const n = d.score.n || best.score.score.n;
    out.push({ round: r, generations: d.generations, n, best: best.id, bestCourses: inCourses(best.score.score.completion, n), designCourses: inCourses(d.score.completion, n) });
  }
  return out;
}

/** A body's latest comparison, or null if it was never compared. */
export function latestScore(v: BodyVariant): BodyVariant["scores"][number] | null {
  return v.scores.length ? v.scores[v.scores.length - 1] : null;
}

/** Comparisons left during which a living body cannot be retired. */
export function protectedFor(v: BodyVariant, grace: number): number {
  if (v.id === 0 || v.retired !== null) return 0;
  return Math.max(0, grace - v.scores.length);
}

/** Living or retired, in words: "living", "retired in round 3", "never retired (the design)". */
export function lifeText(v: BodyVariant): string {
  if (v.retired !== null) return `retired in round ${v.retired}`;
  return v.id === 0 ? "living (never retired)" : "living";
}

// ---------------------------------------------------------------- family tree

/** One body in the family tree: a line along the rounds, from when it was made to when it was retired. */
export interface Lifeline {
  id: number;
  parent: number | null;
  /** 0 for the starting design; a new body takes the lowest row that is free. */
  row: number;
  /** In rounds done: made after round `start` (0: at the start). */
  start: number;
  /** Retired at the comparison of round `end`; for a living body, the round after the last one done. */
  end: number;
}

export interface FamilyTreeLayout {
  lines: Lifeline[];
  rows: number;
  /** Columns, one per round: the rounds done and the one after. */
  rounds: number;
}

/**
 * The family tree as the search's history: every body is a line along the
 * rounds. A body made after round k starts where the body retired in round k
 * ended, so it takes that body's row, and the tree is never taller than the
 * number of bodies alive at once. The starting design is never retired and
 * keeps row 0.
 */
export function familyTree(variants: ReadonlyArray<Pick<BodyVariant, "id" | "parent" | "born" | "retired">>, roundsDone: number): FamilyTreeLayout {
  const span = (v: Pick<BodyVariant, "parent" | "born" | "retired">) => {
    const start = v.parent === null ? 0 : v.born;
    return { start, end: Math.max(start + 1, v.retired ?? roundsDone + 1) };
  };
  const order = variants.slice().sort((a, b) => Number(a.parent !== null) - Number(b.parent !== null) || span(a).start - span(b).start || a.id - b.id);
  const freeAt: number[] = [];
  const lines: Lifeline[] = [];
  for (const v of order) {
    const { start, end } = span(v);
    let row = freeAt.findIndex((e) => e <= start);
    if (row < 0) row = freeAt.length;
    freeAt[row] = end;
    lines.push({ id: v.id, parent: v.parent, row, start, end });
  }
  return { lines, rows: freeAt.length, rounds: Math.max(roundsDone + 1, ...lines.map((l) => l.end)) };
}

// ---------------------------------------------------------------- the round, the line of parents

/**
 * How far a living body is through the round being trained, 0 to 1. Every
 * body starts a round at (rounds done × generations per round): a new body
 * starts with its parent's brain, at its parent's generation.
 */
export function roundProgress(generation: number | null, roundsDone: number, stage: number): number | null {
  if (generation === null || !(stage > 0)) return null;
  return Math.max(0, Math.min(1, (generation - roundsDone * stage) / stage));
}

/** The bodies from the design down to `id`, design first (for "made from …"). */
export function lineage(variants: Array<Pick<BodyVariant, "id" | "parent">>, id: number): number[] {
  const byId = new Map(variants.map((v) => [v.id, v]));
  const out: number[] = [];
  let cur: number | null = id;
  const seen = new Set<number>();
  while (cur !== null && byId.has(cur) && !seen.has(cur)) {
    seen.add(cur);
    out.unshift(cur);
    cur = byId.get(cur)!.parent;
  }
  return out;
}

// ---------------------------------------------------------------- settings

/** A copy of `BodySearchConfig::default()`, used only when the server cannot be asked. */
export const FALLBACK_SEARCH_DEFAULTS: BodySearchConfig = {
  variants: 6,
  stage_generations: 50,
  grace: 2,
  tries: 9,
  changes: { grow: true, remove: true, split: true, copy_limb: true, wheels: false, sensors: true, resize: true },
  mirror: true,
  locked_parts: [],
  budget: { size: 1.2, mass: 1.2, power: 1.0 },
  max_new_parts: 4,
};

export function copySearch(c: BodySearchConfig): BodySearchConfig {
  return { ...c, changes: { ...c.changes }, locked_parts: c.locked_parts.slice(), budget: { ...c.budget } };
}

/** The seven kinds of change, in display order, in plain words (for the switches and their tips). */
export const CHANGE_SWITCHES: Array<{ key: keyof StructureChanges; label: string; help: string }> = [
  { key: "grow", label: "Grow a bone", help: "Add a new bone to an existing part, on a new motorised hinge." },
  { key: "remove", label: "Remove a part", help: "Take away a part that hangs from the rest by a single hinge, with that hinge and its sensors. Never the core part." },
  { key: "split", label: "Split a bone", help: "Cut a bone in two, with a new motorised hinge between the halves." },
  { key: "copy_limb", label: "Copy a limb", help: "Copy a limb (a part and everything beyond its hinge) to another place on the part it hangs from." },
  { key: "wheels", label: "Add a wheel", help: "Add a wheel on a new spinning motor. Off unless you switch it on: wheels on a legged robot change what kind of robot it is." },
  { key: "sensors", label: "Add or remove a sensor", help: "Add a sensor, or take one away (never the last rangefinder). A new rangefinder goes on one side only, even when pairs are kept identical: a robot looks the way it travels." },
  { key: "resize", label: "Resize a part", help: "Make one part longer or shorter, or thicker or thinner." },
];

/** "Proportions only": every kind of change off but resizing a part. */
export function proportionsOnly(): StructureChanges {
  return { grow: false, remove: false, split: false, copy_limb: false, wheels: false, sensors: false, resize: true };
}

/** Whether the changes are exactly "Proportions only". */
export function isProportionsOnly(c: StructureChanges): boolean {
  return (Object.keys(c) as Array<keyof StructureChanges>).every((k) => c[k] === (k === "resize"));
}

export interface SearchProblem {
  field: string;
  message: string;
}

const intIn = (v: number, lo: number, hi: number) => Number.isInteger(v) && v >= lo && v <= hi;

/** The limits of `validate_search_config`, in the interface's words. `rounds` null = until stopped. */
export function validateSearch(c: BodySearchConfig, rounds: number | null): SearchProblem[] {
  const p: SearchProblem[] = [];
  if (!intIn(c.variants, 2, MAX_SEARCH_VARIANTS)) p.push({ field: "variants", message: `Bodies at once: a whole number from 2 to ${MAX_SEARCH_VARIANTS}.` });
  if (!intIn(c.stage_generations, 1, MAX_STAGE_GENERATIONS)) p.push({ field: "stage_generations", message: `Generations per round: a whole number from 1 to ${MAX_STAGE_GENERATIONS}.` });
  if (!intIn(c.grace, 0, MAX_SEARCH_GRACE)) p.push({ field: "grace", message: `Protection for a new body: a whole number of comparisons from 0 to ${MAX_SEARCH_GRACE}.` });
  if (!intIn(c.tries, 1, MAX_EVAL_TRIES)) p.push({ field: "tries", message: `Tries per course when bodies are compared: a whole number from 1 to ${MAX_EVAL_TRIES}.` });
  if (!Object.values(c.changes).some(Boolean)) p.push({ field: "changes", message: "Switch on at least one kind of change." });
  const ok = (v: number) => v >= 1 && v <= MAX_BODY_BUDGET;
  if (!ok(c.budget.size) || !ok(c.budget.mass) || !ok(c.budget.power)) p.push({ field: "budget", message: `Each limit on the whole body must be between 1× and ${MAX_BODY_BUDGET}× the design.` });
  if (!intIn(c.max_new_parts, 0, LIMITS.MAX_PARTS)) p.push({ field: "max_new_parts", message: `Extra parts: a whole number from 0 to ${LIMITS.MAX_PARTS}.` });
  if (rounds !== null && !intIn(rounds, 1, 100_000)) p.push({ field: "rounds", message: "Stop after: a whole number of rounds, at least 1 (or leave it empty to keep going until you stop it)." });
  return p;
}
