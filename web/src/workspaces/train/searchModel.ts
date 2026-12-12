// Body searches in plain words, and the pure parts of the search screens:
// which runs are ordinary brains, the lead of the best body over the design
// in courses, the round by round series, the family tree's layout, the words
// for each change, and the search settings' defaults and checks. The contract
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

/** "Your design" for body 0, else "Body 5". */
export const bodyName = (id: number): string => (id === 0 ? "Your design" : `Body ${id}`);

/** The same in the middle of a sentence: "your design" / "body 5". */
export const bodyNameLower = (id: number): string => (id === 0 ? "your design" : `body ${id}`);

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
  if (!changes.length) return "The design you built.";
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
  if (!changes.length) return "the design";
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

/** Where a search stands, in a few words: "Training body 5", "Comparing the bodies", "Paused", "Not searching". */
export function searchStatusText(s: Pick<SearchInfo, "status" | "training">): string {
  if (s.status === "stopped") return "Not searching";
  if (s.status === "paused") return s.training !== null ? `Paused while training ${bodyNameLower(s.training)}` : "Paused";
  return s.training !== null ? `Training ${bodyNameLower(s.training)}` : "Comparing the bodies";
}

/**
 * Live in a search: the body to move on to, when the search trains another
 * body than the one on screen. Null when there is nothing to move on to
 * (Live off, not searching, between two bodies, or that body is not in the
 * loaded family tree yet).
 */
export function bodyToFollow(p: { live: boolean; shown: number | null; info: Pick<SearchInfo, "status" | "training"> | null | undefined; known: readonly number[] }): number | null {
  if (!p.live || !p.info || p.info.status === "stopped") return null;
  const t = p.info.training;
  if (t === null || t === p.shown || !p.known.includes(t)) return null;
  return t;
}

/** The line above a search's arena: which body is on screen, and why that one. */
export function watchLine(p: { chosen: number | null; status: SearchInfo["status"]; training: number | null; live: boolean }): string {
  if (p.chosen === null) return "Choose a body in the family tree to watch it.";
  const name = bodyNameLower(p.chosen);
  if (p.status === "stopped") return `Watching ${name}: attempts by its own brain, as for any brain.`;
  const paused = p.status === "paused";
  const doing = paused ? "paused in its training" : "which is training now";
  if (p.training === p.chosen) return p.live ? `Watching ${name}, ${doing}: attempts by its newest brain.` : `Holding on ${name}, ${doing}. Turn Live on to follow its newest brain.`;
  if (p.live) {
    if (p.training === null) return `Watching ${name} while the bodies are compared. The next body to train plays here.`;
    return `Watching ${name} to the end of this attempt, then ${bodyNameLower(p.training)}, ${doing}.`;
  }
  if (p.training === null) return `Holding on ${name}. Turn Live on to follow the training.`;
  return `Holding on ${name}. ${bodyName(p.training)} ${paused ? "is paused in its training" : "is training now"}: turn Live on to follow it.`;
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

/**
 * The best body's lead over the design at the latest comparison, in courses:
 * null before the first comparison or without the set's size. Never negative:
 * the best is ranked first.
 */
export function leadCourses(info: Pick<SearchInfo, "best_completion" | "design_completion">, n: number | null): number | null {
  if (info.best_completion === null || info.design_completion === null || n === null || !(n > 0)) return null;
  return Math.max(0, (info.best_completion - info.design_completion) * n);
}

/** The lead in words, for a list entry: "body 5 leads your design by 2.1 courses". */
export function leadWords(info: Pick<SearchInfo, "best" | "best_completion" | "design_completion">, n: number | null): string {
  if (info.best === null || info.best_completion === null) return "no comparison yet";
  if (info.best === 0) return "your design leads";
  const lead = leadCourses(info, n);
  if (lead === null) return `${bodyNameLower(info.best)} leads`;
  if (lead < 0.05) return `${bodyNameLower(info.best)} is level with your design`;
  return `${bodyNameLower(info.best)} leads by ${coursesText(lead)} course${coursesText(lead) === "1" ? "" : "s"}`;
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

/** "Best body against your design", round by round, from the comparisons. */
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

export interface TreeNode {
  id: number;
  col: number;
  row: number;
}

export interface TreeLayout {
  nodes: TreeNode[];
  edges: Array<{ from: number; to: number }>;
  cols: number;
  rows: number;
}

/**
 * The family tree laid out in columns by when a body was made: the design in
 * column 0, bodies made before the first round in column 1, bodies made after
 * round k in column k + 1. Within a column, bodies sit in the order of their
 * parents' rows (then by id), so a family stays together and lines cross
 * little. Parents are always in an earlier column.
 */
export function treeLayout(variants: Array<Pick<BodyVariant, "id" | "parent" | "born">>): TreeLayout {
  const byCol = new Map<number, Array<Pick<BodyVariant, "id" | "parent" | "born">>>();
  const colOf = (v: Pick<BodyVariant, "id" | "parent" | "born">) => (v.parent === null ? 0 : v.born + 1);
  for (const v of variants) {
    const c = colOf(v);
    if (!byCol.has(c)) byCol.set(c, []);
    byCol.get(c)!.push(v);
  }
  const rowOf = new Map<number, number>();
  const colIndex = new Map<number, number>();
  const nodes: TreeNode[] = [];
  // Columns that hold nobody are skipped, so the tree has no empty gaps.
  const cols = [...byCol.keys()].sort((a, b) => a - b);
  cols.forEach((c, ci) => {
    const list = byCol.get(c)!.slice();
    list.sort((a, b) => {
      const pa = a.parent === null ? -1 : (rowOf.get(a.parent) ?? 1e6);
      const pb = b.parent === null ? -1 : (rowOf.get(b.parent) ?? 1e6);
      return pa - pb || a.id - b.id;
    });
    list.forEach((v, row) => {
      rowOf.set(v.id, row);
      colIndex.set(v.id, ci);
      nodes.push({ id: v.id, col: ci, row });
    });
  });
  const edges = variants.filter((v) => v.parent !== null && rowOf.has(v.parent)).map((v) => ({ from: v.parent as number, to: v.id }));
  return { nodes, edges, cols: cols.length, rows: Math.max(0, ...nodes.map((n) => n.row + 1)) };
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
