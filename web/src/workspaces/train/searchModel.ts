// Body searches in plain words, and the pure parts of the search screens:
// which runs can be a robot's brain, the lead of the best body over the
// starting design in courses, the round by round series, the family tree's
// layout, a body's progress through the round, the words for each change,
// reverting to a body (which bodies go, whether it is offered, the question),
// and the search settings' defaults and checks. The contract
// is crates/model/src/search.rs.
import type { BodySearchConfig, BodySearchSummary, BodyVariant, RunSummary, SearchInfo, StructureChange, StructureChanges } from "../../api/types";
import { LIMITS } from "../../api/types";
import type { Question } from "../../state/ask";
import { MAX_BODY_BUDGET } from "../../model/body";
import { MAX_EVAL_TRIES } from "./tries";

/** `MAX_SEARCH_VARIANTS`, `MAX_STAGE_GENERATIONS`, `MAX_SEARCH_GRACE` (search.rs). */
export const MAX_SEARCH_VARIANTS = 16;
export const MAX_STAGE_GENERATIONS = 10_000;
export const MAX_SEARCH_GRACE = 20;

// ---------------------------------------------------------------- which runs are brains

/**
 * A run that can be a robot's brain: an ordinary run, or body 0 of a body
 * search (the starting design is the robot, and its brain the robot's brain).
 * The runs of changed bodies are not: they belong to their search.
 */
export const isBrainRun = (r: Pick<RunSummary, "search">): boolean => !r.search || r.search.body === 0;

/** The search that is training or paused right now, if any (one thing trains at a time). */
export function activeSearch(searches: SearchInfo[]): SearchInfo | undefined {
  return searches.find((s) => s.status === "running" || s.status === "paused");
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

/** A body's name on Play's body chip: the robot's name for the starting design (it is the robot), else "Body 5". */
export const bodyChipName = (id: number, robotName: string): string => (id === 0 ? robotName : bodyName(id));

/** A living body as Play's body picker lists it. */
export interface PickerBody {
  id: number;
  /** Its place in the latest comparison ("1st" …); null when it was not in it (a new body). */
  rank: number | null;
  /** Its latest score, a share of tries that reached the goal; null before its first comparison. */
  completion: number | null;
  best: boolean;
  training: boolean;
}

/**
 * The living bodies in rank order, as Play's body picker lists them: those
 * in the latest comparison by their place, then those compared earlier (a
 * body the search was reverted to) by their latest place, then the new ones
 * by id. Retired and removed bodies are left out (they are in Lab's tree).
 */
export function pickerBodies(summary: Pick<BodySearchSummary, "round" | "variants" | "best">, training: number | null): PickerBody[] {
  const living = inSearch(summary.variants).filter((v) => v.retired === null);
  const key = (v: BodyVariant) => {
    const s = latestScore(v);
    return s ? { round: s.round, rank: s.rank } : null;
  };
  const sorted = living.slice().sort((a, b) => {
    const ka = key(a);
    const kb = key(b);
    if (ka && kb) return kb.round - ka.round || ka.rank - kb.rank || a.id - b.id;
    if (ka || kb) return ka ? -1 : 1;
    return a.id - b.id;
  });
  return sorted.map((v) => {
    const s = latestScore(v);
    return {
      id: v.id,
      rank: s && s.round === summary.round ? s.rank : null,
      completion: s ? s.score.completion : null,
      best: summary.round > 0 && summary.best === v.id,
      training: training === v.id,
    };
  });
}

/** The round being worked on (rounds completed + 1) while it runs; rounds completed when stopped. */
export function roundText(s: Pick<SearchInfo, "status" | "round">): string {
  if (s.status === "stopped") return s.round === 0 ? "no round finished yet" : `${s.round} round${s.round === 1 ? "" : "s"} done`;
  return `round ${s.round + 1}`;
}

/**
 * Where a search is in its round: training its bodies in turn, or comparing
 * them (it runs and no body is in training); null when it is stopped.
 */
export function roundStep(s: Pick<SearchInfo, "status">, training: number | null): "train" | "compare" | null {
  if (s.status === "stopped") return null;
  return training !== null ? "train" : "compare";
}

/** The round limit in words: "stops after round 10", "stopped by itself after round 10"; null without a limit. */
export function stopAtText(s: Pick<SearchInfo, "status" | "round" | "stop_at_round">): string | null {
  if (s.stop_at_round === null || s.stop_at_round === undefined) return null;
  if (s.status === "stopped") return s.round >= s.stop_at_round ? `stopped by itself after round ${s.stop_at_round}` : `would stop after round ${s.stop_at_round}`;
  return `stops after round ${s.stop_at_round}`;
}

// ---------------------------------------------------------------- scores in courses

/** "1st", "2nd", "3rd", "4th" … */
export function ordinal(n: number): string {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${s}`;
}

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

/**
 * The best body against the starting design, round by round, from the
 * comparisons. Removed bodies are left out: a round whose best body was
 * removed shows the best of those still in the search.
 */
export function roundSeries(summary: BodySearchSummary): RoundPoint[] {
  const design = summary.variants.find((v) => v.id === 0);
  const out: RoundPoint[] = [];
  const kept = inSearch(summary.variants);
  for (let r = 1; r <= summary.round; r++) {
    const d = design?.scores.find((s) => s.round === r);
    let best: { id: number; score: BodyVariant["scores"][number] } | null = null;
    for (const v of kept) {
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

/**
 * Comparisons left during which a living body cannot be retired. A body the
 * search was reverted to counts only its comparisons after that moment, as a
 * new body does.
 */
export function protectedFor(v: Pick<BodyVariant, "id" | "retired" | "restored" | "scores">, grace: number): number {
  if (v.id === 0 || v.retired !== null) return 0;
  const since = v.restored ?? 0;
  // A body reverted to gets through the first comparison after it, whatever `grace` is.
  const allowed = v.restored !== null ? Math.max(grace, 1) : grace;
  return Math.max(0, allowed - v.scores.filter((s) => s.round > since).length);
}

/** Living or retired, in words: "living", "retired in round 3", "never retired (the design)". */
export function lifeText(v: BodyVariant): string {
  if (v.retired !== null) return `retired in round ${v.retired}`;
  return v.id === 0 ? "living (never retired)" : "living";
}

// ---------------------------------------------------------------- family tree

/** One body in the family tree. */
export interface TreeNode {
  id: number;
  /** The body it was made from (null for the starting design). */
  parent: number | null;
  /** Bodies between it and the starting design: 0 for the design, 1 for a body made from it, … */
  depth: number;
  /** Its place down the tree, in rows. A body with bodies made from it sits midway between the first and the last of them. */
  row: number;
  /** Retired bodies made from it, and from those, that are left out: lines that left nothing living. */
  hidden: number;
}

export interface FamilyTreeLayout {
  nodes: TreeNode[];
  rows: number;
  /** The deepest body's depth + 1. */
  columns: number;
}

/**
 * The family tree: the starting design on the left, every body to the right
 * of the one it was made from, the bodies made from one body under each
 * other in the order they were made. With `all` off only the lines that
 * still live are drawn: the living bodies, the body on screen (`keep`) and
 * the bodies they came from; each body then counts the retired ones made
 * from it that are left out. So the tree is about as tall as the number of
 * living bodies however long the search has run. Removed bodies are never
 * drawn nor counted: they are no longer part of the search.
 */
export function familyTree(all: ReadonlyArray<Pick<BodyVariant, "id" | "parent" | "retired"> & { removed?: boolean }>, opts: { all: boolean; keep?: number | null }): FamilyTreeLayout {
  const variants = inSearch(all);
  const byId = new Map(variants.map((v) => [v.id, v]));
  // A body whose parent is unknown hangs from nothing: it is drawn as a root.
  const parentOf = (id: number): number | null => {
    const p = byId.get(id)?.parent ?? null;
    return p !== null && p !== id && byId.has(p) ? p : null;
  };
  const shown = new Set<number>();
  if (opts.all) for (const v of variants) shown.add(v.id);
  else {
    const ends = variants.filter((v) => v.retired === null || v.id === opts.keep).map((v) => v.id);
    for (const end of ends) for (let cur: number | null = end; cur !== null && !shown.has(cur); cur = parentOf(cur)) shown.add(cur);
  }
  // What is left out counts on the nearest body above it that is drawn.
  const hidden = new Map<number, number>();
  for (const v of variants) {
    if (shown.has(v.id)) continue;
    const seen = new Set<number>([v.id]);
    let cur = parentOf(v.id);
    while (cur !== null && !shown.has(cur) && !seen.has(cur)) {
      seen.add(cur);
      cur = parentOf(cur);
    }
    if (cur !== null && shown.has(cur)) hidden.set(cur, (hidden.get(cur) ?? 0) + 1);
  }
  const kids = new Map<number | null, number[]>();
  for (const id of [...shown].sort((a, b) => a - b)) {
    const p = parentOf(id);
    kids.set(p, [...(kids.get(p) ?? []), id]);
  }
  const nodes: TreeNode[] = [];
  const placed = new Set<number>();
  let rows = 0;
  let columns = 0;
  const place = (id: number, depth: number): number => {
    placed.add(id);
    const below = (kids.get(id) ?? []).filter((k) => !placed.has(k)).map((k) => place(k, depth + 1));
    const row = below.length ? (below[0] + below[below.length - 1]) / 2 : rows++;
    columns = Math.max(columns, depth + 1);
    nodes.push({ id, parent: parentOf(id), depth, row, hidden: hidden.get(id) ?? 0 });
    return row;
  };
  for (const root of kids.get(null) ?? []) place(root, 0);
  nodes.sort((a, b) => a.id - b.id);
  return { nodes, rows, columns };
}

/**
 * When the first changed bodies can be replaced: a new body is safe for its
 * first `grace` comparisons, so until the comparison of round `grace + 1`
 * the search trains the bodies it began with. Null once a body has been
 * retired or made after the start (the tree shows it then).
 */
export function firstReplacementRound(summary: Pick<BodySearchSummary, "config" | "round" | "variants">): number | null {
  if (inSearch(summary.variants).some((v) => v.retired !== null || v.born > 0)) return null;
  const round = summary.config.grace + 1;
  return summary.round < round ? round : null;
}

// ---------------------------------------------------------------- the round, the line of parents

/**
 * Where the round in progress ends: every living body trains to it, then
 * they are compared (`BodySearchSummary::round_end`, which keeps the round's
 * length when the setting changes). 0 is data saved before that field:
 * `start_generation + (round + 1) × stage_generations` then.
 */
export function roundEnd(s: Pick<BodySearchSummary, "round" | "start_generation" | "round_end" | "config">): number {
  if (s.round_end > 0) return s.round_end;
  return (s.start_generation ?? 0) + (s.round + 1) * s.config.stage_generations;
}

/**
 * Where the round in progress began: the training age at the latest
 * comparison (every body compared then had trained to it), or
 * `start_generation` before the first. A new body starts there too, with its
 * parent's brain.
 */
export function roundBegan(s: Pick<BodySearchSummary, "round" | "variants" | "start_generation" | "round_end" | "config">): number {
  if (s.round === 0) return s.start_generation ?? 0;
  const design = s.variants.find((v) => v.id === 0)?.scores.find((x) => x.round === s.round);
  if (design) return design.generations;
  for (const v of s.variants) {
    const x = v.scores.find((c) => c.round === s.round);
    if (x) return x.generations;
  }
  return Math.max(0, roundEnd(s) - s.config.stage_generations);
}

/**
 * How far a living body is through the round being trained, 0 to 1: from
 * where the round began (`roundBegan`) to where it ends (`roundEnd`).
 */
export function roundProgress(generation: number | null, began: number, end: number): number | null {
  if (generation === null || !(end > began)) return null;
  return Math.max(0, Math.min(1, (generation - began) / (end - began)));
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

// ---------------------------------------------------------------- reverting to a body

/**
 * The bodies still part of the search: every body but the removed ones (a
 * removed body keeps its place in `variants`, its id, and nothing else).
 */
export function inSearch<T extends { removed?: boolean }>(variants: readonly T[]): T[] {
  return variants.filter((v) => !v.removed);
}

/** The bodies made from `id`, directly or through other bodies, still in the search, by id. */
export function madeFrom(variants: ReadonlyArray<Pick<BodyVariant, "id" | "parent"> & { removed?: boolean }>, id: number): number[] {
  const kept = inSearch(variants);
  const out = new Set<number>();
  // Bodies are made after their parents, so one pass in id order would do; looping until nothing is added also takes any order.
  for (let grew = true; grew; ) {
    grew = false;
    for (const v of kept) {
      if (v.id === id || out.has(v.id) || v.parent === null) continue;
      if (v.parent === id || out.has(v.parent)) {
        out.add(v.id);
        grew = true;
      }
    }
  }
  return [...out].sort((a, b) => a - b);
}

/**
 * Whether "Revert to this body" is offered. Not shown (`shown` false, `why`
 * says why) for a removed body, and for a living body with nothing made from
 * it: there is nothing to take back. Shown but not usable while the search
 * trains or is paused (`why` is its tooltip then); null `why` when it can be
 * used.
 */
export function revertOffer(v: Pick<BodyVariant, "id" | "retired" | "removed">, variants: ReadonlyArray<Pick<BodyVariant, "id" | "parent" | "removed">>, status: SearchInfo["status"]): { shown: boolean; why: string | null } {
  if (v.removed) return { shown: false, why: "It was removed from the search." };
  if (v.retired === null && madeFrom(variants, v.id).length === 0) return { shown: false, why: "It lives and nothing was made from it: there is nothing to take back." };
  if (status !== "stopped") return { shown: true, why: `Pause evolution first: then it can revert to ${bodyNameLower(v.id)}.` };
  return { shown: true, why: null };
}

/** The tooltip of "Revert to this body" when it can be used. */
export function revertTip(v: Pick<BodyVariant, "id" | "retired">, variants: ReadonlyArray<Pick<BodyVariant, "id" | "parent" | "removed">>): string {
  const n = madeFrom(variants, v.id).length;
  const going = n === 0 ? "" : ` ${n === 1 ? "The body made from it is" : `The ${n} bodies made from it are`} deleted with ${n === 1 ? "its brain" : "their brains"}.`;
  const back = v.retired !== null ? " It lives again with the brain it had when it was retired." : "";
  return `Take the search back to ${bodyNameLower(v.id)}.${going}${back} The next new bodies are made from it.`;
}

/** Bodies the question names one by one; more are only counted. */
const NAMED_AT_MOST = 5;

/** "Body 9", "Body 9 and Body 10", "Body 9, Body 10 and Body 13". */
function andList(words: string[]): string {
  return words.length <= 1 ? (words[0] ?? "") : `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
}

/**
 * The question before reverting to a body: which bodies are deleted (named
 * when they are few), that a retired body lives again with its brain, that
 * the next new bodies are made from it (or, while Body search is off for the
 * search, that no new bodies are made), and that it cannot be undone.
 */
export function revertQuestion(v: Pick<BodyVariant, "id" | "retired">, variants: ReadonlyArray<Pick<BodyVariant, "id" | "parent" | "removed">>, evolving = true): Question {
  const gone = madeFrom(variants, v.id);
  const n = gone.length;
  const lines: string[] = [];
  if (n === 1) lines.push(`${bodyName(gone[0])}, made from it, is deleted with its brain.`);
  else if (n > 1 && n <= NAMED_AT_MOST) lines.push(`The ${n} bodies made from it are deleted with their brains: ${andList(gone.map(bodyName))}.`);
  else if (n > NAMED_AT_MOST) lines.push(`The ${n} bodies made from it are deleted with their brains.`);
  if (v.retired !== null) lines.push(`${bodyName(v.id)} lives again with the brain it had when it was retired in round ${v.retired}.`);
  lines.push(`${evolving ? "The next new bodies are made from it." : "No new bodies are made while Body search is off."} This cannot be undone.`);
  return {
    title: `Revert to ${v.id === 0 ? "the starting design" : bodyName(v.id)}?`,
    lines,
    choices: [{ key: "revert", label: "Revert", tone: "danger" }],
  };
}

/**
 * The living bodies the search was reverted to since the last round it
 * completed: the next breed step makes its new bodies from these only.
 * Empty in every other case, and while the search keeps its bodies as they
 * are (`evolving` false: no body is made).
 */
export function nextParents(summary: Pick<BodySearchSummary, "round" | "variants"> & { evolving?: boolean }): number[] {
  if (summary.evolving === false) return [];
  return inSearch(summary.variants)
    .filter((v) => v.retired === null && v.restored !== null && v.restored === summary.round)
    .map((v) => v.id);
}

/** Step 3 of the round after a revert: "next from body 6", with the rest for its tooltip; null when nothing was reverted to. */
export function nextParentsText(summary: Pick<BodySearchSummary, "round" | "variants"> & { evolving?: boolean }): { short: string; tip: string } | null {
  const ids = nextParents(summary);
  if (!ids.length) return null;
  const names = andList(ids.map(bodyNameLower));
  const it = ids.length === 1 ? "it" : "each";
  return {
    short: `next from ${names}`,
    tip: `The search was reverted to ${names}: the next round makes at least one changed copy of ${it}, and no new body from any other. After that, round by round, the weaker half is retired and changed copies of the better bodies take their places, as usual.`,
  };
}

/** Step 3 of the round while Body search is off for the search: its words and its tooltip. */
export const KEEP_BODIES_STEP = {
  short: "off: bodies stay as they are",
  tip: "Body search is off: no body is retired or made. Rounds still train and compare the bodies there are. The Body search switch in the top bar turns it back on.",
};

/** A body's own line after the search was reverted to it: "The search was reverted to it after round 6."; null if it never was. */
export function revertedText(v: Pick<BodyVariant, "restored">): string | null {
  if (v.restored === null) return null;
  return `The search was reverted to it ${v.restored === 0 ? "before the first round was done" : `after round ${v.restored}`}.`;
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
  if (rounds !== null && !intIn(rounds, 1, 100_000)) p.push({ field: "rounds", message: "Stop after: a whole number of rounds, at least 1 (or leave it empty to keep going until you pause it)." });
  return p;
}
