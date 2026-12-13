// What Play and Lab read from a brain's evaluations: the "new courses" split
// (every time / sometimes / never), the Lab table of every set, and the
// standard-test figure over training. Pure; the screens only draw these.
import type { CourseScore, EvalStats, SetScore, TrainConfig } from "../../api/types";
import { testedCourses } from "./configForm";
import { alwaysCompletion, courseTally, everCompletion, setTries } from "./tries";

type SetLike = Pick<SetScore, "n" | "completion"> & Partial<Pick<SetScore, "tries" | "always" | "ever">>;

/** Which set the "new courses" figures come from. */
export type NewCourseSource = "standard" | "all";

/** The set Play's "New courses" describes: the standard test, else every difficulty. */
export function newCourseSet(ev: EvalStats): { set: SetLike; source: NewCourseSource } {
  const b = ev.benchmark;
  if (b && b.n > 0) return { set: b, source: "standard" };
  return { set: ev.validation, source: "all" };
}

/** Courses finished every time, at least once, and in all, as counts. */
export function setCounts(s: SetLike): { n: number; always: number; ever: number } {
  const n = Math.max(0, Math.round(s.n));
  const clamp = (v: number) => Math.max(0, Math.min(n, Math.round(v * n)));
  const always = clamp(alwaysCompletion(s));
  return { n, always, ever: Math.max(always, clamp(everCompletion(s))) };
}

export interface NewCourseSplit {
  always: number;
  sometimes: number;
  never: number;
  n: number;
  source: NewCourseSource;
  tries: number;
}

/**
 * Every time / sometimes / never, from the latest evaluation; null before
 * the first one. Always adds up to the number of courses.
 */
export function newCourseSplit(evals: EvalStats[]): NewCourseSplit | null {
  const ev = evals.at(-1);
  if (!ev) return null;
  const { set, source } = newCourseSet(ev);
  if (!(set.n > 0)) return null;
  const c = setCounts(set);
  return { always: c.always, sometimes: c.ever - c.always, never: c.n - c.ever, n: c.n, source, tries: setTries(set) };
}

// ---------------------------------------------------------------- the Lab table

export interface EvalRow {
  key: "trained" | "all" | "standard" | "held" | "practised";
  label: string;
  n: number;
  /** Share of the tries that reached the goal, 0–1. */
  share: number;
  /** Courses finished at every try. */
  always: number;
  /** Courses finished at one try or more. */
  ever: number;
}

function setRow(key: EvalRow["key"], label: string, s: SetLike): EvalRow {
  const c = setCounts(s);
  return { key, label, n: c.n, share: s.completion, always: c.always, ever: c.ever };
}

function sameSet(a: SetLike, b: SetLike): boolean {
  return a.n === b.n && a.completion === b.completion && alwaysCompletion(a) === alwaysCompletion(b) && everCompletion(a) === everCompletion(b);
}

/** Saved courses as a row: share averaged over the courses, like a set. */
export function courseRow(key: EvalRow["key"], label: string, scores: CourseScore[]): EvalRow | null {
  if (!scores.length) return null;
  const t = scores.map(courseTally);
  return {
    key,
    label,
    n: scores.length,
    share: t.reduce((a, x) => a + x.finished / x.tries, 0) / t.length,
    always: t.filter((x) => x.finished === x.tries).length,
    ever: t.filter((x) => x.finished > 0).length,
  };
}

/**
 * The rows of "Latest evaluation": the trained range (runs with generated
 * terrain), every difficulty, the standard test when it differs from every
 * difficulty, held-out saved courses, practised saved courses.
 */
export function evalTableRows(ev: EvalStats, generated: boolean): EvalRow[] {
  const rows: EvalRow[] = [];
  const t = ev.validation_trained;
  if (generated && t && t.n > 0) rows.push(setRow("trained", "trained difficulty", t));
  if (ev.validation && ev.validation.n > 0) rows.push(setRow("all", "every difficulty", ev.validation));
  const b = ev.benchmark;
  if (b && b.n > 0 && !(ev.validation && sameSet(b, ev.validation))) rows.push(setRow("standard", "standard test", b));
  if (ev.test && ev.test.n > 0) rows.push(setRow("held", "saved test", ev.test));
  else {
    const held = courseRow("held", "saved test", ev.test_courses ?? []);
    if (held) rows.push(held);
  }
  const practised = courseRow("practised", "saved training", ev.practice_courses ?? []);
  if (practised) rows.push(practised);
  return rows;
}

// ---------------------------------------------------------------- saved test courses

export interface SavedCourseRow {
  key: string;
  /** Null for a score from before scores named their course. */
  id: string | null;
  name: string;
  /** Null: not measured yet. */
  score: CourseScore | null;
}

/**
 * Lab's "Saved test courses": the saved courses the run tests now, in
 * library order, each with its score in `ev` (null until measured), then
 * any course `ev` scored that is no longer in the library. A course set to
 * Neither or Training is not listed.
 */
export function savedTestRows(config: TrainConfig, library: ReadonlyArray<{ id: string; name: string; role: string }>, ev: EvalStats | null): SavedCourseRow[] {
  const scores = ev?.test_courses ?? [];
  const rows: SavedCourseRow[] = testedCourses(config, library).map((c) => ({ key: c.id, id: c.id, name: c.name, score: scores.find((s) => s.course_id === c.id) ?? null }));
  scores.forEach((s, i) => {
    if (!s.course_id || !library.some((c) => c.id === s.course_id)) rows.push({ key: s.course_id ?? `#${i}`, id: s.course_id, name: s.name, score: s });
  });
  return rows;
}

// ---------------------------------------------------------------- over training

export interface CoursePoint {
  generation: number;
  /** Courses: share of tries × courses. */
  value: number;
  /** Courses finished every time and at least once. */
  lo: number;
  hi: number;
}

/**
 * The standard-test figure (share × courses) at each evaluation that has
 * one; for a run without any standard test, the every-difficulty set.
 */
export function newCoursesOverTraining(evals: EvalStats[]): { points: CoursePoint[]; n: number; source: NewCourseSource } {
  const standard = evals.some((e) => e.benchmark && e.benchmark.n > 0);
  const points: CoursePoint[] = [];
  let n = 0;
  for (const e of evals) {
    const s: SetLike | null = standard ? (e.benchmark && e.benchmark.n > 0 ? e.benchmark : null) : e.validation && e.validation.n > 0 ? e.validation : null;
    if (!s) continue;
    n = Math.max(n, s.n);
    const c = setCounts(s);
    points.push({ generation: e.generation, value: s.completion * s.n, lo: c.always, hi: c.ever });
  }
  return { points, n, source: standard ? "standard" : "all" };
}
