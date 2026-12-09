// Several tries per test course. An evaluation tries each course it scores
// `TrainConfig::eval_tries` times: the first try is the plain one (what a
// replay shows), the others run with slightly different motor strength, grip
// and sensor noise. Evaluations written before tries existed have `tries` 0
// (or no such fields at all): they made one try. These helpers mirror
// `SetScore::always_completion`, `ever_completion` and `CourseScore::tally`
// (crates/model/src/train.rs) and are the only way the app reads these fields.
import type { CourseScore, EvalStats, SetScore } from "../../api/types";

/** Most tries per course a session may ask for (`MAX_EVAL_TRIES`). */
export const MAX_EVAL_TRIES = 16;
/** Tries per course of a new session (`DEFAULT_EVAL_TRIES`). */
export const DEFAULT_EVAL_TRIES = 5;

type SetLike = Pick<SetScore, "n" | "completion"> & Partial<Pick<SetScore, "tries" | "always" | "ever">>;
type CourseLike = Pick<CourseScore, "result"> & Partial<Pick<CourseScore, "tries" | "finished">>;

/** Tries per course of a set: at least 1 (0 or missing in old histories). */
export function setTries(s: { tries?: number; n?: number }): number {
  const t = s.tries;
  return typeof t === "number" && Number.isFinite(t) && t >= 1 ? Math.round(t) : 1;
}

/** Fraction of the courses finished at every try (old histories: `completion`). */
export function alwaysCompletion(s: SetLike): number {
  return s.tries && typeof s.always === "number" ? s.always : s.completion;
}

/** Fraction of the courses finished at one try or more (old histories: `completion`). */
export function everCompletion(s: SetLike): number {
  return s.tries && typeof s.ever === "number" ? s.ever : s.completion;
}

/** True when the set was scored with more than one try per course. */
export function severalTries(s: { tries?: number; n?: number }): boolean {
  return setTries(s) > 1;
}

/** A course's tries that finished and its tries in all (old histories: its plain try alone). */
export function courseTally(c: CourseLike): { finished: number; tries: number } {
  if (!c.tries) return { finished: c.result.reached ? 1 : 0, tries: 1 };
  const tries = Math.max(1, Math.round(c.tries));
  return { finished: Math.max(0, Math.min(tries, Math.round(c.finished ?? 0))), tries };
}

/**
 * How a set's courses split: finished every time, sometimes, never. Counts of
 * courses that always add up to `n`. Null with one try, where there is no
 * "sometimes" to tell apart.
 */
export function courseSplit(s: SetLike): { always: number; sometimes: number; never: number; n: number } | null {
  if (!severalTries(s) || !(s.n > 0)) return null;
  const n = s.n;
  const clamp = (v: number) => Math.max(0, Math.min(n, Math.round(v * n)));
  const always = clamp(alwaysCompletion(s));
  const ever = Math.max(always, clamp(everCompletion(s)));
  return { always, sometimes: ever - always, never: n - ever, n };
}

/** The split in words: "20 every time · 5 sometimes · 7 never". */
export function splitWords(split: { always: number; sometimes: number; never: number }): string {
  return `${split.always} every time · ${split.sometimes} sometimes · ${split.never} never`;
}

/** A saved course's tally in words: "3 of 5 tries"; null with one try (its outcome says it). */
export function tallyWords(t: { finished: number; tries: number }): string | null {
  return t.tries > 1 ? `${t.finished} of ${t.tries} tries` : null;
}

/**
 * A list of saved courses as one figure, like a `SetScore`: the share of tries
 * finished (per course, averaged over the courses), and its words: "3 of 4
 * courses" with one try, "of tries on 4 courses" with several.
 */
export function courseListScore(scores: CourseLike[]): { share: number; words: string; tries: number } | null {
  if (!scores.length) return null;
  const tallies = scores.map(courseTally);
  const tries = Math.max(...tallies.map((t) => t.tries));
  const share = tallies.reduce((a, t) => a + t.finished / t.tries, 0) / tallies.length;
  if (tries <= 1) {
    const done = tallies.filter((t) => t.finished > 0).length;
    return { share, words: `${done} of ${scores.length} course${scores.length === 1 ? "" : "s"}`, tries };
  }
  return { share, words: `of ${tries} tries on each of ${scores.length} course${scores.length === 1 ? "" : "s"}`, tries };
}

/** The words beside a set's headline share: "21 of 32 new courses" with one try, "of 5 tries on each of 32 new courses" with several. */
export function setWords(s: SetLike, what: string): string {
  const t = setTries(s);
  if (t <= 1) return `${Math.round(s.completion * s.n)} of ${s.n} ${what}`;
  return `of ${t} tries on each of ${s.n} ${what}`;
}

/** Tries per course of an evaluation (its headline set). */
export function evalTries(ev: Pick<EvalStats, "validation" | "validation_trained">): number {
  return Math.max(setTries(ev.validation ?? {}), setTries(ev.validation_trained ?? {}));
}

export interface BandPoint {
  /** Index of the evaluation. */
  i: number;
  x: number;
  lo: number;
  hi: number;
}

/**
 * The chart band behind a line of evaluations: from "finished every time" to
 * "finished at least once", only where an evaluation made several tries.
 * Split into runs of consecutive evaluations, so the band never bridges one-try
 * evaluations (an older part of a session trained more with another setting).
 */
export function bandRuns<T>(items: T[], x: (t: T) => number, set: (t: T) => SetLike): BandPoint[][] {
  const runs: BandPoint[][] = [];
  let cur: BandPoint[] | null = null;
  items.forEach((t, i) => {
    const s = set(t);
    if (!severalTries(s)) {
      cur = null;
      return;
    }
    if (!cur) {
      cur = [];
      runs.push(cur);
    }
    cur.push({ i, x: x(t), lo: alwaysCompletion(s), hi: everCompletion(s) });
  });
  return runs;
}
