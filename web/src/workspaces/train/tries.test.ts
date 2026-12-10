import { describe, expect, it } from "vitest";
import type { CourseScore, EpisodeResult, EvalStats, SetScore } from "../../api/types";
import { alwaysCompletion, bandRuns, courseListScore, courseSplit, courseTally, everCompletion, setTries, setWords, severalTries, splitWords, tallyWords } from "./tries";
import { bandAt, headlineBand } from "./Charts";
import { FALLBACK_TRAIN_DEFAULTS, fromForm, toForm, EVAL_TRIES_FIELD } from "./configForm";
import { courseTriesTip } from "./TrainResults";

const set = (p: Partial<SetScore>): SetScore => ({ n: 32, completion: 0.5, progress: 0.5, tries: 0, always: 0, ever: 0, ...p });
const result = (reached: boolean): EpisodeResult => ({ end: reached ? "reached" : "stalled", reached, secs: 12.3, progress: reached ? 1 : 0.4 }) as EpisodeResult;
const course = (p: Partial<CourseScore>): CourseScore => ({ course_id: "c", name: "C", difficulty: null, result: result(true), tries: 0, finished: 0, ...p });

describe("reading the score of an old (one-try) history", () => {
  it("treats tries 0 or missing as one try: every time and at least once are the completion", () => {
    const old = set({ completion: 0.625 });
    expect(setTries(old)).toBe(1);
    expect(severalTries(old)).toBe(false);
    expect(alwaysCompletion(old)).toBe(0.625);
    expect(everCompletion(old)).toBe(0.625);
    const missing = { n: 32, completion: 0.25, progress: 0.4 };
    expect(setTries(missing)).toBe(1);
    expect(alwaysCompletion(missing)).toBe(0.25);
    expect(everCompletion(missing)).toBe(0.25);
  });

  it("a course's tally is its plain result", () => {
    expect(courseTally(course({ result: result(true) }))).toEqual({ finished: 1, tries: 1 });
    expect(courseTally(course({ result: result(false) }))).toEqual({ finished: 0, tries: 1 });
    expect(courseTally({ result: result(true) })).toEqual({ finished: 1, tries: 1 });
  });

  it("shows no split, no tally words and the course count as before", () => {
    expect(courseSplit(set({ completion: 0.5 }))).toBeNull();
    expect(courseSplit(set({ completion: 0.5, tries: 1, always: 0.5, ever: 0.5 }))).toBeNull();
    expect(tallyWords({ finished: 1, tries: 1 })).toBeNull();
    expect(setWords(set({ n: 32, completion: 0.5 }), "new courses")).toBe("16 of 32 new courses");
  });
});

describe("several tries", () => {
  const s = set({ n: 32, completion: 0.6, tries: 5, always: 0.5, ever: 0.75 });

  it("reads every time and at least once from their fields", () => {
    expect(alwaysCompletion(s)).toBe(0.5);
    expect(everCompletion(s)).toBe(0.75);
    expect(setWords(s, "new courses")).toBe("of 5 tries on each of 32 new courses");
  });

  it("splits the courses into counts that add up to n", () => {
    const split = courseSplit(s)!;
    expect(split).toEqual({ always: 16, sometimes: 8, never: 8, n: 32 });
    expect(splitWords(split)).toBe("16 every time · 8 sometimes · 8 never");
    // Rounding never makes the parts disagree with n, even with odd fractions.
    for (const [a, e] of [
      [0.33, 0.34],
      [0.999, 1],
      [0.2, 0.1], // inconsistent input: at least once below every time
    ]) {
      const x = courseSplit(set({ n: 7, tries: 3, always: a, ever: e }))!;
      expect(x.always + x.sometimes + x.never).toBe(7);
      expect(Math.min(x.always, x.sometimes, x.never)).toBeGreaterThanOrEqual(0);
    }
  });

  it("tallies a course and says it in words, clamped to its tries", () => {
    expect(courseTally(course({ tries: 5, finished: 3 }))).toEqual({ finished: 3, tries: 5 });
    expect(courseTally(course({ tries: 5, finished: 9 }))).toEqual({ finished: 5, tries: 5 });
    expect(tallyWords({ finished: 3, tries: 5 })).toBe("3 of 5 tries");
  });

  it("explains that the outcome and the replay are the first try", () => {
    const tip = courseTriesTip(course({ tries: 5, finished: 3, result: result(false) }), { finished: 3, tries: 5 });
    expect(tip).toContain("3 of 5 tries reached the goal");
    expect(tip).toContain("first try");
    expect(tip).not.toMatch(/[–—]| - /);
  });

  it("scores a list of saved courses as the share of tries", () => {
    const one = courseListScore([course({ result: result(true) }), course({ result: result(false) })])!;
    expect(one).toEqual({ share: 0.5, words: "1 of 2 courses", tries: 1 });
    const many = courseListScore([course({ tries: 5, finished: 5 }), course({ tries: 5, finished: 2 })])!;
    expect(many.share).toBeCloseTo(0.7);
    expect(many.words).toBe("of 5 tries on each of 2 courses");
    expect(courseListScore([])).toBeNull();
  });
});

describe("chart band", () => {
  const ev = (g: number, s: SetScore): EvalStats => ({ run_id: "r", generation: g, validation: s, validation_trained: s, validation_bins: [], practice_courses: [], test: null, test_courses: [], body: null, benchmark: null });

  it("covers only evaluations with several tries, in separate runs", () => {
    const evals = [
      ev(0, set({ completion: 0.1 })),
      ev(10, set({ completion: 0.2, tries: 1, always: 0.2, ever: 0.2 })),
      ev(20, set({ completion: 0.4, tries: 5, always: 0.3, ever: 0.5 })),
      ev(30, set({ completion: 0.5, tries: 5, always: 0.4, ever: 0.6 })),
      ev(40, set({ completion: 0.5 })),
      ev(50, set({ completion: 0.6, tries: 5, always: 0.5, ever: 0.7 })),
    ];
    const band = headlineBand(evals);
    expect(band.map((r) => r.map((p) => p.x))).toEqual([[20, 30], [50]]);
    expect(band[0][0]).toEqual({ i: 2, x: 20, lo: 0.3, hi: 0.5 });
    expect(bandAt(band, 3)).toEqual({ i: 3, x: 30, lo: 0.4, hi: 0.6 });
    expect(bandAt(band, 1)).toBeNull();
    expect(bandAt(undefined, 1)).toBeNull();
  });

  it("is empty for a session scored with one try throughout", () => {
    expect(bandRuns([set({}), set({ tries: 1 })], () => 0, (s) => s)).toEqual([]);
  });
});

describe("tries in the new-session form", () => {
  it("defaults to 5, round-trips, and stays within 1 to 16", () => {
    expect(FALLBACK_TRAIN_DEFAULTS.eval_tries).toBe(5);
    const f = toForm(FALLBACK_TRAIN_DEFAULTS);
    expect(f.numbers.eval_tries).toBe(5);
    expect(fromForm(f, FALLBACK_TRAIN_DEFAULTS).eval_tries).toBe(5);
    expect(fromForm({ ...f, numbers: { ...f.numbers, eval_tries: 9 } }, FALLBACK_TRAIN_DEFAULTS).eval_tries).toBe(9);
    expect(fromForm({ ...f, numbers: { ...f.numbers, eval_tries: 40 } }, FALLBACK_TRAIN_DEFAULTS).eval_tries).toBe(16);
    expect(fromForm({ ...f, numbers: { ...f.numbers, eval_tries: 0 } }, FALLBACK_TRAIN_DEFAULTS).eval_tries).toBe(1);
    expect(fromForm({ ...f, numbers: { ...f.numbers, eval_tries: 3.4 } }, FALLBACK_TRAIN_DEFAULTS).eval_tries).toBe(3);
    expect([EVAL_TRIES_FIELD.min, EVAL_TRIES_FIELD.max]).toEqual([1, 16]);
  });

  it("shows a session from before tries existed as one try", () => {
    const old = { ...FALLBACK_TRAIN_DEFAULTS } as Partial<typeof FALLBACK_TRAIN_DEFAULTS>;
    delete old.eval_tries;
    expect(toForm(old as typeof FALLBACK_TRAIN_DEFAULTS).numbers.eval_tries).toBe(1);
  });

  it("explains tries in plain words without dashes", () => {
    expect(EVAL_TRIES_FIELD.help).toMatch(/steadier/);
    expect(EVAL_TRIES_FIELD.help).not.toMatch(/[–—]| - /);
  });
});
