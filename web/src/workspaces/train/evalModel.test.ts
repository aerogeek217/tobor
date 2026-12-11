import { describe, expect, it } from "vitest";
import type { CourseScore, EpisodeResult, EvalStats, SetScore } from "../../api/types";
import { evalTableRows, newCourseSplit, newCoursesOverTraining } from "./evalModel";

const set = (p: Partial<SetScore>): SetScore => ({ n: 32, completion: 0.5, progress: 0.5, tries: 0, always: 0, ever: 0, ...p });
const result = (reached: boolean): EpisodeResult => ({ end: reached ? "reached" : "stalled", reached, secs: 9, progress: reached ? 1 : 0.4 }) as EpisodeResult;
const course = (p: Partial<CourseScore>): CourseScore => ({ course_id: "c", name: "C", difficulty: null, result: result(true), tries: 0, finished: 0, ...p });
const ev = (g: number, p: Partial<EvalStats> = {}): EvalStats => ({
  run_id: "r",
  generation: g,
  validation: set({ n: 40, completion: 0.25 }),
  validation_trained: set({ n: 20, completion: 0.5 }),
  validation_bins: [],
  practice_courses: [],
  test: null,
  test_courses: [],
  body: null,
  benchmark: null,
  ...p,
});

describe("every time / sometimes / never", () => {
  it("comes from the latest evaluation's standard test", () => {
    const evals = [ev(10, { benchmark: set({ n: 32, completion: 0.1, tries: 5, always: 0, ever: 0.25 }) }), ev(20, { benchmark: set({ n: 32, completion: 0.6, tries: 5, always: 0.5, ever: 0.75 }) })];
    expect(newCourseSplit(evals)).toEqual({ always: 16, sometimes: 8, never: 8, n: 32, source: "standard", tries: 5 });
  });

  it("falls back to every difficulty for a run without a standard test", () => {
    const s = newCourseSplit([ev(5, { validation: set({ n: 40, completion: 0.3, tries: 3, always: 0.25, ever: 0.5 }) })])!;
    expect(s).toEqual({ always: 10, sometimes: 10, never: 20, n: 40, source: "all", tries: 3 });
    // An empty standard test is no standard test.
    expect(newCourseSplit([ev(5, { benchmark: set({ n: 0 }) })])!.source).toBe("all");
  });

  it("with one try, sometimes is empty and the parts still add up", () => {
    const s = newCourseSplit([ev(5, { benchmark: set({ n: 32, completion: 0.5 }) })])!;
    expect(s.sometimes).toBe(0);
    expect(s.always + s.never).toBe(32);
    for (const [a, e] of [
      [0.33, 0.34],
      [0.2, 0.1],
      [0.999, 1],
    ]) {
      const x = newCourseSplit([ev(1, { benchmark: set({ n: 7, tries: 3, always: a, ever: e }) })])!;
      expect(x.always + x.sometimes + x.never).toBe(7);
      expect(Math.min(x.always, x.sometimes, x.never)).toBeGreaterThanOrEqual(0);
    }
  });

  it("is null before the first evaluation", () => {
    expect(newCourseSplit([])).toBeNull();
  });
});

describe("the latest evaluation table", () => {
  it("lists trained range, all difficulties, the standard test, held-out and practised courses", () => {
    const e = ev(30, {
      benchmark: set({ n: 32, completion: 0.5, tries: 5, always: 0.375, ever: 0.625 }),
      test: set({ n: 3, completion: 2 / 3 }),
      practice_courses: [course({ tries: 5, finished: 5 }), course({ tries: 5, finished: 2 }), course({ tries: 5, finished: 0 })],
    });
    const rows = evalTableRows(e, true);
    expect(rows.map((r) => r.key)).toEqual(["trained", "all", "standard", "held", "practised"]);
    expect(rows[2]).toEqual({ key: "standard", label: "standard test", n: 32, share: 0.5, always: 12, ever: 20 });
    expect(rows[3]).toMatchObject({ n: 3, always: 2, ever: 2 });
    expect(rows[4]).toMatchObject({ n: 3, always: 1, ever: 2 });
    expect(rows[4].share).toBeCloseTo(7 / 15);
  });

  it("leaves out the trained range without generated terrain, and a standard test equal to all difficulties", () => {
    const v = set({ n: 32, completion: 0.5, tries: 5, always: 0.25, ever: 0.75 });
    const rows = evalTableRows(ev(1, { validation: v, benchmark: { ...v } }), false);
    expect(rows.map((r) => r.key)).toEqual(["all"]);
  });

  it("scores held-out saved courses from their list when there is no set", () => {
    const rows = evalTableRows(ev(1, { test_courses: [course({ result: result(true) }), course({ result: result(false) })] }), false);
    expect(rows.find((r) => r.key === "held")).toEqual({ key: "held", label: "held-out saved", n: 2, share: 0.5, always: 1, ever: 1 });
  });
});

describe("new courses over training", () => {
  it("plots share × courses of the standard test, with every time and at least once as the band", () => {
    const d = newCoursesOverTraining([ev(0), ev(10, { benchmark: set({ n: 32, completion: 0.25, tries: 5, always: 0.125, ever: 0.375 }) })]);
    expect(d.source).toBe("standard");
    expect(d.n).toBe(32);
    expect(d.points).toEqual([{ generation: 10, value: 8, lo: 4, hi: 12 }]);
  });

  it("uses every difficulty for runs without a standard test", () => {
    const d = newCoursesOverTraining([ev(0), ev(10)]);
    expect(d.source).toBe("all");
    expect(d.points.map((p) => p.value)).toEqual([10, 10]);
  });
});
