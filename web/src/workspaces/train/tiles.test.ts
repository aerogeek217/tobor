import { describe, expect, it } from "vitest";
import type { CourseScore, EpisodeResult, RobotSpec, RunDetail, RunSummary } from "../../api/types";
import { batchFor, generationOnScreen, shortOutcome, shortTileLine, tileResult, type Batch } from "./tiles";
import { trainPickFor } from "./trainSelection";
import { startingDifficulty } from "./courseChoice";
import { thumbScales } from "../../components/thumbs";

const res = (reached: boolean): EpisodeResult => ({ end: reached ? "reached" : "fell", reached, secs: 9.5, progress: reached ? 1 : 0.4 }) as EpisodeResult;
const score = (course_id: string, reached: boolean, tries = 5, finished = 3): CourseScore => ({ course_id, name: course_id, difficulty: null, result: res(reached), tries, finished });

/** A brain with saved generations up to 80 and evaluations at 40 and 80. */
const detail = (id: string, at40: CourseScore[], practice: CourseScore[], test: CourseScore[]) =>
  ({
    summary: { id, last_checkpoint: 80 },
    evals: [
      { generation: 40, practice_courses: at40, test_courses: [] },
      { generation: 80, practice_courses: practice, test_courses: test },
    ],
  }) as unknown as RunDetail;

const batch = (sessionId: string, generation: number | null, rows: Batch["rows"], running = false, following = false): Batch => ({ running, rows, generation, sessionId, following });

describe("a course tile shows the result of the brain on screen, at the generation on screen", () => {
  const d = detail("b1", [score("flat-run", false, 5, 1)], [score("flat-run", true)], [score("ledges", false, 5, 0)]);

  it("following the newest: the latest evaluation, practised or held out", () => {
    expect(tileResult("flat-run", d, null, null)).toMatchObject({ kind: "result", source: "evaluation", finished: 3, tries: 5, generation: 80 });
    expect(tileResult("ledges", d, null, null)).toMatchObject({ kind: "result", finished: 0 });
    expect(tileResult("rolling-hills", d, null, null)).toBeNull();
    expect(tileResult("flat-run", null, null, null)).toBeNull();
  });

  it("holding an earlier generation: the evaluation Lab shows for it", () => {
    expect(tileResult("flat-run", d, 60, null)).toMatchObject({ source: "evaluation", finished: 1, generation: 40 });
    // No evaluation measured that course then.
    expect(tileResult("ledges", d, 60, null)).toBeNull();
  });

  it("Try them all first, when it was run for this brain and the generation on screen", () => {
    const newest = batch("b1", 80, [
      { courseId: "flat-run", name: "Flat", result: res(false), error: null },
      { courseId: "ledges", name: "Ledges", result: null, error: null },
      { courseId: "hills", name: "Hills", result: null, error: "Not connected to the server." },
    ], true);
    expect(tileResult("flat-run", d, null, newest)).toMatchObject({ kind: "result", source: "try", tries: 1, finished: 0, generation: 80 });
    expect(tileResult("ledges", d, null, newest)).toEqual({ kind: "pending" });
    expect(tileResult("hills", d, null, newest)).toEqual({ kind: "failed", error: "Not connected to the server." });
    // Holding generation 80 is the same generation.
    expect(tileResult("flat-run", d, 80, newest)).toMatchObject({ source: "try" });
  });

  it("another generation on screen: back to the evaluation, until it comes back", () => {
    const at80 = batch("b1", 80, [{ courseId: "flat-run", name: "Flat", result: res(false), error: null }]);
    expect(tileResult("flat-run", d, 40, at80)).toMatchObject({ source: "evaluation", generation: 40 });
    const at40 = batch("b1", 40, [{ courseId: "flat-run", name: "Flat", result: res(true), error: null }]);
    expect(tileResult("flat-run", d, 40, at40)).toMatchObject({ source: "try", generation: 40, finished: 1 });
    expect(tileResult("flat-run", d, null, at40)).toMatchObject({ source: "evaluation", generation: 80 });
  });

  it("run while following the newest: it stays while training saves newer generations", () => {
    const followed = batch("b1", 80, [{ courseId: "flat-run", name: "Flat", result: res(false), error: null }], false, true);
    // Training went on: the newest saved generation is now 120.
    const later = { ...d, summary: { ...d.summary, last_checkpoint: 120 } } as RunDetail;
    expect(tileResult("flat-run", later, null, followed)).toMatchObject({ source: "try", generation: 80 });
    // Holding another generation hides it; holding its own shows it.
    expect(tileResult("flat-run", later, 40, followed)).toMatchObject({ source: "evaluation", generation: 40 });
    expect(tileResult("flat-run", later, 80, followed)).toMatchObject({ source: "try", generation: 80 });
    // One run while holding generation 80 does not stay once the newest is followed again.
    const heldAt80 = batch("b1", 80, [{ courseId: "flat-run", name: "Flat", result: res(false), error: null }]);
    expect(batchFor(heldAt80, later, null)).toBeNull();
  });

  it("never another brain's", () => {
    const other = batch("b2", 80, [{ courseId: "flat-run", name: "Flat", result: res(false), error: null }]);
    expect(tileResult("flat-run", d, null, other)).toMatchObject({ source: "evaluation" });
    expect(batchFor(other, d, null)).toBeNull();
  });

  it("the generation on screen is the one held, else the newest saved", () => {
    expect(generationOnScreen(d, 40)).toBe(40);
    expect(generationOnScreen(d, null)).toBe(80);
  });
});

describe("random terrain starts at the brain's practice difficulty", () => {
  it("or 0.3 when it practises on no generated terrain", () => {
    const run = (perGen: number, difficulty: number) => ({ config: { courses_per_gen: perGen }, summary: { difficulty } }) as unknown as RunDetail;
    expect(startingDifficulty(run(8, 0.4567))).toBe(0.46);
    expect(startingDifficulty(run(0, 0.9))).toBe(0.3);
    expect(startingDifficulty(null)).toBe(0.3);
  });
});

describe("a tile's result in short", () => {
  const r = (end: EpisodeResult["end"], progress: number, secs = 8.12) => ({ end, reached: end === "reached", secs, progress }) as EpisodeResult;

  it("names the end and the time or the share of the way", () => {
    expect(shortOutcome(r("reached", 1))).toBe("Goal · 8.1 s");
    expect(shortOutcome(r("stalled", 0.66))).toBe("Stuck · 66%");
    expect(shortOutcome(r("fell", 0.07))).toBe("Fell · 7%");
    expect(shortOutcome(r("time_up", 0.5))).toBe("Time · 50%");
    expect(shortOutcome(r("out_of_bounds", 0.2))).toBe("Off · 20%");
  });

  it("puts finished/tries in front when it comes from an evaluation with several tries", () => {
    expect(shortTileLine({ kind: "result", result: r("reached", 1), source: "evaluation", finished: 4, tries: 5, generation: 80 })).toBe("4/5 Goal · 8.1 s");
    expect(shortTileLine({ kind: "result", result: r("fell", 0.07), source: "try", finished: 0, tries: 1, generation: 7 })).toBe("Fell · 7%");
    expect(shortTileLine({ kind: "pending" })).toBe("…");
    expect(shortTileLine({ kind: "failed", error: "x" })).toBe("failed");
  });

  it("always fits a tile: never longer than 18 characters", () => {
    for (const end of ["reached", "fell", "stalled", "time_up", "out_of_bounds"] as const) {
      const line = shortTileLine({ kind: "result", result: r(end, 1, 299.99), source: "evaluation", finished: 16, tries: 16, generation: 1 });
      expect(line.length).toBeLessThanOrEqual(18);
    }
    expect(shortOutcome(r("reached", 1, 123.4))).toBe("Goal · 123 s");
  });
});

describe("course thumbnails", () => {
  it("stretch heights to fill the drawing, at most `stretch` times", () => {
    // 100 m long, 4 m of climb, in 200 × 40: width-limited at 2 px/m, heights up to 10 px/m.
    expect(thumbScales(100, 4, 200, 40, 6)).toEqual({ sx: 2, sy: 10 });
    // Nearly flat ground stays nearly flat: capped at 6 × 2.
    expect(thumbScales(100, 0.05, 200, 40, 6)).toEqual({ sx: 2, sy: 12 });
    // A tall course is height-limited and not stretched.
    const t = thumbScales(10, 20, 200, 40, 6);
    expect(t.sy).toBe(t.sx);
  });
});

const run = (p: Partial<RunSummary>): RunSummary => ({ id: "x", robot_id: "rover", status: "stopped", generation: 10, created_at: 1, robot_current: true, search: null, ...p }) as RunSummary;
const robots = [{ id: "rover" }, { id: "dog" }] as RobotSpec[];

describe("the chosen brain follows the brain on screen", () => {
  const older = run({ id: "older", created_at: 1 });
  const newest = run({ id: "newest", created_at: 5 });
  const dogs = run({ id: "dogs", robot_id: "dog", created_at: 3 });
  const gone = run({ id: "gone", robot_id: "deleted-robot", created_at: 4 });
  const runs = [older, newest, dogs, gone];

  it("an older brain of its robot is remembered; the default is remembered as default", () => {
    expect(trainPickFor(older, { robotId: "rover", brainId: null }, robots, runs)).toEqual({ robotId: "rover", brainId: "older" });
    expect(trainPickFor(newest, { robotId: "rover", brainId: "older" }, robots, runs)).toEqual({ robotId: "rover", brainId: null });
  });

  it("another library robot's brain brings its robot along", () => {
    expect(trainPickFor(dogs, { robotId: "rover", brainId: null }, robots, runs)).toEqual({ robotId: "dog", brainId: null });
  });

  it("a brain of a robot no longer in the library keeps the chosen robot", () => {
    expect(trainPickFor(gone, { robotId: "rover", brainId: null }, robots, runs)).toEqual({ robotId: "rover", brainId: "gone" });
  });

  it("a body of a body search changes nothing", () => {
    const body = run({ id: "body", search: { search: "s1", body: 2 } as RunSummary["search"] });
    const pick = { robotId: "rover", brainId: "older" };
    expect(trainPickFor(body, pick, robots, runs)).toBe(pick);
  });
});
