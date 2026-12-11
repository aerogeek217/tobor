import { describe, expect, it } from "vitest";
import type { CourseScore, EpisodeResult, RunDetail } from "../../api/types";
import { shortOutcome, shortTileLine, tileResult } from "./raceModel";
import { trainPickFor } from "../train/trainSelection";
import { thumbScales } from "../../components/thumbs";
import type { RobotSpec, RunSummary } from "../../api/types";

const res = (reached: boolean): EpisodeResult => ({ end: reached ? "reached" : "fell", reached, secs: 9.5, progress: reached ? 1 : 0.4 }) as EpisodeResult;
const score = (course_id: string, reached: boolean, tries = 5, finished = 3): CourseScore => ({ course_id, name: course_id, difficulty: null, result: res(reached), tries, finished });

const detail = (id: string, practice: CourseScore[], test: CourseScore[]) =>
  ({ summary: { id }, evals: [{ generation: 40, practice_courses: [], test_courses: [] }, { generation: 80, practice_courses: practice, test_courses: test }] }) as unknown as RunDetail;

describe("a Race tile shows the chosen brain's result", () => {
  const d = detail("b1", [score("flat-run", true)], [score("ledges", false, 5, 0)]);

  it("from its latest evaluation, practised or held out", () => {
    expect(tileResult("flat-run", "b1", null, d)).toMatchObject({ kind: "result", source: "evaluation", finished: 3, tries: 5, generation: 80 });
    expect(tileResult("ledges", "b1", null, d)).toMatchObject({ kind: "result", finished: 0 });
    expect(tileResult("rolling-hills", "b1", null, d)).toBeNull();
  });

  it("never another brain's", () => {
    expect(tileResult("flat-run", "b2", null, d)).toBeNull();
    const batch = { running: false, rows: [{ courseId: "flat-run", name: "Flat", result: res(false), error: null }], generation: 7, sessionId: "b2" };
    expect(tileResult("flat-run", "b1", batch, d)).toMatchObject({ source: "evaluation" });
  });

  it("from Try them all first, while it runs too", () => {
    const batch = {
      running: true,
      rows: [
        { courseId: "flat-run", name: "Flat", result: res(false), error: null },
        { courseId: "ledges", name: "Ledges", result: null, error: null },
        { courseId: "hills", name: "Hills", result: null, error: "Not connected to the server." },
      ],
      generation: 7,
      sessionId: "b1",
    };
    expect(tileResult("flat-run", "b1", batch, d)).toMatchObject({ kind: "result", source: "try", tries: 1, finished: 0, generation: 7 });
    expect(tileResult("ledges", "b1", batch, d)).toEqual({ kind: "pending" });
    expect(tileResult("hills", "b1", batch, d)).toEqual({ kind: "failed", error: "Not connected to the server." });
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

describe("Train's choice follows the brain on screen", () => {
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

  it("a brain of a robot no longer in the library keeps Train's robot", () => {
    expect(trainPickFor(gone, { robotId: "rover", brainId: null }, robots, runs)).toEqual({ robotId: "rover", brainId: "gone" });
  });

  it("a body of a body search changes nothing", () => {
    const body = run({ id: "body", search: { search: "s1", body: 2 } as RunSummary["search"] });
    const pick = { robotId: "rover", brainId: "older" };
    expect(trainPickFor(body, pick, robots, runs)).toBe(pick);
  });
});
