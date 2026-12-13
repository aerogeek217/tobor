import { describe, expect, it } from "vitest";
import type { BodyVariant, EndReason, EpisodeResult, EvalStats, SetScore, VariantScore } from "../../api/types";
import { playDetails, searchBodyFacts, type BodyFacts, type DetailGroup, type DetailRow } from "./playDetails";

const set = (p: Partial<SetScore>): SetScore => ({ n: 32, completion: 0.5, progress: 0.5, tries: 5, always: 0.5, ever: 0.75, ...p });
const ev = (g: number, p: Partial<EvalStats> = {}): EvalStats => ({
  run_id: "r",
  generation: g,
  validation: set({ n: 40 }),
  validation_trained: set({ n: 20 }),
  validation_bins: [],
  practice_courses: [],
  test: null,
  test_courses: [],
  body: null,
  benchmark: set({}),
  ...p,
});
const score = (round: number, completion: number, rank: number): VariantScore => ({ round, generations: round * 50, score: set({ completion }), rank });
const variant = (p: Partial<BodyVariant>): BodyVariant => ({
  id: 0,
  parent: null,
  born: 0,
  changes: [],
  retired: null,
  removed: false,
  restored: null,
  generations: 0,
  stats: { mass: 18, width: 1.25, height: 0.6, power: 4000, change: 0 },
  parts: 9,
  joints: 8,
  sensors: 4,
  scores: [],
  ...p,
});
const result = (end: EndReason, p: Partial<EpisodeResult> = {}): EpisodeResult => ({
  end,
  reached: end === "reached",
  progress: end === "reached" ? 1 : 0.64,
  secs: 12.34,
  effort: 0,
  final_x: 0,
  final_y: 0,
  posture: 0.1,
  slip: 0.4,
  action_change: 0.7,
  ...p,
});

const rover: BodyFacts = { name: "Rover", parts: 5, hinges: 4, sensors: 2, stats: { mass: 12.5, width: 1.2, height: 0.48 }, change: null, rank: null };
const brain = { generation: 550, elapsedSecs: 3725, benchmark: 0.98, evals: [ev(500)] };

const rows = (groups: DetailGroup[], key: DetailGroup["key"]): Record<string, string> => {
  const g = groups.find((x) => x.key === key);
  if (!g || !("rows" in g)) throw new Error(`no ${key} rows`);
  return Object.fromEntries(g.rows.map((r: DetailRow) => [r.label, r.value]));
};

describe("Play's Details palette", () => {
  it("a robot with one body and a brain: Body, Brain and Test courses", () => {
    const g = playDetails({ body: rover, brain, ended: null });
    expect(g.map((x) => x.title)).toEqual(["Body", "Brain", "Test courses"]);
    expect(rows(g, "body")).toEqual({ name: "Rover", parts: "5", hinges: "4", sensors: "2", mass: "12.5 kg", size: "1.20 × 0.48 m" });
    expect(rows(g, "brain")).toEqual({ generations: "550", "training time": "1:02:05", "standard test": "31.4 of 32" });
    const t = g.find((x) => x.key === "tests");
    expect(t && "split" in t ? t.split : null).toEqual({ always: 16, sometimes: 8, never: 8, n: 32, source: "standard", tries: 5 });
  });

  it("a changed body in a search: its change and its place in its latest comparison", () => {
    const variants = [
      variant({ id: 0, scores: [score(1, 0.5, 3), score(2, 0.6, 4)] }),
      variant({ id: 3, parent: 0, born: 1, changes: [{ type: "add_sensor", sensor: 4, part: 0 }], scores: [score(2, 0.98, 1)], sensors: 5 }),
      variant({ id: 1, retired: 2, scores: [score(1, 0.4, 4), score(2, 0.3, 6)] }),
      variant({ id: 2, scores: [score(1, 0.7, 1), score(2, 0.7, 2)] }),
      variant({ id: 4, scores: [score(2, 0.65, 3)] }),
      variant({ id: 5, removed: true, scores: [score(1, 0.6, 2), score(2, 0.62, 5)] }),
      variant({ id: 6, born: 2 }),
    ];
    const facts = searchBodyFacts("Rover", variants[1], variants, 32);
    expect(facts).toMatchObject({ name: "Body 3", change: "sensor added", rank: { round: 2, place: 1, of: 6, score: "31.4 of 32" } });
    const g = playDetails({ body: facts, brain, ended: null });
    const b = g.find((x) => x.key === "body");
    expect(b && "rows" in b ? b.rows.map((r) => r.label) : []).toEqual(["name", "change", "round 2", "parts", "hinges", "sensors", "mass", "size"]);
    expect(rows(g, "body")).toMatchObject({ name: "Body 3", change: "sensor added", "round 2": "1st of 6 · 31.4 of 32", sensors: "5", mass: "18.0 kg", size: "1.25 × 0.60 m" });

    // The starting design is the robot: its name, no change; a new body has no place yet.
    expect(searchBodyFacts("Rover", variants[0], variants, 32)).toMatchObject({ name: "Rover", change: null, rank: { place: 4, of: 6 } });
    expect(searchBodyFacts("Rover", variants[6], variants, 32)).toMatchObject({ name: "Body 6", change: "unchanged", rank: null });
  });

  it("no standard test yet: a dash", () => {
    expect(rows(playDetails({ body: rover, brain: { ...brain, benchmark: null }, ended: null }), "brain")["standard test"]).toBe("—");
    expect(rows(playDetails({ body: rover, brain: { ...brain, benchmark: undefined }, ended: null }), "brain")["standard test"]).toBe("—");
  });

  it("no evaluation yet: Test courses has no split", () => {
    const t = playDetails({ body: rover, brain: { ...brain, evals: [] }, ended: null }).find((x) => x.key === "tests");
    expect(t && "split" in t ? t.split : "missing").toBeNull();
  });

  it("a robot without a brain: Body only", () => {
    expect(playDetails({ body: rover, brain: null, ended: result("fell") }).map((x) => x.key)).toEqual(["body"]);
  });

  it("while the attempt plays: no This attempt", () => {
    expect(playDetails({ body: rover, brain, ended: null }).some((x) => x.key === "attempt")).toBe(false);
  });

  it("reached the goal: the result, the time and the gait", () => {
    const g = playDetails({ body: rover, brain, ended: result("reached") });
    expect(g.at(-1)?.title).toBe("This attempt");
    expect(rows(g, "attempt")).toEqual({ result: "Reached the goal", time: "12.3 s", body: "upright", feet: "slide a little", motors: "jerky" });
  });

  it.each([
    ["fell", "Fell over"],
    ["stalled", "Got stuck"],
    ["time_up", "Ran out of time"],
    ["out_of_bounds", "Left the course"],
  ] as const)("ended %s: why, how far and when", (end, word) => {
    const r = rows(playDetails({ body: rover, brain, ended: result(end) }), "attempt");
    expect(r).toMatchObject({ result: word, progress: "64 %", time: "12.3 s" });
    expect(Object.keys(r)).toEqual(["result", "progress", "time", "body", "feet", "motors"]);
  });

  it("an attempt recorded without gait figures: the result alone", () => {
    const old = { end: "fell", reached: false, progress: 0.2, secs: 3 } as EpisodeResult;
    expect(rows(playDetails({ body: rover, brain, ended: old }), "attempt")).toEqual({ result: "Fell over", progress: "20 %", time: "3.0 s" });
  });
});
