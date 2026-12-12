import { describe, expect, it } from "vitest";
import type { BrainSnapshot, EvalStats, GenStats, RunDetail, RunSummary, TrainConfig } from "../../api/types";
import { encodeTrajectory, decodeTrajectory } from "../../api/trajectory";
import { presetRobots } from "../../api/presets";
import { ioLayout } from "../../model/layout";
import {
  ADVANCED_FIELDS,
  FALLBACK_TRAIN_DEFAULTS,
  brainSummary,
  fromForm,
  paramCount,
  parseHidden,
  toForm,
  validateForm,
} from "./configForm";
import { applyEval, applyGen, applyRunUpdate, binLabel, difficultyBins, evalAt, formatFactor, fromDetail, gaitQuality, headlineValidation, mergeByGeneration, mergeDetail, nearestCheckpoint, realTimeFactor, upsertSummary } from "./runModel";
import { decimate, generationDomain, linearScale, markNear, nearestIndex, niceTicks, paddedExtent, settingsChangedText } from "./chartMath";
import { PlaybackClock, END_HOLD_SECS, angleDelta, frameBlend, interpolateExtra, interpolateMovers, interpolatePose, lerpAngle, replayDuration, scheduleMovers } from "./playback";
import { trailingMean } from "./Charts";
import { brainGeometry, edgesOfNode, hitNode, layerOffsets, sensorReadingsFromActivations, strongestEdges } from "./brainLayout";

// ------------------------------------------------------------------ fixtures

const summary = (p: Partial<RunSummary> = {}): RunSummary => ({
  id: "r1",
  robot_id: "rover",
  robot_name: "Rover",
  status: "running",
  generation: 0,
  created_at: 1000,
  elapsed_secs: 0,
  difficulty: 0,
  last_checkpoint: null,
  validation_completion: null,
  test_completion: null,
  champion_completion: null,
  robot_current: true,
  tunes_body: false,
  search: null,
  benchmark: null,
  settings_changes: 0,
  learner: "evolution",
  ...p,
});

const gen = (g: number, p: Partial<GenStats> = {}): GenStats => ({
  run_id: "r1",
  generation: g,
  elapsed_secs: g * 2,
  fitness_best: g,
  fitness_mean: g / 2,
  fitness_median: g / 2,
  champion_fitness: g * 0.8,
  champion_completion: Math.min(1, g / 100),
  population_completion: 0,
  difficulty: 0.1,
  episodes: 100,
  sim_steps: 1e5,
  steps_per_sec: 4e5,
  sim_secs: 600,
  ...p,
});

/** The new score fields as a history from before tries wrote them. */
const OLD = { tries: 0, always: 0, ever: 0 };

const ev = (g: number): EvalStats => ({
  run_id: "r1",
  generation: g,
  validation: { n: 10, completion: g / 200, progress: 0.5, ...OLD },
  validation_trained: { n: 4, completion: g / 100, progress: 0.6, ...OLD },
  validation_bins: [],
  practice_courses: [],
  test: null,
  test_courses: [],
  body: null,
  benchmark: null,
});

const rover = presetRobots().find((r) => r.id === "rover")!;

const detail = (p: Partial<RunDetail> = {}): RunDetail => ({
  summary: summary({ generation: 3 }),
  config: FALLBACK_TRAIN_DEFAULTS,
  robot: rover,
  body: null,
  layout: ioLayout(rover),
  gens: [gen(0), gen(1), gen(2)],
  evals: [ev(0)],
  checkpoints: [0],
  config_changes: [],
  ...p,
});

// ------------------------------------------------------------------ config form

describe("config form", () => {
  it("round-trips TrainConfig through the form unchanged", () => {
    const c: TrainConfig = {
      ...FALLBACK_TRAIN_DEFAULTS,
      seed: 77,
      brain: { hidden: [64, 16, 8], clock_hz: 2.25 },
      terrain: { ...FALLBACK_TRAIN_DEFAULTS.terrain, features: ["flat", "gap", "stairs"], auto_curriculum: false, start_difficulty: 0.3 },
      use_library_courses: false,
      fitness: { finish_bonus: 2, speed_bonus: 0.1, effort_penalty: 0.2, fall_penalty: 0.4, posture_penalty: 0, slip_penalty: 3.5, smoothness_penalty: 0.25 },
      max_episode_secs: 90,
      min_avg_speed: 0,
    };
    // The client always names its practice courses (here: none, no library given).
    expect(fromForm(toForm(c), FALLBACK_TRAIN_DEFAULTS)).toEqual({ ...c, practice_courses: [], terrain: { ...c.terrain, features: ["flat", "stairs", "gap"] } });
    const explicit: TrainConfig = { ...FALLBACK_TRAIN_DEFAULTS, practice_courses: ["flat-run"], use_library_courses: true };
    expect(fromForm(toForm(explicit), FALLBACK_TRAIN_DEFAULTS)).toEqual(explicit);
  });

  it("sends the ticked saved courses always, and 0 generated courses when generated terrain is off", () => {
    const lib = [
      { id: "flat-run", role: "train" },
      { id: "ledges", role: "test" },
      { id: "hills", role: "train" },
    ];
    // Defaults tick the courses whose role is "train" (legacy config: practice_courses null).
    const f = toForm(FALLBACK_TRAIN_DEFAULTS, lib);
    expect(f.practiceCourses).toEqual(["flat-run", "hills"]);
    expect(f.generatedTerrain).toBe(true);
    expect(fromForm(f, FALLBACK_TRAIN_DEFAULTS).practice_courses).toEqual(["flat-run", "hills"]);
    // Saved courses only.
    const only = { ...f, generatedTerrain: false, practiceCourses: ["ledges"] };
    const c = fromForm(only, FALLBACK_TRAIN_DEFAULTS);
    expect(c.courses_per_gen).toBe(0);
    expect(c.practice_courses).toEqual(["ledges"]);
    // Round trip keeps a count to switch generated terrain back on with.
    const back = toForm(c, lib);
    expect(back.generatedTerrain).toBe(false);
    expect(back.practiceCourses).toEqual(["ledges"]);
    expect(back.numbers.courses_per_gen).toBeGreaterThan(0);
    // Nothing to practise on is rejected.
    expect(validateForm({ ...only, practiceCourses: [] }).map((p) => p.field)).toContain("practice");
    // Generated terrain with nothing ticked is fine and sends an empty list.
    expect(fromForm({ ...f, practiceCourses: [] }, FALLBACK_TRAIN_DEFAULTS).practice_courses).toEqual([]);
  });

  it("covers every numeric field it shows", () => {
    const f = toForm(FALLBACK_TRAIN_DEFAULTS);
    for (const d of ADVANCED_FIELDS) expect(Number.isFinite(f.numbers[d.key])).toBe(true);
  });

  it("edits flow into the config, rounding integer fields", () => {
    const f = toForm(FALLBACK_TRAIN_DEFAULTS);
    f.numbers.eval_every = 4.6;
    f.numbers.clock_hz = 2;
    f.hidden = "16 x 16";
    const c = fromForm(f, FALLBACK_TRAIN_DEFAULTS);
    expect(c.eval_every).toBe(5);
    expect(c.brain.clock_hz).toBe(2);
    expect(c.brain.hidden).toEqual([16, 16]);
  });

  it("parses hidden layers and validates", () => {
    expect(parseHidden("")).toEqual([]);
    expect(parseHidden("32,32")).toEqual([32, 32]);
    expect(parseHidden("32, abc")).toBeNull();
    expect(parseHidden("0")).toBeNull();
    const f = toForm(FALLBACK_TRAIN_DEFAULTS);
    expect(validateForm(f)).toEqual([]);
    f.hidden = "q";
    expect(validateForm(f).map((p) => p.field)).toEqual(["hidden"]);
    expect(() => fromForm(f, FALLBACK_TRAIN_DEFAULTS)).toThrow();
  });

  it("counts brain parameters like BrainSpec::param_count", () => {
    expect(paramCount({ hidden: [32, 32], clock_hz: 1.5 }, 10, 2)).toBe(10 * 32 + 32 + 32 * 32 + 32 + 32 * 2 + 2);
    expect(paramCount({ hidden: [], clock_hz: 0 }, 4, 3)).toBe(15);
    const s = brainSummary({ hidden: [8], clock_hz: 1.5 }, ioLayout(rover));
    expect(s.sizes).toEqual([ioLayout(rover).inputs.length, 8, 2]);
  });
});

// ------------------------------------------------------------------ run reducers

describe("run reducers", () => {
  it("merges history by generation, incoming wins, sorted", () => {
    const a = [gen(0), gen(1), gen(2)];
    expect(mergeByGeneration(a, [gen(3), gen(4)]).map((g) => g.generation)).toEqual([0, 1, 2, 3, 4]);
    const m = mergeByGeneration(a, [gen(1, { fitness_best: 99 }), gen(5)]);
    expect(m.map((g) => g.generation)).toEqual([0, 1, 2, 5]);
    expect(m[1].fitness_best).toBe(99);
    expect(mergeByGeneration([], [gen(2), gen(0), gen(2)]).map((g) => g.generation)).toEqual([0, 2]);
  });

  it("applies live Gen / Eval / RunUpdate and ignores other runs", () => {
    let d = fromDetail(detail());
    d = applyGen(d, gen(3));
    expect(d.detail.gens).toHaveLength(4);
    // A generation number is the count completed: summary.generation == latest GenStats.generation.
    expect(d.detail.summary.generation).toBe(3);
    const same = applyGen(d, gen(9, { run_id: "other" }));
    expect(same).toBe(d);
    d = applyEval(d, ev(3));
    expect(d.detail.evals.map((e) => e.generation)).toEqual([0, 3]);
    d = applyRunUpdate(d, summary({ generation: 10, status: "paused", last_checkpoint: 10 }));
    expect(d.detail.summary.status).toBe("paused");
    expect(d.detail.checkpoints).toEqual([0, 10]);
    expect(d.version).toBeGreaterThan(3);
  });

  it("adopts a fetched RunDetail as the truth (e.g. rolled back after a server crash)", () => {
    // We held 0..2 plus live 3..5; the server crashed and came back rolled back to 2, stopped.
    let d = fromDetail(detail());
    for (const g of [3, 4, 5]) d = applyGen(d, gen(g));
    const fetched = detail({ summary: summary({ generation: 2, status: "stopped", last_checkpoint: 2 }), gens: [0, 1, 2].map((g) => gen(g)), checkpoints: [0, 2] });
    const merged = mergeDetail(d, fetched);
    expect(merged.detail.gens.map((g) => g.generation)).toEqual([0, 1, 2]);
    expect(merged.detail.summary.status).toBe("stopped");
    expect(merged.detail.summary.generation).toBe(2);
    expect(merged.version).toBeGreaterThan(d.version);
  });

  it("upserts summaries newest first and finds nearest checkpoints", () => {
    let list = upsertSummary([], summary({ id: "a", created_at: 1 }));
    list = upsertSummary(list, summary({ id: "b", created_at: 5 }));
    list = upsertSummary(list, summary({ id: "a", created_at: 1, status: "stopped" }));
    expect(list.map((r) => r.id)).toEqual(["b", "a"]);
    expect(list[1].status).toBe("stopped");
    expect(nearestCheckpoint([0, 10, 20], 14)).toBe(10);
    expect(nearestCheckpoint([0, 10, 20], 16)).toBe(20);
    expect(nearestCheckpoint([], 3)).toBeNull();
  });
});

// ------------------------------------------------------------------ generalisation & gait readouts

describe("generalisation and gait readouts", () => {
  it("uses trained-range validation as the headline, falling back for old histories", () => {
    const e = ev(50);
    expect(headlineValidation(e)).toEqual({ score: e.validation_trained, trainedRange: true });
    const old = { ...e, validation_trained: { n: 0, completion: 0, progress: 0, ...OLD } };
    expect(headlineValidation(old)).toEqual({ score: e.validation, trainedRange: false });
    // Histories written before the field existed may lack it entirely.
    const older = { ...e } as Partial<EvalStats>;
    delete older.validation_trained;
    expect(headlineValidation(older as EvalStats).trainedRange).toBe(false);
  });

  it("splits validation into four difficulty bins, or reports none for old histories", () => {
    const e = { ...ev(10), validation_bins: [8, 8, 8, 8].map((n, i) => ({ n, completion: [1, 0.75, 0.25, 0][i], progress: 0.5, ...OLD })) };
    const bins = difficultyBins(e, 1)!;
    expect(bins.map((b) => `${b.done}/${b.total}`)).toEqual(["8/8", "6/8", "2/8", "0/8"]);
    expect(bins.map(binLabel)).toEqual(["8/8", "6/8", "2/8", "0/8"]);
    // Several tries: the share of tries, which need not be a whole number of courses.
    const several = { ...e, validation_bins: e.validation_bins.map((b, i) => ({ ...b, completion: [1, 0.7, 0.33, 0][i], tries: 5, always: 0, ever: 0 })) };
    expect(difficultyBins(several, 1)!.map(binLabel)).toEqual(["100%", "70%", "33%", "0%"]);
    expect(bins[1].lo).toBeCloseTo(0.25);
    expect(bins[3].hi).toBeCloseTo(1);
    expect(difficultyBins(ev(10), 1)).toBeNull();
    expect(evalAt([ev(0), ev(10), ev(20)], 15)!.generation).toBe(10);
    expect(evalAt([ev(0), ev(10)], null)!.generation).toBe(10);
  });

  it("computes × real time from sim_secs and elapsed time, hiding it for old data", () => {
    const gs = [0, 1, 2, 3, 4, 5].map((g) => gen(g, { elapsed_secs: g * 2, sim_secs: 600 }));
    expect(realTimeFactor(gs)).toBeCloseTo(300); // 600 sim s per 2 wall s
    expect(realTimeFactor(gs.map((g) => ({ ...g, sim_secs: 0 })))).toBeNull();
    expect(realTimeFactor([gen(1)])).toBeNull();
    expect(formatFactor(300)).toBe("300×");
    expect(formatFactor(2500)).toBe("2.5k×");
  });

  it("turns gait measures into higher-is-better percentages", () => {
    const r = { end: "reached" as const, reached: true, progress: 1, secs: 9, effort: 0.2, final_x: 0, final_y: 0, posture: 0.1, slip: 0.25, action_change: 0 };
    expect(gaitQuality(r)).toEqual({ upright: 0.9, grip: 0.75, smooth: 1 });
  });
});

// ------------------------------------------------------------------ charts

describe("chart maths", () => {
  it("scales and inverts, and survives a one-point domain", () => {
    const s = linearScale([0, 10], [0, 100]);
    expect(s(5)).toBe(50);
    expect(s.invert(25)).toBe(2.5);
    const d = linearScale([3, 3], [0, 100]);
    expect(d(3)).toBe(50);
    expect(generationDomain(0)).toEqual([0, 1]);
    expect(generationDomain(500)).toEqual([0, 500]);
  });

  it("makes nice ticks", () => {
    expect(niceTicks(0, 1, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(niceTicks(0, 1234, 4)).toEqual([0, 500, 1000]);
    expect(niceTicks(2, 2)).toEqual([2]);
    const [lo, hi] = paddedExtent([1, 1]);
    expect(lo).toBeLessThan(1);
    expect(hi).toBeGreaterThan(1);
  });

  it("decimates long series keeping extremes, leaves short ones alone", () => {
    const n = 10000;
    const ys = Array.from({ length: n }, (_, i) => Math.sin(i / 50));
    ys[5000] = 50; // spike
    const idx = decimate(n, (i) => i, (i) => ys[i], 0, n - 1, 200);
    expect(idx.length).toBeLessThan(1000);
    expect(idx).toContain(5000);
    expect(idx[0]).toBe(0);
    expect(idx[idx.length - 1]).toBe(n - 1);
    for (let k = 1; k < idx.length; k++) expect(idx[k]).toBeGreaterThan(idx[k - 1]);
    expect(decimate(3, (i) => i, (i) => i, 0, 2, 200)).toEqual([0, 1, 2]);
    expect(decimate(0, (i) => i, (i) => i, 0, 1, 200)).toEqual([]);
  });

  it("smooths with a window that grows with the run and never lags short runs", () => {
    expect(trailingMean([0, 0.5, 1, 1])).toEqual([0, 0.5, 1, 1]); // short run: raw
    const long = [...new Array(100).fill(0), ...new Array(100).fill(1)];
    const m = trailingMean(long);
    expect(m[100]).toBeCloseTo(1 / 8); // window 8 at 200 points
    expect(m[107]).toBe(1);
  });

  it("finds the nearest point", () => {
    const xs = [0, 10, 20, 30];
    expect(nearestIndex(4, (i) => xs[i], 14)).toBe(1);
    expect(nearestIndex(4, (i) => xs[i], 16)).toBe(2);
    expect(nearestIndex(4, (i) => xs[i], -5)).toBe(0);
    expect(nearestIndex(4, (i) => xs[i], 99)).toBe(3);
    expect(nearestIndex(0, (i) => xs[i], 1)).toBe(-1);
  });
});

// ------------------------------------------------------------------ playback

function traj(frames: number[][], extra = 0) {
  // One robot, one part per triple in each frame.
  const nParts = (frames[0].length - extra) / 3;
  return decodeTrajectory(encodeTrajectory({ id: 1, nRobots: 1, nParts, nFrames: frames.length, extra, fps: 60, kind: 0 }, frames.flat()));
}

describe("playback", () => {
  it("interpolates each robot's own moving parts, holding after its last valid frame", () => {
    // 2 robots, 1 part, 1 moving part, 1 extra; 3 frames at 60 fps.
    const frame = (r: number, f: number) => [r, f, 0, 10 * r + f, 100 * r, f * 0.5, 7];
    const data = [0, 1].flatMap((r) => [0, 1, 2].flatMap((f) => frame(r, f)));
    const t = decodeTrajectory(encodeTrajectory({ id: 1, nRobots: 2, nParts: 1, nFrames: 3, extra: 1, fps: 60, kind: 0, nMovers: 1 }, data));
    const m0 = interpolateMovers(t, 0, 0.5 / 60, 3);
    expect(Array.from(m0)).toEqual([0.5, 0, 0.25]);
    const m1 = interpolateMovers(t, 1, 1.5 / 60, 3);
    expect(m1[0]).toBeCloseTo(11.5, 5);
    expect(m1[1]).toBe(100);
    // Past the valid count (2 frames) it holds frame 1.
    expect(Array.from(interpolateMovers(t, 1, 5, 2))).toEqual([11, 100, 0.5]);
    // The pose and the extras are unaffected by the moving parts in between.
    expect(Array.from(interpolatePose(t, 1, 1 / 60, 3))).toEqual([1, 1, 0]);
    expect(Array.from(interpolateExtra(t, 1, 1 / 60, 3))).toEqual([7]);
  });
  it("keeps sliding and turning parts on the clock past the end of an attempt", () => {
    const bar = { type: "capsule" as const, a: { x: 4, y: 1 }, b: { x: 6, y: 1 }, radius: 0.05 };
    const movers = [
      { id: 1, shape: bar, friction: 1, motion: { type: "slide" as const, travel: { x: 3, y: 0.5 }, period: 6 } },
      { id: 2, shape: bar, friction: 1, motion: { type: "loose" as const, density: 50 } },
      { id: 3, shape: bar, friction: 1, motion: { type: "turn" as const, pivot: { x: 5, y: 1 }, speed: 0.5 } },
    ];
    // Frozen frames: everything where it was when the attempt ended.
    const pose = new Float32Array([0.1, 0.2, 0, 7, 8, 0.3, 0.4, 0.5, 0.6]);
    scheduleMovers(pose, movers, false, 3); // half a period: the platform is fully across
    expect(pose[0]).toBeCloseTo(3, 5);
    expect(pose[1]).toBeCloseTo(0.5, 5);
    expect(pose[2]).toBe(0);
    expect(Array.from(pose.slice(3, 6))).toEqual([7, 8, Math.fround(0.3)]); // loose: untouched
    expect(pose[8]).toBeCloseTo(1.5, 5); // turned 0.5 rad/s for 3 s
    // Mirrored replay: the schedule of the mirrored part (travel and turn flip).
    const m = new Float32Array(9);
    scheduleMovers(m, movers, true, 3);
    expect(m[0]).toBeCloseTo(-3, 5);
    expect(m[1]).toBeCloseTo(0.5, 5);
    expect(m[8]).toBeCloseTo(-1.5, 5);
  });
  it("wraps angles the short way", () => {
    expect(angleDelta(3.1, -3.1)).toBeCloseTo(2 * Math.PI - 6.2, 6);
    expect(angleDelta(-3.1, 3.1)).toBeCloseTo(-(2 * Math.PI - 6.2), 6);
    expect(lerpAngle(3.1, -3.1, 0.5)).toBeCloseTo(Math.PI, 2);
    expect(angleDelta(0, 7 * Math.PI)).toBeCloseTo(Math.PI, 6);
  });

  it("blends frames and clamps to the valid count", () => {
    expect(frameBlend(0.5 / 60, 60, 10)).toEqual({ i0: 0, i1: 1, a: 0.5 });
    expect(frameBlend(100, 60, 10)).toEqual({ i0: 9, i1: 9, a: 0 });
    expect(frameBlend(1, 60, 1)).toEqual({ i0: 0, i1: 0, a: 0 });
  });

  it("interpolates poses, including across the ±π seam", () => {
    const t = traj([
      [0, 0, 3.0],
      [1, 2, -3.0],
      [5, 5, 0],
    ]);
    const p = interpolatePose(t, 0, 0.5 / 60, 3);
    expect(p[0]).toBeCloseTo(0.5);
    expect(p[1]).toBeCloseTo(1);
    // 3.0 -> -3.0 the short way passes through π, not 0.
    expect(Math.abs(p[2])).toBeGreaterThan(3.0);
    // Beyond the valid count the last valid frame holds (frame 1 here).
    const held = interpolatePose(t, 0, 10, 2);
    expect(held[0]).toBeCloseTo(1);
    // Reuses the output buffer.
    const buf = new Float32Array(3);
    expect(interpolatePose(t, 0, 0, 3, buf)).toBe(buf);
  });

  it("uses the replay's own frame rate (30 fps swarms)", () => {
    const frames = [
      [0, 0, 0],
      [1, 0, 0],
      [2, 0, 0],
    ];
    const t30 = decodeTrajectory(encodeTrajectory({ id: 1, nRobots: 1, nParts: 1, nFrames: 3, extra: 0, fps: 30, kind: 0 }, frames.flat()));
    // Halfway between frames 0 and 1 is 1/60 s at 30 fps.
    expect(interpolatePose(t30, 0, 1 / 60, 3)[0]).toBeCloseTo(0.5);
    expect(interpolatePose(t30, 0, 2 / 30, 3)[0]).toBeCloseTo(2);
    expect(frameBlend(1 / 30, 30, 3)).toEqual({ i0: 1, i1: 2, a: 0 });
    expect(replayDuration([3], 30)).toBeCloseTo(2 / 30);
    expect(t30.frameAt(1 / 30)).toBe(1);
  });

  it("interpolates the activation block", () => {
    const t = traj(
      [
        [0, 0, 0, -1, 1],
        [0, 0, 0, 1, 0],
      ],
      2,
    );
    const e = interpolateExtra(t, 0, 0.25 / 60, 2);
    expect(e[0]).toBeCloseTo(-0.5);
    expect(e[1]).toBeCloseTo(0.75);
  });

  it("runs a clock with speed, end hold, loop and one-shot end", () => {
    const c = new PlaybackClock();
    c.reset(1);
    c.speed = 2;
    expect(c.tick(0.2)).toBeNull();
    expect(c.t).toBeCloseTo(0.4);
    c.tick(0.2);
    c.tick(0.2);
    expect(c.atEnd).toBe(true);
    // Holds at the end before looping.
    let r = null;
    for (let i = 0; i < 20 && r === null; i++) r = c.tick(0.1);
    expect(r).toBe("looped");
    expect(c.t).toBe(0);
    c.loop = false;
    c.seek(1);
    const results: Array<string | null> = [];
    for (let i = 0; i < Math.ceil(END_HOLD_SECS / 0.1) + 5; i++) results.push(c.tick(0.1));
    expect(results.filter((x) => x === "ended")).toHaveLength(1);
    c.toggle(); // pause at the end
    expect(c.playing).toBe(false);
    expect(c.t).toBe(1);
    c.toggle(); // play again: restarts from the beginning
    expect(c.playing).toBe(true);
    expect(c.t).toBe(0);
    expect(replayDuration([61, 31], 60)).toBe(1);
  });
});

// ------------------------------------------------------------------ brain view

describe("brain layout", () => {
  const layout = ioLayout(rover, { hidden: [4], clock_hz: 1.5 });
  const sizes = [layout.inputs.length, 4, layout.outputs.length];
  const nParams = sizes[0] * 4 + 4 + 4 * sizes[2] + sizes[2];
  const params = Array.from({ length: nParams }, (_, i) => ((i * 37) % 11) / 10 - 0.5);
  const snap: BrainSnapshot = { spec: { hidden: [4], clock_hz: 1.5 }, layout, params };

  it("maps every neuron to its activation slot in layer order", () => {
    const g = brainGeometry(snap, { width: 300, height: 300, left: 60, right: 50 });
    expect(g.sizes).toEqual(sizes);
    expect(g.nodes).toHaveLength(sizes[0] + 4 + sizes[2]);
    expect(g.nodes.map((n) => n.act)).toEqual(g.nodes.map((_, i) => i));
    expect(g.nActivations).toBe(g.nodes.length);
    expect(g.layerStart).toEqual([0, sizes[0], sizes[0] + 4]);
    // Columns left to right inside the box.
    expect(g.nodes[0].x).toBe(60);
    expect(g.nodes.at(-1)!.x).toBe(250);
    // Nodes stay inside the box vertically.
    for (const n of g.nodes) {
      expect(n.y).toBeGreaterThan(0);
      expect(n.y).toBeLessThan(300);
    }
  });

  it("labels inputs by group and outputs by motor, with robot targets", () => {
    const g = brainGeometry(snap, { width: 300, height: 300, left: 60, right: 50 });
    expect(g.groups.map((x) => x.label)).toEqual(["core", "goal", "clock", "joint 1", "joint 2", "ray 1", "ray 2", "ray 3"]);
    const ray = g.nodes.find((n) => n.label === "ray 2 · proximity")!;
    expect(ray.target).toBe("sensor:2");
    const out = g.nodes.slice(g.layerStart[2]);
    expect(out.map((n) => n.short)).toEqual(["j1 speed", "j2 speed"]);
    expect(out[0].target).toBe("joint:1");
    // Groups are separated by a larger gap than rows within a group.
    const core = g.nodes.slice(0, 5);
    const pitch = core[1].y - core[0].y;
    expect(g.nodes[5].y - g.nodes[4].y).toBeGreaterThan(pitch * 1.5);
  });

  it("keeps the strongest weights per node and exposes all on hover", () => {
    const offs = layerOffsets(sizes);
    expect(offs[1].w).toBe(sizes[0] * 4 + 4);
    const g = brainGeometry(snap, { width: 300, height: 300, left: 60, right: 50 }, 2);
    expect(g.edges).toHaveLength(2 * (4 + sizes[2]));
    // Each kept edge is among the top-2 |w| of its target's row.
    const e0 = strongestEdges(params, sizes, g.layerStart, 1)[0];
    const row = Array.from({ length: sizes[0] }, (_, i) => Math.abs(params[i]));
    expect(Math.abs(e0.w)).toBe(Math.max(...row));
    const hidden0 = g.layerStart[1];
    expect(edgesOfNode(params, g, hidden0)).toHaveLength(sizes[0] + sizes[2]);
    expect(hitNode(g, g.nodes[3].x + 1, g.nodes[3].y)).toBe(3);
    expect(hitNode(g, -100, -100)).toBe(-1);
  });

  it("reads sensor values out of the activation block", () => {
    const acts = new Float32Array(sizes[0] + 4 + sizes[2]);
    const rayIdx = layout.inputs.findIndex((l) => l.group === "rangefinder" && l.target === 3);
    acts[rayIdx] = 0.7;
    const m = sensorReadingsFromActivations(layout.inputs, acts);
    expect(m.get(3)).toBeCloseTo(0.7);
    expect(m.size).toBe(3);
  });
});

describe("marks of a settings change on a brain's charts", () => {
  it("finds the change near the pointer and says what it means", () => {
    expect(markNear([40, 120], 41, 3)).toBe(40);
    expect(markNear([40, 120], 118, 3)).toBe(120);
    expect(markNear([40, 120], 80, 3)).toBeNull();
    expect(markNear([40, 43], 42, 3)).toBe(43);
    expect(markNear([], 10, 5)).toBeNull();
    expect(settingsChangedText(150)).toBe("Settings changed after brain 150: scores before and after can be on different courses.");
  });
});
