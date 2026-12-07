import { describe, expect, it } from "vitest";
import type { ReplayHeader, RobotSpec, RunDetail } from "../../api/types";
import { presetRobots } from "../../api/presets";
import { bodyForRobot, replayBodies, shownBody } from "./bodies";
import { FALLBACK_TRAIN_DEFAULTS, fromForm, isLocked, toForm, toggleLock, validateForm } from "./configForm";
import { FALLBACK_BODY_DEFAULTS } from "../../model/body";

const rover = presetRobots().find((r) => r.id === "rover")!;
const tuned = (k: number): RobotSpec => ({ ...rover, parts: rover.parts.map((p) => ({ ...p, density: p.density * k })) });
const robotInfo = { frames: 2, fitness: 0, result: { reached: false, end: "time_up" as const, secs: 1, progress: 0.1, distance: 0, upright: 1, grip: 1, smooth: 1 } };
const header = (bodies: RobotSpec[], n = 3): Pick<ReplayHeader, "bodies" | "robots" | "run_id" | "generation"> => ({
  bodies,
  robots: Array.from({ length: n }, () => robotInfo) as unknown as ReplayHeader["robots"],
  run_id: "r1",
  generation: 40,
});

describe("the body of each robot in a replay", () => {
  it("uses the run's robot when the replay has no bodies", () => {
    expect(bodyForRobot(header([]), rover, 0)).toBe(rover);
    expect(replayBodies(header([]), rover)).toEqual([rover, rover, rover]);
  });
  it("gives every robot of a swarm its own body", () => {
    const bs = [tuned(1.1), tuned(1.2), tuned(0.9)];
    const h = header(bs);
    expect(bodyForRobot(h, rover, 1)).toBe(bs[1]);
    expect(replayBodies(h, rover)).toEqual(bs);
  });
  it("falls back to the run's robot for a body that does not match it", () => {
    const odd = { ...rover, parts: rover.parts.slice(1) };
    expect(bodyForRobot(header([odd]), rover, 0)).toBe(rover);
    expect(bodyForRobot(header([tuned(2)]), rover, 2)).toBe(rover);
  });
});

describe("the body the summary shows", () => {
  const run = (p: { tunes: boolean; body: RobotSpec | null }) =>
    ({ summary: { id: "r1", tunes_body: p.tunes } as RunDetail["summary"], robot: rover, body: p.body }) as Pick<RunDetail, "body" | "robot" | "summary">;
  it("is the replayed generation's best brain when a replay of this run is on screen", () => {
    const champ = tuned(1.3);
    expect(shownBody(run({ tunes: true, body: tuned(1.1) }), header([champ, tuned(1.5)]))).toEqual({ body: champ, generation: 40 });
  });
  it("is the newest best brain's otherwise", () => {
    const newest = tuned(1.1);
    expect(shownBody(run({ tunes: true, body: newest }), null)).toEqual({ body: newest, generation: null });
    expect(shownBody(run({ tunes: true, body: newest }), { ...header([tuned(2)]), run_id: "other" })).toEqual({ body: newest, generation: null });
  });
  it("is nothing for a fixed body", () => {
    expect(shownBody(run({ tunes: false, body: null }), header([]))).toBeNull();
  });
});

describe("Tune the body in the new-brain form", () => {
  it("is off by default and sends no body", () => {
    const f = toForm(FALLBACK_TRAIN_DEFAULTS);
    expect(f.tuneBody).toBe(false);
    expect(f.body).toEqual(FALLBACK_BODY_DEFAULTS);
    expect(fromForm(f, FALLBACK_TRAIN_DEFAULTS).body).toBeNull();
  });
  it("sends the tuning when on, and reads it back", () => {
    const f = toForm(FALLBACK_TRAIN_DEFAULTS);
    const on = { ...f, tuneBody: true, body: { ...f.body, range: 0.5, sensors: false, budget: { size: 1.5, mass: 1.1, power: 1 } } };
    const c = fromForm(on, FALLBACK_TRAIN_DEFAULTS);
    expect(c.body).toEqual(on.body);
    expect(c.body).not.toBe(on.body);
    const back = toForm(c);
    expect(back.tuneBody).toBe(true);
    expect(back.body).toEqual(on.body);
  });
  it("starts from the server's body defaults", () => {
    const d = { ...FALLBACK_BODY_DEFAULTS, range: 0.2 };
    expect(toForm(FALLBACK_TRAIN_DEFAULTS, [], d).body.range).toBe(0.2);
  });
  it("locks and unlocks, a mirror pair together", () => {
    let t = toggleLock(FALLBACK_BODY_DEFAULTS, "part", 4, 2);
    expect(t.locked_parts).toEqual([2, 4]);
    expect(isLocked(t, "part", 2)).toBe(true);
    t = toggleLock(t, "joint", 3);
    expect(t.locked_joints).toEqual([3]);
    t = toggleLock(t, "part", 2, 4);
    expect(t.locked_parts).toEqual([]);
    expect(FALLBACK_BODY_DEFAULTS.locked_parts).toEqual([]);
  });
  it("checks the range and the limits only when on", () => {
    const f = toForm(FALLBACK_TRAIN_DEFAULTS);
    const bad = { ...f, body: { ...f.body, range: 0, budget: { size: 0.5, mass: 1, power: 1 } } };
    expect(validateForm(bad)).toEqual([]);
    expect(validateForm({ ...bad, tuneBody: true }).map((p) => p.field)).toEqual(["body.range", "body.budget"]);
  });
});
