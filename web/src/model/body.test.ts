import { describe, expect, it } from "vitest";
import type { BodyTuning, RobotSpec } from "../api/types";
import { presetRobots } from "../api/presets";
import { bodyStats, bodyValues, estimateBodyPlan, FALLBACK_BODY_DEFAULTS, loopParts, mirrorMaps, mirrorPairs, motorPower } from "./body";
import { compareBodies, formatAmount, percentText, statLines, turnText } from "./bodyCompare";
import { robotMass } from "./robot";
import { morph, runValues, tunedRun } from "../../mock/morph";

const preset = (id: string) => presetRobots().find((r) => r.id === id)!;
const tuning = (p: Partial<BodyTuning> = {}): BodyTuning => ({ ...FALLBACK_BODY_DEFAULTS, budget: { ...FALLBACK_BODY_DEFAULTS.budget }, ...p });
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T;

describe("mirror pairs", () => {
  it("pairs the biped's legs across the core's centre line", () => {
    expect(mirrorPairs(preset("biped"))).toEqual([
      [2, 4],
      [3, 5],
    ]);
  });
  it("pairs the rover's wheels and leaves the chassis alone", () => {
    expect(mirrorPairs(preset("rover"))).toEqual([[2, 3]]);
  });
  it("needs the same density", () => {
    const r = clone(preset("rover"));
    r.parts[2].density += 1;
    expect(mirrorPairs(r)).toEqual([]);
  });
  it("pairs joints and sensors along with their parts", () => {
    const b = preset("biped");
    const m = mirrorMaps(b, mirrorPairs(b));
    expect(m.joints.get(1)).toBe(3);
    expect(m.joints.get(2)).toBe(4);
    expect(m.sensors.get(4)).toBe(5);
    expect(m.sensors.has(1)).toBe(false);
  });
});

describe("closed loops", () => {
  it("finds no loop in a tree", () => {
    expect(loopParts(preset("biped"))).toEqual([]);
  });
  it("finds the parts of a loop", () => {
    const r = clone(preset("biped"));
    // Join the two feet: core-2-3 and core-4-5 now close a loop through 3-5.
    r.joints.push({ id: 9, a: 3, b: 5, anchor: { x: 0, y: 0.08 }, limits: null, motor: { type: "passive", stiffness: 0, damping: 0 } });
    expect(loopParts(r)).toEqual([1, 2, 3, 4, 5]);
  });
});

describe("the values a tuning tunes", () => {
  it("counts the biped's values with and without mirror pairs", () => {
    const b = preset("biped");
    // parts: 3 units × (length, thickness, density); joints: 2 units × (torque, speed, min, max); 3 rangefinders × 2.
    expect(estimateBodyPlan(b, tuning()).values).toBe(9 + 8 + 6);
    expect(estimateBodyPlan(b, tuning({ mirror: false })).values).toBe(15 + 16 + 6);
    expect(estimateBodyPlan(b, tuning({ mirror: false })).pairs).toEqual([]);
  });
  it("leaves out switched-off kinds and locked things (a locked part locks its pair)", () => {
    const b = preset("biped");
    expect(bodyValues(b, tuning({ lengths: false, radii: false, densities: false, motors: false, joint_limits: false, sensors: false }))).toEqual([]);
    const locked = bodyValues(b, tuning({ locked_parts: [2], locked_joints: [], locked_sensors: [1] }));
    const partKinds = ["length", "radius", "density"];
    expect(locked.some((v) => partKinds.includes(v.kind) && (v.ids.includes(2) || v.ids.includes(4)))).toBe(false);
    expect(locked.some((v) => partKinds.includes(v.kind) && v.ids.includes(3))).toBe(true);
    expect(locked.filter((v) => v.kind === "sensor_range")).toHaveLength(2);
  });
  it("reports the design's size", () => {
    const r = preset("rover");
    const s = bodyStats(r);
    expect(s.mass).toBeCloseTo(robotMass(r));
    expect(s.power).toBeCloseTo(motorPower(r));
    expect(s.width).toBeGreaterThan(0);
    expect(estimateBodyPlan(r, tuning()).design).toEqual(s);
  });
});

describe("comparing a tuned body with its design", () => {
  it("lists changes in plain words, largest first", () => {
    const d = preset("rover");
    const b = clone(d);
    const wheel = b.parts.find((p) => p.id === 2)!;
    wheel.shape.radius *= 0.92;
    const chassis = b.parts.find((p) => p.id === 1)!;
    if (chassis.shape.type === "capsule") chassis.shape.b = { x: chassis.shape.b.x + 0.9 * 0.14, y: chassis.shape.b.y };
    const j = b.joints[0];
    if (j.motor.type !== "passive") j.motor = { ...j.motor, max_torque: j.motor.max_torque * 1.1 };
    const c = compareBodies(d, b);
    expect(c.map((x) => `${x.label} ${x.amount}`)).toEqual([`bone 1 length +14 %`, `joint ${j.id} torque +10 %`, `wheel 2 radius −8 %`]);
  });
  it("finds nothing when the body is the design", () => {
    expect(compareBodies(preset("dog"), preset("dog"))).toEqual([]);
  });
  it("words directions and amounts", () => {
    expect(percentText(1.14)).toBe("+14 %");
    expect(percentText(0.92)).toBe("−8 %");
    expect(percentText(1.001)).toBe("0 %");
    expect(turnText(0.1)).toBe("+6°");
    expect(formatAmount(27.34)).toBe("27.3");
    expect(formatAmount(0.923)).toBe("0.92");
  });
  it("puts each number against its limit", () => {
    const d = { mass: 10, width: 1, height: 2, power: 100, change: 0 };
    const b = { mass: 11, width: 1.1, height: 2, power: 90, change: 0.3 };
    const [mass, width, , power] = statLines(d, b, { size: 1.2, mass: 1.2, power: 1 });
    expect(mass.min).toBeCloseTo(10 / 1.2);
    expect(mass.max).toBeCloseTo(12);
    expect(mass.amount).toBe("+10 %");
    expect(width.max).toBeCloseTo(1.2);
    expect(power.max).toBe(100);
    expect(power.amount).toBe("−10 %");
  });
});

describe("mock bodies", () => {
  it("all-zero values give back the design", () => {
    const d = preset("biped");
    const t = tuning();
    const v = runValues(d, t);
    const b = morph(d, t, v, v.map(() => 0));
    expect(compareBodies(d, b)).toEqual([]);
  });
  it("keep ids, parts, joints and sensors, stay mirrored and inside the budgets", () => {
    const d: RobotSpec = preset("biped");
    const t = tuning();
    const run = tunedRun(d, t, 7)!;
    for (const g of [10, 100, 300]) {
      for (const member of [0, 3]) {
        const b = run.body(g, member);
        expect(b.parts.map((p) => [p.id, p.shape.type])).toEqual(d.parts.map((p) => [p.id, p.shape.type]));
        expect(b.joints.map((j) => [j.id, j.a, j.b, j.motor.type])).toEqual(d.joints.map((j) => [j.id, j.a, j.b, j.motor.type]));
        expect(b.sensors.map((s) => [s.id, s.type, s.part])).toEqual(d.sensors.map((s) => [s.id, s.type, s.part]));
        const s = bodyStats(b);
        const ds = bodyStats(d);
        expect(s.width).toBeLessThanOrEqual(ds.width * t.budget.size + 1e-6);
        expect(s.height).toBeLessThanOrEqual(ds.height * t.budget.size + 1e-6);
        expect(s.mass).toBeLessThanOrEqual(ds.mass * t.budget.mass + 1e-6);
        expect(s.mass).toBeGreaterThanOrEqual(ds.mass / t.budget.mass - 1e-6);
        expect(s.power).toBeLessThanOrEqual(ds.power * t.budget.power + 1e-6);
        const r2 = b.parts.find((p) => p.id === 2)!.shape.radius;
        const r4 = b.parts.find((p) => p.id === 4)!.shape.radius;
        expect(r2).toBeCloseTo(r4);
      }
    }
    // Drifts away from the design over the generations; variations differ.
    expect(run.stats(300).change).toBeGreaterThan(run.stats(10).change);
    expect(compareBodies(run.body(100, 0), run.body(100, 1)).length).toBeGreaterThan(0);
  });
});
