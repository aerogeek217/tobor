import { describe, expect, it } from "vitest";
import { hasErrors, validateCourse, validateRobot } from "./validate";
import { presetCourses, presetRobots } from "../api/presets";
import type { Motion, MoverShape, RobotSpec } from "../api/types";

const preset = (id: string) => presetRobots().find((r) => r.id === id) as RobotSpec;
const errors = (r: RobotSpec) => validateRobot(r).filter((i) => i.severity === "error");

describe("validation port", () => {
  it("accepts every preset without errors or hints", () => {
    for (const r of presetRobots()) expect(validateRobot(r)).toEqual([]);
    for (const c of presetCourses()) expect(validateCourse(c)).toEqual([]);
  });
  it("flags an empty robot", () => {
    const issues = validateRobot({ id: "x", name: "x", parts: [], joints: [], sensors: [], core: 0 });
    expect(issues).toEqual([{ severity: "error", target: { type: "robot" }, message: "The robot has no parts." }]);
  });
  it("requires connectivity to the core", () => {
    const r = preset("biped");
    r.joints = r.joints.filter((j) => j.id !== 2); // drop the left knee
    const e = errors(r);
    expect(e).toHaveLength(1);
    expect(e[0].target).toEqual({ type: "part", id: 3 });
  });
  it("servo needs limits; limits need min ≤ 0 ≤ max", () => {
    const r = preset("biped");
    r.joints[0].limits = null;
    r.joints[1].limits = { min: 0.1, max: 0.5 };
    const e = errors(r);
    expect(e.map((i) => [i.target, i.message])).toEqual([
      [{ type: "joint", id: 1 }, "A servo needs angle limits."],
      [{ type: "joint", id: 2 }, "Angle limits must satisfy min ≤ 0 ≤ max and span a non-zero range."],
    ]);
  });
  it("applies the clamps from limits.rs", () => {
    const r = preset("rover");
    r.parts[0].shape.radius = 6;
    r.parts[1].density = 0.5;
    r.parts[2].friction = 5;
    r.joints[0].motor = { type: "spin", max_torque: 0, max_speed: 100 };
    (r.sensors[0] as { range: number }).range = 31;
    const msgs = errors(r).map((i) => i.message);
    expect(msgs).toContain("Radius must be between 0.01 and 5 m.");
    expect(msgs).toContain("Density must be between 1 and 2000 kg/m².");
    expect(msgs).toContain("Friction must be between 0 and 4.");
    expect(msgs).toContain("Motor torque must be above 0 and at most 20000 N·m.");
    expect(msgs).toContain("Motor speed must be above 0 and at most 60 rad/s.");
    expect(msgs).toContain("Rangefinder range must be above 0 and at most 30 m.");
  });
  it("warns about missing motors and rangefinders", () => {
    const r = preset("rover");
    r.joints.forEach((j) => (j.motor = { type: "passive", stiffness: 0, damping: 0 }));
    r.sensors = [];
    const w = validateRobot(r).filter((i) => i.severity === "warning").map((i) => i.message);
    expect(w).toEqual([
      "No motors: the brain has nothing to control.",
      "No rangefinders: the robot cannot see the terrain ahead.",
    ]);
    expect(hasErrors(validateRobot(r))).toBe(false);
  });
  it("hints when a hinge is outside its parts", () => {
    const r = preset("biped");
    r.joints[0].anchor = { x: 3, y: 3 };
    const i = validateRobot(r);
    expect(i).toHaveLength(1);
    expect(i[0].hint).toBe(true);
    expect(validateRobot(r, { hints: false })).toEqual([]);
  });
  it("keeps hinges and rangefinders within the robot's extent", () => {
    const messages = (edit: (r: RobotSpec) => void) => {
      const r = preset("rover");
      edit(r);
      return errors(r).map((i) => [i.target, i.message]);
    };
    const origin = (r: RobotSpec, at: { x: number; y: number }) => {
      const s = r.sensors[0];
      if (s.type === "rangefinder") s.origin = at;
    };
    const joint = [{ type: "joint", id: 1 }, "Joint anchor is not a valid position."];
    const sensor = [{ type: "sensor", id: 1 }, "Rangefinder position or direction is not valid."];
    // As far as a part may be: fine. Farther is not a place on the robot.
    expect(messages((r) => (r.joints[0].anchor = { x: -20, y: 20 }))).toEqual([]);
    expect(messages((r) => origin(r, { x: 20, y: -20 }))).toEqual([]);
    expect(messages((r) => (r.joints[0].anchor = { x: 1e30, y: 0 }))).toEqual([joint]);
    expect(messages((r) => (r.joints[0].anchor = { x: 0, y: -20.5 }))).toEqual([joint]);
    expect(messages((r) => origin(r, { x: 0, y: 1e30 }))).toEqual([sensor]);
    expect(messages((r) => origin(r, { x: -20.5, y: 0 }))).toEqual([sensor]);
  });
  it("keeps a moving part in range wherever it goes", () => {
    const c = presetCourses().find((p) => (p.movers ?? []).length > 0)!;
    const messages = (shape: MoverShape, motion: Motion) =>
      validateCourse({ ...c, movers: [{ id: 1, friction: 1, shape, motion }] }).map((i) => i.message);
    const bar = (x0: number, x1: number): MoverShape => ({ type: "capsule", a: { x: x0, y: 1 }, b: { x: x1, y: 1 }, radius: 0.05 });
    const slide = (dx: number): Motion => ({ type: "slide", travel: { x: dx, y: 0 }, period: 60 });
    const turn = (x: number): Motion => ({ type: "turn", pivot: { x, y: 1 }, speed: 0.01 });
    const hinge = (x: number): Motion => ({ type: "hinge", pivot: { x, y: 1 }, density: 100, limits: null, damping: 0 });
    // A slide takes all of the part along, not only its first point.
    expect(messages(bar(1990, 1999), slide(1))).toEqual([]);
    expect(messages(bar(1990, 1999), slide(5))).toEqual(["Moving part 1: where it travels to is out of range."]);
    // A part on a pivot goes all the way round it.
    expect(messages(bar(0, 2), turn(1000))).toEqual([]);
    expect(messages(bar(0, 2), turn(1498))).toEqual(["Moving part 1: where it turns to is out of range."]);
    expect(messages(bar(0, 2), hinge(1000))).toEqual([]);
    expect(messages(bar(0, 2), hinge(1498))).toEqual(["Moving part 1: where it swings to is out of range."]);
    const crate: MoverShape = { type: "box", center: { x: 0, y: 1 }, half: { x: 1, y: 1 }, angle: 0, radius: 0.05 };
    expect(messages(crate, hinge(1000))).toEqual(["Moving part 1: where it swings to is out of range."]);
    expect(messages(crate, hinge(999))).toEqual([]);
    // A pivot that is itself out of range is reported as that, once.
    expect(messages(bar(0, 2), turn(2500))).toEqual(["Moving part 1: its pivot is out of range."]);
  });
  it("validates courses", () => {
    const c = presetCourses()[0];
    expect(validateCourse({ ...c, terrain: [] }).map((i) => i.message)).toEqual(["The course has no terrain."]);
    expect(validateCourse({ ...c, goal: { ...c.start } }).map((i) => i.message)).toContain(
      "The start and goal are too close together.",
    );
    expect(validateCourse({ ...c, goal_radius: 20 }).map((i) => i.message)).toContain(
      "Goal radius must be between 0.05 and 10 m.",
    );
    // The goal is a disc: what counts is the way from the start to its edge.
    const goalAt = (d: number, r: number) =>
      validateCourse({ ...c, goal: { x: c.start.x + d, y: c.start.y }, goal_radius: r }).map((i) => i.message);
    const inside = "The start is inside the goal or within 0.5 m of it.";
    expect(goalAt(0.5, 10)).toEqual([inside]);
    expect(goalAt(10.4, 10)).toEqual([inside]);
    expect(goalAt(10.5, 10)).toEqual([]);
    expect(goalAt(0.4, 0.05)).toEqual(["The start and goal are too close together."]);
    expect(goalAt(5, Number.NaN)).toEqual(["Goal radius must be between 0.05 and 10 m."]);
    expect(validateCourse({ ...c, terrain: [{ points: [{ x: 0, y: 0 }] }] }).map((i) => i.message)).toContain(
      "A terrain line needs at least two points.",
    );
  });
});
