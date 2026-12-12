import { describe, expect, it } from "vitest";
import { hasErrors, validateCourse, validateRobot } from "./validate";
import { presetCourses, presetRobots } from "../api/presets";
import type { RobotSpec } from "../api/types";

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
