import { describe, expect, it } from "vitest";
import {
  addCapsule,
  addCircle,
  addContact,
  addJoint,
  addRangefinder,
  deleteSelection,
  dragHandle,
  duplicateSelection,
  mirrorAxisFor,
  mirrorDuplicateSelection,
  moveSelection,
  scaleRobot,
  setMotorType,
} from "./robotEdits";
import { emptyRobot } from "./robot";
import { validateRobot } from "./validate";
import { ioLayout } from "./layout";
import { presetRobots } from "../api/presets";
import type { PartShape, RobotSpec } from "../api/types";
import { capsuleRadiusHandle } from "../workspaces/build/hit";

const preset = (id: string) => presetRobots().find((r) => r.id === id) as RobotSpec;

describe("robot edits", () => {
  it("builds a valid two-wheeler from scratch", () => {
    let r = emptyRobot("t", "T");
    ({ robot: r } = addCapsule(r, { x: -0.4, y: 0.3 }, { x: 0.4, y: 0.3 }, 0.08));
    expect(r.core).toBe(1);
    ({ robot: r } = addCircle(r, { x: -0.4, y: 0.25 }, 0.2));
    ({ robot: r } = addCircle(r, { x: 0.4, y: 0.25 }, 0.2));
    ({ robot: r } = addJoint(r, 2, 1, { x: -0.4, y: 0.28 }));
    ({ robot: r } = addJoint(r, 1, 3, { x: 0.4, y: 0.28 }));
    ({ robot: r } = addRangefinder(r, 1, { x: 0.45, y: 0.3 }, -0.4, 2.5));
    ({ robot: r } = addContact(r, 2));
    // Part nearer the core becomes `a`; wheels get free spin motors.
    expect(r.joints[0]).toMatchObject({ a: 1, b: 2, limits: null, motor: { type: "spin" } });
    expect(validateRobot(r)).toEqual([]);
    expect(ioLayout(r).inputs).toHaveLength(10 + 6 + 2);
    // JSON round-trip is exact.
    expect(JSON.parse(JSON.stringify(r))).toEqual(r);
  });

  it("bone joints default to a servo with limits", () => {
    let r = emptyRobot("t", "T");
    ({ robot: r } = addCapsule(r, { x: 0, y: 0 }, { x: 0, y: 1 }, 0.1));
    ({ robot: r } = addCapsule(r, { x: 0, y: 1 }, { x: 1, y: 1 }, 0.1));
    ({ robot: r } = addJoint(r, 1, 2, { x: 0, y: 1 }));
    expect(r.joints[0].motor.type).toBe("servo");
    expect(r.joints[0].limits).not.toBeNull();
    r = setMotorType(r, 1, "spin");
    expect(r.joints[0].motor).toEqual({ type: "spin", max_torque: 100, max_speed: 8 });
    r = setMotorType({ ...r, joints: [{ ...r.joints[0], limits: null }] }, 1, "servo");
    expect(r.joints[0].limits).not.toBeNull();
  });

  it("moves parts with their sensors and joint anchors, from the gesture base", () => {
    const base = preset("rover");
    const r = moveSelection(base, ["part:1"], { x: 1, y: 0.5 });
    expect(r.parts[0].shape).toMatchObject({ a: { x: 0.55, y: 0.8 }, b: { x: 1.45, y: 0.8 } });
    expect(r.parts[1]).toBe(base.parts[1]);
    expect(r.joints[0].anchor).toEqual({ x: 0.55, y: 0.75 });
    expect((r.sensors[0] as { origin: unknown }).origin).toEqual({ x: 1.55, y: 0.85 });
  });

  it("drags a knee and keeps the shin attached", () => {
    const base = preset("biped");
    const r = dragHandle(base, 2, "b", { x: -0.3, y: 0.5 });
    expect(r.parts[1].shape).toMatchObject({ b: { x: -0.3, y: 0.5 } });
    expect(r.parts[2].shape).toMatchObject({ a: { x: -0.3, y: 0.5 }, b: { x: -0.16, y: 0.08 } });
    expect(r.joints[1].anchor).toEqual({ x: -0.3, y: 0.5 });
    // Hip unchanged.
    expect(r.joints[0].anchor).toEqual({ x: 0, y: 0.95 });
    const unlinked = dragHandle(base, 2, "b", { x: -0.3, y: 0.5 }, false);
    expect(unlinked.parts[2]).toBe(base.parts[2]);
  });

  it("carries a wheel hinged at the dragged end", () => {
    let r = emptyRobot("t", "T");
    ({ robot: r } = addCapsule(r, { x: 0, y: 1 }, { x: 0, y: 0.2 }, 0.05));
    ({ robot: r } = addCircle(r, { x: 0, y: 0.2 }, 0.2));
    ({ robot: r } = addJoint(r, 1, 2, { x: 0, y: 0.2 }));
    const out = dragHandle(r, 1, "b", { x: 0.3, y: 0.1 });
    expect(out.parts[1].shape).toMatchObject({ center: { x: 0.3, y: 0.1 } });
    expect(out.joints[0].anchor).toEqual({ x: 0.3, y: 0.1 });
  });

  it("deletes parts with their joints and sensors and keeps order", () => {
    const r = deleteSelection(preset("biped"), ["part:3", "sensor:2"]);
    expect(r.parts.map((p) => p.id)).toEqual([1, 2, 4, 5]);
    expect(r.joints.map((j) => j.id)).toEqual([1, 3, 4]);
    expect(r.sensors.map((s) => s.id)).toEqual([1, 3, 5]);
    const noCore = deleteSelection(preset("biped"), ["part:1"]);
    expect(noCore.core).toBe(2);
  });

  it("duplicates with fresh ids appended at the end", () => {
    const base = preset("biped");
    const { robot, selection } = duplicateSelection(base, ["part:2", "part:3"], { x: 1, y: 0 });
    expect(robot.parts.map((p) => p.id)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(robot.joints.map((j) => [j.id, j.a, j.b])).toContainEqual([5, 6, 7]); // knee copied, hip not
    expect(robot.joints).toHaveLength(5);
    expect(robot.sensors.at(-1)).toMatchObject({ type: "contact", id: 6, part: 7 });
    expect(selection).toEqual(["part:6", "part:7", "joint:5"]);
  });

  it("mirror-duplicates a leg across the core axis", () => {
    const base = preset("biped");
    const keys = ["part:2", "part:3"];
    const axis = mirrorAxisFor(base, keys);
    expect(axis).toBe(0);
    const { robot } = mirrorDuplicateSelection(base, keys, axis);
    const thigh = robot.parts[5];
    expect(thigh.shape).toMatchObject({ a: { x: 0, y: 0.95 }, b: { x: 0.12, y: 0.52 } });
    const hip = robot.joints[4];
    expect(hip).toMatchObject({ a: 1, b: 6, anchor: { x: 0, y: 0.95 }, limits: { min: -1, max: 1 } });
    const knee = robot.joints[5];
    expect(knee.limits).toEqual({ min: -0.2, max: 1.6 });
    expect(validateRobot(robot)).toEqual([]);
  });

  it("mirrors rangefinder angles", () => {
    const base = preset("rover");
    const { robot } = mirrorDuplicateSelection(base, ["sensor:2"], 0);
    const s = robot.sensors.at(-1)!;
    expect(s).toMatchObject({ type: "rangefinder", part: 1, origin: { x: -0.55, y: 0.35 } });
    expect((s as { angle: number }).angle).toBeCloseTo(Math.PI + 0.5 - 2 * Math.PI);
  });

  it("scales a robot", () => {
    const r = scaleRobot(preset("rover"), 2);
    expect(r.parts[1].shape).toMatchObject({ center: { x: -0.9, y: 0.5 }, radius: 0.5 });
    expect((r.sensors[0] as { range: number }).range).toBe(6);
  });
  it("drags a bone's thickness handle to set its radius", () => {
    const r: RobotSpec = {
      id: "t", name: "t", core: 1, joints: [], sensors: [],
      parts: [{ id: 1, shape: { type: "capsule", a: { x: 0, y: 0 }, b: { x: 1, y: 0 }, radius: 0.05 }, density: 50, friction: 0.8, fragile: false }],
    };
    const s = r.parts[0].shape as Extract<PartShape, { type: "capsule" }>;
    expect(capsuleRadiusHandle(s)).toEqual({ x: 0.5, y: 0.05 });
    const out = dragHandle(r, 1, "radius", { x: 0.3, y: -0.12 });
    expect(out.parts[0].shape.radius).toBeCloseTo(0.12);
    expect((out.parts[0].shape as typeof s).a).toEqual({ x: 0, y: 0 }); // ends unchanged
    expect(dragHandle(r, 1, "radius", { x: 0.5, y: 0 }).parts[0].shape.radius).toBe(0.01); // clamped to the minimum
  });
});
