// Robot helpers: TypeScript ports of the RobotSpec / PartShape methods in
// crates/model/src/robot.rs plus editor utilities (ids, hit testing, defaults).
import type { JointSpec, MotorSpec, PartShape, PartSpec, RobotSpec, SensorSpec, Vec2 } from "../api/types";
import {
  boxInclude,
  emptyBox,
  boxIsEmpty,
  dist,
  pointCapsuleDistance,
  pointCircleDistance,
  type Box,
} from "./geometry";

export function shapeBounds(s: PartShape): Box {
  const b = emptyBox();
  if (s.type === "capsule") {
    boxInclude(b, s.a, s.radius);
    boxInclude(b, s.b, s.radius);
  } else {
    boxInclude(b, s.center, s.radius);
  }
  return b;
}

export function shapeCenter(s: PartShape): Vec2 {
  return s.type === "capsule" ? { x: (s.a.x + s.b.x) / 2, y: (s.a.y + s.b.y) / 2 } : s.center;
}

export function shapeArea(s: PartShape): number {
  if (s.type === "capsule") return dist(s.a, s.b) * 2 * s.radius + Math.PI * s.radius * s.radius;
  return Math.PI * s.radius * s.radius;
}

/** Signed distance from p to the part surface (negative inside). */
export function shapeDistance(s: PartShape, p: Vec2): number {
  return s.type === "capsule" ? pointCapsuleDistance(p, s.a, s.b, s.radius) : pointCircleDistance(p, s.center, s.radius);
}

export function robotBounds(r: RobotSpec): Box {
  const b = emptyBox();
  for (const p of r.parts) {
    const pb = shapeBounds(p.shape);
    b.minX = Math.min(b.minX, pb.minX);
    b.minY = Math.min(b.minY, pb.minY);
    b.maxX = Math.max(b.maxX, pb.maxX);
    b.maxY = Math.max(b.maxY, pb.maxY);
  }
  return b;
}

/** `RobotSpec::scale`: rest-pose height clamped to [0.1, 10]. */
export function robotScale(r: RobotSpec): number {
  const b = robotBounds(r);
  if (boxIsEmpty(b)) return 1;
  return Math.min(10, Math.max(0.1, b.maxY - b.minY));
}

export function robotMass(r: RobotSpec): number {
  return r.parts.reduce((m, p) => m + p.density * shapeArea(p.shape), 0);
}

export const isDriven = (m: MotorSpec): boolean => m.type !== "passive";
export const drivenJoints = (r: RobotSpec): JointSpec[] => r.joints.filter((j) => isDriven(j.motor));

export function nextId(items: ReadonlyArray<{ id: number }>): number {
  let m = 0;
  for (const it of items) if (it.id > m) m = it.id;
  return m + 1;
}

export const partById = (r: RobotSpec, id: number): PartSpec | undefined => r.parts.find((p) => p.id === id);
export const jointById = (r: RobotSpec, id: number): JointSpec | undefined => r.joints.find((j) => j.id === id);
export const sensorById = (r: RobotSpec, id: number): SensorSpec | undefined => r.sensors.find((s) => s.id === id);

/** Parts containing p (within `tolerance` of the surface), nearest first. */
export function partsAt(r: RobotSpec, p: Vec2, tolerance = 0): PartSpec[] {
  return r.parts
    .map((part) => ({ part, d: shapeDistance(part.shape, p) }))
    .filter((e) => e.d <= tolerance)
    .sort((a, b) => a.d - b.d)
    .map((e) => e.part);
}

/** Topmost part under p (later parts are drawn on top). */
export function topPartAt(r: RobotSpec, p: Vec2, tolerance = 0): PartSpec | undefined {
  for (let i = r.parts.length - 1; i >= 0; i--) {
    if (shapeDistance(r.parts[i].shape, p) <= tolerance) return r.parts[i];
  }
  return undefined;
}

export const DEFAULTS = {
  density: 50,
  friction: 0.8,
  wheelFriction: 1.2,
  boneRadius: 0.06,
  wheelRadius: 0.2,
  servo: { type: "servo", max_torque: 100, max_speed: 8 } as MotorSpec,
  spin: { type: "spin", max_torque: 60, max_speed: 12 } as MotorSpec,
  passive: { type: "passive", stiffness: 0, damping: 0.5 } as MotorSpec,
  limits: { min: -0.8, max: 0.8 },
  range: 3,
};

export function emptyRobot(id: string, name: string): RobotSpec {
  return { id, name, parts: [], joints: [], sensors: [], core: 0 };
}

export function newRobotId(): string {
  return "robot-" + Math.random().toString(36).slice(2, 8);
}
export function newCourseId(): string {
  return "course-" + Math.random().toString(36).slice(2, 8);
}

/** Deep clone for JSON-shaped specs. */
export function clone<T>(x: T): T {
  return JSON.parse(JSON.stringify(x)) as T;
}

/** A JSON value with object keys sorted and null or missing fields dropped, so two specs compare by content. */
function canonical(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(canonical);
  if (v && typeof v === "object") {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(v as object).sort()) {
      const x = (v as Record<string, unknown>)[k];
      if (x !== null && x !== undefined) out[k] = canonical(x);
    }
    return out;
  }
  return v;
}

/**
 * The same body: everything but the name is equal (the id, parts, joints,
 * sensors and core part). Mirrors `same_body` in crates/server/src/runs/mod.rs,
 * which decides whether saving a robot changes the body its brain was trained on.
 */
export function sameBody(a: RobotSpec, b: RobotSpec): boolean {
  return JSON.stringify(canonical({ ...a, name: "" })) === JSON.stringify(canonical({ ...b, name: "" }));
}

/** `base` if no name in `taken` is it, else "base 2", "base 3" … */
export function uniqueName(base: string, taken: readonly string[]): string {
  const used = new Set(taken.map((n) => n.trim().toLowerCase()));
  if (!used.has(base.trim().toLowerCase())) return base;
  for (let k = 2; ; k++) if (!used.has(`${base} ${k}`.toLowerCase())) return `${base} ${k}`;
}
