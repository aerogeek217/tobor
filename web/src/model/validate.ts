// Port of validate_robot / validate_course from crates/model/src/validate.rs,
// plus a few editor-only hints (marked `hint: true`) that the server does not
// check but that usually indicate a mistake.
import { boxCorners } from "./moverShape";
import type { CourseSpec, Issue, IssueTarget, RobotSpec, Vec2 } from "../api/types";
import { LIMITS as L } from "../api/types";
import { dist } from "./geometry";
import { shapeDistance } from "./robot";

export interface EditorIssue extends Issue {
  /** True for editor-only hints not enforced by the server. */
  hint?: boolean;
  /** True for issues reported by the server on save. */
  fromServer?: boolean;
  /**
   * The moving part an issue is about. Issues now target it directly
   * (`{ type: "mover", id }`); this and the message are fallbacks for issues
   * from a server that still reports them as course issues.
   */
  mover?: number;
}

const finite = (n: number) => Number.isFinite(n);
const inRange = (n: number, lo: number, hi: number) => finite(n) && n >= lo && n <= hi;
const finiteV = (p: Vec2) => finite(p.x) && finite(p.y);
/** A position in robot design space: a part's, a hinge's or a rangefinder's. */
const inRobotExtent = (p: Vec2) =>
  finiteV(p) && Math.abs(p.x) <= L.MAX_ROBOT_EXTENT && Math.abs(p.y) <= L.MAX_ROBOT_EXTENT;
const TAU = Math.PI * 2;

class Report {
  issues: EditorIssue[] = [];
  error(target: IssueTarget, message: string, mover?: number) {
    this.issues.push({ severity: "error", target, message, ...(mover !== undefined ? { mover } : {}) });
  }
  warn(target: IssueTarget, message: string, hint = false) {
    this.issues.push({ severity: "warning", target, message, ...(hint ? { hint } : {}) });
  }
}

export function validateRobot(robot: RobotSpec, opts: { hints?: boolean } = {}): EditorIssue[] {
  const r = new Report();
  const whole: IssueTarget = { type: "robot" };
  if (robot.parts.length === 0) {
    r.error(whole, "The robot has no parts.");
    return r.issues;
  }
  if (robot.parts.length > L.MAX_PARTS) r.error(whole, `Too many parts (max ${L.MAX_PARTS}).`);
  if (robot.joints.length > L.MAX_JOINTS) r.error(whole, `Too many joints (max ${L.MAX_JOINTS}).`);
  if (robot.sensors.length > L.MAX_SENSORS) r.error(whole, `Too many sensors (max ${L.MAX_SENSORS}).`);

  const partIds = new Set<number>();
  for (const p of robot.parts) {
    const t: IssueTarget = { type: "part", id: p.id };
    if (partIds.has(p.id)) r.error(t, `Duplicate part id ${p.id}.`);
    partIds.add(p.id);
    const pts = p.shape.type === "capsule" ? [p.shape.a, p.shape.b] : [p.shape.center];
    if (pts.some((q) => !inRobotExtent(q))) r.error(t, "Part position is out of range.");
    if (!inRange(p.shape.radius, L.MIN_RADIUS, L.MAX_RADIUS)) {
      r.error(t, `Radius must be between ${L.MIN_RADIUS} and ${L.MAX_RADIUS} m.`);
    }
    if (!inRange(p.density, L.MIN_DENSITY, L.MAX_DENSITY)) {
      r.error(t, `Density must be between ${L.MIN_DENSITY} and ${L.MAX_DENSITY} kg/m².`);
    }
    if (!inRange(p.friction, 0, L.MAX_FRICTION)) r.error(t, `Friction must be between 0 and ${L.MAX_FRICTION}.`);
  }
  if (!partIds.has(robot.core)) r.error(whole, "The core part does not exist.");

  const jointIds = new Set<number>();
  for (const j of robot.joints) {
    const t: IssueTarget = { type: "joint", id: j.id };
    if (jointIds.has(j.id)) r.error(t, `Duplicate joint id ${j.id}.`);
    jointIds.add(j.id);
    if (j.a === j.b) r.error(t, "A joint must connect two different parts.");
    if (!partIds.has(j.a) || !partIds.has(j.b)) r.error(t, "The joint refers to a part that does not exist.");
    if (!inRobotExtent(j.anchor)) r.error(t, "Joint anchor is not a valid position.");
    if (j.limits) {
      const { min, max } = j.limits;
      const span = max - min;
      const ok = finite(min) && finite(max) && min <= 0 && max >= 0 && span >= 0.01 && span <= 2 * TAU;
      if (!ok) r.error(t, "Angle limits must satisfy min ≤ 0 ≤ max and span a non-zero range.");
    }
    const m = j.motor;
    if (m.type === "passive") {
      if (!inRange(m.stiffness, 0, L.MAX_TORQUE) || !inRange(m.damping, 0, L.MAX_TORQUE)) {
        r.error(t, "Spring stiffness and damping must be 0 or more.");
      }
    } else {
      if (!(m.max_torque > 0 && inRange(m.max_torque, 0, L.MAX_TORQUE))) {
        r.error(t, `Motor torque must be above 0 and at most ${L.MAX_TORQUE} N·m.`);
      }
      if (!(m.max_speed > 0 && inRange(m.max_speed, 0, L.MAX_MOTOR_SPEED))) {
        r.error(t, `Motor speed must be above 0 and at most ${L.MAX_MOTOR_SPEED} rad/s.`);
      }
      if (m.type === "servo" && !j.limits) r.error(t, "A servo needs angle limits.");
    }
  }

  const sensorIds = new Set<number>();
  for (const s of robot.sensors) {
    const t: IssueTarget = { type: "sensor", id: s.id };
    if (sensorIds.has(s.id)) r.error(t, `Duplicate sensor id ${s.id}.`);
    sensorIds.add(s.id);
    if (!partIds.has(s.part)) r.error(t, "The sensor is attached to a part that does not exist.");
    if (s.type === "rangefinder") {
      if (!inRobotExtent(s.origin) || !finite(s.angle)) r.error(t, "Rangefinder position or direction is not valid.");
      if (!(s.range > 0 && inRange(s.range, 0, L.MAX_RANGE))) {
        r.error(t, `Rangefinder range must be above 0 and at most ${L.MAX_RANGE} m.`);
      }
    }
  }

  if (partIds.has(robot.core)) {
    const reached = new Set<number>([robot.core]);
    const frontier = [robot.core];
    while (frontier.length) {
      const id = frontier.pop()!;
      for (const j of robot.joints) {
        const other = j.a === id ? j.b : j.b === id ? j.a : null;
        if (other === null) continue;
        if (partIds.has(other) && !reached.has(other)) {
          reached.add(other);
          frontier.push(other);
        }
      }
    }
    for (const p of robot.parts) {
      if (!reached.has(p.id)) r.error({ type: "part", id: p.id }, "This part is not connected to the core by joints.");
    }
  }

  if (!robot.joints.some((j) => j.motor.type !== "passive")) {
    r.warn(whole, "No motors: the brain has nothing to control.");
  }
  if (!robot.sensors.some((s) => s.type === "rangefinder")) {
    r.warn(whole, "No rangefinders: the robot cannot see the terrain ahead.");
  }

  if (opts.hints !== false) {
    const parts = new Map(robot.parts.map((p) => [p.id, p]));
    for (const j of robot.joints) {
      const a = parts.get(j.a);
      const b = parts.get(j.b);
      if (!a || !b) continue;
      const slack = 0.005;
      if (shapeDistance(a.shape, j.anchor) > slack || shapeDistance(b.shape, j.anchor) > slack) {
        r.warn({ type: "joint", id: j.id }, "The hinge is not inside both parts it connects.", true);
      }
    }
    for (const s of robot.sensors) {
      const part = parts.get(s.part);
      if (part && s.type === "rangefinder" && shapeDistance(part.shape, s.origin) > 0.05) {
        r.warn({ type: "sensor", id: s.id }, "The rangefinder origin is away from its part.", true);
      }
    }
  }
  return r.issues;
}

export function validateCourse(course: CourseSpec): EditorIssue[] {
  const r = new Report();
  const t: IssueTarget = { type: "course" };
  if (course.terrain.length === 0) r.error(t, "The course has no terrain.");
  if (course.terrain.length > L.MAX_POLYLINES) r.error(t, `Too many terrain lines (max ${L.MAX_POLYLINES}).`);
  const count = course.terrain.reduce((n, pl) => n + pl.points.length, 0);
  if (count > L.MAX_COURSE_POINTS) r.error(t, `Too many terrain points (max ${L.MAX_COURSE_POINTS}).`);
  const inExtent = (p: Vec2) =>
    finiteV(p) && Math.abs(p.x) <= L.MAX_COURSE_EXTENT && Math.abs(p.y) <= L.MAX_COURSE_EXTENT;
  for (const pl of course.terrain) {
    if (pl.points.length < 2) r.error(t, "A terrain line needs at least two points.");
    if (pl.points.some((p) => !inExtent(p))) r.error(t, "A terrain point is out of range.");
  }
  if (!inExtent(course.start) || !inExtent(course.goal)) r.error(t, "The start or goal is out of range.");
  else if (dist(course.start, course.goal) < 0.5) r.error(t, "The start and goal are too close together.");
  else if (dist(course.start, course.goal) - course.goal_radius < 0.5) {
    // The goal is a disc: a robot that starts in it has arrived.
    r.error(t, "The start is inside the goal or within 0.5 m of it.");
  }
  if (!inRange(course.goal_radius, 0.05, 10)) r.error(t, "Goal radius must be between 0.05 and 10 m.");

  // Moving parts.
  const movers = course.movers ?? [];
  if (movers.length > L.MAX_MOVING_PARTS) r.error(t, `Too many moving parts (max ${L.MAX_MOVING_PARTS}).`);
  const moverIds = new Set<number>();
  for (const m of movers) {
    const what = `Moving part ${m.id}`;
    const err = (msg: string) => r.error({ type: "mover", id: m.id }, msg, m.id);
    if (moverIds.has(m.id)) err(`Duplicate moving part id ${m.id}.`);
    moverIds.add(m.id);
    const sh = m.shape;
    // A box: the centre first (a slide is checked from it), then the corners.
    // (A bad angle is reported on its own below, not as a position.)
    const pts = sh.type === "capsule" ? [sh.a, sh.b] : sh.type === "box" && finite(sh.angle) ? [sh.center, ...boxCorners(sh)] : [sh.center];
    if (pts.some((q) => !inExtent(q))) err(`${what}: its position is out of range.`);
    if (sh.type === "box") {
      // The upper limit of a box's rounding is checked against its size below.
      if (!(finite(sh.radius) && sh.radius >= L.MIN_RADIUS)) err(`${what}: the corner rounding must be at least ${L.MIN_RADIUS} m.`);
    } else if (!inRange(sh.radius, L.MIN_RADIUS, L.MAX_RADIUS)) {
      err(`${what}: radius must be between ${L.MIN_RADIUS} and ${L.MAX_RADIUS} m.`);
    }
    if (sh.type === "box") {
      if (!inRange(sh.half.x, L.MIN_RADIUS, L.MAX_RADIUS) || !inRange(sh.half.y, L.MIN_RADIUS, L.MAX_RADIUS)) {
        err(`${what}: a box must be between ${2 * L.MIN_RADIUS} and ${2 * L.MAX_RADIUS} m wide and tall.`);
      } else if (sh.radius > Math.min(sh.half.x, sh.half.y)) {
        err(`${what}: the corner rounding cannot be more than half the box's smaller side.`);
      }
      if (!finite(sh.angle)) err(`${what}: its angle is not a valid number.`);
    }
    if (!inRange(m.friction, 0, L.MAX_FRICTION)) err(`${what}: friction must be between 0 and ${L.MAX_FRICTION}.`);
    const densityOk = (d: number) => inRange(d, L.MIN_DENSITY, L.MAX_DENSITY);
    const densityMsg = `${what}: density must be between ${L.MIN_DENSITY} and ${L.MAX_DENSITY} kg/m².`;
    const mo = m.motion;
    // A part on a pivot goes all the way round it (a hinge with limits is
    // held to the same): the circle its farthest point draws has to be in range.
    const sweepsInExtent = (pivot: Vec2) => {
      const reach = Math.max(0, ...pts.filter(finiteV).map((q) => dist(q, pivot)));
      return Math.abs(pivot.x) + reach <= L.MAX_COURSE_EXTENT && Math.abs(pivot.y) + reach <= L.MAX_COURSE_EXTENT;
    };
    switch (mo.type) {
      case "slide": {
        const { travel } = mo;
        if (!finiteV(travel) || pts.some((q) => finiteV(q) && !inExtent({ x: q.x + travel.x, y: q.y + travel.y }))) {
          err(`${what}: where it travels to is out of range.`);
        }
        if (!inRange(mo.period, L.MIN_SLIDE_PERIOD, L.MAX_SLIDE_PERIOD)) {
          err(`${what}: the time there and back must be between ${L.MIN_SLIDE_PERIOD} and ${L.MAX_SLIDE_PERIOD} s.`);
        } else if (finiteV(mo.travel) && (Math.PI * Math.hypot(mo.travel.x, mo.travel.y)) / mo.period > L.MAX_SLIDE_SPEED) {
          err(`${what}: it travels too fast (at most ${L.MAX_SLIDE_SPEED} m/s).`);
        }
        break;
      }
      case "turn":
        if (!inExtent(mo.pivot)) err(`${what}: its pivot is out of range.`);
        else if (!sweepsInExtent(mo.pivot)) err(`${what}: where it turns to is out of range.`);
        if (!inRange(mo.speed, -L.MAX_TURN_SPEED, L.MAX_TURN_SPEED)) err(`${what}: it may turn at most ${L.MAX_TURN_SPEED} rad/s either way.`);
        break;
      case "hinge": {
        if (!inExtent(mo.pivot)) err(`${what}: its pivot is out of range.`);
        else if (!sweepsInExtent(mo.pivot)) err(`${what}: where it swings to is out of range.`);
        if (!densityOk(mo.density)) err(densityMsg);
        if (mo.limits) {
          const { min, max } = mo.limits;
          const span = max - min;
          const ok = finite(min) && finite(max) && min <= 0 && max >= 0 && span >= 0.01 && span <= 2 * TAU;
          if (!ok) err(`${what}: angle limits must satisfy min ≤ 0 ≤ max and span a non-zero range.`);
        }
        if (!inRange(mo.damping, 0, L.MAX_HINGE_DAMPING)) err(`${what}: damping must be 0 or more.`);
        break;
      }
      case "loose":
        if (!densityOk(mo.density)) err(densityMsg);
        break;
    }
  }
  return r.issues;
}

/** The moving part a course issue is about (local issues carry it; server ones name it in the message). */
export function issueMover(i: EditorIssue): number | null {
  if (i.target.type === "mover") return i.target.id;
  if (i.mover !== undefined) return i.mover;
  if (i.target.type !== "course") return null;
  const m = /^(?:Moving part|Duplicate moving part id) (\d+)/.exec(i.message);
  return m ? Number(m[1]) : null;
}

export const hasErrors = (issues: Issue[]): boolean => issues.some((i) => i.severity === "error");

export function targetKey(t: IssueTarget): string {
  return "id" in t ? `${t.type}:${t.id}` : t.type;
}

/** Local issues plus save-time issues the local check did not already report. */
export function mergeIssues(local: EditorIssue[], fromSave: Issue[]): EditorIssue[] {
  const seen = new Set(local.map((i) => `${targetKey(i.target)}|${i.message}`));
  return [...local, ...fromSave.filter((i) => !seen.has(`${targetKey(i.target)}|${i.message}`)).map((i) => ({ ...i, fromServer: true }))];
}
