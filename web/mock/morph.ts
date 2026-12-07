// Mock body tuning: turns a design, a BodyTuning and a vector of body values
// into a tuned RobotSpec, roughly as crates/morph does (stretch bones about
// the hinge on the core's side, move what hangs beyond, then fit the
// budgets). Only proportions change; ids, parts, joints and sensors stay.
import type { BodyStats, BodyTuning, PartShape, RobotSpec, Vec2 } from "../src/api/types";
import { LIMITS } from "../src/api/types";
import { bodyStats, bodyValues, jointTree, mirrorPairs, motorPower, type BodyValue } from "../src/model/body";
import { robotBounds, robotMass, shapeCenter } from "../src/model/robot";
import { hash, rng } from "./sim";

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T;

/** The values a tuning tunes on a design (fixed for a run). */
export function runValues(design: RobotSpec, tuning: BodyTuning): BodyValue[] {
  return bodyValues(design, tuning, tuning.mirror ? mirrorPairs(design) : []);
}

/**
 * The tuned body for `v` (one number per value, each in −1..1: −1 and 1 are
 * the ends of the allowed range).
 */
export function morph(design: RobotSpec, tuning: BodyTuning, values: BodyValue[], v: number[]): RobotSpec {
  const lnR = Math.log(1 + tuning.range);
  const factor = (x: number) => Math.exp(clamp(x, -1, 1) * lnR);
  const f = { length: new Map<number, number>(), radius: new Map<number, number>(), density: new Map<number, number>(), torque: new Map<number, number>(), speed: new Map<number, number>(), limit_min: new Map<number, number>(), limit_max: new Map<number, number>(), sensor_range: new Map<number, number>() };
  const turn = new Map<number, number>();
  values.forEach((val, i) => {
    val.ids.forEach((id, k) => {
      if (val.kind === "sensor_angle") turn.set(id, clamp(v[i] ?? 0, -1, 1) * tuning.range * val.signs[k]);
      else f[val.kind].set(id, factor(v[i] ?? 0));
    });
  });
  const body = clone(design);
  const get = (m: Map<number, number>, id: number) => m.get(id) ?? 1;

  // Lengths: walk the joint tree from the core, stretching each bone along its
  // axis about its hinge on the core's side and carrying the offset outward.
  const parts = new Map(design.parts.map((p) => [p.id, p]));
  const stretchFns = new Map<number, (p: Vec2) => Vec2>();
  const offset = new Map<number, Vec2>([[design.core, { x: 0, y: 0 }]]);
  const stretchFor = (partId: number, pivot: Vec2 | null): ((p: Vec2) => Vec2) => {
    const part = parts.get(partId);
    const k = get(f.length, partId);
    if (!part || part.shape.type !== "capsule" || k === 1) return (p) => p;
    const { a, b } = part.shape;
    const L = Math.hypot(b.x - a.x, b.y - a.y);
    if (L < 1e-9) return (p) => p;
    const u = { x: (b.x - a.x) / L, y: (b.y - a.y) / L };
    // The pivot: the hinge projected on the axis (the centre for the core).
    const base = pivot ?? shapeCenter(part.shape);
    const t0 = (base.x - a.x) * u.x + (base.y - a.y) * u.y;
    const c = { x: a.x + u.x * t0, y: a.y + u.y * t0 };
    return (p) => {
      const along = (p.x - c.x) * u.x + (p.y - c.y) * u.y;
      return { x: p.x + along * (k - 1) * u.x, y: p.y + along * (k - 1) * u.y };
    };
  };
  stretchFns.set(design.core, stretchFor(design.core, null));
  const { edges } = jointTree(design);
  for (const e of edges) {
    const M = stretchFns.get(e.parent)!;
    const T = offset.get(e.parent)!;
    const moved = M(e.joint.anchor);
    offset.set(e.child, { x: moved.x + T.x - e.joint.anchor.x, y: moved.y + T.y - e.joint.anchor.y });
    stretchFns.set(e.child, stretchFor(e.child, e.joint.anchor));
  }
  const place = (partId: number, p: Vec2): Vec2 => {
    const M = stretchFns.get(partId) ?? ((q: Vec2) => q);
    const T = offset.get(partId) ?? { x: 0, y: 0 };
    const q = M(p);
    return { x: q.x + T.x, y: q.y + T.y };
  };
  body.parts.forEach((p) => {
    const s = p.shape;
    const r = s.radius * get(f.radius, p.id);
    p.shape = s.type === "capsule" ? { ...s, a: place(p.id, s.a), b: place(p.id, s.b), radius: r } : { ...s, center: place(p.id, s.center), radius: r };
    p.density = p.density * get(f.density, p.id);
  });
  body.joints.forEach((j) => {
    j.anchor = place(j.a, j.anchor);
    if (j.motor.type !== "passive") {
      j.motor = { ...j.motor, max_torque: j.motor.max_torque * get(f.torque, j.id), max_speed: j.motor.max_speed * get(f.speed, j.id) };
    }
    if (j.limits) j.limits = { min: clamp(j.limits.min * get(f.limit_min, j.id), -Math.PI, 0), max: clamp(j.limits.max * get(f.limit_max, j.id), 0, Math.PI) };
  });
  body.sensors.forEach((s) => {
    if (s.type !== "rangefinder") return;
    s.origin = place(s.part, s.origin);
    s.angle = s.angle + (turn.get(s.id) ?? 0);
    s.range = s.range * get(f.sensor_range, s.id);
  });

  // Budgets, in order: size, mass, power.
  const d = bodyStats(design);
  const now = robotBounds(body);
  const w = now.maxX - now.minX;
  const h = now.maxY - now.minY;
  const s = Math.min(1, w > 0 ? (d.width * tuning.budget.size) / w : 1, h > 0 ? (d.height * tuning.budget.size) / h : 1);
  if (s < 1) {
    const core = body.parts.find((p) => p.id === body.core);
    const c = core ? shapeCenter(core.shape) : { x: 0, y: 0 };
    const sc = (p: Vec2) => ({ x: c.x + (p.x - c.x) * s, y: c.y + (p.y - c.y) * s });
    body.parts.forEach((p) => {
      const sh: PartShape = p.shape;
      p.shape = sh.type === "capsule" ? { ...sh, a: sc(sh.a), b: sc(sh.b), radius: sh.radius * s } : { ...sh, center: sc(sh.center), radius: sh.radius * s };
    });
    body.joints.forEach((j) => (j.anchor = sc(j.anchor)));
    body.sensors.forEach((x) => {
      if (x.type === "rangefinder") x.origin = sc(x.origin);
    });
  }
  const m = robotMass(body);
  const lo = d.mass / tuning.budget.mass;
  const hi = d.mass * tuning.budget.mass;
  const mk = m > hi ? hi / m : m < lo ? lo / m : 1;
  if (mk !== 1) body.parts.forEach((p) => (p.density *= mk));
  const pw = motorPower(body);
  const pk = pw > d.power * tuning.budget.power ? (d.power * tuning.budget.power) / pw : 1;
  if (pk !== 1) body.joints.forEach((j) => j.motor.type !== "passive" && (j.motor = { ...j.motor, max_torque: j.motor.max_torque * pk }));

  // Hard limits.
  body.parts.forEach((p) => {
    p.density = clamp(p.density, LIMITS.MIN_DENSITY, LIMITS.MAX_DENSITY);
    p.shape = { ...p.shape, radius: clamp(p.shape.radius, LIMITS.MIN_RADIUS, LIMITS.MAX_RADIUS) };
  });
  body.joints.forEach((j) => {
    if (j.motor.type !== "passive") j.motor = { ...j.motor, max_torque: clamp(j.motor.max_torque, 0.01, LIMITS.MAX_TORQUE), max_speed: clamp(j.motor.max_speed, 0.01, LIMITS.MAX_MOTOR_SPEED) };
  });
  body.sensors.forEach((x) => {
    if (x.type === "rangefinder") x.range = clamp(x.range, 0.05, LIMITS.MAX_RANGE);
  });
  return body;
}

/** `BodyStats::change`: the mean distance of the values from the design, 0..1. */
export function changeOf(v: number[]): number {
  return v.length ? v.reduce((a, x) => a + Math.min(1, Math.abs(x)), 0) / v.length : 0;
}

/**
 * The champion's body values at a generation: each drifts smoothly from 0
 * (the design) toward its own target, with a little wander.
 */
export function championValues(runSeed: number, n: number, generation: number): number[] {
  const r = rng(hash("body-target", runSeed));
  const settle = 1 - Math.exp(-generation / 60);
  return Array.from({ length: n }, (_, i) => {
    const target = (r() - 0.5) * 1.7;
    const wander = generation > 0 ? 0.06 * Math.sin(generation / 9 + i * 1.7) : 0;
    return clamp(target * settle + wander, -1, 1);
  });
}

/** A variation's body values: the champion's plus its own noise. */
export function memberValues(champion: number[], runSeed: number, generation: number, member: number): number[] {
  if (member === 0) return champion;
  const r = rng(hash("body-member", runSeed, generation, member));
  return champion.map((x) => clamp(x + (r() - 0.5) * 0.6, -1, 1));
}

export interface TunedRun {
  values: BodyValue[];
  body(generation: number, member?: number): RobotSpec;
  stats(generation: number): BodyStats;
}

/** Body tuning for one mock run (null for a fixed body). */
export function tunedRun(design: RobotSpec, tuning: BodyTuning | null, runSeed: number): TunedRun | null {
  if (!tuning) return null;
  const values = runValues(design, tuning);
  const vec = (g: number, member = 0) => memberValues(championValues(runSeed, values.length, g), runSeed, g, member);
  return {
    values,
    body: (g, member = 0) => morph(design, tuning, values, vec(g, member)),
    stats: (g) => bodyStats(morph(design, tuning, values, vec(g)), changeOf(vec(g))),
  };
}
