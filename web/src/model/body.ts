// Body tuning helpers shared by the interface, the local backend and the mock
// server: the design's size (`BodyStats`), mirror-image pairs, closed loops,
// and an approximate `BodyPlan` for when the server cannot answer. The server
// (crates/morph) is authoritative; everything here only has to be close.
import type { BodyPlan, BodyStats, BodyTuning, JointSpec, PartShape, RobotSpec, SensorSpec, Vec2 } from "../api/types";
import { robotBounds, robotMass, shapeCenter } from "./robot";

/**
 * A copy of `BodyTuning::default()` (crates/model/src/train.rs), used only
 * when the server does not answer `GET /api/body-defaults`.
 */
export const FALLBACK_BODY_DEFAULTS: BodyTuning = {
  range: 0.3,
  lengths: true,
  radii: true,
  densities: true,
  motors: true,
  joint_limits: true,
  sensors: true,
  mirror: true,
  locked_parts: [],
  locked_joints: [],
  locked_sensors: [],
  budget: { size: 1.2, mass: 1.2, power: 1.0 },
};

/** `MAX_BODY_RANGE` and `MAX_BODY_BUDGET` in train.rs. */
export const MAX_BODY_RANGE = 1.0;
export const MAX_BODY_BUDGET = 4.0;

export const isDriven = (j: JointSpec): boolean => j.motor.type !== "passive";

/** Total motor power: Σ max_torque × max_speed over driven joints. */
export function motorPower(r: RobotSpec): number {
  let p = 0;
  for (const j of r.joints) if (j.motor.type !== "passive") p += j.motor.max_torque * j.motor.max_speed;
  return p;
}

/** Mass, rest-pose size and motor power of a body (`change` is left to the caller). */
export function bodyStats(r: RobotSpec, change = 0): BodyStats {
  const b = robotBounds(r);
  const empty = !Number.isFinite(b.minX);
  return {
    mass: robotMass(r),
    width: empty ? 0 : b.maxX - b.minX,
    height: empty ? 0 : b.maxY - b.minY,
    power: motorPower(r),
    change,
  };
}

// ---------------------------------------------------------------- mirror pairs

const near = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol;
const nearV = (a: Vec2, b: Vec2, tol: number) => near(a.x, b.x, tol) && near(a.y, b.y, tol);

function tolerance(r: RobotSpec): number {
  const b = robotBounds(r);
  const size = Number.isFinite(b.minX) ? Math.max(b.maxX - b.minX, b.maxY - b.minY) : 1;
  return Math.max(1e-4, size * 1e-3);
}

/** The vertical line mirror pairs are reflected across: through the core part's centre. */
export function mirrorAxis(r: RobotSpec): number {
  const core = r.parts.find((p) => p.id === r.core) ?? r.parts[0];
  return core ? shapeCenter(core.shape).x : 0;
}

function reflectShape(s: PartShape, axis: number): PartShape {
  const m = (p: Vec2) => ({ x: 2 * axis - p.x, y: p.y });
  return s.type === "capsule" ? { ...s, a: m(s.a), b: m(s.b) } : { ...s, center: m(s.center) };
}

function sameShape(a: PartShape, b: PartShape, tol: number): boolean {
  if (a.type !== b.type || !near(a.radius, b.radius, tol)) return false;
  if (a.type === "circle" && b.type === "circle") return nearV(a.center, b.center, tol);
  if (a.type === "capsule" && b.type === "capsule") return (nearV(a.a, b.a, tol) && nearV(a.b, b.b, tol)) || (nearV(a.a, b.b, tol) && nearV(a.b, b.a, tol));
  return false;
}

/**
 * Mirror-image part pairs: reflecting one across the vertical line through
 * the core part's centre gives the other, with the same density and friction.
 * A part that is its own mirror image is in no pair. Approximates the server.
 */
export function mirrorPairs(r: RobotSpec): Array<[number, number]> {
  const tol = tolerance(r);
  const axis = mirrorAxis(r);
  const used = new Set<number>();
  const out: Array<[number, number]> = [];
  for (const p of r.parts) {
    if (used.has(p.id)) continue;
    const m = reflectShape(p.shape, axis);
    if (sameShape(m, p.shape, tol)) continue; // its own mirror image
    const q = r.parts.find((x) => x.id !== p.id && !used.has(x.id) && x.density === p.density && x.friction === p.friction && sameShape(m, x.shape, tol));
    if (!q) continue;
    used.add(p.id);
    used.add(q.id);
    out.push([p.id, q.id]);
  }
  return out;
}

export interface MirrorMaps {
  parts: Map<number, number>;
  joints: Map<number, number>;
  sensors: Map<number, number>;
}

/**
 * Partners of parts, joints and sensors given the part pairs (from the server's
 * plan or `mirrorPairs`). A joint's partner joins the partners of its parts at
 * the reflected hinge; a sensor's partner sits on the partner part at the
 * reflected place. Things that are their own mirror image have no entry.
 */
export function mirrorMaps(r: RobotSpec, pairs: Array<[number, number]>): MirrorMaps {
  const tol = tolerance(r);
  const axis = mirrorAxis(r);
  const parts = new Map<number, number>();
  for (const [a, b] of pairs) {
    parts.set(a, b);
    parts.set(b, a);
  }
  const mp = (id: number) => parts.get(id) ?? id;
  const refl = (p: Vec2) => ({ x: 2 * axis - p.x, y: p.y });
  const joints = new Map<number, number>();
  for (const j of r.joints) {
    if (joints.has(j.id)) continue;
    const a = mp(j.a);
    const b = mp(j.b);
    if (a === j.a && b === j.b) continue;
    const k = r.joints.find((x) => x.id !== j.id && !joints.has(x.id) && ((x.a === a && x.b === b) || (x.a === b && x.b === a)) && nearV(refl(j.anchor), x.anchor, tol));
    if (!k) continue;
    joints.set(j.id, k.id);
    joints.set(k.id, j.id);
  }
  const sensors = new Map<number, number>();
  for (const s of r.sensors) {
    if (sensors.has(s.id)) continue;
    const part = mp(s.part);
    if (part === s.part) continue;
    const t = r.sensors.find((x) => {
      if (x.id === s.id || sensors.has(x.id) || x.part !== part || x.type !== s.type) return false;
      if (s.type === "rangefinder" && x.type === "rangefinder") return nearV(refl(s.origin), x.origin, tol) && near(s.range, x.range, tol);
      return true;
    });
    if (!t) continue;
    sensors.set(s.id, t.id);
    sensors.set(t.id, s.id);
  }
  return { parts, joints, sensors };
}

// ---------------------------------------------------------------- joint tree and loops

export interface TreeEdge {
  joint: JointSpec;
  parent: number;
  child: number;
}

/** Joints in breadth-first order from the core, plus the joints that close loops. */
export function jointTree(r: RobotSpec): { edges: TreeEdge[]; extra: JointSpec[]; parent: Map<number, number> } {
  const parent = new Map<number, number>();
  const seen = new Set<number>([r.core]);
  const edges: TreeEdge[] = [];
  const used = new Set<number>();
  const queue = [r.core];
  while (queue.length) {
    const id = queue.shift()!;
    for (const j of r.joints) {
      if (used.has(j.id)) continue;
      const other = j.a === id ? j.b : j.b === id ? j.a : null;
      if (other === null || seen.has(other)) continue;
      used.add(j.id);
      seen.add(other);
      parent.set(other, id);
      edges.push({ joint: j, parent: id, child: other });
      queue.push(other);
    }
  }
  const extra = r.joints.filter((j) => !used.has(j.id) && seen.has(j.a) && seen.has(j.b));
  return { edges, extra, parent };
}

/** Parts in a closed loop of joints (their length cannot be tuned). */
export function loopParts(r: RobotSpec): number[] {
  const { extra, parent } = jointTree(r);
  const out = new Set<number>();
  const path = (id: number) => {
    const p = [id];
    let cur = id;
    while (parent.has(cur)) {
      cur = parent.get(cur)!;
      p.push(cur);
    }
    return p;
  };
  for (const j of extra) {
    const pa = path(j.a);
    const pb = path(j.b);
    const inB = new Set(pb);
    const lca = pa.find((x) => inB.has(x));
    for (const x of pa) {
      out.add(x);
      if (x === lca) break;
    }
    for (const x of pb) {
      out.add(x);
      if (x === lca) break;
    }
  }
  return r.parts.map((p) => p.id).filter((id) => out.has(id));
}

// ---------------------------------------------------------------- tuned values

export type BodyValueKind = "length" | "radius" | "density" | "torque" | "speed" | "limit_min" | "limit_max" | "sensor_angle" | "sensor_range";

/**
 * One value evolution would tune, shared by a mirror pair. `ids` are part,
 * joint or sensor ids depending on the kind; `signs` (for sensor directions)
 * turn a mirror partner the other way.
 */
export interface BodyValue {
  kind: BodyValueKind;
  ids: number[];
  signs: number[];
}

/** Every value a tuning would tune on a robot (approximates the server's count). */
export function bodyValues(r: RobotSpec, t: BodyTuning, pairs: Array<[number, number]> = t.mirror ? mirrorPairs(r) : []): BodyValue[] {
  const maps = t.mirror ? mirrorMaps(r, pairs) : { parts: new Map(), joints: new Map(), sensors: new Map() };
  const lockedP = new Set(t.locked_parts);
  const lockedJ = new Set(t.locked_joints);
  const lockedS = new Set(t.locked_sensors);
  const loops = new Set(loopParts(r));
  const out: BodyValue[] = [];
  const group = <T extends { id: number }>(items: T[], map: Map<number, number>, locked: Set<number>) => {
    const done = new Set<number>();
    const groups: Array<{ items: T[] }> = [];
    for (const x of items) {
      if (done.has(x.id)) continue;
      done.add(x.id);
      const partner = map.get(x.id);
      const other = partner !== undefined ? items.find((y) => y.id === partner) : undefined;
      if (other) done.add(other.id);
      const members = other ? [x, other] : [x];
      // A pair is locked when either of its members is.
      if (members.some((m) => locked.has(m.id))) continue;
      groups.push({ items: members });
    }
    return groups;
  };
  for (const g of group(r.parts, maps.parts, lockedP)) {
    const ids = g.items.map((p) => p.id);
    const signs = ids.map(() => 1);
    if (t.lengths && g.items.every((p) => p.shape.type === "capsule" && !loops.has(p.id))) out.push({ kind: "length", ids, signs });
    if (t.radii) out.push({ kind: "radius", ids, signs });
    if (t.densities) out.push({ kind: "density", ids, signs });
  }
  for (const g of group(r.joints, maps.joints, lockedJ)) {
    const ids = g.items.map((j) => j.id);
    const signs = ids.map(() => 1);
    const j = g.items[0];
    if (t.motors && isDriven(j)) {
      out.push({ kind: "torque", ids, signs }, { kind: "speed", ids, signs });
    }
    if (t.joint_limits && j.limits) {
      if (j.limits.min !== 0) out.push({ kind: "limit_min", ids, signs });
      if (j.limits.max !== 0) out.push({ kind: "limit_max", ids, signs });
    }
  }
  const rangefinders = r.sensors.filter((s): s is Extract<SensorSpec, { type: "rangefinder" }> => s.type === "rangefinder");
  for (const g of group(rangefinders, maps.sensors, lockedS)) {
    const ids = g.items.map((s) => s.id);
    if (t.sensors) {
      out.push({ kind: "sensor_angle", ids, signs: ids.map((_, i) => (i === 0 ? 1 : -1)) }, { kind: "sensor_range", ids, signs: ids.map(() => 1) });
    }
  }
  return out;
}

/** An approximate `BodyPlan`, for the local backend (and the mock server). */
export function estimateBodyPlan(r: RobotSpec, t: BodyTuning): BodyPlan {
  const pairs = t.mirror ? mirrorPairs(r) : [];
  return {
    values: bodyValues(r, t, pairs).length,
    pairs,
    loop_parts: loopParts(r),
    design: bodyStats(r),
  };
}
