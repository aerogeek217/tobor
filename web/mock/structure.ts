// Mock stand-in for crates/morph::structure::mutate: one change to a body
// (two when a mirror pair changes together), within the search's switches,
// locks, budgets and part limit. Plausible, not physical: the result is a
// valid robot whose parts, hinges and sensors really changed, so pictures,
// replays and layouts work on it.
import type { BodySearchConfig, JointSpec, PartSpec, RobotSpec, SensorSpec, StructureChange, Vec2 } from "../src/api/types";
import { LIMITS } from "../src/api/types";
import { bodyStats, mirrorAxis, mirrorPairs } from "../src/model/body";
import { validateRobot, hasErrors } from "../src/model/validate";

type Kind = StructureChange["type"];

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T;
const nextId = (xs: Array<{ id: number }>) => (xs.length ? Math.max(...xs.map((x) => x.id)) + 1 : 0);
const sub = (a: Vec2, b: Vec2) => ({ x: a.x - b.x, y: a.y - b.y });
const add = (a: Vec2, b: Vec2) => ({ x: a.x + b.x, y: a.y + b.y });
const mul = (a: Vec2, k: number) => ({ x: a.x * k, y: a.y * k });
const len = (a: Vec2) => Math.hypot(a.x, a.y);
const lerp = (a: Vec2, b: Vec2, t: number) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
const rot = (a: Vec2, t: number) => ({ x: a.x * Math.cos(t) - a.y * Math.sin(t), y: a.x * Math.sin(t) + a.y * Math.cos(t) });

const jointsOf = (r: RobotSpec, id: number) => r.joints.filter((j) => j.a === id || j.b === id);
const centre = (p: PartSpec): Vec2 => (p.shape.type === "capsule" ? lerp(p.shape.a, p.shape.b, 0.5) : p.shape.center);

/** A typical servo of the robot, for new motors (weaker than the average). */
function newServo(r: RobotSpec): JointSpec["motor"] {
  const servos = r.joints.map((j) => j.motor).filter((m): m is Extract<JointSpec["motor"], { type: "servo" }> => m.type === "servo");
  const t = servos.length ? servos.reduce((a, m) => a + m.max_torque, 0) / servos.length : 10;
  const s = servos.length ? servos.reduce((a, m) => a + m.max_speed, 0) / servos.length : 6;
  return { type: "servo", max_torque: Math.max(0.5, t * 0.4), max_speed: s };
}

/** The end of a capsule farther from the core, and the other end. */
function outerEnd(r: RobotSpec, p: Extract<PartSpec["shape"], { type: "capsule" }>): { tip: Vec2; base: Vec2 } {
  const core = r.parts.find((x) => x.id === r.core);
  const c = core ? centre(core) : { x: 0, y: 0 };
  return len(sub(p.a, c)) > len(sub(p.b, c)) ? { tip: p.a, base: p.b } : { tip: p.b, base: p.a };
}

interface Draft {
  robot: RobotSpec;
  changes: StructureChange[];
}

function grow(r: RobotSpec, partId: number, mirrorOf?: { axis: number; dir: Vec2 }): Draft | null {
  const p = r.parts.find((x) => x.id === partId);
  if (!p || p.shape.type !== "capsule") return null;
  const { tip, base } = outerEnd(r, p.shape);
  const L = len(sub(tip, base));
  if (L < 0.02) return null;
  // A short toe, bent forward from the bone's line.
  let dir = rot(mul(sub(tip, base), 1 / L), 0.9);
  if (mirrorOf) dir = { x: -mirrorOf.dir.x, y: mirrorOf.dir.y };
  const part: PartSpec = { id: nextId(r.parts), shape: { type: "capsule", a: tip, b: add(tip, mul(dir, L * 0.4)), radius: Math.max(LIMITS.MIN_RADIUS, p.shape.radius * 0.8) }, density: p.density, friction: p.friction, fragile: false };
  const joint: JointSpec = { id: nextId(r.joints), a: p.id, b: part.id, anchor: tip, limits: { min: -0.8, max: 0.8 }, motor: newServo(r) };
  r.parts.push(part);
  r.joints.push(joint);
  return { robot: r, changes: [{ type: "grow", part: part.id, onto: p.id, joint: joint.id }] };
}

function remove(r: RobotSpec, partId: number): Draft | null {
  if (partId === r.core || jointsOf(r, partId).length !== 1) return null;
  r.parts = r.parts.filter((p) => p.id !== partId);
  r.joints = r.joints.filter((j) => j.a !== partId && j.b !== partId);
  r.sensors = r.sensors.filter((s) => s.part !== partId);
  return { robot: r, changes: [{ type: "remove", part: partId }] };
}

function resize(r: RobotSpec, partId: number, length: number, radius: number): Draft | null {
  const p = r.parts.find((x) => x.id === partId);
  if (!p) return null;
  if (p.shape.type === "capsule") {
    const leaf = partId !== r.core && jointsOf(r, partId).length === 1;
    // Only a bone with a single hinge can change length without pulling a hinge out of it.
    const lf = leaf ? length : 1;
    if (leaf) {
      const anchor = jointsOf(r, partId)[0].anchor;
      const near = len(sub(p.shape.a, anchor)) < len(sub(p.shape.b, anchor)) ? "a" : "b";
      const far = near === "a" ? "b" : "a";
      p.shape[far] = add(p.shape[near], mul(sub(p.shape[far], p.shape[near]), lf));
      for (const s of r.sensors) if (s.part === partId && s.type === "rangefinder") s.origin = add(p.shape[near], mul(sub(s.origin, p.shape[near]), lf));
    }
    p.shape.radius = Math.max(LIMITS.MIN_RADIUS, p.shape.radius * radius);
    return { robot: r, changes: [{ type: "resize", part: partId, length: lf, radius }] };
  }
  p.shape.radius = Math.max(LIMITS.MIN_RADIUS, p.shape.radius * radius);
  return { robot: r, changes: [{ type: "resize", part: partId, length: 1, radius }] };
}

function split(r: RobotSpec, partId: number): Draft | null {
  const p = r.parts.find((x) => x.id === partId);
  if (!p || p.shape.type !== "capsule" || len(sub(p.shape.a, p.shape.b)) < 0.1) return null;
  const { tip, base } = outerEnd(r, p.shape);
  const m = lerp(base, tip, 0.5);
  const half: PartSpec = { ...clone(p), id: nextId(r.parts), shape: { type: "capsule", a: m, b: tip, radius: p.shape.radius }, fragile: false };
  p.shape = { type: "capsule", a: base, b: m, radius: p.shape.radius };
  // Hinges and sensors on the outer half move to the new part.
  for (const j of r.joints) if ((j.a === partId || j.b === partId) && len(sub(j.anchor, tip)) < len(sub(j.anchor, base))) {
    if (j.a === partId) j.a = half.id;
    else j.b = half.id;
  }
  for (const s of r.sensors) if (s.part === partId && s.type === "rangefinder" && len(sub(s.origin, tip)) < len(sub(s.origin, base))) s.part = half.id;
  const joint: JointSpec = { id: nextId(r.joints), a: p.id, b: half.id, anchor: m, limits: { min: -0.6, max: 0.6 }, motor: newServo(r) };
  r.parts.push(half);
  r.joints.push(joint);
  return { robot: r, changes: [{ type: "split", part: p.id, new_part: half.id, joint: joint.id }] };
}

function copyLimb(r: RobotSpec, partId: number): Draft | null {
  // Only one-part limbs in the mock: a part with a single hinge, copied a little way along the part it hangs from.
  const p = r.parts.find((x) => x.id === partId);
  const js = jointsOf(r, partId);
  if (!p || partId === r.core || js.length !== 1) return null;
  const j = js[0];
  const parentId = j.a === partId ? j.b : j.a;
  const parent = r.parts.find((x) => x.id === parentId);
  if (!parent) return null;
  const at = parent.shape.type === "capsule" ? lerp(parent.shape.a, parent.shape.b, 0.35) : parent.shape.center;
  const shift = sub(at, j.anchor);
  if (len(shift) < 1e-3) return null;
  const copy: PartSpec = clone(p);
  copy.id = nextId(r.parts);
  if (copy.shape.type === "capsule") {
    copy.shape.a = add(copy.shape.a, shift);
    copy.shape.b = add(copy.shape.b, shift);
  } else copy.shape.center = add(copy.shape.center, shift);
  const joint: JointSpec = { ...clone(j), id: nextId(r.joints), a: parentId, b: copy.id, anchor: at };
  r.parts.push(copy);
  r.joints.push(joint);
  return { robot: r, changes: [{ type: "copy_limb", from: partId, part: copy.id }] };
}

function wheel(r: RobotSpec, partId: number): Draft | null {
  const p = r.parts.find((x) => x.id === partId);
  if (!p || p.shape.type !== "capsule") return null;
  const { tip } = outerEnd(r, p.shape);
  const part: PartSpec = { id: nextId(r.parts), shape: { type: "circle", center: tip, radius: Math.max(0.03, p.shape.radius * 2) }, density: p.density, friction: Math.max(p.friction, 1), fragile: false };
  const joint: JointSpec = { id: nextId(r.joints), a: p.id, b: part.id, anchor: tip, limits: null, motor: { type: "spin", max_torque: (newServo(r) as { max_torque: number }).max_torque, max_speed: 10 } };
  r.parts.push(part);
  r.joints.push(joint);
  return { robot: r, changes: [{ type: "wheel", part: part.id, onto: p.id, joint: joint.id }] };
}

function addSensor(r: RobotSpec, angle: number): Draft | null {
  const core = r.parts.find((x) => x.id === r.core);
  if (!core) return null;
  const ref = r.sensors.find((s): s is Extract<SensorSpec, { type: "rangefinder" }> => s.type === "rangefinder");
  const s: SensorSpec = { type: "rangefinder", id: nextId(r.sensors), part: core.id, origin: centre(core), angle, range: ref?.range ?? 2 };
  r.sensors.push(s);
  return { robot: r, changes: [{ type: "add_sensor", sensor: s.id, part: core.id }] };
}

function removeSensor(r: RobotSpec, sensorId: number): Draft | null {
  const s = r.sensors.find((x) => x.id === sensorId);
  if (!s) return null;
  if (s.type === "rangefinder" && r.sensors.filter((x) => x.type === "rangefinder").length <= 1) return null;
  r.sensors = r.sensors.filter((x) => x.id !== sensorId);
  return { robot: r, changes: [{ type: "remove_sensor", sensor: sensorId }] };
}

const KIND_SWITCH: Record<Kind, keyof BodySearchConfig["changes"]> = {
  grow: "grow",
  remove: "remove",
  split: "split",
  copy_limb: "copy_limb",
  wheel: "wheels",
  add_sensor: "sensors",
  remove_sensor: "sensors",
  resize: "resize",
};

/**
 * One changed copy of `parent`, or null when nothing allowed could be made
 * (after a few attempts). `design` sets the budgets.
 */
export function mutate(parent: RobotSpec, design: RobotSpec, cfg: BodySearchConfig, rnd: () => number): { robot: RobotSpec; changes: StructureChange[] } | null {
  const kinds = (Object.keys(KIND_SWITCH) as Kind[]).filter((k) => cfg.changes[KIND_SWITCH[k]]);
  if (!kinds.length) return null;
  const locked = new Set(cfg.locked_parts);
  const d = bodyStats(design);
  const pick = <T>(xs: T[]): T | undefined => xs[Math.floor(rnd() * xs.length)];
  for (let attempt = 0; attempt < 24; attempt++) {
    const kind = pick(kinds)!;
    const r = clone(parent);
    const pairs = cfg.mirror ? mirrorPairs(r) : [];
    const partner = (id: number) => {
      for (const [a, b] of pairs) if (a === id) return b;
      else if (b === id) return a;
      return undefined;
    };
    const free = r.parts.filter((p) => !locked.has(p.id));
    let draft: Draft | null = null;
    const target = pick(free);
    if (!target && kind !== "add_sensor" && kind !== "remove_sensor") continue;
    switch (kind) {
      case "grow": {
        draft = grow(r, target!.id);
        const q = partner(target!.id);
        if (draft && q !== undefined && !locked.has(q)) {
          const made = draft.robot.parts[draft.robot.parts.length - 1];
          const dir = made.shape.type === "capsule" ? mul(sub(made.shape.b, made.shape.a), 1 / Math.max(1e-6, len(sub(made.shape.b, made.shape.a)))) : { x: 1, y: 0 };
          const two = grow(draft.robot, q, { axis: mirrorAxis(r), dir });
          if (two) draft = { robot: two.robot, changes: [...draft.changes, ...two.changes] };
        }
        break;
      }
      case "remove": {
        draft = remove(r, target!.id);
        const q = partner(target!.id);
        if (draft && q !== undefined && !locked.has(q)) {
          const two = remove(draft.robot, q);
          if (two) draft = { robot: two.robot, changes: [...draft.changes, ...two.changes] };
        }
        break;
      }
      case "resize": {
        const lf = rnd() < 0.5 ? 1 : 0.8 + rnd() * 0.45;
        const rf = lf === 1 ? 0.8 + rnd() * 0.4 : 1;
        draft = resize(r, target!.id, lf, rf);
        const q = partner(target!.id);
        if (draft && q !== undefined && !locked.has(q)) {
          const two = resize(draft.robot, q, lf, rf);
          if (two) draft = { robot: two.robot, changes: [...draft.changes, ...two.changes] };
        }
        break;
      }
      case "split":
        draft = split(r, target!.id);
        break;
      case "copy_limb":
        draft = copyLimb(r, target!.id);
        break;
      case "wheel":
        draft = wheel(r, target!.id);
        break;
      case "add_sensor":
        draft = addSensor(r, -0.2 - rnd() * 0.9);
        break;
      case "remove_sensor": {
        const s = pick(r.sensors.filter((x) => !locked.has(x.part)));
        draft = s ? removeSensor(r, s.id) : null;
        break;
      }
    }
    if (!draft) continue;
    const out = draft.robot;
    if (out.parts.length > Math.min(LIMITS.MAX_PARTS, design.parts.length + cfg.max_new_parts)) continue;
    if (hasErrors(validateRobot(out, { hints: false }))) continue;
    const s = bodyStats(out);
    const b = cfg.budget;
    if (s.width > d.width * b.size + 1e-9 || s.height > d.height * b.size + 1e-9) continue;
    if (s.mass > d.mass * b.mass + 1e-9 || s.mass < d.mass / b.mass - 1e-9) continue;
    if (d.power > 0 && s.power > d.power * b.power + 1e-9) {
      // As the real search does at a power budget of 1: the other motors give up a little torque.
      const k = (d.power * b.power) / s.power;
      for (const j of out.joints) if (j.motor.type !== "passive") j.motor.max_torque *= k;
    }
    return { robot: out, changes: draft.changes };
  }
  return null;
}
