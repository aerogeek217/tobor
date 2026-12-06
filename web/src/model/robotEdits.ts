// Pure robot edit operations used by the Build workspace. Every function takes
// a RobotSpec and returns a new one (structurally shared where unchanged).
// Array order is significant (it fixes brain I/O order), so edits never
// reorder existing parts, joints or sensors; new items are appended.
import type { AngleLimits, JointSpec, MotorSpec, PartShape, PartSpec, RobotSpec, SensorSpec, Vec2 } from "../api/types";
import { LIMITS } from "../api/types";
import { add, dist, mirrorX, pointSegmentDistance, sub, tidy, tidyV, wrapAngle } from "./geometry";
import { DEFAULTS, nextId, partById } from "./robot";

export type SelKind = "part" | "joint" | "sensor";
export const selKey = (kind: SelKind, id: number) => `${kind}:${id}`;
export function parseKey(key: string): { kind: SelKind; id: number } {
  const [kind, id] = key.split(":");
  return { kind: kind as SelKind, id: Number(id) };
}
export function idsOf(keys: Iterable<string>, kind: SelKind): Set<number> {
  const out = new Set<number>();
  for (const k of keys) {
    const p = parseKey(k);
    if (p.kind === kind) out.add(p.id);
  }
  return out;
}

const clampRadius = (r: number) => Math.min(LIMITS.MAX_RADIUS, Math.max(LIMITS.MIN_RADIUS, tidy(r)));

// ---------------------------------------------------------------------------
// Creation

function withFirstCore(r: RobotSpec, newId: number): RobotSpec {
  return r.parts.length === 1 || !partById(r, r.core) ? { ...r, core: newId } : r;
}

export function addCapsule(r: RobotSpec, a: Vec2, b: Vec2, radius: number): { robot: RobotSpec; id: number } {
  const id = nextId(r.parts);
  const part: PartSpec = {
    id,
    shape: { type: "capsule", a: tidyV(a), b: tidyV(b), radius: clampRadius(radius) },
    density: DEFAULTS.density,
    friction: DEFAULTS.friction,
    fragile: false,
  };
  return { robot: withFirstCore({ ...r, parts: [...r.parts, part] }, id), id };
}

export function addCircle(r: RobotSpec, center: Vec2, radius: number): { robot: RobotSpec; id: number } {
  const id = nextId(r.parts);
  const part: PartSpec = {
    id,
    shape: { type: "circle", center: tidyV(center), radius: clampRadius(radius) },
    density: DEFAULTS.density,
    friction: DEFAULTS.wheelFriction,
    fragile: false,
  };
  return { robot: withFirstCore({ ...r, parts: [...r.parts, part] }, id), id };
}

/** Joint-graph distance of every part from the core (unreachable parts absent). */
export function coreDistances(r: RobotSpec): Map<number, number> {
  const d = new Map<number, number>();
  if (!partById(r, r.core)) return d;
  d.set(r.core, 0);
  const q = [r.core];
  while (q.length) {
    const id = q.shift()!;
    for (const j of r.joints) {
      const o = j.a === id ? j.b : j.b === id ? j.a : null;
      if (o !== null && !d.has(o)) {
        d.set(o, d.get(id)! + 1);
        q.push(o);
      }
    }
  }
  return d;
}

/**
 * Hinge two parts at `anchor`. Part `a` is the one nearer the core so the
 * joint angle reads as "child relative to parent". Wheels get a free-spinning
 * spin motor; bones get a servo with modest limits.
 */
export function addJoint(r: RobotSpec, p1: number, p2: number, anchor: Vec2): { robot: RobotSpec; id: number } {
  const dists = coreDistances(r);
  const rank = (id: number) => dists.get(id) ?? 1e9 + r.parts.findIndex((p) => p.id === id);
  const [a, b] = rank(p1) <= rank(p2) ? [p1, p2] : [p2, p1];
  const pa = partById(r, a);
  const pb = partById(r, b);
  const wheel = pa?.shape.type === "circle" || pb?.shape.type === "circle";
  const id = nextId(r.joints);
  const joint: JointSpec = {
    id,
    a,
    b,
    anchor: tidyV(anchor),
    limits: wheel ? null : { ...DEFAULTS.limits },
    motor: wheel ? { ...DEFAULTS.spin } : { ...DEFAULTS.servo },
  };
  return { robot: { ...r, joints: [...r.joints, joint] }, id };
}

export function addRangefinder(
  r: RobotSpec,
  part: number,
  origin: Vec2,
  angle: number,
  range: number,
): { robot: RobotSpec; id: number } {
  const id = nextId(r.sensors);
  const s: SensorSpec = {
    type: "rangefinder",
    id,
    part,
    origin: tidyV(origin),
    angle: tidy(wrapAngle(angle)),
    range: Math.min(LIMITS.MAX_RANGE, Math.max(0.05, tidy(range))),
  };
  return { robot: { ...r, sensors: [...r.sensors, s] }, id };
}

export function addContact(r: RobotSpec, part: number): { robot: RobotSpec; id: number } {
  const id = nextId(r.sensors);
  return { robot: { ...r, sensors: [...r.sensors, { type: "contact", id, part }] }, id };
}

// ---------------------------------------------------------------------------
// Updates

export function updatePart(r: RobotSpec, id: number, fn: (p: PartSpec) => PartSpec): RobotSpec {
  return { ...r, parts: r.parts.map((p) => (p.id === id ? fn(p) : p)) };
}
export function updateJoint(r: RobotSpec, id: number, fn: (j: JointSpec) => JointSpec): RobotSpec {
  return { ...r, joints: r.joints.map((j) => (j.id === id ? fn(j) : j)) };
}
export function updateSensor(r: RobotSpec, id: number, fn: (s: SensorSpec) => SensorSpec): RobotSpec {
  return { ...r, sensors: r.sensors.map((s) => (s.id === id ? fn(s) : s)) };
}

export function setCore(r: RobotSpec, id: number): RobotSpec {
  return partById(r, id) ? { ...r, core: id } : r;
}

export function setRadius(r: RobotSpec, id: number, radius: number): RobotSpec {
  return updatePart(r, id, (p) => ({ ...p, shape: { ...p.shape, radius: clampRadius(radius) } }));
}

/** Change a joint's motor type, fixing limits so the result stays valid. */
export function setMotorType(r: RobotSpec, id: number, type: MotorSpec["type"]): RobotSpec {
  return updateJoint(r, id, (j) => {
    if (j.motor.type === type) return j;
    let motor: MotorSpec;
    if (type === "passive") motor = { ...(DEFAULTS.passive as Extract<MotorSpec, { type: "passive" }>) };
    else {
      const prev = j.motor.type === "passive" ? null : j.motor;
      const base = type === "servo" ? DEFAULTS.servo : DEFAULTS.spin;
      motor = {
        type,
        max_torque: prev?.max_torque ?? (base as { max_torque: number }).max_torque,
        max_speed: prev?.max_speed ?? (base as { max_speed: number }).max_speed,
      };
    }
    const limits = type === "servo" && !j.limits ? { ...DEFAULTS.limits } : j.limits;
    return { ...j, motor, limits };
  });
}

/** Clamp limits into a valid range: min ∈ [−2π, 0], max ∈ [0, 2π]. */
export function clampLimits(l: AngleLimits): AngleLimits {
  const T = Math.PI * 2;
  return { min: tidy(Math.max(-T, Math.min(0, l.min))), max: tidy(Math.min(T, Math.max(0, l.max))) };
}

// ---------------------------------------------------------------------------
// Moving

function translateShape(s: PartShape, d: Vec2): PartShape {
  return s.type === "capsule"
    ? { ...s, a: tidyV(add(s.a, d)), b: tidyV(add(s.b, d)) }
    : { ...s, center: tidyV(add(s.center, d)) };
}

/**
 * Translate the selection by `delta`, computed from `base` (the spec at the
 * start of the drag) so repeated calls do not accumulate error. Sensors on
 * moved parts follow; a joint anchor follows if the joint is selected or
 * either of its parts moves.
 */
export function moveSelection(base: RobotSpec, keys: Iterable<string>, delta: Vec2): RobotSpec {
  const ks = [...keys];
  const parts = idsOf(ks, "part");
  const joints = idsOf(ks, "joint");
  const sensors = idsOf(ks, "sensor");
  return {
    ...base,
    parts: base.parts.map((p) => (parts.has(p.id) ? { ...p, shape: translateShape(p.shape, delta) } : p)),
    joints: base.joints.map((j) =>
      joints.has(j.id) || parts.has(j.a) || parts.has(j.b) ? { ...j, anchor: tidyV(add(j.anchor, delta)) } : j,
    ),
    sensors: base.sensors.map((s) =>
      s.type === "rangefinder" && (sensors.has(s.id) || parts.has(s.part))
        ? { ...s, origin: tidyV(add(s.origin, delta)) }
        : s,
    ),
  };
}

/** Similarity transform taking segment (f, m) to (f, m2); points move rigidly with the bone. */
function similarity(f: Vec2, m: Vec2, m2: Vec2): (p: Vec2) => Vec2 {
  const u = sub(m, f);
  const w = sub(m2, f);
  const l2 = u.x * u.x + u.y * u.y;
  if (l2 < 1e-12) {
    const d = sub(m2, m);
    return (p) => add(p, d);
  }
  // Complex ratio w / u.
  const re = (w.x * u.x + w.y * u.y) / l2;
  const im = (w.y * u.x - w.x * u.y) / l2;
  return (p) => {
    const q = sub(p, f);
    return add(f, { x: q.x * re - q.y * im, y: q.x * im + q.y * re });
  };
}

export type Handle = "a" | "b" | "center" | "radius";

const EPS_LINK = 1e-3;

/**
 * Drag one end of a bone (or a wheel's centre / rim) to `to`, computed from
 * `base`. Joint anchors and rangefinder origins on the part are carried along
 * rigidly. With `linked`, bone ends of jointed parts that coincide with the
 * dragged end move too (so a knee stays a knee).
 */
export function dragHandle(base: RobotSpec, partId: number, handle: Handle, to: Vec2, linked = true): RobotSpec {
  const part = partById(base, partId);
  if (!part) return base;
  const s = part.shape;
  if (s.type === "circle") {
    if (handle === "radius") return setRadius(base, partId, dist(s.center, to));
    return moveSelection(base, [selKey("part", partId)], sub(to, s.center));
  }
  // A bone's thickness: the distance from the pointer to its spine.
  if (handle === "radius") return setRadius(base, partId, tidy(pointSegmentDistance(to, s.a, s.b), 1e-3));
  if (handle !== "a" && handle !== "b") return base;
  const target = tidyV(to);
  const moving = s[handle];
  // Parts whose end is dragged: the part itself plus linked partners.
  const stretched = new Map<number, { end: "a" | "b" }>([[partId, { end: handle }]]);
  const carried = new Set<number>();
  if (linked) {
    for (const j of base.joints) {
      if (j.a !== partId && j.b !== partId) continue;
      if (dist(j.anchor, moving) > EPS_LINK) continue;
      const other = partById(base, j.a === partId ? j.b : j.a);
      if (!other) continue;
      if (other.shape.type === "circle") {
        // A wheel on this end rides along.
        if (dist(other.shape.center, moving) <= EPS_LINK) carried.add(other.id);
        continue;
      }
      if (dist(other.shape.a, moving) <= EPS_LINK) stretched.set(other.id, { end: "a" });
      else if (dist(other.shape.b, moving) <= EPS_LINK) stretched.set(other.id, { end: "b" });
    }
  }
  const maps = new Map<number, (p: Vec2) => Vec2>();
  const shift = sub(target, moving);
  for (const id of carried) maps.set(id, (p) => add(p, shift));
  const parts = base.parts.map((p) => {
    if (carried.has(p.id)) return { ...p, shape: translateShape(p.shape, shift) };
    const st = stretched.get(p.id);
    if (!st || p.shape.type !== "capsule") return p;
    const fixed = st.end === "a" ? p.shape.b : p.shape.a;
    maps.set(p.id, similarity(fixed, p.shape[st.end], target));
    return { ...p, shape: { ...p.shape, [st.end]: target } };
  });
  return {
    ...base,
    parts,
    joints: base.joints.map((j) => {
      const m = maps.get(j.a) ?? maps.get(j.b);
      return m ? { ...j, anchor: tidyV(m(j.anchor)) } : j;
    }),
    sensors: base.sensors.map((sn) => {
      const m = maps.get(sn.part);
      if (!m || sn.type !== "rangefinder") return sn;
      if (carried.has(sn.part)) return { ...sn, origin: tidyV(m(sn.origin)) };
      const st = stretched.get(sn.part)!;
      const p = partById(base, sn.part)!.shape as Extract<PartShape, { type: "capsule" }>;
      const fixed = st.end === "a" ? p.b : p.a;
      const rot =
        Math.atan2(target.y - fixed.y, target.x - fixed.x) -
        Math.atan2(p[st.end].y - fixed.y, p[st.end].x - fixed.x);
      return { ...sn, origin: tidyV(m(sn.origin)), angle: tidy(wrapAngle(sn.angle + rot)) };
    }),
  };
}

// ---------------------------------------------------------------------------
// Delete / duplicate / mirror

export function deleteSelection(r: RobotSpec, keys: Iterable<string>): RobotSpec {
  const ks = [...keys];
  const parts = idsOf(ks, "part");
  const joints = idsOf(ks, "joint");
  const sensors = idsOf(ks, "sensor");
  const remaining = r.parts.filter((p) => !parts.has(p.id));
  return {
    ...r,
    parts: remaining,
    joints: r.joints.filter((j) => !joints.has(j.id) && !parts.has(j.a) && !parts.has(j.b)),
    sensors: r.sensors.filter((s) => !sensors.has(s.id) && !parts.has(s.part)),
    core: parts.has(r.core) ? (remaining[0]?.id ?? r.core) : r.core,
  };
}

interface CopyOpts {
  map: (p: Vec2) => Vec2;
  mapAngle: (a: number) => number;
  mapLimits: (l: AngleLimits) => AngleLimits;
  /** Also copy joints linking the selection to unselected parts. */
  outerJoints: boolean;
}

function copySelection(r: RobotSpec, keys: Iterable<string>, o: CopyOpts): { robot: RobotSpec; selection: string[] } {
  const ks = [...keys];
  const parts = idsOf(ks, "part");
  // Sensors explicitly selected without their part are copied onto the same part.
  const selSensors = idsOf(ks, "sensor");
  const idMap = new Map<number, number>();
  let pid = nextId(r.parts);
  const newParts: PartSpec[] = [];
  for (const p of r.parts) {
    if (!parts.has(p.id)) continue;
    const id = pid++;
    idMap.set(p.id, id);
    const s = p.shape;
    const shape: PartShape =
      s.type === "capsule"
        ? { ...s, a: tidyV(o.map(s.a)), b: tidyV(o.map(s.b)) }
        : { ...s, center: tidyV(o.map(s.center)) };
    newParts.push({ ...p, id, shape });
  }
  let jid = nextId(r.joints);
  const newJoints: JointSpec[] = [];
  for (const j of r.joints) {
    const ina = parts.has(j.a);
    const inb = parts.has(j.b);
    if (!(ina && inb) && !(o.outerJoints && (ina || inb))) continue;
    newJoints.push({
      ...j,
      id: jid++,
      a: idMap.get(j.a) ?? j.a,
      b: idMap.get(j.b) ?? j.b,
      anchor: tidyV(o.map(j.anchor)),
      limits: j.limits ? o.mapLimits(j.limits) : null,
      motor: { ...j.motor },
    });
  }
  let sid = nextId(r.sensors);
  const newSensors: SensorSpec[] = [];
  for (const s of r.sensors) {
    if (!parts.has(s.part) && !selSensors.has(s.id)) continue;
    const part = idMap.get(s.part) ?? s.part;
    if (s.type === "rangefinder") {
      newSensors.push({ ...s, id: sid++, part, origin: tidyV(o.map(s.origin)), angle: tidy(wrapAngle(o.mapAngle(s.angle))) });
    } else {
      newSensors.push({ ...s, id: sid++, part });
    }
  }
  return {
    robot: {
      ...r,
      parts: [...r.parts, ...newParts],
      joints: [...r.joints, ...newJoints],
      sensors: [...r.sensors, ...newSensors],
    },
    selection: (() => {
      const fresh = new Set(newParts.map((p) => p.id));
      return [
        ...newParts.map((p) => selKey("part", p.id)),
        ...newJoints.filter((j) => fresh.has(j.a) && fresh.has(j.b)).map((j) => selKey("joint", j.id)),
        ...newSensors.filter((s) => !fresh.has(s.part)).map((s) => selKey("sensor", s.id)),
      ];
    })(),
  };
}

export function duplicateSelection(r: RobotSpec, keys: Iterable<string>, offset: Vec2) {
  return copySelection(r, keys, {
    map: (p) => add(p, offset),
    mapAngle: (a) => a,
    mapLimits: (l) => ({ ...l }),
    outerJoints: false,
  });
}

/**
 * Copy the selection reflected across the vertical line x = axis. Joints that
 * hinge the selection to the rest of the robot are copied too (a mirrored leg
 * gets its own hip). Mirroring reverses rotation, so limits become
 * [−max, −min] and ray angles θ → π − θ.
 */
export function mirrorDuplicateSelection(r: RobotSpec, keys: Iterable<string>, axis: number) {
  return copySelection(r, keys, {
    map: (p) => mirrorX(p, axis),
    mapAngle: (a) => Math.PI - a,
    mapLimits: (l) => ({ min: tidy(-l.max) + 0, max: tidy(-l.min) + 0 }),
    outerJoints: true,
  });
}

/** A sensible mirror axis: the hinge joining the selection to the rest, else the core centre. */
export function mirrorAxisFor(r: RobotSpec, keys: Iterable<string>): number {
  const parts = idsOf(keys, "part");
  const hinge = r.joints.find((j) => parts.has(j.a) !== parts.has(j.b));
  const core = partById(r, r.core);
  if (core && !parts.has(core.id)) {
    const s = core.shape;
    return s.type === "capsule" ? (s.a.x + s.b.x) / 2 : s.center.x;
  }
  return hinge ? hinge.anchor.x : 0;
}

/** Scale every length about `origin` (mass scales with area). */
export function scaleRobot(r: RobotSpec, factor: number, origin: Vec2 = { x: 0, y: 0 }): RobotSpec {
  const m = (p: Vec2) => tidyV({ x: origin.x + (p.x - origin.x) * factor, y: origin.y + (p.y - origin.y) * factor });
  return {
    ...r,
    parts: r.parts.map((p) => {
      const s = p.shape;
      const radius = clampRadius(s.radius * factor);
      return {
        ...p,
        shape: s.type === "capsule" ? { ...s, a: m(s.a), b: m(s.b), radius } : { ...s, center: m(s.center), radius },
      };
    }),
    joints: r.joints.map((j) => ({ ...j, anchor: m(j.anchor) })),
    sensors: r.sensors.map((s) =>
      s.type === "rangefinder" ? { ...s, origin: m(s.origin), range: Math.min(LIMITS.MAX_RANGE, tidy(s.range * factor)) } : s,
    ),
  };
}
