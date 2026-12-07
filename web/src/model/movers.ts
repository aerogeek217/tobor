// Moving parts of a course (`MovingPart` in crates/model/src/course.rs):
// the motion formulas, mirroring, reach, and the pure editing operations the
// course editor uses. Nothing here mutates its inputs.
import type { CourseSpec, Motion, MovingPart, PartShape, Vec2 } from "../api/types";
import { LIMITS as L, TERRAIN_HALF_THICKNESS } from "../api/types";
import { add, dist, emptyBox, boxInclude, sub, tidy, tidyV, type Box } from "./geometry";
import { nextId, shapeBounds, shapeCenter, shapeDistance } from "./robot";

export type MotionKind = Motion["type"];
export type MoverShapeKind = PartShape["type"];

/** A transform `[x, y, angle]`: a point p of the part as drawn goes to (x, y) + rotate(p, angle). */
export type Tf = [number, number, number];

export const MOTION_KINDS: MotionKind[] = ["slide", "turn", "hinge", "loose"];

/** Plain words for each motion, as a choice ("It …"). */
export const MOTION_LABEL: Record<MotionKind, string> = {
  slide: "Slides back and forth",
  turn: "Turns steadily",
  hinge: "Swings on a pivot",
  loose: "Lies loose",
};

/** Short names (lists, chips). */
export const MOTION_SHORT: Record<MotionKind, string> = {
  slide: "platform",
  turn: "turning bar",
  hinge: "seesaw",
  loose: "loose",
};

export const MOTION_HELP: Record<MotionKind, string> = {
  slide:
    "A platform: it travels in a straight line to a second position and back, smoothly, in a set time, without turning. Nothing can push it or slow it.",
  turn: "It turns steadily about a fixed pivot. Nothing can push it or slow it.",
  hinge:
    "It swings freely about a fixed pivot under gravity and whatever rests on it or pushes it: a seesaw, a trapdoor, a swinging gate.",
  loose: "It lies where it is put and can be pushed, rolled and stood on.",
};

export const SHAPE_LABEL: Record<MoverShapeKind, string> = { capsule: "Bar", circle: "Ball" };

/** True for motions that follow a schedule and that nothing can push (slide, turn). */
export const isScheduled = (m: Motion): boolean => m.type === "slide" || m.type === "turn";

/** The course's moving parts (courses saved before moving parts existed have none). */
export const moversOf = (c: CourseSpec): MovingPart[] => c.movers ?? [];

/** A course with `movers` present (old saved courses lack the key). */
export function withMovers(c: CourseSpec): CourseSpec {
  return Array.isArray(c.movers) ? c : { ...c, movers: [] };
}

// ---------------------------------------------------------------- formulas

/**
 * `MovingPart::scheduled_transform`: where a slide or turn part is at time
 * `t` seconds; null for hinge and loose parts, which are simulated.
 */
export function scheduledTransform(m: MovingPart, t: number): Tf | null {
  const mo = m.motion;
  if (mo.type === "slide") {
    const s = 0.5 * (1 - Math.cos((2 * Math.PI * t) / mo.period));
    return [mo.travel.x * s, mo.travel.y * s, 0];
  }
  if (mo.type === "turn") {
    const a = mo.speed * t;
    const c = Math.cos(a);
    const sn = Math.sin(a);
    // The pivot stays put: origin = pivot − rotate(pivot, angle).
    return [mo.pivot.x - (mo.pivot.x * c - mo.pivot.y * sn), mo.pivot.y - (mo.pivot.x * sn + mo.pivot.y * c), a];
  }
  return null;
}

/** A rotation by `angle` about `pivot`, as a transform. */
export function rotationAbout(pivot: Vec2, angle: number): Tf {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [pivot.x - (pivot.x * c - pivot.y * s), pivot.y - (pivot.x * s + pivot.y * c), angle];
}

/**
 * Transforms of every part at time `t` as laid out in a trajectory
 * (`x, y, angle` per part): scheduled parts by their formula, hinged and
 * loose parts where they are drawn.
 */
export function scheduledPose(movers: readonly MovingPart[], t: number, out?: Float32Array): Float32Array {
  const buf = out && out.length >= 3 * movers.length ? out : new Float32Array(3 * movers.length);
  movers.forEach((m, i) => {
    const tf = scheduledTransform(m, t) ?? [0, 0, 0];
    buf[3 * i] = tf[0];
    buf[3 * i + 1] = tf[1];
    buf[3 * i + 2] = tf[2];
  });
  return buf;
}

export const applyTf = (tf: ArrayLike<number>, p: Vec2): Vec2 => {
  const c = Math.cos(tf[2]);
  const s = Math.sin(tf[2]);
  return { x: tf[0] + p.x * c - p.y * s, y: tf[1] + p.x * s + p.y * c };
};

export function transformShape(s: PartShape, tf: ArrayLike<number>): PartShape {
  return s.type === "capsule"
    ? { type: "capsule", a: applyTf(tf, s.a), b: applyTf(tf, s.b), radius: s.radius }
    : { type: "circle", center: applyTf(tf, s.center), radius: s.radius };
}

// ---------------------------------------------------------------- mirroring

const mx = (p: Vec2): Vec2 => ({ x: -p.x, y: p.y });

export function mirroredShape(s: PartShape): PartShape {
  return s.type === "capsule" ? { type: "capsule", a: mx(s.a), b: mx(s.b), radius: s.radius } : { type: "circle", center: mx(s.center), radius: s.radius };
}

/** `Motion::mirrored_x`. */
export function mirroredMotion(m: Motion): Motion {
  switch (m.type) {
    case "slide":
      return { type: "slide", travel: mx(m.travel), period: m.period };
    case "turn":
      return { type: "turn", pivot: mx(m.pivot), speed: -m.speed };
    case "hinge":
      return { ...m, pivot: mx(m.pivot), limits: m.limits ? { min: -m.limits.max, max: -m.limits.min } : null };
    case "loose":
      return { ...m };
  }
}

/** `MovingPart::mirrored_x`. */
export function mirroredMover(m: MovingPart): MovingPart {
  return { id: m.id, shape: mirroredShape(m.shape), friction: m.friction, motion: mirroredMotion(m.motion) };
}

/**
 * Where a moving part is, in the course as authored, given its transform
 * from a trajectory. In a mirrored replay or playground the transform applies
 * to the part reflected across x = 0 and the result is reflected back
 * (protocol.rs, "Binary trajectory message").
 */
export function moverShapeAt(m: MovingPart, tf: ArrayLike<number> | null, mirrored: boolean): PartShape {
  if (!tf) return m.shape;
  if (!mirrored) return transformShape(m.shape, tf);
  return mirroredShape(transformShape(mirroredShape(m.shape), tf));
}

// ---------------------------------------------------------------- geometry

export const moverCenter = (m: MovingPart): Vec2 => shapeCenter(m.shape);

export function pivotOf(m: MovingPart): Vec2 | null {
  return m.motion.type === "turn" || m.motion.type === "hinge" ? m.motion.pivot : null;
}

/** Distance from the pivot to the farthest point of the part. */
export function sweepRadius(shape: PartShape, pivot: Vec2): number {
  return shape.type === "capsule" ? Math.max(dist(pivot, shape.a), dist(pivot, shape.b)) + shape.radius : dist(pivot, shape.center) + shape.radius;
}

/** `MovingPart::reach`: a box holding the part wherever its schedule or pivot can take it. */
export function moverReach(m: MovingPart): Box {
  const sb = shapeBounds(m.shape);
  const b: Box = { ...sb };
  const mo = m.motion;
  if (mo.type === "slide") {
    boxInclude(b, { x: sb.minX + mo.travel.x, y: sb.minY + mo.travel.y });
    boxInclude(b, { x: sb.maxX + mo.travel.x, y: sb.maxY + mo.travel.y });
  } else if (mo.type === "turn" || mo.type === "hinge") {
    const far = sweepRadius(m.shape, mo.pivot);
    boxInclude(b, { x: mo.pivot.x - far, y: mo.pivot.y - far });
    boxInclude(b, { x: mo.pivot.x + far, y: mo.pivot.y + far });
  }
  return b;
}

/** Bounds of every moving part's reach (empty for a course without any). */
export function moversBounds(c: CourseSpec): Box {
  const b = emptyBox();
  for (const m of moversOf(c)) {
    const r = moverReach(m);
    boxInclude(b, { x: r.minX, y: r.minY });
    boxInclude(b, { x: r.maxX, y: r.maxY });
  }
  return b;
}

/** Fastest a sliding part travels (at the middle of its run), m/s: π |travel| / period. */
export function slidePeakSpeed(m: Motion): number {
  return m.type === "slide" ? (Math.PI * Math.hypot(m.travel.x, m.travel.y)) / m.period : 0;
}

/** The moving part under a point (topmost = last drawn), within `tol` metres. */
export function moverAt(c: CourseSpec, p: Vec2, tol = 0): MovingPart | null {
  const ms = moversOf(c);
  for (let i = ms.length - 1; i >= 0; i--) if (shapeDistance(ms[i].shape, p) <= tol) return ms[i];
  return null;
}

// ---------------------------------------------------------------- handles

/** What a drag on a moving part changes. */
export type MoverHandle = "body" | "a" | "b" | "radius" | "travel" | "pivot";

export const HANDLE_HELP: Record<Exclude<MoverHandle, "body">, string> = {
  a: "drag to reshape",
  b: "drag to reshape",
  radius: "drag to resize",
  travel: "where it travels to",
  pivot: "the pivot",
};

/** The handles a selected part shows on the canvas, in hit-test priority order. */
export function moverHandles(m: MovingPart): Array<{ handle: Exclude<MoverHandle, "body">; at: Vec2 }> {
  const out: Array<{ handle: Exclude<MoverHandle, "body">; at: Vec2 }> = [];
  const mo = m.motion;
  if (mo.type === "slide") out.push({ handle: "travel", at: add(moverCenter(m), mo.travel) });
  if (mo.type === "turn" || mo.type === "hinge") out.push({ handle: "pivot", at: mo.pivot });
  if (m.shape.type === "capsule") {
    out.push({ handle: "a", at: m.shape.a }, { handle: "b", at: m.shape.b });
  } else {
    out.push({ handle: "radius", at: { x: m.shape.center.x + m.shape.radius, y: m.shape.center.y } });
  }
  return out;
}

const clampRadius = (r: number) => Math.min(L.MAX_RADIUS, Math.max(L.MIN_RADIUS, tidy(r, 0.001)));

/** Translate a part, its pivot with it (where it travels to is relative, so it moves too). */
export function translateMover(m: MovingPart, d: Vec2): MovingPart {
  const T = (p: Vec2) => tidyV(add(p, d));
  const shape: PartShape = m.shape.type === "capsule" ? { ...m.shape, a: T(m.shape.a), b: T(m.shape.b) } : { ...m.shape, center: T(m.shape.center) };
  const mo = m.motion;
  const motion: Motion = mo.type === "turn" || mo.type === "hinge" ? { ...mo, pivot: T(mo.pivot) } : mo;
  return { ...m, shape, motion };
}

/**
 * Apply a handle drag to `base` (the part when the drag started): `p` is the
 * pointer in course space, `delta` how far it moved since the drag started.
 */
export function dragMoverHandle(base: MovingPart, handle: MoverHandle, p: Vec2, delta: Vec2): MovingPart {
  const s = base.shape;
  const mo = base.motion;
  switch (handle) {
    case "body":
      return translateMover(base, delta);
    case "a":
    case "b":
      if (s.type !== "capsule") return base;
      return { ...base, shape: { ...s, [handle]: tidyV(p) } };
    case "radius":
      if (s.type === "circle") return { ...base, shape: { ...s, radius: clampRadius(dist(s.center, p)) } };
      return base;
    case "travel":
      if (mo.type !== "slide") return base;
      return { ...base, motion: { ...mo, travel: tidyV(sub(p, shapeCenter(s))) } };
    case "pivot":
      if (mo.type !== "turn" && mo.type !== "hinge") return base;
      return { ...base, motion: { ...mo, pivot: tidyV(p) } };
  }
}

// ---------------------------------------------------------------- new parts

export const DEFAULT_FRICTION = 1;

/** The motion a part gets when switched to `kind`, keeping what carries over (pivot, weight). */
export function motionOfKind(kind: MotionKind, shape: PartShape, prev?: Motion): Motion {
  const pivot = prev && (prev.type === "turn" || prev.type === "hinge") ? prev.pivot : tidyV(shapeCenter(shape));
  const density = prev && (prev.type === "hinge" || prev.type === "loose") ? prev.density : null;
  switch (kind) {
    case "slide":
      return prev?.type === "slide" ? prev : { type: "slide", travel: { x: 3, y: 0 }, period: 6 };
    case "turn":
      return prev?.type === "turn" ? prev : { type: "turn", pivot, speed: 0.5 };
    case "hinge":
      return prev?.type === "hinge" ? prev : { type: "hinge", pivot, density: density ?? 100, limits: { min: -0.35, max: 0.35 }, damping: 5 };
    case "loose":
      return prev?.type === "loose" ? prev : { type: "loose", density: density ?? 50 };
  }
}

export function withMotionKind(m: MovingPart, kind: MotionKind): MovingPart {
  if (m.motion.type === kind) return m;
  return { ...m, motion: motionOfKind(kind, m.shape, m.motion) };
}

/** A bar becomes a ball of about its size, and back, keeping its centre. */
export function withShapeKind(m: MovingPart, kind: MoverShapeKind): MovingPart {
  const s = m.shape;
  if (s.type === kind) return m;
  const c = tidyV(shapeCenter(s));
  if (s.type === "capsule") {
    const r = clampRadius(Math.max(s.radius, dist(s.a, s.b) / 4));
    return { ...m, shape: { type: "circle", center: c, radius: r } };
  }
  const half = Math.max(s.radius * 2, 0.2);
  return { ...m, shape: { type: "capsule", a: { x: tidy(c.x - half), y: c.y }, b: { x: tidy(c.x + half), y: c.y }, radius: clampRadius(Math.min(s.radius, 0.05)) } };
}

/**
 * A new part with sensible settings for its motion, placed at `at`. `ground`
 * is the height of the ground under `at`, if any: a loose part is set down on
 * it.
 */
export function newMover(id: number, kind: MotionKind, shape: MoverShapeKind, at: Vec2, ground: number | null = null): MovingPart {
  const half = kind === "hinge" ? 1.5 : kind === "turn" ? 1 : kind === "slide" ? 0.75 : 0.4;
  const r = shape === "circle" ? (kind === "loose" ? 0.25 : 0.4) : 0.05;
  let c = tidyV(at);
  if (kind === "loose" && ground !== null && ground <= at.y + 0.5) c = { x: c.x, y: tidy(ground + TERRAIN_HALF_THICKNESS + r + 0.005, 0.001) };
  const ps: PartShape =
    shape === "circle"
      ? { type: "circle", center: c, radius: r }
      : { type: "capsule", a: { x: tidy(c.x - half), y: c.y }, b: { x: tidy(c.x + half), y: c.y }, radius: r };
  return { id, shape: ps, friction: kind === "loose" ? 0.8 : DEFAULT_FRICTION, motion: motionOfKind(kind, ps) };
}

// ---------------------------------------------------------------- course edits

const withList = (c: CourseSpec, movers: MovingPart[]): CourseSpec => ({ ...c, movers });

export const nextMoverId = (c: CourseSpec): number => nextId(moversOf(c));

export function addMover(c: CourseSpec, m: MovingPart): CourseSpec {
  return withList(c, [...moversOf(c), m]);
}

export function updateMover(c: CourseSpec, id: number, fn: (m: MovingPart) => MovingPart): CourseSpec {
  let changed = false;
  const list = moversOf(c).map((m) => {
    if (m.id !== id) return m;
    const n = fn(m);
    if (n !== m) changed = true;
    return n;
  });
  return changed ? withList(c, list) : c;
}

export function deleteMovers(c: CourseSpec, ids: readonly number[]): CourseSpec {
  const kill = new Set(ids);
  const list = moversOf(c).filter((m) => !kill.has(m.id));
  return list.length === moversOf(c).length ? c : withList(c, list);
}

/** Move parts by `delta` from where they are in `base` (a drag's starting course). */
export function translateMovers(c: CourseSpec, ids: readonly number[], delta: Vec2, base: CourseSpec = c): CourseSpec {
  const sel = new Set(ids);
  const from = new Map(moversOf(base).map((m) => [m.id, m]));
  return withList(
    c,
    moversOf(c).map((m) => (sel.has(m.id) && from.has(m.id) ? translateMover(from.get(m.id)!, delta) : m)),
  );
}

/** Copies of parts, offset by `offset`, with new ids. Returns the new ids too. */
export function duplicateMovers(c: CourseSpec, ids: readonly number[], offset: Vec2 = { x: 0.5, y: 0.5 }): { course: CourseSpec; ids: number[] } {
  const sel = new Set(ids);
  let next = nextMoverId(c);
  const copies: MovingPart[] = [];
  for (const m of moversOf(c)) {
    if (!sel.has(m.id)) continue;
    copies.push({ ...translateMover(m, offset), id: next++ });
  }
  return { course: withList(c, [...moversOf(c), ...copies]), ids: copies.map((m) => m.id) };
}

/** True when the course has a part that follows a schedule (so a preview shows something). */
export const hasScheduled = (c: CourseSpec): boolean => moversOf(c).some((m) => isScheduled(m.motion));

/** Parts whose box overlaps `box` (marquee selection). */
export function moversInBox(c: CourseSpec, box: Box): number[] {
  return moversOf(c)
    .filter((m) => {
      const b = shapeBounds(m.shape);
      return b.minX <= box.maxX && b.maxX >= box.minX && b.minY <= box.maxY && b.maxY >= box.minY;
    })
    .map((m) => m.id);
}

/** Endpoint of a hinge part's swing to angle `a` about its pivot (for drawing limits). */
export function swungShape(m: MovingPart, angle: number): PartShape {
  const p = pivotOf(m);
  if (!p) return m.shape;
  return transformShape(m.shape, rotationAbout(p, angle));
}

