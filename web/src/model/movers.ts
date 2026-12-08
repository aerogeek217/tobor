// Moving parts of a course (`MovingPart` in crates/model/src/course.rs):
// the motion formulas, mirroring, reach, and the pure editing operations the
// course editor uses. Nothing here mutates its inputs.
import type { CourseSpec, Motion, MoverShape, MovingPart, Vec2 } from "../api/types";
import { LIMITS as L, TERRAIN_HALF_THICKNESS } from "../api/types";
import { add, dist, emptyBox, boxInclude, sub, tidy, tidyV, type Box } from "./geometry";
import { nextId } from "./robot";
import {
  boxCorners,
  boxToWorld,
  farthestFrom,
  mirroredMoverShape,
  moverShapeBounds,
  moverShapeCenter,
  moverShapeDepth,
  moverShapeDistance,
  transformMoverShape,
  translateMoverShape,
  worldToBox,
  type BoxShape,
  type MoverShapeKind,
} from "./moverShape";

export type { MoverShapeKind } from "./moverShape";
export type MotionKind = Motion["type"];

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

export const SHAPE_KINDS: MoverShapeKind[] = ["capsule", "circle", "box"];
export const SHAPE_LABEL: Record<MoverShapeKind, string> = { capsule: "Bar", circle: "Ball", box: "Box" };
export const SHAPE_HELP: Record<MoverShapeKind, string> = {
  capsule: "A bar with rounded ends",
  circle: "A ball",
  box: "A solid box; its corners can be rounded",
};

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

export const transformShape: (s: MoverShape, tf: ArrayLike<number>) => MoverShape = transformMoverShape;

// ---------------------------------------------------------------- mirroring

const mx = (p: Vec2): Vec2 => ({ x: -p.x, y: p.y });

/** `MoverShape::mirrored_x`. */
export const mirroredShape: (s: MoverShape) => MoverShape = mirroredMoverShape;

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
export function moverShapeAt(m: MovingPart, tf: ArrayLike<number> | null, mirrored: boolean): MoverShape {
  if (!tf) return m.shape;
  if (!mirrored) return transformShape(m.shape, tf);
  return mirroredShape(transformShape(mirroredShape(m.shape), tf));
}

// ---------------------------------------------------------------- geometry

export const moverCenter = (m: MovingPart): Vec2 => moverShapeCenter(m.shape);

export function pivotOf(m: MovingPart): Vec2 | null {
  return m.motion.type === "turn" || m.motion.type === "hinge" ? m.motion.pivot : null;
}

/** Distance from the pivot to the farthest point of the part (`MoverShape::farthest_from`). */
export const sweepRadius = (shape: MoverShape, pivot: Vec2): number => farthestFrom(shape, pivot);

/** `MovingPart::reach`: a box holding the part wherever its schedule or pivot can take it. */
export function moverReach(m: MovingPart): Box {
  const sb = moverShapeBounds(m.shape);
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
  for (let i = ms.length - 1; i >= 0; i--) if (moverShapeDistance(ms[i].shape, p) <= tol) return ms[i];
  return null;
}

// ---------------------------------------------------------------- handles

type Quarter = 0 | 1 | 2 | 3;
/** A box's corner, numbered like `boxCorners`: 0 at (+x, +y) of its own frame, counter-clockwise. */
export type CornerHandle = `corner${Quarter}`;
/** A box's side: 0 right (+x), 1 top (+y), 2 left, 3 bottom, in its own frame. */
export type SideHandle = `side${Quarter}`;

/** What a drag on a moving part changes. */
export type MoverHandle = "body" | "a" | "b" | "radius" | "travel" | "pivot" | "rotate" | CornerHandle | SideHandle;

const CORNER_SIGNS: ReadonlyArray<[number, number]> = [
  [1, 1],
  [-1, 1],
  [-1, -1],
  [1, -1],
];
const SIDE_SIGNS: ReadonlyArray<[number, number]> = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];
const QUARTERS: Quarter[] = [0, 1, 2, 3];

export function handleHelp(h: Exclude<MoverHandle, "body">): string {
  if (h === "a" || h === "b") return "drag to reshape";
  if (h === "radius" || h.startsWith("corner") || h.startsWith("side")) return "drag to resize";
  if (h === "rotate") return "drag to turn it";
  return h === "travel" ? "where it travels to" : "the pivot";
}

/** How far a box's turning handle sits beyond its top side, in screen pixels. */
export const ROTATE_HANDLE_PX = 22;

/**
 * The handles a selected part shows on the canvas, in hit-test priority
 * order. `px` is one screen pixel in metres (it places a box's turning handle).
 */
export function moverHandles(m: MovingPart, px = 0.02): Array<{ handle: Exclude<MoverHandle, "body">; at: Vec2 }> {
  const out: Array<{ handle: Exclude<MoverHandle, "body">; at: Vec2 }> = [];
  const mo = m.motion;
  const s = m.shape;
  if (mo.type === "slide") out.push({ handle: "travel", at: add(moverCenter(m), mo.travel) });
  if (mo.type === "turn" || mo.type === "hinge") out.push({ handle: "pivot", at: mo.pivot });
  if (s.type === "capsule") {
    out.push({ handle: "a", at: s.a }, { handle: "b", at: s.b });
  } else if (s.type === "circle") {
    out.push({ handle: "radius", at: { x: s.center.x + s.radius, y: s.center.y } });
  } else {
    out.push({ handle: "rotate", at: rotateHandleAt(s, px) });
    const corners = boxCorners(s);
    for (const i of QUARTERS) out.push({ handle: `corner${i}`, at: corners[i] });
    for (const i of QUARTERS) {
      const [sx, sy] = SIDE_SIGNS[i];
      out.push({ handle: `side${i}`, at: boxToWorld(s.center, s.angle, { x: sx * s.half.x, y: sy * s.half.y }) });
    }
  }
  return out;
}

/** Where a box's turning handle is: beyond the middle of its top side. */
export function rotateHandleAt(s: BoxShape, px = 0.02): Vec2 {
  return boxToWorld(s.center, s.angle, { x: 0, y: s.half.y + ROTATE_HANDLE_PX * px });
}

const clampRadius = (r: number) => Math.min(L.MAX_RADIUS, Math.max(L.MIN_RADIUS, tidy(r, 0.001)));
/** A box's half size along one side, kept within what validation allows. */
const clampHalf = clampRadius;
/** Corner rounding new boxes get. */
export const BOX_ROUNDING = 0.02;
/** A rounding that fits a box of half size `half` (at most half its smaller side, at least the minimum radius). */
const fitRounding = (r: number, half: Vec2) => Math.max(L.MIN_RADIUS, Math.min(r, half.x, half.y));

/** Translate a part, its pivot with it (where it travels to is relative, so it moves too). */
export function translateMover(m: MovingPart, d: Vec2): MovingPart {
  const T = (p: Vec2) => tidyV(add(p, d));
  const shape = translateMoverShape(m.shape, d, tidyV);
  const mo = m.motion;
  const motion: Motion = mo.type === "turn" || mo.type === "hinge" ? { ...mo, pivot: T(mo.pivot) } : mo;
  return { ...m, shape, motion };
}

/**
 * Resize a box by dragging one corner (`sx`, `sy` both ±1) or one side (the
 * other sign 0) to `p`: the opposite corner or side stays put, and the box
 * keeps its angle. It never turns inside out; its rounding shrinks to fit.
 */
export function resizeBox(s: BoxShape, sx: number, sy: number, p: Vec2): BoxShape {
  const q = worldToBox(s.center, s.angle, p);
  let { x: hx, y: hy } = s.half;
  let cx = 0;
  let cy = 0;
  if (sx !== 0) {
    const o = -sx * s.half.x;
    hx = clampHalf((sx * (q.x - o)) / 2);
    cx = o + sx * hx;
  }
  if (sy !== 0) {
    const o = -sy * s.half.y;
    hy = clampHalf((sy * (q.y - o)) / 2);
    cy = o + sy * hy;
  }
  const half = { x: hx, y: hy };
  return { ...s, center: tidyV(boxToWorld(s.center, s.angle, { x: cx, y: cy })), half, radius: fitRounding(s.radius, half) };
}

/** Angle in (−π, π]. */
const wrap = (a: number) => {
  let x = a % (2 * Math.PI);
  if (x <= -Math.PI) x += 2 * Math.PI;
  if (x > Math.PI) x -= 2 * Math.PI;
  return x;
};

/**
 * Turn a box about its centre so its turning handle (beyond its top side)
 * points at `p`; with `step`, to a multiple of `step` radians.
 */
export function turnBox(s: BoxShape, p: Vec2, step?: number): BoxShape {
  if (p.x === s.center.x && p.y === s.center.y) return s;
  let a = wrap(Math.atan2(p.y - s.center.y, p.x - s.center.x) - Math.PI / 2);
  if (step && step > 0) a = wrap(Math.round(a / step) * step);
  return { ...s, angle: tidy(a) };
}

/** A box with a new size (half width and half height), about the same centre; its rounding shrinks to fit. */
export function withBoxHalf(m: MovingPart, half: Vec2): MovingPart {
  const s = m.shape;
  if (s.type !== "box") return m;
  return { ...m, shape: { ...s, half: { ...half }, radius: fitRounding(s.radius, half) } };
}

/**
 * Apply a handle drag to `base` (the part when the drag started): `p` is the
 * pointer in course space, `delta` how far it moved since the drag started.
 * `angleStep` snaps a box's turn.
 */
export function dragMoverHandle(base: MovingPart, handle: MoverHandle, p: Vec2, delta: Vec2, opts: { angleStep?: number } = {}): MovingPart {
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
      return { ...base, motion: { ...mo, travel: tidyV(sub(p, moverShapeCenter(s))) } };
    case "pivot":
      if (mo.type !== "turn" && mo.type !== "hinge") return base;
      return { ...base, motion: { ...mo, pivot: tidyV(p) } };
    case "rotate":
      if (s.type !== "box") return base;
      return { ...base, shape: turnBox(s, p, opts.angleStep) };
    default: {
      if (s.type !== "box") return base;
      const i = Number(handle.slice(-1));
      const [sx, sy] = handle.startsWith("corner") ? CORNER_SIGNS[i] : SIDE_SIGNS[i];
      return { ...base, shape: resizeBox(s, sx, sy, p) };
    }
  }
}

// ---------------------------------------------------------------- new parts

export const DEFAULT_FRICTION = 1;

/** The motion a part gets when switched to `kind`, keeping what carries over (pivot, weight). */
export function motionOfKind(kind: MotionKind, shape: MoverShape, prev?: Motion): Motion {
  const pivot = prev && (prev.type === "turn" || prev.type === "hinge") ? prev.pivot : tidyV(moverShapeCenter(shape));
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

/** A shape of `kind` about the size of `s`, about the same centre and lying the same way. */
function reshaped(s: MoverShape, kind: MoverShapeKind): MoverShape {
  const c = tidyV(moverShapeCenter(s));
  const bar = (dir: number, half: number, radius: number): MoverShape => {
    const dx = Math.cos(dir) * half;
    const dy = Math.sin(dir) * half;
    return { type: "capsule", a: { x: tidy(c.x - dx), y: tidy(c.y - dy) }, b: { x: tidy(c.x + dx), y: tidy(c.y + dy) }, radius };
  };
  const box = (half: Vec2, angle: number): MoverShape => ({ type: "box", center: c, half, angle: tidy(angle), radius: fitRounding(BOX_ROUNDING, half) });
  if (s.type === "capsule") {
    const length = dist(s.a, s.b);
    if (kind === "circle") return { type: "circle", center: c, radius: clampRadius(Math.max(s.radius, length / 4)) };
    const dir = length > 0 ? Math.atan2(s.b.y - s.a.y, s.b.x - s.a.x) : 0;
    return box({ x: clampHalf(length / 2 + s.radius), y: clampHalf(Math.max(s.radius, 0.05)) }, dir);
  }
  if (s.type === "circle") {
    if (kind === "capsule") return bar(0, tidy(Math.max(s.radius * 2, 0.2)), clampRadius(Math.min(s.radius, 0.05)));
    return box({ x: s.radius, y: s.radius }, 0);
  }
  // A box: a bar along its longer side, or a ball about its size.
  const wide = s.half.x >= s.half.y;
  const along = wide ? s.half.x : s.half.y;
  const across = wide ? s.half.y : s.half.x;
  if (kind === "circle") return { type: "circle", center: c, radius: clampRadius(Math.max(across, along / 2)) };
  return bar(wide ? s.angle : s.angle + Math.PI / 2, tidy(Math.max(along - across, 0.05)), clampRadius(across));
}

/**
 * The part with another shape of about its size, keeping its centre and its
 * motion. A loose part keeps its lowest point, so it stays on what it lay on.
 */
export function withShapeKind(m: MovingPart, kind: MoverShapeKind): MovingPart {
  if (m.shape.type === kind) return m;
  let shape = reshaped(m.shape, kind);
  if (m.motion.type === "loose") {
    const before = moverShapeBounds(m.shape).minY;
    const after = moverShapeBounds(shape).minY;
    shape = translateMoverShape(shape, { x: 0, y: before - after }, tidyV);
  }
  return { ...m, shape };
}

/**
 * A new part with sensible settings for its motion, placed at `at`. `ground`
 * is the height of the ground under `at`, if any: a loose part is set down on
 * it.
 */
export function newMover(id: number, kind: MotionKind, shape: MoverShapeKind, at: Vec2, ground: number | null = null): MovingPart {
  const half = kind === "hinge" ? 1.5 : kind === "turn" ? 1 : kind === "slide" ? 0.75 : 0.4;
  const r = shape === "circle" ? (kind === "loose" ? 0.25 : 0.4) : 0.05;
  const c = tidyV(at);
  let ps: MoverShape =
    shape === "circle"
      ? { type: "circle", center: c, radius: r }
      : shape === "box"
        ? { type: "box", center: c, half: kind === "loose" ? { x: 0.25, y: 0.25 } : { x: half, y: 0.1 }, angle: 0, radius: BOX_ROUNDING }
        : { type: "capsule", a: { x: tidy(c.x - half), y: c.y }, b: { x: tidy(c.x + half), y: c.y }, radius: r };
  if (kind === "loose" && ground !== null && ground <= at.y + 0.5) {
    const y = tidy(ground + TERRAIN_HALF_THICKNESS + moverShapeDepth(ps) + 0.005, 0.001);
    ps = translateMoverShape(ps, { x: 0, y: y - c.y }, (p) => ({ x: p.x, y }));
  }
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
      const b = moverShapeBounds(m.shape);
      return b.minX <= box.maxX && b.maxX >= box.minX && b.minY <= box.maxY && b.maxY >= box.minY;
    })
    .map((m) => m.id);
}

/** The part swung to angle `a` about its pivot (for drawing a hinge's limits). */
export function swungShape(m: MovingPart, angle: number): MoverShape {
  const p = pivotOf(m);
  if (!p) return m.shape;
  return transformShape(m.shape, rotationAbout(p, angle));
}
