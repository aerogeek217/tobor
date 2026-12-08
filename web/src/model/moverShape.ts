// Geometry of a moving part's shape (`MoverShape` in crates/model/src/course.rs):
// a bar or a ball as robots use, or a box with rounded corners. Bars and balls
// are also `PartShape`s, so these functions accept a robot part's shape too.
// Nothing here mutates its inputs.
import type { MoverShape, Vec2 } from "../api/types";
import { boxInclude, dist, emptyBox, pointCapsuleDistance, pointCircleDistance, type Box } from "./geometry";

export type MoverShapeKind = MoverShape["type"];
export type BoxShape = Extract<MoverShape, { type: "box" }>;

/** A point given in a box's own frame (x along its width, y along its height), in course space. */
export function boxToWorld(center: Vec2, angle: number, p: Vec2): Vec2 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return { x: center.x + p.x * c - p.y * s, y: center.y + p.x * s + p.y * c };
}

/** A course-space point in a box's own frame. */
export function worldToBox(center: Vec2, angle: number, p: Vec2): Vec2 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const dx = p.x - center.x;
  const dy = p.y - center.y;
  return { x: dx * c + dy * s, y: -dx * s + dy * c };
}

/**
 * `MoverShape::corners`: a box's outline before rounding, counter-clockwise
 * from the corner at (+half.x, +half.y) in its own frame.
 */
export function boxCorners(b: Pick<BoxShape, "center" | "half" | "angle">): [Vec2, Vec2, Vec2, Vec2] {
  const { center, half, angle } = b;
  return [
    boxToWorld(center, angle, { x: half.x, y: half.y }),
    boxToWorld(center, angle, { x: -half.x, y: half.y }),
    boxToWorld(center, angle, { x: -half.x, y: -half.y }),
    boxToWorld(center, angle, { x: half.x, y: -half.y }),
  ];
}

/** `MoverShape::corners`: null for bars and balls. */
export const moverCorners = (s: MoverShape): [Vec2, Vec2, Vec2, Vec2] | null => (s.type === "box" ? boxCorners(s) : null);

/** `MoverShape::bounds`: a box holding the shape (for a box, its unrounded outline). */
export function moverShapeBounds(s: MoverShape): Box {
  const b = emptyBox();
  if (s.type === "capsule") {
    boxInclude(b, s.a, s.radius);
    boxInclude(b, s.b, s.radius);
  } else if (s.type === "circle") {
    boxInclude(b, s.center, s.radius);
  } else {
    for (const p of boxCorners(s)) boxInclude(b, p);
  }
  return b;
}

/** `MoverShape::center`: geometric centre, also the centre of mass. */
export function moverShapeCenter(s: MoverShape): Vec2 {
  return s.type === "capsule" ? { x: (s.a.x + s.b.x) / 2, y: (s.a.y + s.b.y) / 2 } : s.center;
}

/** `MoverShape::area`, m², a box's corners rounded. */
export function moverShapeArea(s: MoverShape): number {
  if (s.type === "capsule") return dist(s.a, s.b) * 2 * s.radius + Math.PI * s.radius * s.radius;
  if (s.type === "circle") return Math.PI * s.radius * s.radius;
  return 4 * s.half.x * s.half.y - (4 - Math.PI) * s.radius * s.radius;
}

/** `MoverShape::farthest_from`: the farthest any point of the shape is from `p`. */
export function farthestFrom(s: MoverShape, p: Vec2): number {
  if (s.type === "capsule") return Math.max(dist(p, s.a), dist(p, s.b)) + s.radius;
  if (s.type === "circle") return dist(p, s.center) + s.radius;
  return Math.max(...boxCorners(s).map((c) => dist(p, c)));
}

/** Signed distance from `p` to the shape's surface (negative inside), corners rounded. */
export function moverShapeDistance(s: MoverShape, p: Vec2): number {
  if (s.type === "capsule") return pointCapsuleDistance(p, s.a, s.b, s.radius);
  if (s.type === "circle") return pointCircleDistance(p, s.center, s.radius);
  const q = worldToBox(s.center, s.angle, p);
  const r = Math.min(s.radius, s.half.x, s.half.y);
  const dx = Math.abs(q.x) - (s.half.x - r);
  const dy = Math.abs(q.y) - (s.half.y - r);
  const outside = Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
  const inside = Math.min(Math.max(dx, dy), 0);
  return outside + inside - r;
}

const mx = (p: Vec2): Vec2 => ({ x: -p.x, y: p.y });

/** `MoverShape::mirrored_x`: reflected across x = 0 (a box's angle flips). */
export function mirroredMoverShape(s: MoverShape): MoverShape {
  if (s.type === "capsule") return { type: "capsule", a: mx(s.a), b: mx(s.b), radius: s.radius };
  if (s.type === "circle") return { type: "circle", center: mx(s.center), radius: s.radius };
  return { type: "box", center: mx(s.center), half: { ...s.half }, angle: -s.angle, radius: s.radius };
}

/** The shape moved by a transform `[x, y, angle]` (a point p goes to (x, y) + rotate(p, angle)). */
export function transformMoverShape(s: MoverShape, tf: ArrayLike<number>): MoverShape {
  const c = Math.cos(tf[2]);
  const sn = Math.sin(tf[2]);
  const T = (p: Vec2): Vec2 => ({ x: tf[0] + p.x * c - p.y * sn, y: tf[1] + p.x * sn + p.y * c });
  if (s.type === "capsule") return { type: "capsule", a: T(s.a), b: T(s.b), radius: s.radius };
  if (s.type === "circle") return { type: "circle", center: T(s.center), radius: s.radius };
  return { type: "box", center: T(s.center), half: { ...s.half }, angle: s.angle + tf[2], radius: s.radius };
}

/** The shape moved by `d`. */
export function translateMoverShape(s: MoverShape, d: Vec2, round: (p: Vec2) => Vec2 = (p) => p): MoverShape {
  const T = (p: Vec2) => round({ x: p.x + d.x, y: p.y + d.y });
  if (s.type === "capsule") return { ...s, a: T(s.a), b: T(s.b) };
  return { ...s, center: T(s.center) };
}

/** How far the shape's lowest point is below its centre. */
export function moverShapeDepth(s: MoverShape): number {
  const c = moverShapeCenter(s);
  return c.y - moverShapeBounds(s).minY;
}
