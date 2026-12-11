// Pure renderer for a course's moving parts. With `pose` (a trajectory's
// moving-part transforms, `x, y, angle` per part in `CourseSpec::movers`
// order) they are drawn where the stream puts them, following the
// mirrored-replay rule; without it they are drawn as placed. In the editor,
// `guides` also shows where a sliding part travels and what a turning or
// swinging part sweeps.
import type { MoverShape, MovingPart, Vec2 } from "../api/types";
import { add, dist } from "../model/geometry";
import { moverCenter, moverShapeAt, pivotOf, sweepRadius, swungShape } from "../model/movers";
import { boxCorners, translateMoverShape } from "../model/moverShape";
import { shapePath, type Look } from "./drawRobot";
import { drawMoversFriendly } from "./friendlyCourse";
import { worldTransform, type Viewport } from "./viewport";
import { theme } from "./theme";

export interface DrawMoversOptions {
  view: Viewport;
  /** Default "precise". "friendly": cool shapes with the dark outline, no editor extras. */
  look?: Look;
  /** Per-part transforms from a trajectory, or null/undefined for "as placed". */
  pose?: ArrayLike<number> | null;
  /** The transforms are those of a mirrored run (see protocol.rs). */
  mirrored?: boolean;
  alpha?: number;
  /** Editor: where each part travels to / what it sweeps. */
  guides?: boolean;
  /** Editor: also draw each part faintly where it is placed (while a preview moves them). */
  placedGhost?: boolean;
  selected?: ReadonlySet<number>;
  flagged?: ReadonlySet<number>;
  hovered?: number | null;
}

export const MOVER_FILL = "#132a33";
export const MOVER_STROKE = theme.cool;

function tfOf(pose: ArrayLike<number> | null | undefined, i: number): ArrayLike<number> | null {
  if (!pose || pose.length < 3 * i + 3) return null;
  return [pose[3 * i], pose[3 * i + 1], pose[3 * i + 2]];
}

/**
 * Add a moving part's outline to the current path, grown by `inflate`: a bar
 * or a ball as robots draw them, or a box turned by its angle with its
 * corners rounded.
 */
export function moverPath(ctx: CanvasRenderingContext2D, s: MoverShape, inflate = 0): void {
  if (s.type !== "box") {
    shapePath(ctx, s, inflate);
    return;
  }
  const r = Math.max(0, Math.min(s.radius, s.half.x, s.half.y) + inflate);
  const inner = { x: Math.max(0, s.half.x - s.radius), y: Math.max(0, s.half.y - s.radius) };
  // The centres of the corner arcs, counter-clockwise from (+x, +y) of the box's own frame.
  const centres = boxCorners({ center: s.center, half: inner, angle: s.angle });
  centres.forEach((c, i) => {
    const a0 = s.angle + (i * Math.PI) / 2;
    if (i === 0) ctx.moveTo(c.x + r * Math.cos(a0), c.y + r * Math.sin(a0));
    ctx.arc(c.x, c.y, r, a0, a0 + Math.PI / 2);
  });
  ctx.closePath();
}

function outline(ctx: CanvasRenderingContext2D, s: MoverShape, inflate = 0) {
  ctx.beginPath();
  moverPath(ctx, s, inflate);
}

export function drawMovers(ctx: CanvasRenderingContext2D, movers: readonly MovingPart[], opts: DrawMoversOptions): void {
  if (!movers.length) return;
  if (opts.look === "friendly") {
    ctx.save();
    ctx.globalAlpha = opts.alpha ?? 1;
    drawMoversFriendly(ctx, movers, opts.view, opts.pose ?? null, !!opts.mirrored);
    ctx.restore();
    return;
  }
  const v = opts.view;
  const px = 1 / v.scale;
  ctx.save();
  ctx.setTransform(...worldTransform(v));
  ctx.globalAlpha = opts.alpha ?? 1;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  if (opts.guides) for (const m of movers) drawGuide(ctx, m, px, opts.selected?.has(m.id) ?? false);

  if (opts.placedGhost && opts.pose) {
    ctx.setLineDash([3 * px, 3 * px]);
    ctx.lineWidth = px;
    ctx.strokeStyle = "rgba(98,198,227,0.35)";
    for (const m of movers) {
      outline(ctx, m.shape);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  movers.forEach((m, i) => {
    const s = moverShapeAt(m, tfOf(opts.pose, i), !!opts.mirrored);
    const sel = opts.selected?.has(m.id);
    const hov = opts.hovered === m.id;
    if (opts.flagged?.has(m.id)) {
      outline(ctx, s, 4 * px);
      ctx.fillStyle = theme.dangerSoft;
      ctx.fill();
    }
    if (sel) {
      outline(ctx, s, 3 * px);
      ctx.fillStyle = theme.accentSoft;
      ctx.fill();
    }
    outline(ctx, s);
    ctx.fillStyle = MOVER_FILL;
    ctx.fill();
    ctx.strokeStyle = sel ? theme.accent : hov ? "#9ee0f2" : MOVER_STROKE;
    ctx.lineWidth = (sel || hov ? 2 : 1.5) * px;
    ctx.stroke();
    // A ball shows a spoke so rolling reads.
    if (s.type === "circle" && s.radius / px > 6) {
      const tf = tfOf(opts.pose, i);
      let a = tf ? tf[2] : 0;
      if (opts.mirrored) a = -a;
      ctx.beginPath();
      ctx.moveTo(s.center.x, s.center.y);
      ctx.lineTo(s.center.x + Math.cos(a) * s.radius * 0.8, s.center.y + Math.sin(a) * s.radius * 0.8);
      ctx.lineWidth = px;
      ctx.stroke();
    }
    // The pivot of a turning or swinging part stays put.
    const p = pivotOf(m);
    if (p) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3 * px, 0, Math.PI * 2);
      ctx.fillStyle = theme.bg;
      ctx.fill();
      ctx.lineWidth = 1.5 * px;
      ctx.strokeStyle = sel ? theme.accent : MOVER_STROKE;
      ctx.stroke();
    }
  });
  ctx.restore();
}

function drawGuide(ctx: CanvasRenderingContext2D, m: MovingPart, px: number, selected: boolean) {
  const mo = m.motion;
  const color = selected ? "rgba(255,138,61,0.75)" : "rgba(98,198,227,0.5)";
  ctx.strokeStyle = color;
  ctx.lineWidth = px;
  ctx.setLineDash([5 * px, 4 * px]);
  if (mo.type === "slide") {
    const c = moverCenter(m);
    const e = add(c, mo.travel);
    ctx.beginPath();
    ctx.moveTo(c.x, c.y);
    ctx.lineTo(e.x, e.y);
    ctx.stroke();
    outline(ctx, translateMoverShape(m.shape, mo.travel));
    ctx.stroke();
    ctx.setLineDash([]);
    arrowHead(ctx, c, e, px, color);
    arrowHead(ctx, e, c, px, color);
  } else if (mo.type === "turn") {
    const r = sweepRadius(m.shape, mo.pivot);
    ctx.beginPath();
    ctx.arc(mo.pivot.x, mo.pivot.y, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    // Which way it turns: an arrow on the sweep circle.
    if (mo.speed !== 0 && r > 0) {
      const a0 = Math.PI / 2;
      const a1 = a0 + Math.sign(mo.speed) * Math.min(0.6, (18 * px) / r);
      const p0 = { x: mo.pivot.x + r * Math.cos(a0), y: mo.pivot.y + r * Math.sin(a0) };
      const p1 = { x: mo.pivot.x + r * Math.cos(a1), y: mo.pivot.y + r * Math.sin(a1) };
      arrowHead(ctx, p0, p1, px, color);
    }
  } else if (mo.type === "hinge") {
    const r = sweepRadius(m.shape, mo.pivot);
    if (mo.limits) {
      for (const a of [mo.limits.min, mo.limits.max]) {
        outline(ctx, swungShape(m, a));
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.beginPath();
      // The swing as an arc through the part's far end.
      const far = farthestAngle(m);
      ctx.arc(mo.pivot.x, mo.pivot.y, r, far + mo.limits.min, far + mo.limits.max);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(mo.pivot.x, mo.pivot.y, r, far + Math.PI + mo.limits.min, far + Math.PI + mo.limits.max);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(mo.pivot.x, mo.pivot.y, r, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }
  ctx.setLineDash([]);
}

/** Direction from the pivot to the part's farthest point. */
function farthestAngle(m: MovingPart): number {
  const p = pivotOf(m)!;
  const s = m.shape;
  const far = (pts: Vec2[]) => pts.reduce((best, q) => (dist(q, p) > dist(best, p) ? q : best));
  const q = s.type === "capsule" ? far([s.a, s.b]) : s.type === "box" ? far(boxCorners(s)) : s.center;
  return Math.atan2(q.y - p.y, q.x - p.x);
}

function arrowHead(ctx: CanvasRenderingContext2D, from: { x: number; y: number }, to: { x: number; y: number }, px: number, color: string) {
  const a = Math.atan2(to.y - from.y, to.x - from.x);
  const L = 7 * px;
  ctx.beginPath();
  ctx.moveTo(to.x, to.y);
  ctx.lineTo(to.x - L * Math.cos(a - 0.45), to.y - L * Math.sin(a - 0.45));
  ctx.moveTo(to.x, to.y);
  ctx.lineTo(to.x - L * Math.cos(a + 0.45), to.y - L * Math.sin(a + 0.45));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25 * px;
  ctx.stroke();
}
