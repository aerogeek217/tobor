// The friendly look of a course (arenas): solid ground with a green top line
// and a dark outline, no hatching; the goal as a pole with an orange pennant;
// a quiet start marker; moving parts as cool shapes with the dark outline.
import { TERRAIN_HALF_THICKNESS, type CourseSpec, type MovingPart, type Vec2 } from "../api/types";
import { isXMonotonic } from "../model/geometry";
import { moverShapeAt, pivotOf } from "../model/movers";
import { worldToScreen, worldTransform, type Viewport } from "./viewport";
import { friendly } from "./theme";
import type { DrawCourseOptions } from "./drawCourse";
import { moverPath } from "./drawMovers";

export function drawCourseFriendly(ctx: CanvasRenderingContext2D, course: CourseSpec, opts: DrawCourseOptions): void {
  const v = opts.view;
  ctx.save();
  ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
  ctx.globalAlpha = opts.alpha ?? 1;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  const S = (p: Vec2) => worldToScreen(v, p);
  const bottom = v.height + 10;
  // The top line straddles the physical surface's centre line; at least 5 px.
  const top = Math.max(5, 2 * TERRAIN_HALF_THICKNESS * v.scale);

  if (opts.showFlags !== false && opts.showGoalRadius) {
    const g = S(course.goal);
    ctx.beginPath();
    ctx.arc(g.x, g.y, course.goal_radius * v.scale, 0, Math.PI * 2);
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = "rgba(255,138,61,0.4)";
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const lines = course.terrain.filter((pl) => pl.points.length >= 2).map((pl) => ({ pts: pl.points.map(S), ground: isXMonotonic(pl.points) }));
  // Ground: filled down to the bottom with a dark outline whose sides make
  // ledge ends read as solid. Every outline goes first and every fill over
  // them, so pieces that touch show no seam; then every top line.
  const groundPaths = lines.filter((l) => l.ground).map(({ pts }) => {
    const p = new Path2D();
    p.moveTo(pts[0].x, bottom);
    for (const q of pts) p.lineTo(q.x, q.y);
    p.lineTo(pts[pts.length - 1].x, bottom);
    p.closePath();
    return p;
  });
  ctx.strokeStyle = friendly.outline;
  ctx.lineWidth = 5;
  for (const p of groundPaths) ctx.stroke(p);
  ctx.fillStyle = friendly.ground;
  for (const p of groundPaths) ctx.fill(p);
  const path = (pts: Vec2[]) => {
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
  };
  for (const { pts, ground } of lines) {
    if (!ground) {
      // A free-standing line: the green line with a dark outline around it.
      path(pts);
      ctx.strokeStyle = friendly.outline;
      ctx.lineWidth = top + 4;
      ctx.stroke();
    }
    path(pts);
    ctx.strokeStyle = friendly.groundTop;
    ctx.lineWidth = top;
    ctx.stroke();
  }

  if (opts.showMovers !== false && course.movers?.length) drawMoversFriendly(ctx, course.movers, v, opts.moverPose ?? null, !!opts.moversMirrored);

  if (opts.showFlags !== false) {
    drawStart(ctx, S(course.start));
    drawGoal(ctx, S(course.goal), course.goal.x >= course.start.x ? 1 : -1);
  }
  ctx.restore();
}

/** The goal: a light pole with an orange pennant pointing along the course. */
export function drawGoal(ctx: CanvasRenderingContext2D, p: Vec2, dir: 1 | -1): void {
  const h = 40;
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.lineTo(p.x, p.y - h);
  ctx.strokeStyle = friendly.outline;
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = friendly.pole;
  ctx.lineWidth = 3.5;
  ctx.stroke();
  const x0 = p.x + dir * 1.5;
  const y0 = p.y - h + 1;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x0 + dir * 24, y0);
  ctx.lineTo(x0 + dir * 18, y0 + 7);
  ctx.lineTo(x0 + dir * 24, y0 + 14);
  ctx.lineTo(x0, y0 + 14);
  ctx.closePath();
  ctx.fillStyle = friendly.pennant;
  ctx.fill();
  ctx.strokeStyle = friendly.outline;
  ctx.lineWidth = 2;
  ctx.stroke();
}

/** The start: a short, quiet tick. */
function drawStart(ctx: CanvasRenderingContext2D, p: Vec2): void {
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.lineTo(p.x, p.y - 16);
  ctx.strokeStyle = friendly.start;
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(p.x, p.y - 18, 3, 0, Math.PI * 2);
  ctx.fillStyle = friendly.start;
  ctx.fill();
}

function tfOf(pose: ArrayLike<number> | null, i: number): ArrayLike<number> | null {
  if (!pose || pose.length < 3 * i + 3) return null;
  return [pose[3 * i], pose[3 * i + 1], pose[3 * i + 2]];
}

export function drawMoversFriendly(ctx: CanvasRenderingContext2D, movers: readonly MovingPart[], v: Viewport, pose: ArrayLike<number> | null, mirrored: boolean): void {
  const px = 1 / v.scale;
  ctx.save();
  ctx.setTransform(...worldTransform(v));
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  movers.forEach((m, i) => {
    const tf = tfOf(pose, i);
    const s = moverShapeAt(m, tf, mirrored);
    ctx.beginPath();
    moverPath(ctx, s);
    ctx.fillStyle = friendly.mover;
    ctx.fill();
    ctx.strokeStyle = friendly.outline;
    ctx.lineWidth = Math.min(3 * px, Math.max(px, s.radius * 0.7));
    ctx.stroke();
    if (s.type === "circle" && s.radius / px > 6) {
      let a = tf ? tf[2] : 0;
      if (mirrored) a = -a;
      ctx.beginPath();
      ctx.moveTo(s.center.x, s.center.y);
      ctx.lineTo(s.center.x + Math.cos(a) * s.radius * 0.75, s.center.y + Math.sin(a) * s.radius * 0.75);
      ctx.lineWidth = 2 * px;
      ctx.stroke();
    }
    const p = pivotOf(m);
    if (p) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3.5 * px, 0, Math.PI * 2);
      ctx.fillStyle = friendly.outline;
      ctx.fill();
    }
  });
  ctx.restore();
}
