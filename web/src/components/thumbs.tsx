// Small pictures drawn from the real geometry: a robot standing in its rest
// pose (pickers), and a course's ground, start, goal and moving parts (tiles).
import { useEffect, useRef } from "react";
import type { CourseSpec, RobotSpec } from "../api/types";
import { drawRobot } from "../render/drawRobot";
import { friendly } from "../render/theme";
import { fitBox, makeViewport } from "../render/viewport";
import { robotBounds } from "../model/robot";
import { courseBoundsWithMovers } from "../model/course";
import { isXMonotonic } from "../model/geometry";
import { boxCorners } from "../model/moverShape";
import { poseFor, standOffset } from "../workspaces/train/BodyPicture";

/** A robot standing in its rest pose, fitted into `width` × `height` CSS pixels. */
export function RobotIcon({ robot, width = 44, height = 30 }: { robot: RobotSpec; width?: number; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(width * dpr);
    c.height = Math.round(height * dpr);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, c.width, c.height);
    const b = robotBounds(robot);
    if (!Number.isFinite(b.minX)) return;
    const off = standOffset(robot);
    const view = fitBox(makeViewport({ width, height, dpr }), { minX: b.minX + off.x, maxX: b.maxX + off.x, minY: b.minY + off.y, maxY: b.maxY + off.y }, Math.ceil(Math.min(3.5, Math.max(1.6, height / 15))) + 1);
    // Thin parts are thickened to about a fifteenth of the picture's height.
    drawRobot(ctx, robot, poseFor(robot, off), { view, look: "friendly", minPartPx: Math.min(3.5, Math.max(1.6, height / 15)) });
  }, [robot, width, height]);
  return <canvas ref={ref} className="robot-icon" style={{ width, height }} aria-hidden="true" />;
}

/**
 * A course in a `width` × `height` box: the ground line (filled below when
 * `filled`), the start flag, the goal flag and the moving parts as placed.
 */
/**
 * Horizontal and vertical scale of a course drawing: the course fits the
 * width, and its heights are stretched to fill the drawing's height, but by
 * no more than `stretch` times, so flat ground stays flat.
 */
export function thumbScales(w: number, h: number, boxW: number, boxH: number, stretch: number): { sx: number; sy: number } {
  const sx = Math.min(boxW / w, boxH / h);
  const sy = Math.max(sx, Math.min(boxH / h, sx * stretch));
  return { sx, sy };
}

export function CourseThumb({ course, width = 170, height = 44, filled = false, stretch = filled ? 2.5 : 6 }: { course: CourseSpec; width?: number; height?: number; filled?: boolean; stretch?: number }) {
  const b = courseBoundsWithMovers(course);
  for (const p of [course.start, course.goal]) {
    b.minX = Math.min(b.minX, p.x);
    b.maxX = Math.max(b.maxX, p.x);
    b.minY = Math.min(b.minY, p.y);
    b.maxY = Math.max(b.maxY, p.y);
  }
  if (!Number.isFinite(b.minX)) return <svg className="course-thumb" viewBox={`0 0 ${width} ${height}`} aria-hidden="true" />;
  const flag = Math.min(18, height * 0.4);
  const pad = 6;
  const w = Math.max(b.maxX - b.minX, 0.01);
  const h = Math.max(b.maxY - b.minY, 0.01);
  const { sx: s, sy: vs } = thumbScales(w, h, width - 2 * pad, height - 2 * pad - flag, stretch);
  const ox = (width - w * s) / 2;
  const base = filled ? height - pad - (height - 2 * pad - flag - h * vs) / 2 : height - pad;
  const X = (x: number) => ox + (x - b.minX) * s;
  const Y = (y: number) => base - (y - b.minY) * vs;
  const pts = (ps: Array<{ x: number; y: number }>) => ps.map((p) => `${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(" ");
  const gx = X(course.goal.x);
  const gy = Y(course.goal.y);
  const sx = X(course.start.x);
  const sy = Y(course.start.y);
  const dir = course.goal.x >= course.start.x ? 1 : -1;
  return (
    <svg className="course-thumb" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      {filled &&
        course.terrain
          .filter((pl) => pl.points.length > 1 && isXMonotonic(pl.points))
          .map((pl, i) => {
            const first = pl.points[0];
            const last = pl.points[pl.points.length - 1];
            return <polygon key={`f${i}`} points={`${pts(pl.points)} ${X(last.x).toFixed(1)},${height + 2} ${X(first.x).toFixed(1)},${height + 2}`} fill={friendly.ground} stroke={friendly.outline} strokeWidth={2} strokeLinejoin="round" />;
          })}
      {course.terrain.map((pl, i) => (
        <polyline key={i} points={pts(pl.points)} fill="none" stroke={friendly.groundTop} strokeWidth={filled ? 4 : 3} strokeLinecap="round" strokeLinejoin="round" />
      ))}
      {(course.movers ?? []).map((m) =>
        m.shape.type === "capsule" ? (
          <g key={`m${m.id}`}>
            <line x1={X(m.shape.a.x)} y1={Y(m.shape.a.y)} x2={X(m.shape.b.x)} y2={Y(m.shape.b.y)} stroke={friendly.outline} strokeWidth={Math.max(2, m.shape.radius * 2 * s) + 3} strokeLinecap="round" />
            <line x1={X(m.shape.a.x)} y1={Y(m.shape.a.y)} x2={X(m.shape.b.x)} y2={Y(m.shape.b.y)} stroke={friendly.mover} strokeWidth={Math.max(2, m.shape.radius * 2 * s)} strokeLinecap="round" />
          </g>
        ) : m.shape.type === "box" ? (
          <polygon key={`m${m.id}`} points={pts(boxCorners(m.shape))} fill={friendly.mover} stroke={friendly.outline} strokeWidth={1.5} strokeLinejoin="round" />
        ) : (
          <circle key={`m${m.id}`} cx={X(m.shape.center.x)} cy={Y(m.shape.center.y)} r={Math.max(2, m.shape.radius * s)} fill={friendly.mover} stroke={friendly.outline} strokeWidth={1.5} />
        ),
      )}
      <path d={`M${sx} ${sy} V${sy - flag * 0.55}`} stroke={friendly.start} strokeWidth={2} strokeLinecap="round" />
      <circle cx={sx} cy={sy - flag * 0.55 - 2} r={2} fill={friendly.start} />
      <path d={`M${gx} ${gy} V${gy - flag}`} stroke={friendly.pole} strokeWidth={2} strokeLinecap="round" />
      <path d={`M${gx} ${gy - flag} h${11 * dir} l${-3 * dir} ${flag * 0.22} l${3 * dir} ${flag * 0.22} h${-11 * dir} Z`} fill={friendly.pennant} stroke={friendly.outline} strokeWidth={1} strokeLinejoin="round" />
    </svg>
  );
}
