// Pure robot renderer, shared by the Build editor, the test-drive playground,
// course silhouettes and (later) the Train workspace replays and swarms.
//
// `pose` is either null (the rest pose as designed) or per-part transforms
// `x, y, angle` laid out [3·i, 3·i+1, 3·i+2] in `robot.parts` order, with the
// protocol.rs convention: a design-space point p of a part is drawn at
// (x, y) + rotate(p, angle). A trajectory's `transforms(robot, frame)` view
// can be passed straight in.
import type { PartShape, RobotSpec, Vec2 } from "../api/types";
import { robotBounds } from "../model/robot";
import { worldTransform, type Viewport } from "./viewport";
import { theme } from "./theme";
import { drawRobotFriendly } from "./friendly";

export type Pose = ArrayLike<number> | null;

/**
 * How robots and courses are drawn: `precise` (the default; outlines, joint
 * markers, hatching, as the editors show them) or `friendly` (filled,
 * rounded, outlined shapes coloured by role; the arenas and pickers).
 */
export type Look = "precise" | "friendly";

export interface DrawRobotOptions {
  view: Viewport;
  /** Default "precise". "friendly" draws with render/friendly.ts. */
  look?: Look;
  /**
   * Friendly look only: draw every part at least this many CSS pixels thick
   * (half-width), so a robot in a small picture keeps its shape. Not for the
   * arena, where the true thickness matters.
   */
  minPartPx?: number;
  /** Draw the robot layer reflected across x = 0 (mirrored playground/replay frames). */
  mirrored?: boolean;
  /** Overall opacity, for ghosts and swarms. */
  alpha?: number;
  /** Simplified single-colour drawing (swarm members, silhouettes). */
  silhouette?: string;
  showJoints?: boolean;
  showLimits?: boolean;
  showSensors?: boolean;
  /** Draw rays at full range (true) or only when a reading exists (false). */
  showRays?: boolean;
  /**
   * Sensor readings by sensor id: rangefinder proximity (ray is shortened to
   * `range · (1 − proximity)` when > 0) or contact touch (lit when ≥ 0.5).
   */
  readings?: ReadonlyMap<number, number>;
  /** Keys like "part:3", "joint:1", "sensor:2" drawn as selected. */
  selected?: ReadonlySet<string>;
  /** Keys drawn with an error halo. */
  flagged?: ReadonlySet<string>;
  hovered?: string | null;
}

const IDENTITY = [0, 0, 0];

function partTf(pose: Pose, i: number): [number, number, number] {
  if (!pose || pose.length < 3 * i + 3) return IDENTITY as [number, number, number];
  return [pose[3 * i], pose[3 * i + 1], pose[3 * i + 2]];
}

/** Transform a design-space point of part i into the world. */
export function applyPartTransform(pose: Pose, i: number, p: Vec2): Vec2 {
  const [x, y, a] = partTf(pose, i);
  const c = Math.cos(a);
  const s = Math.sin(a);
  return { x: x + p.x * c - p.y * s, y: y + p.x * s + p.y * c };
}

/**
 * Transforms that place the rest pose on a course the way the simulator does:
 * bounding box centred on `start.x`, bottom `clearance` above `start.y`.
 */
export function restPoseAt(robot: RobotSpec, start: Vec2, clearance = 0.02): Float32Array {
  const b = robotBounds(robot);
  const dx = Number.isFinite(b.minX) ? start.x - (b.minX + b.maxX) / 2 : start.x;
  const dy = Number.isFinite(b.minY) ? start.y + clearance - b.minY : start.y;
  const out = new Float32Array(robot.parts.length * 3);
  for (let i = 0; i < robot.parts.length; i++) {
    out[3 * i] = dx;
    out[3 * i + 1] = dy;
  }
  return out;
}

/**
 * Where a contact sensor's glyph sits: the centre of a wheel, or for a bone
 * the lower of its two end points (feet are where contact matters).
 */
export function contactGlyphPoint(s: PartShape): Vec2 {
  if (s.type === "circle") return s.center;
  return s.a.y < s.b.y ? s.a : s.b;
}

export function shapePath(ctx: CanvasRenderingContext2D, s: PartShape, inflate = 0): void {
  // Never negative: a shrunk outline of a thin part, drawn small, would throw.
  const r = Math.max(0, s.radius + inflate);
  if (s.type === "circle") {
    ctx.moveTo(s.center.x + r, s.center.y);
    ctx.arc(s.center.x, s.center.y, r, 0, Math.PI * 2);
    return;
  }
  const { a, b } = s;
  const th = Math.atan2(b.y - a.y, b.x - a.x);
  if (a.x === b.x && a.y === b.y) {
    ctx.moveTo(a.x + r, a.y);
    ctx.arc(a.x, a.y, r, 0, Math.PI * 2);
    return;
  }
  ctx.moveTo(b.x + Math.cos(th - Math.PI / 2) * r, b.y + Math.sin(th - Math.PI / 2) * r);
  ctx.arc(b.x, b.y, r, th - Math.PI / 2, th + Math.PI / 2);
  ctx.arc(a.x, a.y, r, th + Math.PI / 2, th + (3 * Math.PI) / 2);
  ctx.closePath();
}

export function drawRobot(ctx: CanvasRenderingContext2D, robot: RobotSpec, pose: Pose, opts: DrawRobotOptions): void {
  if (opts.look === "friendly") {
    drawRobotFriendly(ctx, robot, pose, opts);
    return;
  }
  const v = opts.view;
  const px = 1 / v.scale; // one CSS pixel in metres
  const sel = opts.selected;
  const flagged = opts.flagged;
  const silhouette = opts.silhouette;

  ctx.save();
  ctx.setTransform(...worldTransform(v));
  if (opts.mirrored) ctx.scale(-1, 1);
  ctx.globalAlpha = opts.alpha ?? 1;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  const index = new Map<number, number>();
  robot.parts.forEach((p, i) => index.set(p.id, i));

  // ---- parts
  robot.parts.forEach((part, i) => {
    const [x, y, a] = partTf(pose, i);
    const key = `part:${part.id}`;
    const isCore = part.id === robot.core;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(a);

    if (silhouette) {
      ctx.beginPath();
      shapePath(ctx, part.shape);
      ctx.fillStyle = silhouette;
      ctx.fill();
      ctx.restore();
      return;
    }

    if (flagged?.has(key)) {
      ctx.beginPath();
      shapePath(ctx, part.shape, 4 * px);
      ctx.fillStyle = theme.dangerSoft;
      ctx.fill();
    }
    if (sel?.has(key) || opts.hovered === key) {
      ctx.beginPath();
      shapePath(ctx, part.shape, 3 * px);
      ctx.strokeStyle = sel?.has(key) ? theme.accent : theme.inkSoft;
      ctx.lineWidth = (sel?.has(key) ? 2 : 1) * px;
      ctx.setLineDash(sel?.has(key) ? [] : [3 * px, 3 * px]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.beginPath();
    shapePath(ctx, part.shape);
    ctx.fillStyle = isCore ? theme.partFillCore : part.shape.type === "circle" ? theme.wheelFill : theme.partFill;
    ctx.fill();
    ctx.lineWidth = 1.5 * px;
    ctx.strokeStyle = isCore ? theme.accent : theme.partStroke;
    ctx.stroke();

    // Bone spine / wheel spoke so rotation is visible.
    const s = part.shape;
    ctx.beginPath();
    if (s.type === "capsule") {
      ctx.moveTo(s.a.x, s.a.y);
      ctx.lineTo(s.b.x, s.b.y);
      ctx.strokeStyle = isCore ? "rgba(255,138,61,0.35)" : "rgba(205,216,223,0.18)";
      ctx.lineWidth = 1 * px;
      ctx.stroke();
    } else {
      const r = s.radius;
      ctx.moveTo(s.center.x, s.center.y);
      ctx.lineTo(s.center.x + r * 0.85, s.center.y);
      ctx.moveTo(s.center.x + r * 0.62, s.center.y);
      ctx.arc(s.center.x, s.center.y, r * 0.62, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(205,216,223,0.3)";
      ctx.lineWidth = 1 * px;
      ctx.stroke();
    }

    if (part.fragile) {
      ctx.beginPath();
      shapePath(ctx, part.shape, -2.5 * px);
      ctx.setLineDash([4 * px, 3 * px]);
      ctx.strokeStyle = theme.danger;
      ctx.lineWidth = 1.25 * px;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (isCore) {
      const c = s.type === "capsule" ? { x: (s.a.x + s.b.x) / 2, y: (s.a.y + s.b.y) / 2 } : s.center;
      const d = 4 * px;
      ctx.beginPath();
      ctx.moveTo(c.x, c.y + d);
      ctx.lineTo(c.x + d, c.y);
      ctx.lineTo(c.x, c.y - d);
      ctx.lineTo(c.x - d, c.y);
      ctx.closePath();
      ctx.fillStyle = theme.accent;
      ctx.fill();
    }
    ctx.restore();
  });

  if (silhouette) {
    ctx.restore();
    return;
  }

  // ---- sensors
  if (opts.showSensors !== false) {
    for (const sensor of robot.sensors) {
      const i = index.get(sensor.part);
      if (i === undefined) continue;
      const key = `sensor:${sensor.id}`;
      const reading = opts.readings?.get(sensor.id);
      const isSel = sel?.has(key) || opts.hovered === key;
      if (sensor.type === "rangefinder") {
        const [, , pa] = partTf(pose, i);
        const o = applyPartTransform(pose, i, sensor.origin);
        const ang = sensor.angle + pa;
        const dx = Math.cos(ang);
        const dy = Math.sin(ang);
        const showRay = opts.showRays !== false || reading !== undefined;
        if (showRay) {
          const hit = reading !== undefined && reading > 0 ? sensor.range * (1 - reading) : null;
          ctx.beginPath();
          ctx.moveTo(o.x, o.y);
          ctx.lineTo(o.x + dx * sensor.range, o.y + dy * sensor.range);
          ctx.setLineDash([4 * px, 4 * px]);
          ctx.strokeStyle = isSel ? theme.accent : hit !== null ? "rgba(98,198,227,0.25)" : "rgba(98,198,227,0.5)";
          ctx.lineWidth = (isSel ? 1.5 : 1) * px;
          ctx.stroke();
          ctx.setLineDash([]);
          if (hit !== null) {
            ctx.beginPath();
            ctx.moveTo(o.x, o.y);
            ctx.lineTo(o.x + dx * hit, o.y + dy * hit);
            ctx.strokeStyle = theme.cool;
            ctx.lineWidth = 1.75 * px;
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(o.x + dx * hit, o.y + dy * hit, 3 * px, 0, Math.PI * 2);
            ctx.fillStyle = theme.cool;
            ctx.fill();
          }
        }
        if (flagged?.has(key)) {
          ctx.beginPath();
          ctx.arc(o.x, o.y, 9 * px, 0, Math.PI * 2);
          ctx.fillStyle = theme.dangerSoft;
          ctx.fill();
        }
        // Eye glyph: a small wedge pointing along the ray.
        const g = 6 * px;
        ctx.beginPath();
        ctx.moveTo(o.x + dx * g * 1.3, o.y + dy * g * 1.3);
        ctx.lineTo(o.x - dy * g * 0.7 - dx * g * 0.5, o.y + dx * g * 0.7 - dy * g * 0.5);
        ctx.lineTo(o.x + dy * g * 0.7 - dx * g * 0.5, o.y - dx * g * 0.7 - dy * g * 0.5);
        ctx.closePath();
        ctx.fillStyle = isSel ? theme.accent : theme.cool;
        ctx.fill();
      } else {
        const part = robot.parts[i];
        const c = applyPartTransform(pose, i, contactGlyphPoint(part.shape));
        const lit = reading !== undefined && reading >= 0.5;
        const r = 3.5 * px;
        // Contact pad drawn on the part (see contactGlyphPoint).
        const cx = c.x;
        const cy = c.y;
        if (flagged?.has(key)) {
          ctx.beginPath();
          ctx.arc(cx, cy, 9 * px, 0, Math.PI * 2);
          ctx.fillStyle = theme.dangerSoft;
          ctx.fill();
        }
        ctx.beginPath();
        ctx.rect(cx - r, cy - r, 2 * r, 2 * r);
        ctx.fillStyle = lit ? theme.cool : theme.bg;
        ctx.fill();
        ctx.lineWidth = (isSel ? 2 : 1.25) * px;
        ctx.strokeStyle = isSel ? theme.accent : theme.cool;
        ctx.stroke();
      }
    }
  }

  // ---- joints
  if (opts.showJoints !== false) {
    for (const j of robot.joints) {
      const ia = index.get(j.a);
      const ib = index.get(j.b);
      if (ia === undefined) continue;
      const key = `joint:${j.id}`;
      const isSel = sel?.has(key) ?? false;
      const isHover = opts.hovered === key;
      const p = applyPartTransform(pose, ia, j.anchor);
      const [, , aa] = partTf(pose, ia);

      if (opts.showLimits !== false && j.limits && ib !== undefined) {
        const bc = robot.parts[ib].shape;
        const bCenter = bc.type === "capsule" ? { x: (bc.a.x + bc.b.x) / 2, y: (bc.a.y + bc.b.y) / 2 } : bc.center;
        const ref = Math.atan2(bCenter.y - j.anchor.y, bCenter.x - j.anchor.x) + aa;
        const R = (isSel ? 30 : 20) * px;
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.arc(p.x, p.y, R, ref + j.limits.min, ref + j.limits.max);
        ctx.closePath();
        ctx.fillStyle = isSel ? theme.accentSoft : "rgba(242,193,78,0.10)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(p.x, p.y, R, ref + j.limits.min, ref + j.limits.max);
        ctx.strokeStyle = isSel ? theme.accent : "rgba(242,193,78,0.55)";
        ctx.lineWidth = 1.25 * px;
        ctx.stroke();
        // Rest direction tick and, when posed, the current angle needle.
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(p.x + Math.cos(ref) * R * 1.1, p.y + Math.sin(ref) * R * 1.1);
        ctx.strokeStyle = "rgba(223,231,236,0.35)";
        ctx.lineWidth = 1 * px;
        ctx.stroke();
        if (pose) {
          const [, , ab] = partTf(pose, ib);
          const cur = ref + (ab - aa);
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(p.x + Math.cos(cur) * R, p.y + Math.sin(cur) * R);
          ctx.strokeStyle = theme.warn;
          ctx.lineWidth = 1.5 * px;
          ctx.stroke();
        }
      }

      if (flagged?.has(key)) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 11 * px, 0, Math.PI * 2);
        ctx.fillStyle = theme.dangerSoft;
        ctx.fill();
      }
      const r = (isSel || isHover ? 6 : 5) * px;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = theme.bg;
      ctx.fill();
      ctx.lineWidth = 1.5 * px;
      const color = isSel ? theme.accent : j.motor.type === "passive" ? theme.inkSoft : theme.warn;
      ctx.strokeStyle = color;
      ctx.stroke();
      // Motor glyph.
      ctx.beginPath();
      if (j.motor.type === "servo") {
        ctx.arc(p.x, p.y, r * 0.45, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      } else if (j.motor.type === "spin") {
        const rr = r * 1.65;
        ctx.arc(p.x, p.y, rr, -0.4, Math.PI * 0.9);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.25 * px;
        ctx.stroke();
        const ex = p.x + Math.cos(Math.PI * 0.9) * rr;
        const ey = p.y + Math.sin(Math.PI * 0.9) * rr;
        ctx.beginPath();
        ctx.moveTo(ex - 2.5 * px, ey + 1 * px);
        ctx.lineTo(ex, ey);
        ctx.lineTo(ex + 0.5 * px, ey + 3 * px);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(p.x, p.y, r * 0.3, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      } else {
        ctx.arc(p.x, p.y, r * 0.25, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      }
    }
  }
  ctx.restore();
}
