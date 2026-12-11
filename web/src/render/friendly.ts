// The friendly look of a robot, used by the arenas (Play and Lab), the
// pickers and the small body pictures: every part a filled, rounded shape with
// a dark outline, coloured by its role. The editors keep the precise look of
// drawRobot.ts. Pure and allocation-light: the arena calls it every frame.
import type { PartShape, RobotSpec, Vec2 } from "../api/types";
import { robotBounds } from "../model/robot";
import { worldTransform } from "./viewport";
import { friendly, theme } from "./theme";
import type { DrawRobotOptions, Pose } from "./drawRobot";

/**
 * What a part is for, by the robot's structure alone:
 * - `core`: the robot's core part;
 * - `wheel`: any other round part;
 * - `foot`: a bone at the end of a limb (one joint) that lies along the
 *   ground and reaches the bottom of the robot at rest, like a foot pad;
 * - `bone`: everything else, including legs that end in a point.
 */
export type PartRole = "core" | "wheel" | "foot" | "bone";

const roleCache = new WeakMap<RobotSpec, PartRole[]>();

export function partRoles(robot: RobotSpec): PartRole[] {
  const hit = roleCache.get(robot);
  if (hit) return hit;
  const degree = new Map<number, number>();
  for (const j of robot.joints) {
    degree.set(j.a, (degree.get(j.a) ?? 0) + 1);
    degree.set(j.b, (degree.get(j.b) ?? 0) + 1);
  }
  const b = robotBounds(robot);
  const height = Number.isFinite(b.minY) ? b.maxY - b.minY : 0;
  // How close to the bottom of the robot a part must reach to count as resting on the ground.
  const tol = Math.max(0.02, 0.08 * height);
  const roles = robot.parts.map((p): PartRole => {
    if (p.id === robot.core) return "core";
    const s = p.shape;
    if (s.type === "circle") return "wheel";
    if ((degree.get(p.id) ?? 0) > 1) return "bone";
    const low = Math.min(s.a.y, s.b.y) - s.radius;
    if (low > b.minY + tol) return "bone";
    const dx = Math.abs(s.b.x - s.a.x);
    const dy = Math.abs(s.b.y - s.a.y);
    const len = Math.hypot(dx, dy);
    // Along the ground (more across than down), or barely longer than it is thick.
    return dy <= dx || len <= 2 * s.radius ? "foot" : "bone";
  });
  roleCache.set(robot, roles);
  return roles;
}

export const ROLE_FILL: Record<PartRole, string> = {
  core: friendly.core,
  wheel: friendly.cool,
  foot: friendly.foot,
  bone: friendly.cool,
};

function tfOf(pose: Pose, i: number, out: number[]): number[] {
  if (!pose || pose.length < 3 * i + 3) {
    out[0] = out[1] = out[2] = 0;
  } else {
    out[0] = pose[3 * i];
    out[1] = pose[3 * i + 1];
    out[2] = pose[3 * i + 2];
  }
  return out;
}

/** The part outline as a path (same geometry as the precise look). */
function partPath(ctx: CanvasRenderingContext2D, s: PartShape, inflate = 0): void {
  const r = Math.max(0, s.radius + inflate);
  if (s.type === "circle") {
    ctx.moveTo(s.center.x + r, s.center.y);
    ctx.arc(s.center.x, s.center.y, r, 0, Math.PI * 2);
    return;
  }
  const { a, b } = s;
  if (a.x === b.x && a.y === b.y) {
    ctx.moveTo(a.x + r, a.y);
    ctx.arc(a.x, a.y, r, 0, Math.PI * 2);
    return;
  }
  const th = Math.atan2(b.y - a.y, b.x - a.x);
  ctx.moveTo(b.x + Math.cos(th - Math.PI / 2) * r, b.y + Math.sin(th - Math.PI / 2) * r);
  ctx.arc(b.x, b.y, r, th - Math.PI / 2, th + Math.PI / 2);
  ctx.arc(a.x, a.y, r, th + Math.PI / 2, th + (3 * Math.PI) / 2);
  ctx.closePath();
}

/**
 * Where the eye sits on the core part, in its own frame: near its top and
 * towards +x, the way robots are built to walk (a mirrored replay flips the
 * whole robot, eye included, so it always looks towards the goal).
 */
export function eyePoint(s: PartShape, others: readonly PartShape[] = []): { p: Vec2; r: number } {
  if (s.type === "circle") return { p: { x: s.center.x + s.radius * 0.42, y: s.center.y + s.radius * 0.28 }, r: s.radius * 0.2 };
  const { a, b, radius } = s;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  // Upright core: the upper end. Lying core: the front (+x) end.
  const upright = Math.abs(dy) >= Math.abs(dx);
  const end = upright ? (b.y >= a.y ? b : a) : b.x >= a.x ? b : a;
  const back = end === b ? a : b;
  const r = radius * 0.32;
  const at = (t: number): Vec2 => ({ x: back.x + (end.x - back.x) * t + radius * 0.35, y: back.y + (end.y - back.y) * t + radius * 0.2 });
  // Slide it back along the body while another part covers it (a rover's
  // wheels sit on the ends of its body).
  for (let t = 1; t >= 0; t -= 0.125) {
    const p = at(t);
    if (!others.some((o) => insideShape(o, p, r))) return { p, r };
  }
  return { p: at(1), r };
}

function insideShape(s: PartShape, p: Vec2, margin: number): boolean {
  if (s.type === "circle") return Math.hypot(p.x - s.center.x, p.y - s.center.y) < s.radius + margin;
  const ex = s.b.x - s.a.x;
  const ey = s.b.y - s.a.y;
  const l2 = ex * ex + ey * ey;
  const t = l2 > 0 ? Math.max(0, Math.min(1, ((p.x - s.a.x) * ex + (p.y - s.a.y) * ey) / l2)) : 0;
  return Math.hypot(p.x - (s.a.x + ex * t), p.y - (s.a.y + ey * t)) < s.radius + margin;
}

const eyeCache = new WeakMap<RobotSpec, { p: Vec2; r: number } | null>();
/** The core's eye in its own (authored) frame, clear of the parts drawn over it. */
function robotEye(robot: RobotSpec): { p: Vec2; r: number } | null {
  if (eyeCache.has(robot)) return eyeCache.get(robot)!;
  const core = robot.parts.find((p) => p.id === robot.core);
  const e = core ? eyePoint(core.shape, robot.parts.filter((p) => p !== core).map((p) => p.shape)) : null;
  eyeCache.set(robot, e);
  return e;
}

const tf = [0, 0, 0];

/**
 * Draw a robot in the friendly look. Honours `view`, `mirrored`, `alpha`,
 * `selected` (an accent halo), and with `showSensors`, the rangefinder rays
 * (thin, dashed, cool) and lit contact sensors. Never draws joint markers.
 */
export function drawRobotFriendly(ctx: CanvasRenderingContext2D, robot: RobotSpec, pose: Pose, opts: DrawRobotOptions): void {
  const v = opts.view;
  const px = 1 / v.scale;
  const roles = partRoles(robot);
  ctx.save();
  ctx.setTransform(...worldTransform(v));
  if (opts.mirrored) ctx.scale(-1, 1);
  ctx.globalAlpha = opts.alpha ?? 1;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  // Rays first, under the body.
  if (opts.showSensors) drawRays(ctx, robot, pose, opts, px);

  // Core first, then the rest in design order, feet last: legs overlap the
  // body they hang from, and feet sit on top of the legs.
  const order = drawOrder(roles);
  for (const i of order) {
    const part = robot.parts[i];
    const role = roles[i];
    const s = part.shape;
    const [x, y, a] = tfOf(pose, i, tf);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(a);
    const key = `part:${part.id}`;
    // Small pictures thicken thin parts so they keep their shape.
    const grow = opts.minPartPx ? Math.max(0, opts.minPartPx * px - s.radius) : 0;
    const r = s.radius + grow;
    if (opts.selected?.has(key) || opts.hovered === key) {
      ctx.beginPath();
      partPath(ctx, s, grow + 4 * px);
      ctx.fillStyle = theme.accent;
      ctx.fill();
    }
    // The outline is about 3 px on screen, thinner on parts only a few pixels thick.
    const lw = Math.max(1 * px, Math.min(3 * px, r * 0.45));
    ctx.beginPath();
    partPath(ctx, s, grow);
    ctx.fillStyle = ROLE_FILL[role];
    ctx.fill();
    ctx.lineWidth = lw;
    ctx.strokeStyle = friendly.outline;
    ctx.stroke();
    if (role === "wheel" && s.type === "circle") {
      // A ring with a dark hub, and a dark bolt on the ring so turning reads.
      ctx.beginPath();
      ctx.arc(s.center.x, s.center.y, r * 0.48, 0, Math.PI * 2);
      ctx.fillStyle = friendly.outline;
      ctx.fill();
      if (r > 5 * px) {
        ctx.beginPath();
        ctx.arc(s.center.x + r * 0.74, s.center.y, r * 0.09, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    if (part.fragile) {
      // Fragile (breaks when it hits the ground): a dashed inner line.
      const inner = r - lw - 1.5 * px;
      if (inner > 1.5 * px) {
        ctx.beginPath();
        partPath(ctx, s, inner - s.radius);
        ctx.setLineDash([4 * px, 3 * px]);
        ctx.strokeStyle = friendly.fragile;
        ctx.lineWidth = Math.min(1.5 * px, inner * 0.5);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    if (role === "core") {
      const minR = (opts.minPartPx ?? 0) * px;
      const e = grow ? eyePoint({ ...s, radius: r }, robot.parts.filter((q) => q !== part).map((q) => ({ ...q.shape, radius: Math.max(q.shape.radius, minR) }))) : robotEye(robot);
      if (!e) {
        ctx.restore();
        continue;
      }
      ctx.beginPath();
      ctx.arc(e.p.x, e.p.y, Math.max(e.r, 1.2 * px), 0, Math.PI * 2);
      ctx.fillStyle = friendly.outline;
      ctx.fill();
    }
    ctx.restore();
  }

  if (opts.showSensors) drawContacts(ctx, robot, pose, opts, px);
  if (opts.selected?.size) drawSelectedJoints(ctx, robot, pose, opts, px);
  ctx.restore();
}

const orderCache = new WeakMap<PartRole[], number[]>();
function drawOrder(roles: PartRole[]): number[] {
  const hit = orderCache.get(roles);
  if (hit) return hit;
  const rank = (r: PartRole) => (r === "core" ? 0 : r === "foot" ? 2 : 1);
  const order = roles.map((_, i) => i).sort((x, y) => rank(roles[x]) - rank(roles[y]) || x - y);
  orderCache.set(roles, order);
  return order;
}

function worldPoint(pose: Pose, i: number, p: Vec2): Vec2 {
  const [x, y, a] = tfOf(pose, i, tf);
  const c = Math.cos(a);
  const s = Math.sin(a);
  return { x: x + p.x * c - p.y * s, y: y + p.x * s + p.y * c };
}

function partIndex(robot: RobotSpec, id: number): number {
  for (let i = 0; i < robot.parts.length; i++) if (robot.parts[i].id === id) return i;
  return -1;
}

function drawRays(ctx: CanvasRenderingContext2D, robot: RobotSpec, pose: Pose, opts: DrawRobotOptions, px: number) {
  ctx.setLineDash([5 * px, 5 * px]);
  ctx.lineWidth = 1.25 * px;
  for (const sensor of robot.sensors) {
    if (sensor.type !== "rangefinder") continue;
    const i = partIndex(robot, sensor.part);
    if (i < 0) continue;
    const reading = opts.readings?.get(sensor.id);
    if (opts.showRays === false && reading === undefined) continue;
    const o = worldPoint(pose, i, sensor.origin);
    const ang = sensor.angle + tfOf(pose, i, tf)[2];
    const len = reading !== undefined && reading > 0 ? sensor.range * (1 - reading) : sensor.range;
    const sel = opts.selected?.has(`sensor:${sensor.id}`);
    ctx.beginPath();
    ctx.moveTo(o.x, o.y);
    ctx.lineTo(o.x + Math.cos(ang) * len, o.y + Math.sin(ang) * len);
    ctx.strokeStyle = sel ? theme.accent : friendly.ray;
    ctx.stroke();
    if (reading !== undefined && reading > 0) {
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(o.x + Math.cos(ang) * len, o.y + Math.sin(ang) * len, 2.5 * px, 0, Math.PI * 2);
      ctx.fillStyle = sel ? theme.accent : friendly.cool;
      ctx.fill();
      ctx.setLineDash([5 * px, 5 * px]);
    }
  }
  ctx.setLineDash([]);
}

/** A lit contact sensor: a bright dot where the part meets the ground. */
function drawContacts(ctx: CanvasRenderingContext2D, robot: RobotSpec, pose: Pose, opts: DrawRobotOptions, px: number) {
  for (const sensor of robot.sensors) {
    if (sensor.type !== "contact") continue;
    const reading = opts.readings?.get(sensor.id);
    if (reading === undefined || reading < 0.5) continue;
    const i = partIndex(robot, sensor.part);
    if (i < 0) continue;
    const s = robot.parts[i].shape;
    const local = s.type === "circle" ? s.center : s.a.y < s.b.y ? s.a : s.b;
    const c = worldPoint(pose, i, local);
    ctx.beginPath();
    ctx.arc(c.x, c.y, 3.5 * px, 0, Math.PI * 2);
    ctx.fillStyle = theme.ink;
    ctx.fill();
    ctx.lineWidth = 1.5 * px;
    ctx.strokeStyle = friendly.outline;
    ctx.stroke();
  }
}

/** A joint or sensor picked elsewhere (the brain view): an accent ring. */
function drawSelectedJoints(ctx: CanvasRenderingContext2D, robot: RobotSpec, pose: Pose, opts: DrawRobotOptions, px: number) {
  ctx.lineWidth = 2 * px;
  ctx.strokeStyle = theme.accent;
  for (const j of robot.joints) {
    if (!opts.selected?.has(`joint:${j.id}`)) continue;
    const i = partIndex(robot, j.a);
    if (i < 0) continue;
    const p = worldPoint(pose, i, j.anchor);
    ctx.beginPath();
    ctx.arc(p.x, p.y, 7 * px, 0, Math.PI * 2);
    ctx.stroke();
  }
  for (const s of robot.sensors) {
    if (s.type !== "rangefinder" || !opts.selected?.has(`sensor:${s.id}`)) continue;
    const i = partIndex(robot, s.part);
    if (i < 0) continue;
    const p = worldPoint(pose, i, s.origin);
    ctx.beginPath();
    ctx.arc(p.x, p.y, 6 * px, 0, Math.PI * 2);
    ctx.stroke();
  }
}
