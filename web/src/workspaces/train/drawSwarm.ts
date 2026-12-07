// Fast swarm ghosts: every robot as one filled silhouette path, no per-part
// save/restore, so 128 ghosts stay well inside a 60 fps frame budget.
import type { PartShape, RobotSpec } from "../../api/types";
import type { Trajectory } from "../../api/trajectory";
import { shapePath } from "../../render/drawRobot";
import { worldTransform, type Viewport } from "../../render/viewport";
import { interpolatePose } from "./playback";

const scratch: { pose: Float32Array | null } = { pose: null };

function transformed(s: PartShape, x: number, y: number, a: number): PartShape {
  const c = Math.cos(a);
  const sn = Math.sin(a);
  const T = (p: { x: number; y: number }) => ({ x: x + p.x * c - p.y * sn, y: y + p.x * sn + p.y * c });
  return s.type === "capsule" ? { type: "capsule", a: T(s.a), b: T(s.b), radius: s.radius } : { type: "circle", center: T(s.center), radius: s.radius };
}

/**
 * Draw robots `from..n-1` of a replay at time `t` as translucent ghosts.
 * `bodies[r]` is each robot's body (in a run that tunes its body every
 * variation has its own) and `frames[r]` its valid frame count.
 */
export function drawSwarm(
  ctx: CanvasRenderingContext2D,
  bodies: readonly RobotSpec[],
  traj: Trajectory,
  t: number,
  frames: number[],
  opts: {
    view: Viewport;
    mirrored: boolean;
    from?: number;
    color?: string;
    alpha?: number;
    /** Per robot: colour once its episode has ended (e.g. reached / fell), or null. */
    endColor?: Array<string | null>;
  },
): void {
  const n = traj.header.nRobots;
  ctx.save();
  ctx.setTransform(...worldTransform(opts.view));
  if (opts.mirrored) ctx.scale(-1, 1);
  ctx.globalAlpha = opts.alpha ?? 0.16;
  for (let r = opts.from ?? 1; r < n; r++) {
    const pose = interpolatePose(traj, r, t, frames[r] ?? traj.header.nFrames, scratch.pose ?? undefined);
    scratch.pose = pose;
    const robot = bodies[r] ?? bodies[0];
    if (!robot) continue;
    ctx.beginPath();
    for (let i = 0; i < robot.parts.length; i++) {
      shapePath(ctx, transformed(robot.parts[i].shape, pose[3 * i], pose[3 * i + 1], pose[3 * i + 2]));
    }
    const ended = t * traj.header.fps >= (frames[r] ?? traj.header.nFrames) - 1;
    ctx.fillStyle = (ended && opts.endColor?.[r]) || (opts.color ?? "#dfe7ec");
    ctx.fill("nonzero");
  }
  ctx.restore();
}
