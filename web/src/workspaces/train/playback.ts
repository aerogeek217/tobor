// Replay playback: a clock that runs at any display rate and speed, and
// interpolation between the trajectory's frames at its own fps (60 for
// champions, 30 for swarms; angles take the short
// way round).
import type { Trajectory } from "../../api/trajectory";
import type { MovingPart } from "../../api/types";
import { mirroredMover, scheduledTransform } from "../../model/movers";

export const SPEEDS = [0.25, 0.5, 1, 2, 4] as const;

/** Seconds of the final frame held before looping (so the outcome can be read). */
export const END_HOLD_SECS = 1.2;

export class PlaybackClock {
  /** Playback position, seconds. */
  t = 0;
  duration = 0;
  playing = true;
  speed = 1;
  loop = true;
  /** Time spent holding at the end, seconds. */
  private held = 0;
  private endFired = false;

  constructor(duration = 0) {
    this.duration = duration;
  }

  reset(duration: number, play = true): void {
    this.duration = Math.max(0, duration);
    this.t = 0;
    this.held = 0;
    this.endFired = false;
    this.playing = play;
  }

  seek(t: number): void {
    this.t = Math.max(0, Math.min(this.duration, t));
    this.held = 0;
    if (this.t < this.duration) this.endFired = false;
  }

  get atEnd(): boolean {
    return this.t >= this.duration;
  }

  /**
   * The replay has played to its end: at the end and its last frame held for
   * END_HOLD_SECS (or paused there, or nothing to play).
   */
  get ended(): boolean {
    if (this.duration <= 0) return true;
    if (!this.atEnd) return false;
    return this.endFired || !this.playing || this.held >= END_HOLD_SECS;
  }

  /** Fraction 0..1 of the way through. */
  get progress(): number {
    return this.duration > 0 ? this.t / this.duration : 0;
  }

  /**
   * Advance by `dtReal` wall-clock seconds. Returns "ended" once when the end
   * is reached and the hold time has passed (callers fetch the next replay
   * then), "looped" when it wrapped, otherwise null.
   */
  tick(dtReal: number, loop = this.loop): "ended" | "looped" | null {
    if (!this.playing || this.duration <= 0) return null;
    const dt = Math.max(0, Math.min(dtReal, 0.25)) * this.speed;
    if (this.t < this.duration) {
      this.t = Math.min(this.duration, this.t + dt);
      return null;
    }
    this.held += Math.max(0, Math.min(dtReal, 0.25));
    if (this.held < END_HOLD_SECS) return null;
    if (loop) {
      this.t = 0;
      this.held = 0;
      this.endFired = false;
      return "looped";
    }
    if (!this.endFired) {
      this.endFired = true;
      return "ended";
    }
    return null;
  }

  toggle(): void {
    if (!this.playing && this.atEnd) this.seek(0);
    this.playing = !this.playing;
  }
}

/** Shortest signed difference b − a, in (−π, π]. */
export function angleDelta(a: number, b: number): number {
  let d = (b - a) % (2 * Math.PI);
  if (d > Math.PI) d -= 2 * Math.PI;
  else if (d <= -Math.PI) d += 2 * Math.PI;
  return d;
}

export function lerpAngle(a: number, b: number, t: number): number {
  return a + angleDelta(a, b) * t;
}

/** Frame index pair and blend for a time, given the valid frame count. */
export function frameBlend(seconds: number, fps: number, validFrames: number): { i0: number; i1: number; a: number } {
  if (validFrames <= 1) return { i0: 0, i1: 0, a: 0 };
  const f = Math.max(0, seconds * fps);
  const last = validFrames - 1;
  if (f >= last) return { i0: last, i1: last, a: 0 };
  const i0 = Math.floor(f);
  return { i0, i1: i0 + 1, a: f - i0 };
}

/**
 * Interpolated part transforms (x, y, angle per part) for one robot at time
 * `seconds`, written into `out` (allocated if missing or too short).
 * Frames past the robot's valid count hold its last valid frame.
 */
export function interpolatePose(traj: Trajectory, robot: number, seconds: number, validFrames: number, out?: Float32Array): Float32Array {
  const n = traj.header.nParts;
  const buf = out && out.length >= 3 * n ? out : new Float32Array(3 * n);
  const valid = Math.max(1, Math.min(validFrames, traj.header.nFrames));
  const { i0, i1, a } = frameBlend(seconds, traj.header.fps, valid);
  const A = traj.transforms(robot, i0);
  const B = traj.transforms(robot, i1);
  for (let k = 0; k < n; k++) {
    const o = 3 * k;
    buf[o] = A[o] + (B[o] - A[o]) * a;
    buf[o + 1] = A[o + 1] + (B[o + 1] - A[o + 1]) * a;
    buf[o + 2] = lerpAngle(A[o + 2], B[o + 2], a);
  }
  return buf;
}

/**
 * Interpolated moving-part transforms (x, y, angle per moving part) of one
 * robot's world at time `seconds`, into `out`. Like the pose, frames past
 * the robot's valid count hold its last valid frame.
 */
export function interpolateMovers(traj: Trajectory, robot: number, seconds: number, validFrames: number, out?: Float32Array): Float32Array {
  const n = traj.header.nMovers;
  const buf = out && out.length >= 3 * n ? out : new Float32Array(3 * n);
  if (n === 0) return buf;
  const valid = Math.max(1, Math.min(validFrames, traj.header.nFrames));
  const { i0, i1, a } = frameBlend(seconds, traj.header.fps, valid);
  const A = traj.movers(robot, i0);
  const B = traj.movers(robot, i1);
  for (let k = 0; k < n; k++) {
    const o = 3 * k;
    buf[o] = A[o] + (B[o] - A[o]) * a;
    buf[o + 1] = A[o + 1] + (B[o + 1] - A[o + 1]) * a;
    buf[o + 2] = lerpAngle(A[o + 2], B[o + 2], a);
  }
  return buf;
}

/**
 * Puts every sliding and turning part of `pose` (a trajectory's moving-part
 * transforms) where its schedule has it at time `seconds`. Scheduled parts
 * follow the clock in every robot's world, so this is what keeps them moving
 * in a swarm after the robot whose moving parts are drawn has finished and
 * its frames only repeat. Swinging and loose parts are left as they are.
 * `mirrored`: the replay ran on the mirrored course, whose transforms apply
 * to the mirrored parts.
 */
export function scheduleMovers(pose: Float32Array, movers: readonly MovingPart[], mirrored: boolean, seconds: number): void {
  movers.forEach((m, k) => {
    const tf = scheduledTransform(mirrored ? mirroredMover(m) : m, seconds);
    if (!tf || 3 * k + 2 >= pose.length) return;
    pose[3 * k] = tf[0];
    pose[3 * k + 1] = tf[1];
    pose[3 * k + 2] = tf[2];
  });
}

/** Interpolated `extra` block (activations) at time `seconds`, into `out`. */
export function interpolateExtra(traj: Trajectory, robot: number, seconds: number, validFrames: number, out?: Float32Array): Float32Array {
  const n = traj.header.extra;
  const buf = out && out.length >= n ? out : new Float32Array(n);
  if (n === 0) return buf;
  const valid = Math.max(1, Math.min(validFrames, traj.header.nFrames));
  const { i0, i1, a } = frameBlend(seconds, traj.header.fps, valid);
  const A = traj.extra(robot, i0);
  const B = traj.extra(robot, i1);
  for (let k = 0; k < n; k++) buf[k] = A[k] + (B[k] - A[k]) * a;
  return buf;
}

/** Playback duration of a replay: the longest valid robot episode. */
export function replayDuration(frames: number[], fps: number): number {
  const m = frames.reduce((x, f) => Math.max(x, f), 0);
  return m > 1 ? (m - 1) / fps : 0;
}
