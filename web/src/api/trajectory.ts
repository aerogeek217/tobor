// Decoder for the binary trajectory message (format 2) documented in
// crates/model/src/protocol.rs:
//
//   40-byte little-endian header (magic, id, n_robots, n_parts, n_frames,
//   extra, fps, kind, n_movers, reserved) followed by f32 data, robot-major:
//   data[((r * n_frames + f) * stride) + k], stride = 3 * n_parts +
//   3 * n_movers + extra. Each robot-frame is x, y, angle per part
//   (RobotSpec::parts order), then x, y, angle per moving part
//   (CourseSpec::movers order), then `extra` floats.
import { TRAJ_HEADER_BYTES, TRAJ_KIND_PLAYGROUND, TRAJ_KIND_REPLAY, TRAJ_MAGIC } from "./types";

export interface TrajectoryHeader {
  /** replay_id for replays, 0 for playground frames. */
  id: number;
  nRobots: number;
  nParts: number;
  nFrames: number;
  extra: number;
  fps: number;
  kind: number;
  /** Moving parts of the course, each with a transform per robot-frame. */
  nMovers: number;
}

export interface PartTransform {
  x: number;
  y: number;
  angle: number;
}

export class TrajectoryError extends Error {}

const littleEndianHost = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

export const trajectoryStride = (h: Pick<TrajectoryHeader, "nParts" | "nMovers" | "extra">): number => 3 * h.nParts + 3 * h.nMovers + h.extra;

export class Trajectory {
  readonly header: TrajectoryHeader;
  /** All f32 data after the header. */
  readonly data: Float32Array;
  readonly stride: number;

  constructor(header: TrajectoryHeader, data: Float32Array) {
    this.header = header;
    this.data = data;
    this.stride = trajectoryStride(header);
  }

  get isPlayground(): boolean {
    return this.header.kind === TRAJ_KIND_PLAYGROUND;
  }
  get isReplay(): boolean {
    return this.header.kind === TRAJ_KIND_REPLAY;
  }

  private offset(robot: number, frame: number): number {
    const { nRobots, nFrames } = this.header;
    if (robot < 0 || robot >= nRobots || frame < 0 || frame >= nFrames) {
      throw new RangeError(`robot ${robot} / frame ${frame} out of range`);
    }
    return (robot * nFrames + frame) * this.stride;
  }

  /**
   * The `x, y, angle` triples of every part for one robot-frame, as a view
   * (no copy) suitable for `drawRobot`'s `pose` argument.
   */
  transforms(robot: number, frame: number): Float32Array {
    const o = this.offset(robot, frame);
    return this.data.subarray(o, o + 3 * this.header.nParts);
  }

  part(robot: number, frame: number, part: number): PartTransform {
    if (part < 0 || part >= this.header.nParts) throw new RangeError(`part ${part} out of range`);
    const o = this.offset(robot, frame) + 3 * part;
    return { x: this.data[o], y: this.data[o + 1], angle: this.data[o + 2] };
  }

  /**
   * The `x, y, angle` triples of every moving part for one robot-frame (view,
   * no copy): robot `robot`'s own copy of the course's moving parts.
   */
  movers(robot: number, frame: number): Float32Array {
    const o = this.offset(robot, frame) + 3 * this.header.nParts;
    return this.data.subarray(o, o + 3 * this.header.nMovers);
  }

  /** The `extra` block for one robot-frame (view, no copy). */
  extra(robot: number, frame: number): Float32Array {
    const o = this.offset(robot, frame) + 3 * this.header.nParts + 3 * this.header.nMovers;
    return this.data.subarray(o, o + this.header.extra);
  }

  /** Frame index for a time in seconds, clamped to the valid range. */
  frameAt(seconds: number, validFrames = this.header.nFrames): number {
    const f = Math.floor(seconds * this.header.fps);
    return Math.max(0, Math.min(validFrames - 1, f));
  }
}

export function decodeTrajectory(buffer: ArrayBuffer): Trajectory {
  if (buffer.byteLength < TRAJ_HEADER_BYTES) throw new TrajectoryError("trajectory message shorter than its header");
  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic !== TRAJ_MAGIC) {
    const old = magic === 0x314a5254 ? " (format 1: the server is older than this page)" : "";
    throw new TrajectoryError(`bad trajectory magic 0x${magic.toString(16)}${old}`);
  }
  const header: TrajectoryHeader = {
    id: dv.getUint32(4, true),
    nRobots: dv.getUint32(8, true),
    nParts: dv.getUint32(12, true),
    nFrames: dv.getUint32(16, true),
    extra: dv.getUint32(20, true),
    fps: dv.getFloat32(24, true),
    kind: dv.getUint32(28, true),
    nMovers: dv.getUint32(32, true),
  };
  const count = header.nRobots * header.nFrames * trajectoryStride(header);
  const needed = TRAJ_HEADER_BYTES + count * 4;
  if (buffer.byteLength < needed) {
    throw new TrajectoryError(`trajectory data truncated: ${buffer.byteLength} bytes, expected ${needed}`);
  }
  let data: Float32Array;
  if (littleEndianHost) {
    data = new Float32Array(buffer, TRAJ_HEADER_BYTES, count);
  } else {
    data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = dv.getFloat32(TRAJ_HEADER_BYTES + i * 4, true);
  }
  return new Trajectory(header, data);
}

/** Build a trajectory message (used by tests and mocks). `nMovers` defaults to 0. */
export function encodeTrajectory(
  h: Omit<TrajectoryHeader, "nMovers"> & { nMovers?: number },
  data: ArrayLike<number>,
): ArrayBuffer {
  const buf = new ArrayBuffer(TRAJ_HEADER_BYTES + data.length * 4);
  const dv = new DataView(buf);
  dv.setUint32(0, TRAJ_MAGIC, true);
  dv.setUint32(4, h.id, true);
  dv.setUint32(8, h.nRobots, true);
  dv.setUint32(12, h.nParts, true);
  dv.setUint32(16, h.nFrames, true);
  dv.setUint32(20, h.extra, true);
  dv.setFloat32(24, h.fps, true);
  dv.setUint32(28, h.kind, true);
  dv.setUint32(32, h.nMovers ?? 0, true);
  dv.setUint32(36, 0, true);
  for (let i = 0; i < data.length; i++) dv.setFloat32(TRAJ_HEADER_BYTES + i * 4, data[i], true);
  return buf;
}
