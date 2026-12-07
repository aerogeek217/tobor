import { describe, expect, it } from "vitest";
import { decodeTrajectory, encodeTrajectory, TrajectoryError } from "./trajectory";
import { TRAJ_HEADER_BYTES, TRAJ_KIND_PLAYGROUND, TRAJ_KIND_REPLAY, TRAJ_MAGIC } from "./types";

function synthetic(nRobots: number, nFrames: number, nParts: number, extra: number) {
  const stride = 3 * nParts + extra;
  const data = new Float32Array(nRobots * nFrames * stride);
  for (let r = 0; r < nRobots; r++)
    for (let f = 0; f < nFrames; f++)
      for (let k = 0; k < stride; k++) data[(r * nFrames + f) * stride + k] = r * 1000 + f * 10 + k * 0.5;
  return data;
}

describe("trajectory decoder", () => {
  it("decodes the header and robot-major data", () => {
    const data = synthetic(3, 4, 2, 5);
    const buf = encodeTrajectory({ id: 42, nRobots: 3, nParts: 2, nFrames: 4, extra: 5, fps: 60, kind: TRAJ_KIND_REPLAY }, data);
    expect(new DataView(buf).getUint32(0, true)).toBe(TRAJ_MAGIC);
    expect(String.fromCharCode(...new Uint8Array(buf, 0, 4))).toBe("TRJ2");
    const t = decodeTrajectory(buf);
    expect(t.header).toEqual({ id: 42, nRobots: 3, nParts: 2, nFrames: 4, extra: 5, fps: 60, kind: 0, nMovers: 0 });
    expect(t.stride).toBe(11);
    expect(t.isReplay).toBe(true);
    // robot 2, frame 3, part 1 → k = 3,4,5
    expect(t.part(2, 3, 1)).toEqual({ x: 2031.5, y: 2032, angle: 2032.5 });
    const tf = t.transforms(1, 2);
    expect(Array.from(tf)).toEqual([1020, 1020.5, 1021, 1021.5, 1022, 1022.5]);
    const ex = t.extra(1, 2);
    expect(ex.length).toBe(5);
    expect(ex[0]).toBe(1023);
    expect(ex[4]).toBe(1025);
  });
  it("handles playground frames (one robot, one frame)", () => {
    const buf = encodeTrajectory({ id: 0, nRobots: 1, nParts: 3, nFrames: 1, extra: 4, fps: 60, kind: TRAJ_KIND_PLAYGROUND }, [
      1, 2, 0.5, 3, 4, -0.5, 5, 6, 0, 0.1, 0.2, -1, 1,
    ]);
    const t = decodeTrajectory(buf);
    expect(t.isPlayground).toBe(true);
    expect(t.part(0, 0, 2)).toEqual({ x: 5, y: 6, angle: 0 });
    expect(Array.from(t.extra(0, 0))).toEqual([Math.fround(0.1), Math.fround(0.2), -1, 1]);
  });
  it("handles zero extra and out-of-range access", () => {
    const t = decodeTrajectory(encodeTrajectory({ id: 1, nRobots: 2, nParts: 1, nFrames: 2, extra: 0, fps: 30, kind: 0 }, synthetic(2, 2, 1, 0)));
    expect(t.extra(1, 1).length).toBe(0);
    expect(() => t.part(2, 0, 0)).toThrow(RangeError);
    expect(() => t.part(0, 2, 0)).toThrow(RangeError);
    expect(() => t.part(0, 0, 1)).toThrow(RangeError);
    expect(t.frameAt(10)).toBe(1);
    expect(t.frameAt(0.04)).toBe(1);
  });
  it("rejects bad magic and truncated data", () => {
    const buf = encodeTrajectory({ id: 0, nRobots: 1, nParts: 1, nFrames: 2, extra: 0, fps: 60, kind: 0 }, [1, 2, 3, 4, 5, 6]);
    expect(() => decodeTrajectory(buf.slice(0, buf.byteLength - 4))).toThrow(TrajectoryError);
    const bad = buf.slice(0);
    new DataView(bad).setUint32(0, 0xdeadbeef, true);
    expect(() => decodeTrajectory(bad)).toThrow(/magic/);
    expect(() => decodeTrajectory(new ArrayBuffer(8))).toThrow(TrajectoryError);
  });

  it("reads format 2: moving-part transforms between the part transforms and the extras", () => {
    // The contract's own example (protocol.rs tests): 3 robots, 5 parts,
    // 11 frames, 4 extras, 2 moving parts → stride 15 + 6 + 4 = 25.
    const nRobots = 3, nParts = 5, nFrames = 11, extra = 4, nMovers = 2;
    const stride = 3 * nParts + 3 * nMovers + extra;
    const data = new Float32Array(nRobots * nFrames * stride);
    for (let i = 0; i < data.length; i++) data[i] = i;
    const buf = encodeTrajectory({ id: 7, nRobots, nParts, nFrames, extra, fps: 60, kind: TRAJ_KIND_REPLAY, nMovers }, data);
    expect(TRAJ_HEADER_BYTES).toBe(40);
    expect(buf.byteLength).toBe(40 + 4 * nRobots * nFrames * 25);
    const dv = new DataView(buf);
    expect(dv.getUint32(32, true)).toBe(2);
    expect(dv.getUint32(36, true)).toBe(0);
    const t = decodeTrajectory(buf);
    expect(t.header.nMovers).toBe(2);
    expect(t.stride).toBe(25);
    const base = (2 * nFrames + 3) * 25; // robot 2, frame 3
    expect(Array.from(t.transforms(2, 3))).toEqual(Array.from({ length: 15 }, (_, k) => base + k));
    expect(Array.from(t.movers(2, 3))).toEqual(Array.from({ length: 6 }, (_, k) => base + 15 + k));
    expect(Array.from(t.extra(2, 3))).toEqual(Array.from({ length: 4 }, (_, k) => base + 21 + k));
    // Truncation counts the moving parts too.
    expect(() => decodeTrajectory(buf.slice(0, buf.byteLength - 4))).toThrow(TrajectoryError);
  });
  it("names a format-1 message as such", () => {
    const buf = encodeTrajectory({ id: 0, nRobots: 1, nParts: 1, nFrames: 1, extra: 0, fps: 60, kind: 0 }, [1, 2, 3]);
    new DataView(buf).setUint32(0, 0x314a5254, true);
    expect(() => decodeTrajectory(buf)).toThrow(/format 1/);
  });
});
