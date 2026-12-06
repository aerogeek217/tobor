import { describe, expect, it } from "vitest";
import {
  closestOnSegment,
  isXMonotonic,
  pointCapsuleDistance,
  pointCircleDistance,
  rdp,
  rotate,
  segmentOutsideCircle,
  snapTo,
  tidy,
  wrapAngle,
} from "./geometry";

describe("point–capsule distance", () => {
  const a = { x: 0, y: 0 };
  const b = { x: 2, y: 0 };
  it("is negative inside, zero on the surface, positive outside", () => {
    expect(pointCapsuleDistance({ x: 1, y: 0 }, a, b, 0.5)).toBeCloseTo(-0.5);
    expect(pointCapsuleDistance({ x: 1, y: 0.5 }, a, b, 0.5)).toBeCloseTo(0);
    expect(pointCapsuleDistance({ x: 1, y: 2 }, a, b, 0.5)).toBeCloseTo(1.5);
  });
  it("uses the rounded end caps beyond the segment", () => {
    expect(pointCapsuleDistance({ x: 3, y: 0 }, a, b, 0.5)).toBeCloseTo(0.5);
    expect(pointCapsuleDistance({ x: -3, y: 4 }, a, b, 1)).toBeCloseTo(4);
  });
  it("handles degenerate segments as circles", () => {
    expect(pointCapsuleDistance({ x: 3, y: 4 }, a, a, 1)).toBeCloseTo(4);
    expect(pointCircleDistance({ x: 3, y: 4 }, a, 1)).toBeCloseTo(4);
  });
  it("closestOnSegment clamps t", () => {
    expect(closestOnSegment({ x: -5, y: 1 }, a, b).t).toBe(0);
    expect(closestOnSegment({ x: 1, y: 1 }, a, b).t).toBeCloseTo(0.5);
  });
});

describe("rdp", () => {
  it("removes collinear points and keeps endpoints", () => {
    const pts = [0, 1, 2, 3, 4].map((x) => ({ x, y: 0 }));
    expect(rdp(pts, 0.01)).toEqual([pts[0], pts[4]]);
  });
  it("keeps corners above epsilon", () => {
    const pts = [
      { x: 0, y: 0 },
      { x: 1, y: 0.001 },
      { x: 2, y: 0 },
      { x: 2, y: 1 },
      { x: 3, y: 1 },
    ];
    const out = rdp(pts, 0.05);
    expect(out).toEqual([pts[0], pts[2], pts[3], pts[4]]);
  });
  it("returns short inputs unchanged", () => {
    expect(rdp([{ x: 0, y: 0 }], 1)).toHaveLength(1);
  });
});

describe("misc", () => {
  it("rotate is CCW positive", () => {
    const r = rotate({ x: 1, y: 0 }, Math.PI / 2);
    expect(r.x).toBeCloseTo(0);
    expect(r.y).toBeCloseTo(1);
  });
  it("wrapAngle wraps into (−π, π]", () => {
    expect(wrapAngle(3 * Math.PI)).toBeCloseTo(Math.PI);
    expect(wrapAngle(-Math.PI / 2 - 2 * Math.PI)).toBeCloseTo(-Math.PI / 2);
  });
  it("tidy and snap remove float noise and negative zero", () => {
    expect(tidy(0.1 + 0.2)).toBe(0.3);
    expect(Object.is(tidy(-0.00001), 0)).toBe(true);
    expect(snapTo(0.123, 0.05)).toBe(0.1);
  });
  it("isXMonotonic allows vertical segments, rejects backtracking", () => {
    expect(isXMonotonic([{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 2, y: 1 }])).toBe(true);
    expect(isXMonotonic([{ x: 2, y: 0 }, { x: 1, y: 0 }, { x: 0, y: 1 }])).toBe(true);
    expect(isXMonotonic([{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 0.5, y: 1 }])).toBe(false);
    expect(isXMonotonic([{ x: 0, y: 0 }, { x: 0, y: 1 }])).toBe(false);
  });
  it("segmentOutsideCircle cuts the middle out", () => {
    const pieces = segmentOutsideCircle({ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 5, y: 0 }, 1);
    expect(pieces).toHaveLength(2);
    expect(pieces[0][1]).toBeCloseTo(0.4);
    expect(pieces[1][0]).toBeCloseTo(0.6);
    expect(segmentOutsideCircle({ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 5, y: 5 }, 1)).toEqual([[0, 1]]);
    expect(segmentOutsideCircle({ x: 4.5, y: 0 }, { x: 5.5, y: 0 }, { x: 5, y: 0 }, 1)).toEqual([]);
  });
});
