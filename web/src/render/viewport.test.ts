import { describe, expect, it } from "vitest";
import { fitBox, gridSteps, makeViewport, panBy, screenToWorld, worldToScreen, worldTransform, zoomAt } from "./viewport";

describe("viewport", () => {
  const v = makeViewport({ cx: 1, cy: 2, scale: 100, width: 800, height: 600 });
  it("maps world to screen with +y up", () => {
    expect(worldToScreen(v, { x: 1, y: 2 })).toEqual({ x: 400, y: 300 });
    expect(worldToScreen(v, { x: 2, y: 3 })).toEqual({ x: 500, y: 200 });
  });
  it("round-trips", () => {
    const p = { x: -3.25, y: 7.5 };
    const q = screenToWorld(v, worldToScreen(v, p));
    expect(q.x).toBeCloseTo(p.x);
    expect(q.y).toBeCloseTo(p.y);
  });
  it("zooms toward the cursor", () => {
    const cursor = { x: 650, y: 120 };
    const before = screenToWorld(v, cursor);
    const z = zoomAt(v, cursor, 2.5);
    expect(z.scale).toBe(250);
    const after = screenToWorld(z, cursor);
    expect(after.x).toBeCloseTo(before.x);
    expect(after.y).toBeCloseTo(before.y);
  });
  it("pans with the cursor", () => {
    const p = panBy(v, 100, 50);
    // The world point that was under (400,300) is now under (500,350).
    const w = screenToWorld(p, { x: 500, y: 350 });
    expect(w.x).toBeCloseTo(1);
    expect(w.y).toBeCloseTo(2);
  });
  it("fits a box", () => {
    const f = fitBox(v, { minX: 0, minY: 0, maxX: 10, maxY: 2 }, 50);
    expect(f.cx).toBe(5);
    expect(f.cy).toBe(1);
    expect(f.scale).toBeCloseTo(70); // (800 − 100) / 10
  });
  it("world transform matches worldToScreen at dpr 2", () => {
    const d = { ...v, dpr: 2 };
    const [a, , , dd, e, f] = worldTransform(d);
    const p = { x: 3, y: -1 };
    const s = worldToScreen(d, p);
    expect(a * p.x + e).toBeCloseTo(s.x * 2);
    expect(dd * p.y + f).toBeCloseTo(s.y * 2);
  });
  it("grid steps follow 1-2-5 and stay legible", () => {
    for (const scale of [5, 37, 100, 260, 999, 3000]) {
      const { minor, major } = gridSteps(scale, 16);
      expect(minor * scale).toBeGreaterThanOrEqual(16 - 1e-9);
      expect(minor * scale).toBeLessThan(16 * 2.5 + 1e-9);
      const lead = Number((minor / Math.pow(10, Math.floor(Math.log10(minor) + 1e-9))).toPrecision(3));
      expect([1, 2, 5]).toContain(lead);
      expect(major / minor).toBeGreaterThanOrEqual(2);
    }
    expect(gridSteps(100, 16).minor).toBeCloseTo(0.2);
  });
});
