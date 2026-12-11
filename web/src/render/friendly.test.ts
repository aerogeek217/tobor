import { describe, expect, it } from "vitest";
import type { RobotSpec } from "../api/types";
import { presetRobots } from "../api/presets";
import { eyePoint, partRoles } from "./friendly";

const byId = (id: string): RobotSpec => {
  const r = presetRobots().find((x) => x.id === id);
  if (!r) throw new Error(`no preset ${id}`);
  return r;
};
const roles = (id: string) => {
  const r = byId(id);
  return Object.fromEntries(r.parts.map((p, i) => [p.id, partRoles(r)[i]]));
};

describe("a part's role in the friendly look", () => {
  it("the core is the core; round parts are wheels", () => {
    expect(roles("rover")).toEqual({ 1: "core", 2: "wheel", 3: "wheel" });
  });

  it("flat parts at the end of a leg that reach the ground are feet", () => {
    expect(roles("walker")).toEqual({ 1: "core", 2: "bone", 3: "bone", 4: "bone", 5: "bone", 6: "foot", 7: "foot" });
    expect(roles("hopper")).toEqual({ 1: "core", 2: "bone", 3: "bone", 4: "foot" });
  });

  it("legs that end in a point stay bones", () => {
    expect(Object.values(roles("dog")).filter((r) => r === "foot")).toEqual([]);
    expect(Object.values(roles("biped")).filter((r) => r === "foot")).toEqual([]);
  });

  it("a flat part that does not reach the ground is not a foot", () => {
    const r: RobotSpec = {
      ...byId("hopper"),
      parts: byId("hopper").parts.map((p) => (p.id === 4 && p.shape.type === "capsule" ? { ...p, shape: { ...p.shape, a: { x: -0.15, y: 0.5 }, b: { x: 0.3, y: 0.5 } } } : p)),
    };
    expect(partRoles(r)[3]).toBe("bone");
  });

  it("is computed once per robot", () => {
    const r = byId("walker");
    expect(partRoles(r)).toBe(partRoles(r));
  });
});

describe("the eye", () => {
  it("sits at the top, front of an upright core and the front of a lying one", () => {
    expect(eyePoint({ type: "capsule", a: { x: 0, y: 1 }, b: { x: 0, y: 1.5 }, radius: 0.1 }).p.y).toBeCloseTo(1.52);
    expect(eyePoint({ type: "capsule", a: { x: -0.4, y: 0.5 }, b: { x: 0.4, y: 0.5 }, radius: 0.1 }).p.x).toBeGreaterThan(0.4);
    expect(eyePoint({ type: "circle", center: { x: 0, y: 0 }, radius: 1 }).p.x).toBeGreaterThan(0);
  });

  it("moves back along the body when a part covers the front end (a rover's wheel)", () => {
    const r = byId("rover");
    const core = r.parts.find((p) => p.id === r.core)!.shape;
    const wheels = r.parts.filter((p) => p.id !== r.core).map((p) => p.shape);
    const e = eyePoint(core, wheels);
    for (const w of wheels) if (w.type === "circle") expect(Math.hypot(e.p.x - w.center.x, e.p.y - w.center.y)).toBeGreaterThan(w.radius);
    expect(e.p.x).toBeGreaterThan(0);
  });
});
