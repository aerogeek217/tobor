import { describe, expect, it } from "vitest";
import { missingStarterCourses, missingStarterRobots, presetCourses, presetRobots } from "./presets";

describe("missingStarterRobots", () => {
  it("offers nothing when the library has every starter", () => {
    expect(missingStarterRobots(presetRobots())).toEqual([]);
    expect(missingStarterRobots([...presetRobots(), { id: "my-own" }])).toEqual([]);
  });

  it("offers the starters the library lacks, by name", () => {
    const all = presetRobots();
    const without = (...ids: string[]) => all.filter((r) => !ids.includes(r.id));
    expect(missingStarterRobots(without("walker"))).toEqual(all.filter((r) => r.id === "walker"));
    expect(missingStarterRobots(without("walker", "biped")).map((r) => r.name)).toEqual(["Biped", "Walker"]);
    expect(missingStarterRobots([]).length).toBe(all.length);
  });
});

describe("missingStarterCourses", () => {
  it("offers nothing when the library has every starter course", () => {
    expect(missingStarterCourses(presetCourses())).toEqual([]);
    expect(missingStarterCourses([...presetCourses(), { id: "my-own" }])).toEqual([]);
  });

  it("offers the starter courses the library lacks, by name, each with its moving parts", () => {
    const all = presetCourses();
    const missing = missingStarterCourses([]);
    expect(missing.length).toBe(all.length);
    expect(missing.map((c) => c.name)).toEqual(all.map((c) => c.name).sort((a, b) => a.localeCompare(b)));
    for (const c of missing) expect(Array.isArray(c.movers)).toBe(true);
    const first = all[0];
    expect(missingStarterCourses(all.filter((c) => c.id !== first.id))).toEqual([first]);
  });
});
