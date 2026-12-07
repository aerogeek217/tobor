import { describe, expect, it } from "vitest";
import { missingStarterRobots, presetRobots } from "./presets";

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
