import { describe, expect, it } from "vitest";
import { brainWord, newerGeneration, newestGeneration, skipWords } from "./arenaWords";

describe("newestGeneration", () => {
  it("is the generation reached while training, the final saved brain once stopped", () => {
    expect(newestGeneration("running", 12, 10)).toBe(12);
    expect(newestGeneration("paused", 12, 10)).toBe(12);
    expect(newestGeneration("stopped", 12, 12)).toBe(12);
    expect(newestGeneration("stopped", 12, null)).toBe(null);
  });
});

describe("brainWord", () => {
  it("says newest only for the newest brain", () => {
    expect(brainWord(12, 12, "running")).toBe("newest brain");
    expect(brainWord(10, 12, "running")).toBe("best brain");
    expect(brainWord(10, null, "running")).toBe("best brain");
    expect(brainWord(12, 12, "stopped")).toBe("final brain");
    expect(brainWord(10, 12, "stopped")).toBe("best brain");
  });
});

describe("newerGeneration", () => {
  it("is the newest brain when another one is on screen", () => {
    expect(newerGeneration(10, 14, "running")).toBe(14);
    expect(newerGeneration(10, 14, "paused")).toBe(14);
    expect(newerGeneration(14, 14, "running")).toBe(null);
    expect(newerGeneration(null, 14, "running")).toBe(null);
    expect(newerGeneration(10, null, "stopped")).toBe(null);
  });

  it("is the final saved brain once training has stopped, even when the attempt on screen was recorded later", () => {
    expect(newerGeneration(10, 14, "stopped")).toBe(14);
    expect(newerGeneration(15, 14, "stopped")).toBe(14);
    // While it trains, a brain older than the one on screen is not newer.
    expect(newerGeneration(15, 14, "running")).toBe(null);
  });
});

describe("skipWords", () => {
  it("names the generation it goes to and the one playing", () => {
    const w = skipWords({ target: { kind: "generation", generation: 14 }, shown: 10, follow: true, status: "running" });
    expect(w.label).toBe("14");
    expect(w.tip).toContain("newest brain, generation 14");
    expect(w.tip).toContain("Generation 10 is playing");
    expect(w.tip).toContain("plays by itself when this attempt ends");
    // Holding a generation: nothing plays by itself.
    expect(skipWords({ target: { kind: "generation", generation: 14 }, shown: 10, follow: false, status: "running" }).tip).not.toContain("by itself");
  });

  it("says final once training has stopped, and the body for a search", () => {
    const w = skipWords({ target: { kind: "generation", generation: 14 }, shown: 10, follow: true, status: "stopped" });
    expect(w.label).toBe("14");
    expect(w.tip).toContain("final saved brain, generation 14");
    expect(w.tip).not.toContain("by itself");
    const b = skipWords({ target: { kind: "body" }, shown: 10, follow: true, status: "stopped" });
    expect(b.label).toBe(null);
    expect(b.tip).toContain("body the search is training now");
  });

  it("says the newest is playing when there is nothing to skip to, and uses no dashes as punctuation", () => {
    const none = skipWords({ target: null, shown: 14, follow: true, status: "running" });
    expect(none.label).toBe(null);
    expect(none.tip).toContain("is the newest");
    for (const w of [none, skipWords({ target: { kind: "generation", generation: 14 }, shown: 10, follow: true, status: "running" }), skipWords({ target: { kind: "body" }, shown: 1, follow: true, status: "running" })]) {
      expect(w.tip).not.toMatch(/[–—]| - /);
    }
  });
});
