import { describe, expect, it } from "vitest";
import { brainWord, newerBrainNote, newestGeneration, showNewestWords } from "./arenaWords";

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

describe("newerBrainNote", () => {
  it("names the newer generation and says it plays next, with both numbers in the tip", () => {
    const n = newerBrainNote({ shown: 10, newest: 14, follow: true, status: "running" });
    expect(n?.text).toBe("Newer: generation 14 · plays next");
    expect(n?.tip).toContain("generation 10");
    expect(n?.tip).toContain("generation 14");
  });

  it("calls it the final brain once training has stopped", () => {
    expect(newerBrainNote({ shown: 10, newest: 14, follow: true, status: "stopped" })?.text).toBe("Final: generation 14 · plays next");
    // An attempt recorded just before the stop can be newer than the last save.
    expect(newerBrainNote({ shown: 15, newest: 14, follow: true, status: "stopped" })?.text).toBe("Final: generation 14 · plays next");
  });

  it("says nothing when the newest is shown, or with Live off", () => {
    expect(newerBrainNote({ shown: 14, newest: 14, follow: true, status: "running" })).toBe(null);
    expect(newerBrainNote({ shown: 10, newest: null, follow: true, status: "stopped" })).toBe(null);
    expect(newerBrainNote({ shown: 10, newest: 14, follow: false, status: "running" })).toBe(null);
  });

  it("uses no dashes as punctuation", () => {
    const all = [
      newerBrainNote({ shown: 10, newest: 14, follow: true, status: "running" }),
      newerBrainNote({ shown: 10, newest: 14, follow: true, status: "stopped" }),
      showNewestWords(10, 14),
    ];
    for (const w of all) expect(`${w?.text} ${w?.tip}`).not.toMatch(/[–—]| - /);
  });
});

describe("showNewestWords", () => {
  it("shows the newest number on the button and both in the tip", () => {
    const w = showNewestWords(10, 14);
    expect(w.text).toBe("Show newest (14)");
    expect(w.tip).toContain("generation 10");
    expect(w.tip).toContain("generation 14");
  });
});
