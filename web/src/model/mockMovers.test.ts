import { describe, expect, it } from "vitest";
import { generateCourse, mirrorCourse, synthReplay } from "../../mock/sim";
import { validateCourse } from "./validate";
import { presetRobots } from "../api/presets";
import { ioLayout } from "./layout";
import { FALLBACK_TRAIN_DEFAULTS } from "../workspaces/train/configForm";
import { scheduledTransform } from "./movers";

describe("mock generator with moving parts", () => {
  it("makes valid courses whose new kinds hold moving parts", () => {
    for (const features of [["flat", "platform"], ["flat", "seesaw"], ["flat", "loose"]] as const) {
      for (let seed = 1; seed <= 6; seed++) {
        const c = generateCourse({ seed, difficulty: 0.7, scale: 0.6, length: 30, features: [...features] });
        expect(validateCourse(c).filter((i) => i.severity === "error")).toEqual([]);
        expect(c.movers.length).toBeGreaterThan(0);
        expect(c.movers.every((m) => m.motion.type === { platform: "slide", seesaw: "hinge", loose: "loose" }[features[1]])).toBe(true);
      }
    }
    expect(generateCourse({ seed: 1, difficulty: 0.5, scale: 1, length: 30, features: ["flat", "gap"] }).movers).toEqual([]);
  });

  it("writes format-2 replays: sliding parts on schedule, in the simulator's (mirrored) frame", () => {
    const robot = presetRobots().find((r) => r.id === "rover")!;
    const c = generateCourse({ seed: 3, difficulty: 0.5, scale: 1, length: 30, features: ["flat", "platform"] });
    const leftward = mirrorCourse(c); // goal left of start, authored that way
    const cfg = FALLBACK_TRAIN_DEFAULTS;
    const rep = synthReplay({ robot, cfg, layout: ioLayout(robot, cfg.brain), runSeed: 1, course: leftward, difficulty: 0.5, members: [{ skill: 0.5, memberSeed: 0 }], champion: false, unseen: true });
    expect(rep.mirrored).toBe(true);
    expect(rep.nMovers).toBe(c.movers.length);
    const stride = 3 * robot.parts.length + 3 * rep.nMovers;
    const f = 30;
    const at = f * stride + 3 * robot.parts.length;
    // The simulator runs the mirror of the leftward course: the original.
    const expected = scheduledTransform(c.movers[0], f / rep.fps)!;
    expect(rep.data[at]).toBeCloseTo(expected[0], 4);
    expect(rep.data[at + 1]).toBeCloseTo(expected[1], 4);
  });
});
