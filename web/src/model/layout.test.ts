import { describe, expect, it } from "vitest";
import { ioLayout } from "./layout";
import { presetRobots } from "../api/presets";
import type { RobotSpec } from "../api/types";

const preset = (id: string) => presetRobots().find((r) => r.id === id) as RobotSpec;

describe("io_layout port", () => {
  it("rover: 19 inputs / 2 outputs with the default clock", () => {
    const l = ioLayout(preset("rover"));
    expect(l.inputs).toHaveLength(19);
    expect(l.outputs).toHaveLength(2);
    expect(l.outputs.map((o) => o.name)).toEqual(["target_speed", "target_speed"]);
    // Free joints give sin, cos, speed.
    expect(l.inputs.slice(10, 13).map((i) => [i.name, i.target])).toEqual([
      ["sin", 1],
      ["cos", 1],
      ["speed", 1],
    ]);
  });
  it("biped: 23 inputs / 4 outputs with the default clock", () => {
    const l = ioLayout(preset("biped"));
    expect(l.inputs).toHaveLength(23);
    expect(l.outputs).toHaveLength(4);
    expect(l.inputs.slice(0, 10).map((i) => i.name)).toEqual([
      "tilt_sin", "tilt_cos", "spin", "vel_x", "vel_y", "goal_dx", "goal_dy", "goal_dist", "clock_sin", "clock_cos",
    ]);
    expect(l.inputs[10]).toEqual({ group: "joint", name: "angle", target: 1 });
    expect(l.inputs.slice(-2)).toEqual([
      { group: "contact", name: "touch", target: 4 },
      { group: "contact", name: "touch", target: 5 },
    ]);
    expect(l.outputs[0]).toEqual({ group: "motor", name: "target_angle", target: 1 });
  });
  it("omits the clock when clock_hz is 0 and skips passive joints in outputs", () => {
    const r = preset("biped");
    r.joints[1].motor = { type: "passive", stiffness: 0, damping: 0 };
    const l = ioLayout(r, { hidden: [], clock_hz: 0 });
    expect(l.inputs).toHaveLength(21);
    expect(l.outputs.map((o) => o.target)).toEqual([1, 3, 4]);
  });
});
