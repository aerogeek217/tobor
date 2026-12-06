// Port of `io_layout` from crates/model/src/layout.rs. Keep in lock-step.
import type { BrainSpec, IoGroup, IoLabel, IoLayout, RobotSpec } from "../api/types";
import { DEFAULT_CLOCK_HZ, DEFAULT_HIDDEN } from "../api/types";

export const DEFAULT_BRAIN: BrainSpec = { hidden: DEFAULT_HIDDEN.slice(), clock_hz: DEFAULT_CLOCK_HZ };

const label = (group: IoGroup, name: string, target: number | null = null): IoLabel => ({ group, name, target });

export function ioLayout(robot: RobotSpec, brain: BrainSpec = DEFAULT_BRAIN): IoLayout {
  const inputs: IoLabel[] = [];
  for (const n of ["tilt_sin", "tilt_cos", "spin", "vel_x", "vel_y"]) inputs.push(label("core", n));
  for (const n of ["goal_dx", "goal_dy", "goal_dist"]) inputs.push(label("goal", n));
  if (brain.clock_hz > 0) {
    inputs.push(label("clock", "clock_sin"));
    inputs.push(label("clock", "clock_cos"));
  }
  for (const j of robot.joints) {
    const names = j.limits ? ["angle", "speed"] : ["sin", "cos", "speed"];
    for (const n of names) inputs.push(label("joint", n, j.id));
  }
  for (const s of robot.sensors) {
    if (s.type === "rangefinder") inputs.push(label("rangefinder", "proximity", s.id));
    else inputs.push(label("contact", "touch", s.id));
  }
  const outputs: IoLabel[] = [];
  for (const j of robot.joints) {
    if (j.motor.type === "servo") outputs.push(label("motor", "target_angle", j.id));
    else if (j.motor.type === "spin") outputs.push(label("motor", "target_speed", j.id));
  }
  return { inputs, outputs };
}

/** Human-readable text for one label, e.g. "joint 3 · angle". */
export function describeLabel(l: IoLabel): string {
  if (l.target === null) return `${l.group} · ${l.name}`;
  const kind = l.group === "motor" ? "joint" : l.group === "rangefinder" || l.group === "contact" ? l.group : "joint";
  return `${kind} ${l.target} · ${l.name}`;
}
