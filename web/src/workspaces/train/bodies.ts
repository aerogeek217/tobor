// Which body to draw: a run that tunes its body gives every replayed robot
// its own (`ReplayHeader::bodies`); otherwise every robot is the run's robot.
import type { ReplayHeader, RobotSpec, RunDetail } from "../../api/types";

/**
 * The body of robot `r` in a replay: `header.bodies[r]` when the replay
 * carries bodies (and that one matches the run's robot part for part),
 * otherwise the run's robot.
 */
export function bodyForRobot(header: Pick<ReplayHeader, "bodies">, robot: RobotSpec, r: number): RobotSpec {
  const b = header.bodies?.[r];
  return b && b.parts.length === robot.parts.length ? b : robot;
}

/** Every robot's body in a replay, in order (one entry per robot). */
export function replayBodies(header: Pick<ReplayHeader, "bodies" | "robots">, robot: RobotSpec): RobotSpec[] {
  return header.robots.map((_, r) => bodyForRobot(header, robot, r));
}

/**
 * The tuned body the body summary compares with the design: the best
 * brain's body of the replayed generation when a replay of this run is on
 * screen, otherwise the newest champion body (`RunDetail::body`). Null for a
 * run that does not tune its body.
 */
export function shownBody(run: Pick<RunDetail, "body" | "robot" | "summary">, header: Pick<ReplayHeader, "bodies" | "run_id" | "generation"> | null): { body: RobotSpec; generation: number | null } | null {
  if (!run.summary.tunes_body && !run.body) return null;
  if (header && header.run_id === run.summary.id && header.bodies?.length) {
    const b = header.bodies[0];
    if (b && b.parts.length === run.robot.parts.length) return { body: b, generation: header.generation };
  }
  return run.body ? { body: run.body, generation: null } : null;
}
