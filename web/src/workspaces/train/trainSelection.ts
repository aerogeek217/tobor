// The remembered robot follows the brain on screen: a brain shown by any
// means (a new brain started, a body saved as a new robot) brings its robot
// with it, on its brain side. A robot's brain is its one brain, so nothing
// else is remembered. The course stays.
import type { RobotSpec, RunSummary } from "../../api/types";
import { useApp } from "../../state/appStore";
import { currentSelections, setRobot, setSide } from "../../state/selections";
import { trainStore } from "./trainStore";

/** The robot to choose once `shown` is on screen; null to leave the choice as it is. */
export function robotFor(shown: RunSummary | undefined, robotId: string | null, robots: readonly RobotSpec[]): string | null {
  if (!shown || shown.search || shown.robot_id === robotId) return null;
  return robots.some((r) => r.id === shown.robot_id) ? shown.robot_id : null;
}

let started = false;
export function startTrainSelectionSync(): void {
  if (started) return;
  started = true;
  trainStore.subscribe((s, prev) => {
    if (s.selectedId === prev.selectedId || s.selectedId === null) return;
    const id = robotFor(
      s.runs.find((r) => r.id === s.selectedId),
      currentSelections().robotId,
      useApp.getState().robots,
    );
    if (id === null) return;
    setRobot(id);
    setSide(id, "brain");
  });
}
