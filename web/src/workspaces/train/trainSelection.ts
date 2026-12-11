// Train's remembered choice follows the brain on screen: a brain shown by any
// means (picked, a new brain started, the training indicator, an adopted
// body) becomes Train's choice, with its robot when that is in the library.
// The robot's default brain is remembered as "default" (null), so a newer
// default (a brain started later) is shown next time.
import type { RobotSpec, RunSummary } from "../../api/types";
import { useApp } from "../../state/appStore";
import { resolveRobotId, useSelections, type TrainPick } from "../../state/selections";
import { pickBrainFor } from "./robotStatus";
import { trainStore } from "./trainStore";

/** Train's choice once `shown` is on screen (unchanged when it is not a brain of a library robot). */
export function trainPickFor(shown: RunSummary | undefined, pick: TrainPick, robots: readonly RobotSpec[], runs: RunSummary[]): TrainPick {
  if (!shown || shown.search) return pick;
  const robotId = resolveRobotId(pick.robotId, robots);
  const inLibrary = robots.some((r) => r.id === shown.robot_id);
  if (inLibrary && shown.robot_id !== robotId) return { robotId: shown.robot_id, brainId: pickBrainFor(shown.robot_id, runs)?.id === shown.id ? null : shown.id };
  if (shown.robot_id === robotId) return { robotId, brainId: pickBrainFor(robotId, runs)?.id === shown.id ? null : shown.id };
  // A brain of a robot no longer in the library, picked from "all robots".
  return { robotId, brainId: shown.id };
}

let started = false;
export function startTrainSelectionSync(): void {
  if (started) return;
  started = true;
  trainStore.subscribe((s, prev) => {
    if (s.selectedId === prev.selectedId || s.selectedId === null) return;
    const sel = useSelections.getState();
    const next = trainPickFor(
      s.runs.find((r) => r.id === s.selectedId),
      sel.train,
      useApp.getState().robots,
      s.runs,
    );
    if (next.robotId !== sel.train.robotId || next.brainId !== sel.train.brainId) sel.setTrain(next);
  });
}
