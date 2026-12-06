// The app-wide training sync. Started when the app starts (not when Train is
// first opened), because robot training status is shown in every tab.
import { markErrorHandled, useApp, ws } from "../../state/appStore";
import { robotsChanged } from "../../state/library";
import { connectTrainSync, trainStore, trainSync, type TrainSync } from "./trainStore";

export function getTrainSync(): TrainSync {
  return trainSync(() => connectTrainSync(trainStore, ws, () => useApp.getState().backend, markErrorHandled, 250));
}

let started = false;
export function startTrainingSync(): void {
  if (started) return;
  started = true;
  const sync = getTrainSync();
  if (useApp.getState().backendKind === "server") void sync.refreshRuns();
  useApp.subscribe((s, prev) => {
    if (s.backendKind === "server" && prev.backendKind !== "server") void sync.refreshRuns();
  });
  // Saving or deleting a robot changes which sessions still match its body.
  robotsChanged.add(() => void sync.refreshRuns());
}
