// The app-wide training sync. Started when the app starts (not when Train is
// first opened), because robot training status is shown in every tab. Body
// searches have their own sync beside it; choosing a body of a search selects
// that body's run in the training sync.
import { markErrorHandled, useApp, ws } from "../../state/appStore";
import { robotsChanged } from "../../state/library";
import { connectTrainSync, trainStore, trainSync, type TrainSync } from "./trainStore";
import { connectSearchSync, searchStore, type SearchSync } from "./searchStore";

export function getTrainSync(): TrainSync {
  return trainSync(() => connectTrainSync(trainStore, ws, () => useApp.getState().backend, markErrorHandled, 250));
}

let searchSync: SearchSync | null = null;
export function getSearchSync(): SearchSync {
  if (!searchSync) {
    searchSync = connectSearchSync(searchStore, ws, () => useApp.getState().backend, {
      selectRun: (id) => getTrainSync().select(id),
      onStarted: () => trainStore.getState().set({ panel: "run", startError: null }),
      onStartError: markErrorHandled,
    });
  }
  return searchSync;
}

let started = false;
export function startTrainingSync(): void {
  if (started) return;
  started = true;
  const sync = getTrainSync();
  const search = getSearchSync();
  if (useApp.getState().backendKind === "server") {
    void sync.refreshRuns();
    void search.refresh();
  }
  useApp.subscribe((s, prev) => {
    if (s.backendKind === "server" && prev.backendKind !== "server") {
      void sync.refreshRuns();
      void search.refresh();
    }
  });
  // Saving or deleting a robot changes which sessions still match its body.
  robotsChanged.add(() => {
    void sync.refreshRuns();
    void search.refresh();
  });
}
