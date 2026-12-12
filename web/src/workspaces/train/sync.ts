// The app-wide training sync. Started when the app starts (not when Train is
// first opened), because robot training status is shown in every tab. Body
// searches have their own sync beside it; choosing a body of a search selects
// that body's run in the training sync. It also tells the library what each
// robot has (its one brain, its one search) and how to stop them, for saving
// a changed body and deleting a robot.
import { markErrorHandled, useApp, ws } from "../../state/appStore";
import { robotsChanged, setTrainingLink } from "../../state/library";
import { setSide } from "../../state/selections";
import { setView } from "../../state/view";
import { connectTrainSync, trainStore, trainSync, type TrainSync } from "./trainStore";
import { connectSearchSync, searchStore, type SearchSync } from "./searchStore";
import { brainOf, searchOf } from "./oneBrain";

export function getTrainSync(): TrainSync {
  return trainSync(() => connectTrainSync(trainStore, ws, () => useApp.getState().backend, markErrorHandled, 250));
}

let searchSync: SearchSync | null = null;
export function getSearchSync(): SearchSync {
  if (!searchSync) {
    searchSync = connectSearchSync(searchStore, ws, () => useApp.getState().backend, {
      selectRun: (id) => getTrainSync().select(id),
      onStarted: (info) => {
        trainStore.getState().set({ panel: "run", startError: null });
        // A new search is shown at once, in Lab.
        setSide(info.robot_id, "search");
        setView("lab");
      },
      onStartError: markErrorHandled,
    });
  }
  return searchSync;
}

/** Fetch the brains and the searches again (the server does not announce deletions). */
export async function refreshTraining(): Promise<void> {
  await Promise.all([getTrainSync().refreshRuns(), getSearchSync().refresh()]);
}

const isActive = (s: { status: string } | null): boolean => !!s && s.status !== "stopped";

/** Stop a robot's brain or body search if it trains, and wait: null when nothing of it trains any more. */
export async function stopRobot(robotId: string): Promise<string | null> {
  const brain = brainOf(robotId, trainStore.getState().runs);
  if (brain && isActive(brain)) {
    const e = await getTrainSync().stopAndWait(brain.id);
    if (e) return e;
  }
  const search = searchOf(robotId, searchStore.getState().searches);
  if (search && isActive(search)) return getSearchSync().stopAndWait(search.id);
  return null;
}

let started = false;
export function startTrainingSync(): void {
  if (started) return;
  started = true;
  const sync = getTrainSync();
  const search = getSearchSync();
  setTrainingLink({
    of: (robotId) => ({ brain: brainOf(robotId, trainStore.getState().runs) !== null, search: searchOf(robotId, searchStore.getState().searches) !== null }),
    stop: stopRobot,
    refresh: refreshTraining,
  });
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
  // Saving or deleting a robot can delete its brain and its search.
  robotsChanged.add(() => {
    void sync.refreshRuns();
    void search.refresh();
  });
}
