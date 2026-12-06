// One-click links between the workspaces:
// - Build → Train: "Train this robot" (saves first if needed, opens New run with it selected);
// - Course → Train: watch the selected run's champion on the course being edited;
// - Train → Build: open a run's own robot snapshot as an editable copy (TrainPanels).
import { selectServerReady, useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { isDirty } from "../../state/docStore";
import { saveRobot } from "../../state/library";
import { hasErrors, validateRobot } from "../../model/validate";
import { trainStore, useTrain } from "./trainStore";
import { requestReplay, useArena } from "./arenaStore";

/** Save the robot in Build if needed, then open Train → New run with it selected. */
export async function trainThisRobot(): Promise<void> {
  const ed = useRobotEditor.getState();
  const inLibrary = useApp.getState().robots.some((r) => r.id === ed.history.present.id);
  if (isDirty(ed) || !inLibrary) {
    if (!(await saveRobot())) return; // the save reports its own problems
  }
  trainStore.getState().set({ panel: "new", preselectRobotId: ed.history.present.id, startError: null });
  useApp.getState().setWorkspace("train");
}

/** Show the selected run's champion on the course open in the Course editor. */
export function watchOnEditedCourse(): void {
  useArena.getState().set({ course: { kind: "editing" }, generation: null, error: null });
  trainStore.getState().set({ panel: "run" });
  useApp.getState().setWorkspace("train");
  // If Train is already showing a run, fetch now; otherwise it fetches when the run opens.
  if (trainStore.getState().run) requestReplay();
}

export function TrainThisRobotButton() {
  const ready = useApp(selectServerReady);
  const robot = useRobotEditor((s) => s.history.present);
  const invalid = robot.parts.length === 0 || hasErrors(validateRobot(robot, { hints: false }));
  return (
    <button
      className="btn small"
      disabled={!ready || invalid}
      onClick={() => void trainThisRobot()}
      title={!ready ? "Training needs the Tobor server" : invalid ? "Fix the robot's errors first (see Issues)" : "Save if needed, then start a training run for this robot"}
    >
      Train this robot ›
    </button>
  );
}

export function WatchHereButton() {
  const ready = useApp(selectServerReady);
  const run = useTrain((s) => s.run?.detail.summary ?? null);
  const anyRun = useTrain((s) => s.runs.length > 0);
  return (
    <button
      className="btn small"
      disabled={!ready}
      onClick={watchOnEditedCourse}
      title={
        !ready
          ? "Needs the Tobor server"
          : run
            ? `Watch ${run.robot_name}'s champion (run ${run.id}) on this course, unsaved edits included`
            : anyRun
              ? "Watch the selected training run's champion on this course"
              : "Watch a trained robot on this course (start a run in Train first)"
      }
    >
      {run ? `Watch ${run.robot_name} here ›` : "Watch a trained robot here ›"}
    </button>
  );
}
