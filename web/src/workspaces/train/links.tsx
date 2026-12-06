// One-click "next step" links between the four tabs:
// - Robots → Train: "Train this robot ›" (saves first if needed, opens a new training session with it);
// - Courses → Run: "Run a robot here ›" (opens Run on the course being edited);
// - Train → Run: "Run it on a course ›" (opens Run with this robot and brain);
// - Run → Train: "Train more ›" / "Train this robot ›".
import { selectServerReady, useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { isDirty } from "../../state/docStore";
import { openRobot, saveRobot } from "../../state/library";
import { hasErrors, validateRobot } from "../../model/validate";
import { trainStore } from "./trainStore";
import { currentCourseChoice } from "./currentCourse";
import { runArena, showCourse, useRunTab } from "../run/runStore";

/**
 * Train → "Train a new brain" for the current robot (saved first when it is
 * new or has unsaved changes, because training uses the saved robot).
 */
export async function trainThisRobot(): Promise<void> {
  const ed = useRobotEditor.getState();
  const inLibrary = useApp.getState().robots.some((r) => r.id === ed.history.present.id);
  if (isDirty(ed) || !inLibrary) {
    if (!(await saveRobot())) return; // the save reports its own problems
  }
  trainStore.getState().set({ panel: "new", startError: null });
  useApp.getState().setWorkspace("train");
}

/** Courses → Run on the current course (turning Run's random-terrain override off). */
export function runRobotHere(): void {
  useApp.getState().setWorkspace("run");
  const course = currentCourseChoice();
  if (useRunTab.getState().detail) showCourse(course);
  else runArena.useArena.getState().set({ course });
}

/** Train → Run with this brain (its robot becomes current when it is in the library). */
export async function runOnCourse(robotId: string, sessionId: string): Promise<void> {
  if (useRobotEditor.getState().history.present.id !== robotId && useApp.getState().robots.some((r) => r.id === robotId)) {
    if (!(await openRobot(robotId, { stay: true }))) return;
  }
  useRunTab.getState().set({ sessionId, batch: null });
  useApp.getState().setWorkspace("run");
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
      title={!ready ? "Training needs the Tobor server" : invalid ? "Fix the robot's errors first (see Issues)" : "Save if needed, then start a training session for this robot"}
    >
      Train this robot ›
    </button>
  );
}

export function RunRobotHereButton() {
  const ready = useApp(selectServerReady);
  return (
    <button className="btn small" disabled={!ready} onClick={runRobotHere} title={ready ? "Send a trained robot down this course (step 4 · Run)" : "Needs the Tobor server"}>
      Run a robot here ›
    </button>
  );
}
