// One-click links between the tabs and the editors:
// - robot editor → Train: "Train this robot" (saves first, opens a new brain for it);
// - course editor → Race: "Race on this course" (saves first, picks it in Race);
// - Train → Race: "Race it" (Race's robot and brain become this brain's);
// - Race → Train: "Train it" (Train's robot becomes Race's).
import { useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { useCourseEditor } from "../../state/courseStore";
import { isDirty } from "../../state/docStore";
import { leaveEditor, saveEditor } from "../../state/editor";
import { setRaceBrain, setRaceCourse, setRaceRobot, setTrainRobot } from "../../state/selections";
import { trainStore } from "./trainStore";
import { useRunTab } from "../run/runStore";

/** Save the open editor's document when it is new or changed; resolves false when that failed. */
async function saveIfNeeded(): Promise<boolean> {
  const a = useApp.getState();
  const course = a.editor === "course";
  const id = course ? useCourseEditor.getState().history.present.id : useRobotEditor.getState().history.present.id;
  const dirty = course ? isDirty(useCourseEditor.getState()) : isDirty(useRobotEditor.getState());
  const inLibrary = course ? a.courses.some((c) => c.id === id) : a.robots.some((r) => r.id === id);
  if (!dirty && inLibrary) return true;
  return saveEditor(); // the save reports its own problems
}

/** Robot editor → Train with this robot, the new-brain dialog open. */
export async function trainThisRobot(): Promise<void> {
  if (!(await saveIfNeeded())) return;
  const id = useRobotEditor.getState().history.present.id;
  if (!(await leaveEditor())) return;
  setTrainRobot(id);
  useApp.getState().setWorkspace("train");
  trainStore.getState().set({ panel: "new", startError: null });
}

/** Course editor → Race on this course (the tiles, this one picked). */
export async function raceOnThisCourse(): Promise<void> {
  if (!(await saveIfNeeded())) return;
  const id = useCourseEditor.getState().history.present.id;
  if (!(await leaveEditor())) return;
  setRaceCourse(id);
  useRunTab.getState().set({ watching: false });
  useApp.getState().setWorkspace("race");
}

/** Train → Race with this robot and brain. */
export function raceIt(robotId: string, brainId: string): void {
  if (useApp.getState().robots.some((r) => r.id === robotId)) {
    setRaceRobot(robotId);
    setRaceBrain(brainId);
  }
  useApp.getState().setWorkspace("race");
}

/** Race → Train with this robot. */
export function trainIt(robotId: string): void {
  setTrainRobot(robotId);
  useApp.getState().setWorkspace("train");
}
