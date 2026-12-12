// One-click links from the editors back to the screen:
// - robot editor: "Train this robot" (saves first, then shows its brain, or
//   opens the training settings when it has none);
// - course editor: "Watch on this course" (saves first, the arena shows it).
import { useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { useCourseEditor } from "../../state/courseStore";
import { isDirty } from "../../state/docStore";
import { leaveEditor, saveEditor } from "../../state/editor";
import { setCourse, setRobot, setSide } from "../../state/selections";
import { trainStore } from "./trainStore";
import { brainOf } from "./oneBrain";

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

/** Robot editor → the screen with this robot's brain, or its training settings when it has none. */
export async function trainThisRobot(): Promise<void> {
  if (!(await saveIfNeeded())) return;
  const id = useRobotEditor.getState().history.present.id;
  if (!(await leaveEditor())) return;
  setRobot(id);
  setSide(id, "brain");
  if (!brainOf(id, trainStore.getState().runs)) trainStore.getState().set({ panel: "train", startError: null });
}

/** Course editor → the screen, the arena on this course. */
export async function watchOnThisCourse(): Promise<void> {
  if (!(await saveIfNeeded())) return;
  const id = useCourseEditor.getState().history.present.id;
  if (!(await leaveEditor())) return;
  setCourse(id);
}
