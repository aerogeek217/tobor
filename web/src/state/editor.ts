// The robot and course editors are full-screen sub-screens opened from a
// picker: the pencil edits a saved robot or course, "New robot" / "New
// course" starts one (blank, or a starter that is not in the library). The
// editor sits over the tab it was opened from; Back returns there. Leaving
// with unsaved changes asks first: save, discard, or stay.
import { create } from "zustand";
import type { CourseSpec, RobotSpec } from "../api/types";
import { useApp, type EditorKind } from "./appStore";
import { useRobotEditor } from "./robotStore";
import { useCourseEditor } from "./courseStore";
import { isDirty, type DocSlice } from "./docStore";
import {
  backendOrThrow,
  deleteCourse,
  deleteRobot,
  duplicateCourse,
  duplicateRobot,
  notifyRobotsChanged,
  reportError,
  saveCourse,
  saveRobot,
} from "./library";
import { setRaceCourse, setRaceRobot, setTrainRobot, useSelections } from "./selections";
import { clone, emptyRobot, newCourseId, newRobotId } from "../model/robot";
import { emptyCourse } from "../model/course";
import { withMovers } from "../model/movers";

const app = () => useApp.getState();

/** Was the document open in the editor already in the library when it was opened? */
let openedSaved = false;

/** The open editor's document, as far as leaving and saving care. */
function doc(kind: EditorKind): DocSlice<{ id: string; name: string }> {
  return kind === "robot" ? useRobotEditor.getState() : (useCourseEditor.getState() as DocSlice<{ id: string; name: string }>);
}

/** The open editor's document has changes that leaving would lose. */
export function editorHasChanges(): boolean {
  const kind = app().editor;
  if (!kind) return false;
  const s = doc(kind);
  // A new, untouched document has nothing to lose.
  if (s.savedJson === null && s.history.past.length === 0) return false;
  return isDirty(s);
}

function open(kind: EditorKind, saved: boolean): void {
  openedSaved = saved;
  app().set({ editor: kind });
}

function loadRobot(r: RobotSpec, saved: boolean): void {
  useRobotEditor.getState().load(r, saved);
  useRobotEditor.setState({ selection: [], serverIssues: [], mode: "design", tool: saved ? "select" : "bone", jointPicker: null });
}

function loadCourse(c: CourseSpec, saved: boolean): void {
  useCourseEditor.getState().load(withMovers(c), saved);
  // The scale reference starts as Race's robot.
  const silhouetteId = useSelections.getState().race.robotId ?? "";
  useCourseEditor.setState({ selection: [], moverSelection: [], serverIssues: [], silhouetteId, previewing: false });
}

// ---------------------------------------------------------------- opening

/** Edit a saved robot. Resolves true when the editor is open. */
export async function editRobot(id: string): Promise<boolean> {
  try {
    loadRobot(await backendOrThrow().getRobot(id), true);
    open("robot", true);
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
}

/** Start a blank robot (saved on the first Save). */
export function newBlankRobot(): void {
  loadRobot(emptyRobot(newRobotId(), "Untitled robot"), false);
  open("robot", false);
}

/** Add a starter robot that is not in the library, then edit it. */
export async function addStarterRobot(robot: RobotSpec): Promise<boolean> {
  try {
    const saved = await backendOrThrow().putRobot(robot);
    await app().refreshLibrary();
    notifyRobotsChanged();
    app().toast(`Added “${saved.name}” to the library.`, "ok");
  } catch (e) {
    reportError(e);
    return false;
  }
  if (!(await editRobot(robot.id))) return false;
  openedSaved = false; // new to the library: picked in the tab on the way out
  return true;
}

/**
 * Edit a robot that is not in the library (e.g. the body a brain was trained
 * on) as a new, unsaved copy, so saving it never overwrites a library robot.
 */
export function editRobotCopy(robot: RobotSpec, name: string): void {
  const copy = clone(robot);
  copy.id = newRobotId();
  copy.name = name;
  loadRobot(copy, false);
  useRobotEditor.setState({ tool: "select" });
  open("robot", false);
}

/** Edit a saved course. Resolves true when the editor is open. */
export async function editCourse(id: string): Promise<boolean> {
  try {
    loadCourse(await backendOrThrow().getCourse(id), true);
    open("course", true);
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
}

/** Start a blank course. */
export function newBlankCourse(): void {
  loadCourse(emptyCourse(newCourseId(), "Untitled course"), false);
  open("course", false);
}

/** Add a starter course that is not in the library, then edit it. */
export async function addStarterCourse(course: CourseSpec): Promise<boolean> {
  try {
    const saved = await backendOrThrow().putCourse(course);
    await app().refreshLibrary();
    app().toast(`Added “${saved.name}” to the library.`, "ok");
  } catch (e) {
    reportError(e);
    return false;
  }
  if (!(await editCourse(course.id))) return false;
  openedSaved = false;
  return true;
}

// ---------------------------------------------------------------- leaving

export type LeaveAnswer = "save" | "discard" | "stay";

interface LeaveAsk {
  /** The question on screen: the document's name, or null when none is asked. */
  asking: { kind: EditorKind; name: string } | null;
  answer: ((a: LeaveAnswer) => void) | null;
}

/** The "unsaved changes" question (rendered by components/LeaveDialog.tsx). */
export const useLeaveAsk = create<LeaveAsk>()(() => ({ asking: null, answer: null }));

function ask(kind: EditorKind, name: string): Promise<LeaveAnswer> {
  return new Promise((resolve) => {
    useLeaveAsk.setState({
      asking: { kind, name },
      answer: (a) => {
        useLeaveAsk.setState({ asking: null, answer: null });
        resolve(a);
      },
    });
  });
}

/** Answer the open question (the dialog's buttons, Escape = stay). */
export function answerLeave(a: LeaveAnswer): void {
  useLeaveAsk.getState().answer?.(a);
}

/** Save the open editor's document. */
export function saveEditor(): Promise<boolean> {
  return app().editor === "course" ? saveCourse() : saveRobot();
}

/**
 * Settle unsaved changes before something replaces the document: nothing to
 * do, or ask (save, discard, stay). Resolves true when it is fine to go on.
 */
export async function settleChanges(): Promise<boolean> {
  const kind = app().editor;
  if (!kind || !editorHasChanges()) return true;
  const answer = await ask(kind, doc(kind).history.present.name || "Untitled");
  if (answer === "stay") return false;
  if (answer === "save") return saveEditor();
  return true;
}

/**
 * Back to the tab the editor was opened from, asking first about unsaved
 * changes. A robot or course new to the library becomes that tab's choice.
 * Resolves true when the editor closed.
 */
export async function leaveEditor(): Promise<boolean> {
  const kind = app().editor;
  if (!kind) return true;
  if (!(await settleChanges())) return false;
  closeEditor(kind);
  return true;
}

function closeEditor(kind: EditorKind): void {
  const id = doc(kind).history.present.id;
  const saved = kind === "robot" ? app().robots.some((r) => r.id === id) : app().courses.some((c) => c.id === id);
  if (saved && !openedSaved) {
    if (kind === "course") setRaceCourse(id);
    else if (app().workspace === "train") setTrainRobot(id);
    else setRaceRobot(id);
  }
  app().set({ editor: null });
}

// ---------------------------------------------------------------- the editor's menu

/** Duplicate the saved robot or course (after settling unsaved changes) and edit the copy. */
export async function duplicateInEditor(): Promise<boolean> {
  const kind = app().editor;
  if (!kind) return false;
  const id = doc(kind).history.present.id;
  if (!(await settleChanges())) return false;
  const copy = kind === "robot" ? await duplicateRobot(id) : await duplicateCourse(id);
  if (!copy) return false;
  const ok = kind === "robot" ? await editRobot(copy) : await editCourse(copy);
  if (ok) openedSaved = false;
  return ok;
}

/** Delete the robot or course being edited (asks first) and go back to the tab. */
export async function deleteInEditor(): Promise<boolean> {
  const kind = app().editor;
  if (!kind) return false;
  const d = doc(kind).history.present;
  const inLibrary = kind === "robot" ? app().robots.some((r) => r.id === d.id) : app().courses.some((c) => c.id === d.id);
  if (inLibrary) {
    const gone = kind === "robot" ? await deleteRobot(d.id, d.name) : await deleteCourse(d.id, d.name);
    if (!gone) return false;
  } else if (!window.confirm(`Discard the new ${kind} “${d.name || "Untitled"}”? It was never saved.`)) {
    return false;
  }
  app().set({ editor: null });
  return true;
}
