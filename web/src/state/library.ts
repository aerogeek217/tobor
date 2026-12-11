// Library actions that tie the backend, the app store and the two editors:
// save, duplicate, rename, delete. Opening and leaving an editor is in editor.ts.
import type { CourseSpec } from "../api/types";
import { BackendError } from "../api/backend";
import { useApp } from "./appStore";
import { useRobotEditor } from "./robotStore";
import { useCourseEditor } from "./courseStore";
import { isDirty, type DocSlice } from "./docStore";
import { clone, newCourseId, newRobotId } from "../model/robot";
import { withMovers } from "../model/movers";

const app = () => useApp.getState();

/** Called after a robot is saved or deleted (training status depends on the robot's body). */
export const robotsChanged = new Set<() => void>();
export const notifyRobotsChanged = () => robotsChanged.forEach((fn) => fn());

export function backendOrThrow() {
  const b = app().backend;
  if (!b) throw new BackendError("The library is still loading.");
  return b;
}

export function reportError(e: unknown) {
  app().toast(e instanceof Error ? e.message : String(e), "error");
}

function confirmDiscard(kind: "robot" | "course"): boolean {
  const s: DocSlice<unknown> = kind === "robot" ? useRobotEditor.getState() : useCourseEditor.getState();
  // A fresh, untouched document has nothing to lose.
  if (!isDirty(s) || (s.savedJson === null && s.history.past.length === 0)) return true;
  return window.confirm(`The current ${kind} has unsaved changes. Discard them?`);
}

// ---------------------------------------------------------------- robots

export async function saveRobot(): Promise<boolean> {
  const ed = useRobotEditor.getState();
  const doc = ed.history.present;
  try {
    const saved = await backendOrThrow().putRobot(doc);
    useRobotEditor.getState().markSaved(doc);
    useRobotEditor.setState({ serverIssues: [] });
    app().toast(`Saved “${saved.name}”.`, "ok");
    await app().refreshLibrary();
    notifyRobotsChanged();
    return true;
  } catch (e) {
    if (e instanceof BackendError && e.issues.length) {
      useRobotEditor.setState({ serverIssues: e.issues });
      app().toast(`Not saved: ${e.issues.length} problem${e.issues.length > 1 ? "s" : ""} to fix (see Issues).`, "error");
    } else reportError(e);
    return false;
  }
}

/** Copy a saved robot into the library as "… copy"; resolves to the copy's id (null on failure). */
export async function duplicateRobot(id: string): Promise<string | null> {
  try {
    const b = backendOrThrow();
    const r = clone(await b.getRobot(id));
    r.id = newRobotId();
    r.name = `${r.name} copy`;
    await b.putRobot(r);
    await app().refreshLibrary();
    app().toast(`Duplicated as “${r.name}”.`, "ok");
    return r.id;
  } catch (e) {
    reportError(e);
    return null;
  }
}

/** Delete a robot from the library after asking; resolves true when it was deleted. */
export async function deleteRobot(id: string, name: string): Promise<boolean> {
  if (!window.confirm(`Delete robot “${name}” from the library? This cannot be undone.`)) return false;
  try {
    await backendOrThrow().deleteRobot(id);
    const ed = useRobotEditor.getState();
    if (ed.history.present.id === id) useRobotEditor.setState({ savedJson: null });
    await app().refreshLibrary();
    notifyRobotsChanged();
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
}

// ---------------------------------------------------------------- courses

/** Replace the editor content with an unsaved course (e.g. a generated one). */
export function loadUnsavedCourse(c: CourseSpec): boolean {
  if (!confirmDiscard("course")) return false;
  useCourseEditor.getState().load(withMovers(c), false);
  useCourseEditor.setState({ selection: [], moverSelection: [], serverIssues: [] });
  return true;
}

export async function saveCourse(): Promise<boolean> {
  const doc = useCourseEditor.getState().history.present;
  try {
    const saved = await backendOrThrow().putCourse(doc);
    useCourseEditor.getState().markSaved(doc);
    useCourseEditor.setState({ serverIssues: [] });
    app().toast(`Saved “${saved.name}”.`, "ok");
    await app().refreshLibrary();
    notifyRobotsChanged();
    return true;
  } catch (e) {
    if (e instanceof BackendError && e.issues.length) {
      useCourseEditor.setState({ serverIssues: e.issues });
      app().toast(`Not saved: ${e.issues.map((i) => i.message).join(" ")}`, "error");
    } else reportError(e);
    return false;
  }
}

/** Copy a saved course into the library as "… copy"; resolves to the copy's id (null on failure). */
export async function duplicateCourse(id: string): Promise<string | null> {
  try {
    const b = backendOrThrow();
    const c = clone(await b.getCourse(id));
    c.id = newCourseId();
    c.name = `${c.name} copy`;
    await b.putCourse(c);
    await app().refreshLibrary();
    app().toast(`Duplicated as “${c.name}”.`, "ok");
    return c.id;
  } catch (e) {
    reportError(e);
    return null;
  }
}

/** Delete a course from the library after asking; resolves true when it was deleted. */
export async function deleteCourse(id: string, name: string): Promise<boolean> {
  if (!window.confirm(`Delete course “${name}” from the library? This cannot be undone.`)) return false;
  try {
    await backendOrThrow().deleteCourse(id);
    const ed = useCourseEditor.getState();
    if (ed.history.present.id === id) useCourseEditor.setState({ savedJson: null });
    await app().refreshLibrary();
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
}

