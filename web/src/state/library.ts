// Library actions that tie the backend, the app store and the two editors:
// save, duplicate, rename, delete. Opening and leaving an editor is in editor.ts.
import type { CourseSpec } from "../api/types";
import { BackendError } from "../api/backend";
import { useApp } from "./appStore";
import { ask } from "./ask";
import { deleteQuestion, whatItHas } from "../workspaces/train/oneBrain";
import { useRobotEditor } from "./robotStore";
import { useCourseEditor } from "./courseStore";
import { isDirty, type DocSlice } from "./docStore";
import { clone, newCourseId, newRobotId } from "../model/robot";
import { withMovers } from "../model/movers";

const app = () => useApp.getState();

/** Called after a robot is saved or deleted (training status depends on the robot's body). */
export const robotsChanged = new Set<() => void>();
export const notifyRobotsChanged = () => robotsChanged.forEach((fn) => fn());

/**
 * What the library needs to know of training: whether a robot has a brain or
 * a body search, and how to stop them. Set by the training sync
 * (workspaces/train/sync.ts) when the app starts; without it a robot has neither.
 */
export interface TrainingLink {
  of(robotId: string): { brain: boolean; search: boolean };
  /** Stop the robot's brain or search if it trains, and wait: null when nothing trains any more, else the error. */
  stop(robotId: string): Promise<string | null>;
  /** Fetch the brains and searches again. */
  refresh(): Promise<void>;
}

let link: TrainingLink | null = null;
export function setTrainingLink(l: TrainingLink | null): void {
  link = l;
}
export function trainingLink(): TrainingLink | null {
  return link;
}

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

/**
 * Save the robot in the editor. "conflict": the server refused a change to
 * the body of a robot that has a brain or a body search (nothing is said; the
 * caller asks what to do). With `reset` that brain and that search are
 * deleted first.
 */
export async function putRobotInEditor(opts?: { reset?: boolean }): Promise<"ok" | "conflict" | "failed"> {
  const doc = useRobotEditor.getState().history.present;
  try {
    const saved = await backendOrThrow().putRobot(doc, opts);
    useRobotEditor.getState().markSaved(doc);
    useRobotEditor.setState({ serverIssues: [] });
    app().toast(`Saved “${saved.name}”.`, "ok");
    await app().refreshLibrary();
    notifyRobotsChanged();
    return "ok";
  } catch (e) {
    if (e instanceof BackendError && e.status === 409 && !opts?.reset) return "conflict";
    if (e instanceof BackendError && e.issues.length) {
      useRobotEditor.setState({ serverIssues: e.issues });
      app().toast(`Not saved: ${e.issues.length} problem${e.issues.length > 1 ? "s" : ""} to fix (see Issues).`, "error");
    } else reportError(e);
    return "failed";
  }
}

/** Save the robot in the editor as it is (see editor.ts for a changed body of a robot with a brain). */
export async function saveRobot(opts?: { reset?: boolean }): Promise<boolean> {
  const r = await putRobotInEditor(opts);
  if (r === "conflict") reportError(new Error("Not saved: this robot has a brain or a body search made for its body as it was."));
  return r === "ok";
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

/**
 * Delete a robot from the library after asking (its brain and its body search
 * go with it, stopped first if they train); resolves true when it was deleted.
 */
export async function deleteRobot(id: string, name: string): Promise<boolean> {
  const t = link?.of(id) ?? { brain: false, search: false };
  if ((await ask(deleteQuestion(name, whatItHas(t.brain, t.search)))) !== "delete") return false;
  try {
    const stopped = link ? await link.stop(id) : null;
    if (stopped) throw new Error(stopped);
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
  if ((await ask(deleteQuestion(name, null))) !== "delete") return false;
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

