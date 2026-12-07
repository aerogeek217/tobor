// Library actions that tie the backend, the app store and the two editors.
import type { CourseSpec, RobotSpec } from "../api/types";
import { BackendError } from "../api/backend";
import { useApp } from "./appStore";
import { useRobotEditor } from "./robotStore";
import { useCourseEditor } from "./courseStore";
import { isDirty, type DocSlice } from "./docStore";
import { clone, emptyRobot, newCourseId, newRobotId } from "../model/robot";
import { emptyCourse } from "../model/course";
import { withMovers } from "../model/movers";

const app = () => useApp.getState();

/** Called after a robot is saved or deleted (training status depends on the robot's body). */
export const robotsChanged = new Set<() => void>();
const notifyRobotsChanged = () => robotsChanged.forEach((fn) => fn());

function backendOrThrow() {
  const b = app().backend;
  if (!b) throw new BackendError("The library is still loading.");
  return b;
}

function reportError(e: unknown) {
  app().toast(e instanceof Error ? e.message : String(e), "error");
}

function confirmDiscard(kind: "robot" | "course"): boolean {
  const s: DocSlice<unknown> = kind === "robot" ? useRobotEditor.getState() : useCourseEditor.getState();
  // A fresh, untouched document has nothing to lose.
  if (!isDirty(s) || (s.savedJson === null && s.history.past.length === 0)) return true;
  return window.confirm(`The current ${kind} has unsaved changes. Discard them?`);
}

// ---------------------------------------------------------------- robots

export function newRobot() {
  if (!confirmDiscard("robot")) return;
  useRobotEditor.getState().load(emptyRobot(newRobotId(), "Untitled robot"), false);
  useRobotEditor.setState({ selection: [], serverIssues: [], tool: "bone", mode: "design" });
  app().setWorkspace("build");
}

/** Add a starter robot that is not in the library, and make it the current robot. */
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
  return openRobot(robot.id);
}

/**
 * Open a robot that is not in the library (e.g. a training run's snapshot) as
 * a new, unsaved copy, so saving it never overwrites the library robot.
 */
export function openRobotCopy(robot: RobotSpec, name: string): boolean {
  if (!confirmDiscard("robot")) return false;
  const copy = clone(robot);
  copy.id = newRobotId();
  copy.name = name;
  useRobotEditor.getState().load(copy, false);
  useRobotEditor.setState({ selection: [], serverIssues: [], mode: "design" });
  app().setWorkspace("build");
  return true;
}

/** Train and Run show the current robot and course; opening one there stays put. */
const staysPut = () => app().workspace === "train" || app().workspace === "run";

/**
 * Make a library robot the current robot (the one every tab shows). From
 * Robots or Courses this also opens the Robots tab; from Train or Run it
 * stays there. Asks before discarding unsaved edits. Resolves true when the
 * robot is now current.
 */
export async function openRobot(id: string, opts: { stay?: boolean } = {}): Promise<boolean> {
  const stay = opts.stay ?? staysPut();
  const ed = useRobotEditor.getState();
  if (ed.history.present.id !== id && !confirmDiscard("robot")) return false;
  try {
    if (ed.history.present.id !== id) {
      const r = await backendOrThrow().getRobot(id);
      useRobotEditor.getState().load(r, true);
      useRobotEditor.setState({ selection: [], serverIssues: [], mode: "design" });
    }
    if (!stay) app().setWorkspace("build");
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
}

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

export async function duplicateRobot(id: string) {
  try {
    const b = backendOrThrow();
    const r = clone(await b.getRobot(id));
    r.id = newRobotId();
    r.name = `${r.name} copy`;
    await b.putRobot(r);
    await app().refreshLibrary();
    app().toast(`Duplicated as “${r.name}”.`, "ok");
  } catch (e) {
    reportError(e);
  }
}

export async function renameRobot(id: string, name: string) {
  name = name.trim();
  if (!name) return;
  try {
    const b = backendOrThrow();
    const r = { ...(await b.getRobot(id)), name };
    await b.putRobot(r);
    const ed = useRobotEditor.getState();
    if (ed.history.present.id === id) {
      if (isDirty(ed)) ed.apply((d) => ({ ...d, name }));
      else ed.load(r, true);
    }
    await app().refreshLibrary();
  } catch (e) {
    reportError(e);
  }
}

export async function deleteRobot(id: string, name: string) {
  if (!window.confirm(`Delete robot “${name}” from the library? This cannot be undone.`)) return;
  try {
    await backendOrThrow().deleteRobot(id);
    const ed = useRobotEditor.getState();
    if (ed.history.present.id === id) useRobotEditor.setState({ savedJson: null });
    await app().refreshLibrary();
    notifyRobotsChanged();
  } catch (e) {
    reportError(e);
  }
}

// ---------------------------------------------------------------- courses

export function newCourse() {
  if (!confirmDiscard("course")) return;
  useCourseEditor.getState().load(emptyCourse(newCourseId(), "Untitled course"), false);
  useCourseEditor.setState({ selection: [], moverSelection: [], serverIssues: [] });
  app().setWorkspace("course");
}

/** Add a starter course that is not in the library, and make it the current course. */
export async function addStarterCourse(course: CourseSpec): Promise<boolean> {
  try {
    const saved = await backendOrThrow().putCourse(course);
    await app().refreshLibrary();
    app().toast(`Added “${saved.name}” to the library.`, "ok");
  } catch (e) {
    reportError(e);
    return false;
  }
  return openCourse(course.id);
}

/** Replace the editor content with an unsaved course (e.g. a generated one). */
export function loadUnsavedCourse(c: CourseSpec): boolean {
  if (!confirmDiscard("course")) return false;
  useCourseEditor.getState().load(withMovers(c), false);
  useCourseEditor.setState({ selection: [], moverSelection: [], serverIssues: [] });
  return true;
}

/** Make a library course the current course (see openRobot). */
export async function openCourse(id: string, opts: { stay?: boolean } = {}): Promise<boolean> {
  const stay = opts.stay ?? staysPut();
  const ed = useCourseEditor.getState();
  if (ed.history.present.id !== id && !confirmDiscard("course")) return false;
  try {
    if (ed.history.present.id !== id) {
      const c = await backendOrThrow().getCourse(id);
      useCourseEditor.getState().load(withMovers(c), true);
      useCourseEditor.setState({ selection: [], moverSelection: [], serverIssues: [] });
    }
    if (!stay) app().setWorkspace("course");
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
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

export async function duplicateCourse(id: string) {
  try {
    const b = backendOrThrow();
    const c = clone(await b.getCourse(id));
    c.id = newCourseId();
    c.name = `${c.name} copy`;
    await b.putCourse(c);
    await app().refreshLibrary();
    app().toast(`Duplicated as “${c.name}”.`, "ok");
  } catch (e) {
    reportError(e);
  }
}

export async function renameCourse(id: string, name: string) {
  name = name.trim();
  if (!name) return;
  try {
    const b = backendOrThrow();
    const c = { ...(await b.getCourse(id)), name };
    await b.putCourse(c);
    const ed = useCourseEditor.getState();
    if (ed.history.present.id === id) {
      if (isDirty(ed)) ed.apply((d) => ({ ...d, name }));
      else ed.load(c, true);
    }
    await app().refreshLibrary();
  } catch (e) {
    reportError(e);
  }
}

export async function deleteCourse(id: string, name: string) {
  if (!window.confirm(`Delete course “${name}” from the library? This cannot be undone.`)) return;
  try {
    await backendOrThrow().deleteCourse(id);
    const ed = useCourseEditor.getState();
    if (ed.history.present.id === id) useCourseEditor.setState({ savedJson: null });
    await app().refreshLibrary();
  } catch (e) {
    reportError(e);
  }
}

/** Pick the first library robot as the initial Build document, rover preferred. */
export function initialRobot(robots: RobotSpec[]): RobotSpec | undefined {
  return robots.find((r) => r.id === "rover") ?? robots[0];
}
