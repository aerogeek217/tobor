// The screen's one set of choices: a robot and the course the arena shows.
// The course stays when the robot changes. Remembered across reloads
// (localStorage); a remembered robot or course that no longer exists falls
// back to a sensible one. A robot has one training (its brain, and its body
// search when it has one, built on that brain), so there is nothing else to
// choose: it is the robot's.
import { create } from "zustand";
import type { CourseSpec, RobotSpec } from "../api/types";

/** The course choice for generated terrain instead of a saved course. */
export const RANDOM_TERRAIN = "random";

export interface Selections {
  robotId: string | null;
  /** A saved course id, RANDOM_TERRAIN, or null (the brain's default course). */
  courseId: string | null;
}

export const SELECTIONS_KEY = "tobor.selections";

const empty = (): Selections => ({ robotId: null, courseId: null });

function storage(): Storage | null {
  try {
    return (globalThis as { localStorage?: Storage }).localStorage ?? null;
  } catch {
    return null;
  }
}

const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);
const obj = (v: unknown): Record<string, unknown> | null => (v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null);

/**
 * The choices in a stored value. Older shapes carry over: a chosen brain
 * (`brainId`) and the side shown of each robot (`sides`) are dropped, since a
 * robot has one training; the shape
 * with a Train tab and a Race tab (`{ train: { robotId }, race: { courseId } }`)
 * carries over as Train's robot with Race's course.
 */
export function parseSelections(raw: string | null | undefined): Selections {
  if (!raw) return empty();
  try {
    const v = obj(JSON.parse(raw));
    if (!v) return empty();
    const train = obj(v.train);
    const race = obj(v.race);
    if (train || race) return { robotId: str(train?.robotId), courseId: str(race?.courseId) };
    return { robotId: str(v.robotId), courseId: str(v.courseId) };
  } catch {
    return empty();
  }
}

/** Read the remembered choices (anything unreadable counts as nothing chosen). */
export function readSelections(): Selections {
  return parseSelections(storage()?.getItem(SELECTIONS_KEY));
}

function write(s: Selections): void {
  try {
    storage()?.setItem(SELECTIONS_KEY, JSON.stringify({ robotId: s.robotId, courseId: s.courseId }));
  } catch {
    /* private mode: remembered for this visit only */
  }
}

interface SelectionsState extends Selections {
  setPick(p: Partial<Selections>): void;
}

export const useSelections = create<SelectionsState>()((set, get) => ({
  ...readSelections(),
  setPick(p) {
    set(p);
    write(get());
  },
}));

/** Re-read the remembered choices (on start, and in tests). */
export function loadSelections(): void {
  useSelections.setState(readSelections());
}

/** The choices as a plain value. */
export function currentSelections(): Selections {
  const s = useSelections.getState();
  return { robotId: s.robotId, courseId: s.courseId };
}

// ---------------------------------------------------------------- choosing

/** A robot; the course stays. */
export function setRobot(id: string | null): void {
  const s = useSelections.getState();
  if (s.robotId === id) return;
  s.setPick({ robotId: id });
}
export function setCourse(id: string | null): void {
  useSelections.getState().setPick({ courseId: id });
}

// ---------------------------------------------------------------- fallbacks

/** The robot shown when none is chosen: Rover, else the first. */
export function defaultRobotId(robots: readonly RobotSpec[]): string | null {
  return (robots.find((r) => r.id === "rover") ?? robots[0])?.id ?? null;
}

/**
 * The course shown when none is chosen (or the chosen one is gone): the
 * brain's first practised saved course, else the first saved course, else
 * random terrain.
 */
export function defaultCourseId(courses: readonly CourseSpec[], practised: readonly string[] = []): string {
  const first = practised.find((id) => courses.some((c) => c.id === id));
  return first ?? courses[0]?.id ?? RANDOM_TERRAIN;
}

/** A remembered robot id when it is still in the library, else the default. */
export function resolveRobotId(id: string | null, robots: readonly RobotSpec[]): string | null {
  return id && robots.some((r) => r.id === id) ? id : defaultRobotId(robots);
}

/** A chosen course id when it is still in the library (or random terrain), else the default. */
export function resolveCourseId(id: string | null, courses: readonly CourseSpec[], practised: readonly string[] = []): string {
  if (id === RANDOM_TERRAIN) return id;
  return id && courses.some((c) => c.id === id) ? id : defaultCourseId(courses, practised);
}

/**
 * The choices with a deleted robot replaced by its fallback and a deleted
 * course forgotten (the default applies). Returns the same object when
 * nothing changed.
 */
export function reconcileSelections(s: Selections, robots: readonly RobotSpec[], courses: readonly CourseSpec[]): Selections {
  const robotId = resolveRobotId(s.robotId, robots);
  const courseGone = s.courseId !== null && s.courseId !== RANDOM_TERRAIN && !courses.some((c) => c.id === s.courseId);
  if (robotId === s.robotId && !courseGone) return s;
  return { robotId, courseId: courseGone ? null : s.courseId };
}

/** Apply reconcileSelections to the store (after the library loads or changes). */
export function reconcileWithLibrary(robots: readonly RobotSpec[], courses: readonly CourseSpec[]): void {
  const s = currentSelections();
  const next = reconcileSelections(s, robots, courses);
  if (next === s) return;
  useSelections.getState().setPick(next);
}
