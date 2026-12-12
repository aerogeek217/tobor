// The screen's one set of choices: a robot, which side of it is shown (its
// brain or its body search, remembered per robot), and the course the arena
// shows. The course stays when the robot changes. Remembered across reloads
// (localStorage); a remembered robot or course that no longer exists falls
// back to a sensible one. A robot has at most one brain and one body search,
// so there is no brain to choose: it is the robot's.
import { create } from "zustand";
import type { CourseSpec, RobotSpec } from "../api/types";

/** The course choice for generated terrain instead of a saved course. */
export const RANDOM_TERRAIN = "random";

/** What the screen shows of a robot: its brain, or its body search. */
export type Side = "brain" | "search";

export interface Selections {
  robotId: string | null;
  /** The side last shown, by robot id (missing: see `shownSide`). */
  sides: Record<string, Side>;
  /** A saved course id, RANDOM_TERRAIN, or null (the brain's default course). */
  courseId: string | null;
}

export const SELECTIONS_KEY = "tobor.selections";

const empty = (): Selections => ({ robotId: null, sides: {}, courseId: null });

function storage(): Storage | null {
  try {
    return (globalThis as { localStorage?: Storage }).localStorage ?? null;
  } catch {
    return null;
  }
}

const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);
const obj = (v: unknown): Record<string, unknown> | null => (v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null);

function sidesOf(v: unknown): Record<string, Side> {
  const o = obj(v);
  const out: Record<string, Side> = {};
  if (!o) return out;
  for (const [k, s] of Object.entries(o)) if (s === "brain" || s === "search") out[k] = s;
  return out;
}

/**
 * The choices in a stored value. Older shapes carry over: a chosen brain
 * (`brainId`) is dropped, since a robot's brain is its one brain; the shape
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
    if (train || race) return { robotId: str(train?.robotId), sides: {}, courseId: str(race?.courseId) };
    return { robotId: str(v.robotId), sides: sidesOf(v.sides), courseId: str(v.courseId) };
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
    storage()?.setItem(SELECTIONS_KEY, JSON.stringify({ robotId: s.robotId, sides: s.sides, courseId: s.courseId }));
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
  return { robotId: s.robotId, sides: s.sides, courseId: s.courseId };
}

// ---------------------------------------------------------------- choosing

/** A robot; the course stays, and each robot keeps the side it was last shown on. */
export function setRobot(id: string | null): void {
  const s = useSelections.getState();
  if (s.robotId === id) return;
  s.setPick({ robotId: id });
}
/** Show a robot's brain or its body search (remembered for that robot). */
export function setSide(robotId: string, side: Side): void {
  const s = useSelections.getState();
  if (s.sides[robotId] === side) return;
  s.setPick({ sides: { ...s.sides, [robotId]: side } });
}
export function setCourse(id: string | null): void {
  useSelections.getState().setPick({ courseId: id });
}

/**
 * The side shown for a robot: its brain when it has no body search; else the
 * side remembered for it; else the search when it has no brain yet, and the
 * brain otherwise.
 */
export function shownSide(remembered: Side | undefined, hasBrain: boolean, hasSearch: boolean): Side {
  if (!hasSearch) return "brain";
  return remembered ?? (hasBrain ? "brain" : "search");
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
 * course forgotten (the default applies); the sides of deleted robots are
 * forgotten too. Returns the same object when nothing changed.
 */
export function reconcileSelections(s: Selections, robots: readonly RobotSpec[], courses: readonly CourseSpec[]): Selections {
  const robotId = resolveRobotId(s.robotId, robots);
  const courseGone = s.courseId !== null && s.courseId !== RANDOM_TERRAIN && !courses.some((c) => c.id === s.courseId);
  const goneSides = Object.keys(s.sides).filter((id) => !robots.some((r) => r.id === id));
  if (robotId === s.robotId && !courseGone && goneSides.length === 0) return s;
  const sides = { ...s.sides };
  for (const id of goneSides) delete sides[id];
  return { robotId, sides, courseId: courseGone ? null : s.courseId };
}

/** Apply reconcileSelections to the store (after the library loads or changes). */
export function reconcileWithLibrary(robots: readonly RobotSpec[], courses: readonly CourseSpec[]): void {
  const s = currentSelections();
  const next = reconcileSelections(s, robots, courses);
  if (next === s) return;
  useSelections.getState().setPick(next);
}
