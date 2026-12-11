// What each tab has chosen. Train has its own robot (and brain); Race has its
// own robot, brain and course. Picking in one tab never changes the other.
// Both are remembered across reloads (localStorage) and fall back to a
// sensible library item when a remembered one no longer exists.
import { create } from "zustand";
import type { CourseSpec, RobotSpec } from "../api/types";

/** Race's course: a saved course id, or generated terrain. */
export const RANDOM_TERRAIN = "random";

export interface TrainPick {
  robotId: string | null;
  /** The brain chosen by hand (null: the robot's default brain). */
  brainId: string | null;
}

export interface RacePick {
  robotId: string | null;
  brainId: string | null;
  /** A saved course id, RANDOM_TERRAIN, or null (the default course). */
  courseId: string | null;
}

export interface Selections {
  train: TrainPick;
  race: RacePick;
}

export const SELECTIONS_KEY = "tobor.selections";

const EMPTY: Selections = {
  train: { robotId: null, brainId: null },
  race: { robotId: null, brainId: null, courseId: null },
};

function storage(): Storage | null {
  try {
    return (globalThis as { localStorage?: Storage }).localStorage ?? null;
  } catch {
    return null;
  }
}

const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);

/** Read the remembered choices (anything unreadable counts as nothing chosen). */
export function readSelections(): Selections {
  try {
    const raw = storage()?.getItem(SELECTIONS_KEY);
    if (!raw) return structuredClone(EMPTY);
    const v = JSON.parse(raw) as { train?: Partial<TrainPick>; race?: Partial<RacePick> };
    return {
      train: { robotId: str(v.train?.robotId), brainId: str(v.train?.brainId) },
      race: { robotId: str(v.race?.robotId), brainId: str(v.race?.brainId), courseId: str(v.race?.courseId) },
    };
  } catch {
    return structuredClone(EMPTY);
  }
}

function write(s: Selections): void {
  try {
    storage()?.setItem(SELECTIONS_KEY, JSON.stringify({ train: s.train, race: s.race }));
  } catch {
    /* private mode: remembered for this visit only */
  }
}

interface SelectionsState extends Selections {
  setTrain(p: Partial<TrainPick>): void;
  setRace(p: Partial<RacePick>): void;
}

export const useSelections = create<SelectionsState>()((set, get) => ({
  ...readSelections(),
  setTrain(p) {
    set({ train: { ...get().train, ...p } });
    write(get());
  },
  setRace(p) {
    set({ race: { ...get().race, ...p } });
    write(get());
  },
}));

/** Re-read the remembered choices (on start, and in tests). */
export function loadSelections(): void {
  useSelections.setState(readSelections());
}

// ---------------------------------------------------------------- choosing

/** Train: a robot (its brain goes back to the robot's default). */
export function setTrainRobot(id: string | null): void {
  const s = useSelections.getState();
  if (s.train.robotId === id) return;
  s.setTrain({ robotId: id, brainId: null });
}
export function setTrainBrain(id: string | null): void {
  useSelections.getState().setTrain({ brainId: id });
}
/** Race: a robot (its brain goes back to the robot's default). */
export function setRaceRobot(id: string | null): void {
  const s = useSelections.getState();
  if (s.race.robotId === id) return;
  s.setRace({ robotId: id, brainId: null });
}
export function setRaceBrain(id: string | null): void {
  useSelections.getState().setRace({ brainId: id });
}
export function setRaceCourse(id: string | null): void {
  useSelections.getState().setRace({ courseId: id });
}

// ---------------------------------------------------------------- fallbacks

/** The robot a tab starts with when it has none: Rover, else the first. */
export function defaultRobotId(robots: readonly RobotSpec[]): string | null {
  return (robots.find((r) => r.id === "rover") ?? robots[0])?.id ?? null;
}

/** The course Race starts with when it has none: Rolling hills, else the first, else random terrain. */
export function defaultCourseId(courses: readonly CourseSpec[]): string {
  return (courses.find((c) => c.id === "rolling-hills") ?? courses[0])?.id ?? RANDOM_TERRAIN;
}

/** A remembered robot id when it is still in the library, else the default. */
export function resolveRobotId(id: string | null, robots: readonly RobotSpec[]): string | null {
  return id && robots.some((r) => r.id === id) ? id : defaultRobotId(robots);
}

/** A remembered course id when it is still in the library (or random terrain), else the default. */
export function resolveCourseId(id: string | null, courses: readonly CourseSpec[]): string {
  if (id === RANDOM_TERRAIN) return id;
  return id && courses.some((c) => c.id === id) ? id : defaultCourseId(courses);
}

/**
 * The choices with every deleted robot or course replaced by its fallback.
 * A brain chosen for a robot that was replaced goes back to the default.
 * Returns the same object when nothing changed.
 */
export function reconcileSelections(s: Selections, robots: readonly RobotSpec[], courses: readonly CourseSpec[]): Selections {
  const trainRobot = resolveRobotId(s.train.robotId, robots);
  const raceRobot = resolveRobotId(s.race.robotId, robots);
  const raceCourse = resolveCourseId(s.race.courseId, courses);
  if (trainRobot === s.train.robotId && raceRobot === s.race.robotId && raceCourse === s.race.courseId) return s;
  return {
    train: { robotId: trainRobot, brainId: trainRobot === s.train.robotId ? s.train.brainId : null },
    race: { robotId: raceRobot, brainId: raceRobot === s.race.robotId ? s.race.brainId : null, courseId: raceCourse },
  };
}

/** Apply reconcileSelections to the store (after the library loads or changes). */
export function reconcileWithLibrary(robots: readonly RobotSpec[], courses: readonly CourseSpec[]): void {
  const s = useSelections.getState();
  const next = reconcileSelections({ train: s.train, race: s.race }, robots, courses);
  if (next.train === s.train && next.race === s.race) return;
  useSelections.setState({ train: next.train, race: next.race });
  write(useSelections.getState());
}
