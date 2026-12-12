// The course the arena shows, and "Try them all". The chosen course is one of
// the screen's choices (state/selections.ts); this turns it into what the
// arena plays (a saved course, or random terrain at a difficulty), keeps the
// arena on it, and runs the brain on screen on every saved course.
import { create } from "zustand";
import type { CourseSpec, EpisodeResult, RunDetail } from "../../api/types";
import { useApp, ws } from "../../state/appStore";
import { RANDOM_TERRAIN, resolveCourseId, setCourse, useSelections } from "../../state/selections";
import { randomSeed, trainArena, type CourseChoice } from "./arenaStore";
import { practiceIds } from "./configForm";
import { ReplayClient } from "./replay";
import { trainStore, useTrain } from "./trainStore";
import { generationOnScreen, type Batch, type BatchRow } from "./tiles";

// ---------------------------------------------------------------- random terrain

export interface RandomTerrain {
  difficulty: number;
  seed: number;
}

export const useRandomTerrain = create<RandomTerrain>()(() => ({ difficulty: 0.3, seed: randomSeed() }));

/** Random terrain starts at the brain's practice difficulty, or 0.3 when it practises on no generated terrain. */
export function startingDifficulty(run: Pick<RunDetail, "config" | "summary"> | null): number {
  if (!run || run.config.courses_per_gen <= 0) return 0.3;
  return Math.round(run.summary.difficulty * 100) / 100;
}

// ---------------------------------------------------------------- the chosen course

/** The saved course id (or RANDOM_TERRAIN) the arena shows for `run`. */
export function shownCourseId(courseId: string | null, courses: readonly CourseSpec[], run: Pick<RunDetail, "config"> | null): string {
  return resolveCourseId(courseId, courses, run ? practiceIds(run.config, courses as CourseSpec[]) : []);
}

/** The same, as a hook for the pickers. */
export function useShownCourseId(): string {
  const courseId = useSelections((s) => s.courseId);
  const courses = useApp((s) => s.courses);
  const run = useTrain((s) => s.run?.detail ?? null);
  return shownCourseId(courseId, courses, run);
}

/** What the arena plays for `run`. */
export function courseChoiceFor(run: RunDetail | null): CourseChoice {
  const id = shownCourseId(useSelections.getState().courseId, useApp.getState().courses, run);
  if (id === RANDOM_TERRAIN) return { kind: "generated", ...useRandomTerrain.getState() };
  return { kind: "library", id };
}

const sameChoice = (a: CourseChoice | null, b: CourseChoice): boolean =>
  !!a && (a.kind === "library" && b.kind === "library" ? a.id === b.id : a.kind === "generated" && b.kind === "generated" && a.difficulty === b.difficulty && a.seed === b.seed);

/** Put the arena on the chosen course (at once, unless it is already there). */
export function applyCourse(debounced = false): void {
  const run = trainStore.getState().run?.detail ?? null;
  if (!run) return;
  const choice = courseChoiceFor(run);
  if (sameChoice(trainArena.useArena.getState().course, choice)) return;
  trainArena.updateArena({ course: choice }, debounced);
}

/** Pick a course (a saved course id, or RANDOM_TERRAIN): the arena plays it at once. */
export function chooseCourse(id: string): void {
  // Picking random terrain starts it at the brain's practice difficulty as it is now.
  if (id === RANDOM_TERRAIN && useSelections.getState().courseId !== RANDOM_TERRAIN) {
    useRandomTerrain.setState({ difficulty: startingDifficulty(trainStore.getState().run?.detail ?? null) });
  }
  setCourse(id);
  applyCourse();
}

/** Change the random terrain (difficulty or piece); the arena follows while it shows random terrain. */
export function setRandom(p: Partial<RandomTerrain>, debounced = false): void {
  useRandomTerrain.setState(p);
  applyCourse(debounced);
}

/** A brain was opened: random terrain starts at its difficulty, and the arena shows its newest brain on the chosen course. */
export function openRunInArena(run: RunDetail): void {
  useRandomTerrain.setState({ difficulty: startingDifficulty(run) });
  trainArena.resetArenaForRun(run, courseChoiceFor(run));
}

/** The saved courses of `before` that are different in `after`, or no longer there. */
export function changedCourses(before: readonly CourseSpec[], after: readonly CourseSpec[]): string[] {
  const now = new Map(after.map((c) => [c.id, c]));
  return before
    .filter((c) => {
      const n = now.get(c.id);
      return !n || (n !== c && JSON.stringify(n) !== JSON.stringify(c));
    })
    .map((c) => c.id);
}

/**
 * Saved courses were edited or deleted. Every replay on them shows the
 * course as it was: forget those, clear "Try them all" if it tried one of
 * them, and play the attempt on screen again if it is on one of them.
 */
function forgetCourses(ids: string[]): void {
  for (const id of ids) {
    trainArena.replayClient().forgetCourse(id);
    batchClient?.forgetCourse(id);
  }
  if (useTryAll.getState().batch?.rows.some((r) => ids.includes(r.courseId))) cancelBatch();
  const shown = trainArena.useArena.getState().course;
  if (shown?.kind === "library" && ids.includes(shown.id)) trainArena.requestReplay();
}

let started = false;
/** Keep the arena on the chosen course when the choice changes by other means (an editor, a deleted course), and when that course is edited. */
export function startCourseSync(): void {
  if (started) return;
  started = true;
  useSelections.subscribe((s, p) => {
    if (s.courseId !== p.courseId) applyCourse();
  });
  useApp.subscribe((s, p) => {
    if (s.courses !== p.courses) {
      const changed = changedCourses(p.courses, s.courses);
      if (changed.length) forgetCourses(changed);
      applyCourse();
    }
    // An attempt asked for before the socket was open: ask again once it is.
    if (s.wsStatus === "open" && p.wsStatus !== "open" && trainArena.useArena.getState().error && trainStore.getState().run) trainArena.requestReplay();
  });
}

// ---------------------------------------------------------------- try every saved course

export const useTryAll = create<{ batch: Batch | null }>()(() => ({ batch: null }));

let batchClient: ReplayClient | null = null;
function client(): ReplayClient {
  if (!batchClient) {
    batchClient = new ReplayClient(ws, undefined, { idBase: 1_500_000_000 });
    setInterval(() => batchClient?.poll(), 2000);
  }
  return batchClient;
}

let current: object | null = null;

/**
 * Run the brain on screen, at the generation on screen, on every saved
 * course, one after another, filling the tiles as answers come in.
 * Cancelled by starting again, clearing, or another brain.
 */
export async function tryEverySavedCourse(): Promise<void> {
  const run = trainStore.getState().run?.detail;
  if (!run) return;
  const held = trainArena.useArena.getState().generation;
  const generation = generationOnScreen(run, held);
  const sessionId = run.summary.id;
  const rows: BatchRow[] = useApp.getState().courses.map((c) => ({ courseId: c.id, name: c.name, result: null, error: null }));
  const token = {};
  current = token;
  useTryAll.setState({ batch: { running: true, rows, generation, sessionId, following: held === null } });
  const c = client();
  for (let i = 0; i < rows.length; i++) {
    if (current !== token) return;
    const res = await new Promise<{ result: EpisodeResult | null; error: string | null }>((resolve) => {
      const r = c.request({ runId: sessionId, generation, course: { type: "library", id: rows[i].courseId }, who: { type: "champion" } });
      if (r.cached) return resolve({ result: r.cached.header.robots[0]?.result ?? null, error: null });
      if (!r.sent) return resolve({ result: null, error: "Not connected to the server." });
      const off = c.onResult((x) => {
        if (x.requestId !== r.requestId) return;
        off();
        resolve(x.ok ? { result: x.replay.header.robots[0]?.result ?? null, error: null } : { result: null, error: x.error });
      });
    });
    if (current !== token) return;
    const b = useTryAll.getState().batch;
    if (!b) return;
    const next = b.rows.slice();
    next[i] = { ...next[i], ...res };
    useTryAll.setState({ batch: { ...b, rows: next } });
  }
  const b = useTryAll.getState().batch;
  if (b && current === token) useTryAll.setState({ batch: { ...b, running: false } });
}

export function cancelBatch(): void {
  current = null;
  useTryAll.setState({ batch: null });
}
