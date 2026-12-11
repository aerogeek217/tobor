// Race tab state: the chosen brain's detail, watching an attempt or picking a
// course, the random-terrain settings, its own arena, and the "Try them all"
// results. The robot, brain and course themselves are Race's selections
// (state/selections.ts).
import { create } from "zustand";
import type { EpisodeResult, RunDetail, RunSummary } from "../../api/types";
import { useApp, ws } from "../../state/appStore";
import { createArena, randomSeed, type CourseChoice } from "../train/arenaStore";
import { ReplayClient } from "../train/replay";
import { trainStore, useTrain } from "../train/trainStore";
import { defaultBrain, sessionsFor } from "../train/robotStatus";
import { RANDOM_TERRAIN, resolveCourseId, useSelections } from "../../state/selections";

export interface BatchRow {
  courseId: string;
  name: string;
  result: EpisodeResult | null;
  error: string | null;
}

export interface RunTabState {
  /** The detail of the brain Race shows (robot snapshot, saved generations, evaluations). */
  detail: RunDetail | null;
  loading: boolean;
  error: string | null;
  batch: { running: boolean; rows: BatchRow[]; generation: number | null; sessionId: string | null } | null;
  /** Watching an attempt (Go) rather than picking a course from the tiles. */
  watching: boolean;
  /** Random terrain: how hard, and which piece. */
  random: { difficulty: number; seed: number };
  set(p: Partial<RunTabState>): void;
}

export const useRunTab = create<RunTabState>()((set) => ({
  detail: null,
  loading: false,
  error: null,
  batch: null,
  watching: false,
  random: { difficulty: 0.3, seed: randomSeed() },
  set: (p) => set(p),
}));

/**
 * The brain Race shows for its robot: the chosen one (when it is this
 * robot's), else its default brain, else its newest (an earlier body's).
 */
export function chosenSession(robotId: string, sessionId: string | null, runs: RunSummary[]): RunSummary | null {
  const chosen = sessionId ? runs.find((r) => r.id === sessionId && r.robot_id === robotId && !r.search) : undefined;
  return chosen ?? defaultBrain(robotId, runs) ?? sessionsFor(robotId, runs)[0] ?? null;
}

/** The detail with its summary replaced by the live one from the sessions list. */
function liveDetail(): RunDetail | null {
  const d = useRunTab.getState().detail;
  if (!d) return null;
  const live = trainStore.getState().runs.find((r) => r.id === d.summary.id);
  if (!live) return d;
  const checkpoints = live.last_checkpoint !== null && !d.checkpoints.includes(live.last_checkpoint) ? [...d.checkpoints, live.last_checkpoint] : d.checkpoints;
  return { ...d, summary: live, checkpoints };
}

/** Race's course as the arena takes it. */
export function raceCourseChoice(): CourseChoice {
  const id = resolveCourseId(useSelections.getState().race.courseId, useApp.getState().courses);
  if (id === RANDOM_TERRAIN) return { kind: "generated", ...useRunTab.getState().random };
  return { kind: "library", id };
}

/** The Race tab's arena: independent of Train's (own store, clock and request ids). */
export const runArena = createArena({
  getRun: liveDetail,
  useRunMeta: () => {
    const id = useRunTab((s) => s.detail?.summary.id ?? null);
    const status = useTrain((s) => s.runs.find((r) => r.id === id)?.status ?? null);
    const generation = useTrain((s) => s.runs.find((r) => r.id === id)?.generation ?? null);
    const lastCheckpoint = useTrain((s) => s.runs.find((r) => r.id === id)?.last_checkpoint ?? null);
    const learner = useRunTab((s) => s.detail?.summary.learner ?? null);
    return { status, generation, lastCheckpoint, learner };
  },
  idBase: 1_000_000_000,
});

let loadSeq = 0;
/** Load the detail of the session to show (robot snapshot, checkpoints, config) and show its newest brain. */
export async function loadSession(session: RunSummary | null): Promise<void> {
  const seq = ++loadSeq;
  const s = useRunTab.getState();
  if (!session) {
    s.set({ detail: null, loading: false, error: null });
    return;
  }
  if (s.detail?.summary.id === session.id) return;
  const backend = useApp.getState().backend;
  if (!backend || backend.kind !== "server") return;
  s.set({ loading: true, error: null, batch: null });
  try {
    const detail = await backend.getRun(session.id);
    if (seq !== loadSeq) return;
    useRunTab.getState().set({ detail, loading: false });
    // Watching: the attempt plays again with this brain.
    if (useRunTab.getState().watching) runArena.resetArenaForRun(liveDetail()!, raceCourseChoice());
  } catch (e) {
    if (seq !== loadSeq) return;
    useRunTab.getState().set({ loading: false, error: (e as Error).message });
  }
}

/** Go: play the chosen brain on Race's course. */
export function go(): void {
  useRunTab.getState().set({ watching: true });
  const d = liveDetail();
  if (d) runArena.resetArenaForRun(d, raceCourseChoice());
}

/** Back from the attempt to the course tiles. */
export function backToCourses(): void {
  runArena.replayClient().cancel();
  useRunTab.getState().set({ watching: false });
}

/** Change the random terrain (difficulty or piece); replays at once while watching it. */
export function setRandom(p: Partial<RunTabState["random"]>, debounced = false): void {
  const random = { ...useRunTab.getState().random, ...p };
  useRunTab.getState().set({ random });
  if (useRunTab.getState().watching && runArena.useArena.getState().course?.kind === "generated") {
    runArena.updateArena({ course: { kind: "generated", ...random } }, debounced);
  }
}

// ---------------------------------------------------------------- try every saved course

let batchClient: ReplayClient | null = null;
function client(): ReplayClient {
  if (!batchClient) {
    batchClient = new ReplayClient(ws, undefined, { idBase: 1_500_000_000 });
    setInterval(() => batchClient?.poll(), 2000);
  }
  return batchClient;
}

/**
 * Run the current brain on every saved course, one after another, filling the
 * results table as answers come in. Cancelled by starting again or changing
 * robot/brain.
 */
export async function tryEverySavedCourse(): Promise<void> {
  const d = liveDetail();
  if (!d) return;
  const courses = useApp.getState().courses;
  // One brain for the whole table: the newest saved generation when the batch
  // starts (a session still training would otherwise move on between rows).
  const generation = d.summary.last_checkpoint;
  const sessionId = d.summary.id;
  const rows: BatchRow[] = courses.map((c) => ({ courseId: c.id, name: c.name, result: null, error: null }));
  const token = {};
  current = token;
  useRunTab.getState().set({ batch: { running: true, rows, generation, sessionId } });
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
    const b = useRunTab.getState().batch;
    if (!b) return;
    const next = b.rows.slice();
    next[i] = { ...next[i], ...res };
    useRunTab.getState().set({ batch: { ...b, rows: next } });
  }
  const b = useRunTab.getState().batch;
  if (b && current === token) useRunTab.getState().set({ batch: { ...b, running: false } });
}
let current: object | null = null;

export function cancelBatch(): void {
  current = null;
  useRunTab.getState().set({ batch: null });
}
