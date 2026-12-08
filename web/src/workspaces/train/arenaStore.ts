// Arena (replay viewer) state and controller: which course and who to show,
// which generation, "live" (always the newest brain), the playback clock, and
// the replay requests behind them.
//
// `createArena` makes an independent arena: its own store, clock, live frame
// and replay client (with its own request-id range, so two arenas on the same
// socket never take each other's replays). Train uses `trainArena`; the Run
// tab makes its own. Components get theirs from `ArenaContext`.
import { createContext, useContext } from "react";
import { create, type StoreApi, type UseBoundStore } from "zustand";
import type { CourseRef, LearnerKind, ReplayWho, RunDetail, RunStatus } from "../../api/types";
import { useApp, ws } from "../../state/appStore";
import { useCourseEditor } from "../../state/courseStore";
import { PlaybackClock, replayDuration } from "./playback";
import { ReplayClient, type Replay } from "./replay";
import { trainStore, useTrain } from "./trainStore";

export type CourseChoice =
  | { kind: "library"; id: string }
  /** Terrain generated like this session's practice (`CourseRef::RunGenerated`). */
  | { kind: "generated"; difficulty: number; seed: number }
  /** The course open in the Courses editor, sent inline (unsaved edits included). */
  | { kind: "editing" };

export interface ArenaState {
  course: CourseChoice | null;
  who: "champion" | "swarm";
  swarmCount: number;
  /** Checkpoint generation to show; null = the newest brain. */
  generation: number | null;
  /** "Live": keep showing the newest brain while the session trains. */
  follow: boolean;
  followCam: boolean;
  replay: Replay | null;
  loading: boolean;
  error: string | null;
  /** Robot element highlighted from the brain view ("joint:3", "sensor:1"). */
  highlight: string | null;
  /** Bumped when the clock is reset or seeked, so overlays refresh. */
  clockVersion: number;
  set(p: Partial<ArenaState>): void;
}

export const SWARM_COUNTS = [16, 32, 64, 128];
export const randomSeed = () => Math.floor(Math.random() * 1_000_000);

/** Minimum wall time between "live" refreshes. */
export const FOLLOW_MIN_INTERVAL_MS = 2500;
/** Seconds of a failed replay shown before "live" moves on to a newer brain. */
export const FOLLOW_FAILED_MIN_SECS = 5;

export function courseRefFor(choice: CourseChoice): CourseRef | null {
  if (choice.kind === "library") return { type: "library", id: choice.id };
  // The server generates it exactly as this session's training does.
  if (choice.kind === "generated") return { type: "run_generated", seed: choice.seed, difficulty: choice.difficulty };
  return { type: "inline", course: useCourseEditor.getState().history.present };
}

export function whoFor(a: Pick<ArenaState, "who" | "swarmCount">): ReplayWho {
  return a.who === "champion" ? { type: "champion" } : { type: "swarm", count: a.swarmCount };
}

/**
 * A sensible default course: its first practised saved course (always, when it
 * has no generated terrain), else a saved course marked for practice, else any.
 */
export function defaultCourse(run: RunDetail | null): CourseChoice {
  const lib = useApp.getState().courses;
  const practice = run?.config.practice_courses ?? null;
  const practised = practice ? practice.map((id) => lib.find((c) => c.id === id)).find((c) => c !== undefined) : undefined;
  const fallback = practice && practice.length ? undefined : lib.find((c) => c.role === "train");
  const first = practised ?? fallback ?? lib[0];
  if (first) return { kind: "library", id: first.id };
  return { kind: "generated", difficulty: run?.summary.difficulty ?? 0, seed: randomSeed() };
}

export interface RunMeta {
  status: RunStatus | null;
  generation: number | null;
  /** How the session's brain learns (the words for its many-robot view depend on it). */
  learner?: LearnerKind | null;
}

export interface ArenaHandle {
  useArena: UseBoundStore<StoreApi<ArenaState>>;
  clock: PlaybackClock;
  /** The best brain's interpolated activations for the current frame (read by the brain view). */
  liveFrame: { acts: Float32Array | null; version: number };
  getRun(): RunDetail | null;
  /** React hook: live status and generation of the session this arena shows. */
  useRunMeta(): RunMeta;
  replayClient(): ReplayClient;
  requestReplay(): void;
  requestReplaySoon(ms?: number): void;
  maybeSkipFailedReplay(): void;
  onPlaybackEnd(): void;
  /**
   * The session's status or last saved brain changed: once it has stopped,
   * an arena showing the newest brain switches to the final one at once.
   */
  onRunChanged(): void;
  updateArena(p: Partial<ArenaState>, debounced?: boolean): void;
  pickGeneration(g: number | null, debounced?: boolean): void;
  seekClock(t: number): void;
  /** A brain was opened: show its newest replay on `course` (default: keep the current choice). */
  resetArenaForRun(run: RunDetail, course?: CourseChoice): void;
}

export function createArena(opts: { getRun: () => RunDetail | null; useRunMeta: () => RunMeta; idBase: number }): ArenaHandle {
  const useArena = create<ArenaState>()((set) => ({
    course: null,
    who: "champion",
    swarmCount: 32,
    generation: null,
    follow: true,
    followCam: true,
    replay: null,
    loading: false,
    error: null,
    highlight: null,
    clockVersion: 0,
    set: (p) => set(p),
  }));
  const clock = new PlaybackClock();
  // A replay plays once and rests on its last frame; looping is opt-in.
  clock.loop = false;
  const liveFrame = { acts: null as Float32Array | null, version: 0 };
  let client: ReplayClient | null = null;
  let lastFetch = 0;
  let debounce: ReturnType<typeof setTimeout> | null = null;

  const showReplay = (replay: Replay) => {
    const a = useArena.getState();
    const fresh = a.replay?.key !== replay.key || a.replay !== replay;
    const duration = replayDuration(
      replay.header.robots.map((r) => r.frames),
      replay.header.fps || 60,
    );
    if (fresh) clock.reset(duration, true);
    a.set({ replay, loading: false, error: null, clockVersion: a.clockVersion + 1 });
    lastFetch = Date.now();
  };

  const replayClient = () => {
    if (!client) {
      client = new ReplayClient(ws, undefined, { idBase: opts.idBase });
      client.onResult((r) => {
        if (r.ok) showReplay(r.replay);
        else useArena.getState().set({ loading: false, error: r.error });
      });
      setInterval(() => client?.poll(), 2000);
    }
    return client;
  };

  const requestReplay = () => {
    const run = opts.getRun();
    const a = useArena.getState();
    if (!run || !a.course) return;
    const course = courseRefFor(a.course);
    if (!course) return;
    let generation = a.generation;
    // "Newest" on a session that is not training is just its last checkpoint: cacheable.
    if (generation === null && run.summary.status === "stopped") generation = run.summary.last_checkpoint;
    if (generation === null && run.summary.status === "stopped") {
      a.set({ error: "This training session has no saved brain yet.", loading: false });
      return;
    }
    const r = replayClient().request({ runId: run.summary.id, generation, course, who: whoFor(a) });
    lastFetch = Date.now();
    if (r.cached) showReplay(r.cached);
    else a.set({ loading: r.sent, error: r.sent ? null : "Not connected to the server." });
  };

  const requestReplaySoon = (ms = 110) => {
    if (debounce) clearTimeout(debounce);
    debounce = setTimeout(() => {
      debounce = null;
      requestReplay();
    }, ms);
  };

  const seekClock = (t: number) => {
    clock.seek(t);
    const a = useArena.getState();
    a.set({ clockVersion: a.clockVersion + 1 });
  };

  // While "live": a failed replay (stalled, fell, ran out of time) is not worth
  // watching to its dull end once a newer brain exists. Successes play through.
  const maybeSkipFailedReplay = () => {
    const a = useArena.getState();
    const run = opts.getRun();
    if (!a.follow || !a.replay || !run || run.summary.status !== "running") return;
    if (a.replay.header.robots[0]?.result.reached) return;
    if (clock.t < FOLLOW_FAILED_MIN_SECS || clock.atEnd) return;
    if (run.summary.generation <= a.replay.header.generation) return;
    if (replayClient().isLoading || Date.now() - lastFetch < FOLLOW_MIN_INTERVAL_MS) return;
    requestReplay();
  };

  const onPlaybackEnd = () => {
    const a = useArena.getState();
    const run = opts.getRun();
    if (!a.follow || !run || run.summary.status !== "running") return;
    if (replayClient().isLoading) return;
    const shown = a.replay?.header.generation ?? -1;
    if (Date.now() - lastFetch < FOLLOW_MIN_INTERVAL_MS || run.summary.generation <= shown) {
      // Nothing newer yet: play this one again, or with loop off look again shortly.
      if (clock.loop) seekClock(0);
      else setTimeout(onPlaybackEnd, 1000);
      return;
    }
    requestReplay();
  };

  // Training stopped while "live": show the final brain now, without waiting
  // for the replay on screen to play out (onPlaybackEnd only acts while
  // training runs, so nothing else would move the arena on).
  const onRunChanged = () => {
    const a = useArena.getState();
    const run = opts.getRun();
    if (!run || run.summary.status !== "stopped" || !a.follow || a.generation !== null || !a.course) return;
    const last = run.summary.last_checkpoint;
    if (last === null) return;
    if (a.replay && a.replay.header.generation === last && !replayClient().isLoading) return;
    requestReplay();
  };

  const updateArena = (p: Partial<ArenaState>, debounced = false) => {
    useArena.getState().set(p);
    if (debounced) requestReplaySoon();
    else requestReplay();
  };

  const pickGeneration = (g: number | null, debounced = false) => {
    updateArena({ generation: g, follow: g === null ? useArena.getState().follow : false }, debounced);
  };

  const resetArenaForRun = (run: RunDetail, explicit?: CourseChoice) => {
    const a = useArena.getState();
    replayClient().cancel();
    const valid = a.course && (a.course.kind !== "library" || useApp.getState().courses.some((c) => c.id === (a.course as { id: string }).id));
    const course = explicit ?? (valid ? a.course : defaultCourse(run));
    a.set({ replay: null, error: null, loading: false, generation: null, follow: run.summary.status === "running", course });
    requestReplay();
  };

  return {
    useArena,
    clock,
    liveFrame,
    getRun: opts.getRun,
    useRunMeta: opts.useRunMeta,
    replayClient,
    requestReplay,
    requestReplaySoon,
    maybeSkipFailedReplay,
    onPlaybackEnd,
    onRunChanged,
    updateArena,
    pickGeneration,
    seekClock,
    resetArenaForRun,
  };
}

/** The Train tab's arena. */
export const trainArena = createArena({
  getRun: () => trainStore.getState().run?.detail ?? null,
  useRunMeta: () => {
    const status = useTrain((s) => s.run?.detail.summary.status ?? null);
    const generation = useTrain((s) => s.run?.detail.summary.generation ?? null);
    const learner = useTrain((s) => s.run?.detail.summary.learner ?? null);
    return { status, generation, learner };
  },
  idBase: 1,
});

/** Which arena the components below a provider drive (Train's by default). */
export const ArenaContext = createContext<ArenaHandle>(trainArena);
export const useArenaHandle = () => useContext(ArenaContext);

// Train's arena under the names the Train code already uses.
export const useArena = trainArena.useArena;
export const clock = trainArena.clock;
export const replayClient = trainArena.replayClient;
export const requestReplay = trainArena.requestReplay;
export const requestReplaySoon = trainArena.requestReplaySoon;
export const maybeSkipFailedReplay = trainArena.maybeSkipFailedReplay;
export const onPlaybackEnd = trainArena.onPlaybackEnd;
export const updateArena = trainArena.updateArena;
export const pickGeneration = trainArena.pickGeneration;
export const seekClock = trainArena.seekClock;
export const resetArenaForRun = trainArena.resetArenaForRun;
