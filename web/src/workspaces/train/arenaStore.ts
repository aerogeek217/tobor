// Arena (replay viewer) state and controller: which course and who to show,
// which generation, "live" (always the newest brain), the playback clock, and
// the replay requests behind them.
//
// `createArena` makes an independent arena: its own store, clock, live frame
// and replay client (with its own request-id range, so two arenas on the same
// socket never take each other's replays). The screen uses `trainArena`;
// components get theirs from `ArenaContext`.
import { createContext, useContext } from "react";
import { create, type StoreApi, type UseBoundStore } from "zustand";
import type { CourseRef, LearnerKind, ReplayWho, RunDetail, RunStatus } from "../../api/types";
import { useApp, ws } from "../../state/appStore";
import { newerGeneration, newestGeneration, type SkipTarget } from "./arenaWords";
import { PlaybackClock, replayDuration } from "./playback";
import { ReplayClient, type Replay } from "./replay";
import { trainStore, useTrain } from "./trainStore";
import { nextBody, searchStore } from "./searchStore";
import { getSearchSync } from "./sync";

export type CourseChoice =
  | { kind: "library"; id: string }
  /** Terrain generated like this session's practice (`CourseRef::RunGenerated`). */
  | { kind: "generated"; difficulty: number; seed: number };

export interface ArenaState {
  course: CourseChoice | null;
  who: "champion" | "swarm";
  swarmCount: number;
  /** Checkpoint generation to show; null = the newest brain. */
  generation: number | null;
  /**
   * "Live": keep showing the newest brain while the session trains. It moves
   * on to a newer brain when the replay on screen ends, never in the middle.
   */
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

export function courseRefFor(choice: CourseChoice): CourseRef | null {
  if (choice.kind === "library") return { type: "library", id: choice.id };
  // The server generates it exactly as this session's training does.
  return { type: "run_generated", seed: choice.seed, difficulty: choice.difficulty };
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
  /** The session's last saved brain (its final one once training has stopped). */
  lastCheckpoint?: number | null;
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
  /**
   * True when an automatic change is waiting for the replay on screen to
   * end: Live and a newer brain exists, training stopped and the final brain
   * is not the one shown, the brain shown was rolled back, or (a body search)
   * Live and the search trains another body than the one shown, unless a
   * brain picked by hand is held.
   */
  autoChangePending(): boolean;
  /** The replay on screen reached its end (or looped): make a waiting automatic change. */
  onPlaybackEnd(): void;
  /**
   * The session's status, generation or last saved brain changed. Makes a
   * waiting automatic change at once only if the replay on screen has
   * already ended (or nothing is showing); otherwise it waits for the end.
   */
  onRunChanged(): void;
  updateArena(p: Partial<ArenaState>, debounced?: boolean): void;
  pickGeneration(g: number | null, debounced?: boolean): void;
  /**
   * What "skip to newest" would show now: the body a search trains (Live,
   * another body than the one shown), else the newest generation when it is
   * not the one on screen. Null when the newest is on screen, or nothing is.
   */
  skipTarget(): SkipTarget | null;
  /**
   * The user asks for the newest now: what would wait for the end of the
   * attempt on screen happens at once, and a held generation is let go.
   * `follow`: keep following the newest from here on (Play, which has no
   * Live switch of its own).
   */
  skipToNewest(follow?: boolean): void;
  seekClock(t: number): void;
  /** A brain was opened: show its newest replay on `course` (default: keep the current choice). */
  resetArenaForRun(run: RunDetail, course?: CourseChoice): void;
}

export interface ArenaOptions {
  getRun: () => RunDetail | null;
  useRunMeta: () => RunMeta;
  idBase: number;
  /**
   * Another session to move on to (a body search, live: the body it trains
   * now). Like every automatic change it waits for the replay on screen to
   * end; `go` then opens that session, which resets the arena for it. A
   * brain picked by hand is held: the arena does not move on from it by
   * itself, only when the user asks for the newest.
   */
  next?: { pending(): boolean; go(): void };
}

export function createArena(opts: ArenaOptions): ArenaHandle {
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

  // The rule for automatic changes: a replay on screen is never replaced
  // before it has played to its end. Live moving on to a newer brain, the
  // final brain once training stops, and a rolled-back brain all wait for the
  // end (or happen at once when it has already ended or nothing is showing).
  // What the user does (course, generation, view, "skip to newest", Run, Live
  // on, retry) goes through requestReplay directly and acts at once.
  /** Another session waits to take over, and no brain picked by hand holds the one on screen. */
  const nextDue = (): boolean => useArena.getState().generation === null && !!opts.next?.pending();

  const autoChangePending = (): boolean => {
    const a = useArena.getState();
    const run = opts.getRun();
    if (!run || !a.course) return false;
    if (nextDue()) return true;
    const shown = a.replay?.header.generation ?? null;
    // The brain shown no longer exists (server restarted after a crash).
    if (shown !== null && shown > run.summary.generation) return true;
    if (!a.follow || a.generation !== null) return false;
    if (run.summary.status === "stopped") {
      const last = run.summary.last_checkpoint;
      return last !== null && shown !== last;
    }
    return shown !== null && run.summary.generation > shown;
  };

  let retry: ReturnType<typeof setTimeout> | null = null;
  const retryLater = (ms: number) => {
    if (retry) clearTimeout(retry);
    retry = setTimeout(() => {
      retry = null;
      onPlaybackEnd();
    }, ms);
  };

  /** Make the waiting automatic change, if any, provided the replay on screen has ended. */
  const advanceIfDue = (): boolean => {
    if (!autoChangePending()) return false;
    const a = useArena.getState();
    if (a.replay && !clock.ended) return true; // still playing: wait for its end
    // Another session takes over (the next body of a search): open it.
    if (nextDue()) {
      opts.next!.go();
      return true;
    }
    // A replay already on its way is shown when it arrives.
    if (replayClient().isLoading) return true;
    const run = opts.getRun();
    if (run && run.summary.status !== "stopped") {
      const wait = FOLLOW_MIN_INTERVAL_MS - (Date.now() - lastFetch);
      if (wait > 0) {
        retryLater(wait);
        return true;
      }
    }
    if (a.generation !== null) a.set({ generation: null }); // rolled back: show the newest
    requestReplay();
    return true;
  };

  const onPlaybackEnd = () => {
    const a = useArena.getState();
    const run = opts.getRun();
    // Called on loops too; only the end of a replay counts.
    if (!run || !a.replay || !clock.ended) return;
    if (advanceIfDue()) return;
    if (a.follow && a.generation === null && run.summary.status !== "stopped") {
      // Live, nothing newer yet: play this one again, or with loop off look again shortly.
      if (clock.loop) seekClock(0);
      else retryLater(1000);
    }
  };

  const onRunChanged = () => {
    advanceIfDue();
  };

  const updateArena = (p: Partial<ArenaState>, debounced = false) => {
    useArena.getState().set(p);
    if (debounced) requestReplaySoon();
    else requestReplay();
  };

  const pickGeneration = (g: number | null, debounced = false) => {
    updateArena({ generation: g, follow: g === null ? useArena.getState().follow : false }, debounced);
  };

  const skipTarget = (): SkipTarget | null => {
    const a = useArena.getState();
    const run = opts.getRun();
    if (!run || !a.course) return null;
    if (opts.next?.pending()) return { kind: "body" };
    const s = run.summary;
    const newest = newerGeneration(a.replay?.header.generation ?? null, newestGeneration(s.status, s.generation, s.last_checkpoint), s.status);
    return newest === null ? null : { kind: "generation", generation: newest };
  };

  const skipToNewest = (follow = false) => {
    if (opts.next?.pending()) return opts.next.go();
    updateArena(follow ? { generation: null, follow: true } : { generation: null });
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
    autoChangePending,
    onPlaybackEnd,
    onRunChanged,
    updateArena,
    pickGeneration,
    skipTarget,
    skipToNewest,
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
    const lastCheckpoint = useTrain((s) => s.run?.detail.summary.last_checkpoint ?? null);
    const learner = useTrain((s) => s.run?.detail.summary.learner ?? null);
    return { status, generation, lastCheckpoint, learner };
  },
  idBase: 1,
  // A body search, live: move on to the body it trains now.
  next: {
    pending: () => nextBody(searchStore.getState()) !== null,
    go: () => void getSearchSync().followTraining(),
  },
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
export const onPlaybackEnd = trainArena.onPlaybackEnd;
export const updateArena = trainArena.updateArena;
export const pickGeneration = trainArena.pickGeneration;
export const seekClock = trainArena.seekClock;
export const resetArenaForRun = trainArena.resetArenaForRun;
