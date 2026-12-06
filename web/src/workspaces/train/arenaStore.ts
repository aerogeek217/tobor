// Arena (replay viewer) state and controller: which course and who to show,
// which generation, follow-training, the playback clock, and the replay
// requests behind them.
import { create } from "zustand";
import type { CourseRef, ReplayWho, RunDetail } from "../../api/types";
import { useApp, ws } from "../../state/appStore";
import { useCourseEditor } from "../../state/courseStore";
import { PlaybackClock, replayDuration } from "./playback";
import { ReplayClient, type Replay } from "./replay";
import { trainStore } from "./trainStore";

export type CourseChoice = { kind: "library"; id: string } | { kind: "generated"; difficulty: number; seed: number } | { kind: "editing" };

export interface ArenaState {
  course: CourseChoice | null;
  who: "champion" | "swarm";
  swarmCount: number;
  /** Checkpoint generation to show; null = the newest brain. */
  generation: number | null;
  /** Keep fetching the newest champion while the run trains. */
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

export const useArena = create<ArenaState>()((set) => ({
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

/** The one playback clock (the canvas ticks it; controls read it). */
export const clock = new PlaybackClock();

let client: ReplayClient | null = null;
export function replayClient(): ReplayClient {
  if (!client) {
    client = new ReplayClient(ws);
    client.onResult((r) => {
      if (r.ok) showReplay(r.replay);
      else useArena.getState().set({ loading: false, error: r.error });
    });
    setInterval(() => client?.poll(), 2000);
  }
  return client;
}

function showReplay(replay: Replay) {
  const a = useArena.getState();
  const fresh = a.replay?.key !== replay.key || a.replay !== replay;
  const duration = replayDuration(
    replay.header.robots.map((r) => r.frames),
    replay.header.fps || 60,
  );
  if (fresh) clock.reset(duration, true);
  a.set({ replay, loading: false, error: null, clockVersion: a.clockVersion + 1 });
  lastFetch = Date.now();
}

export const SWARM_COUNTS = [16, 32, 64, 128];

export function courseRefFor(choice: CourseChoice): CourseRef | null {
  if (choice.kind === "library") return { type: "library", id: choice.id };
  // The server generates it exactly as this run's training does.
  if (choice.kind === "generated") return { type: "run_generated", seed: choice.seed, difficulty: choice.difficulty };
  return { type: "inline", course: useCourseEditor.getState().history.present };
}

export function whoFor(a: Pick<ArenaState, "who" | "swarmCount">): ReplayWho {
  return a.who === "champion" ? { type: "champion" } : { type: "swarm", count: a.swarmCount };
}

/** A sensible default course: a library train course, else a generated one. */
export function defaultCourse(run: RunDetail | null): CourseChoice {
  const lib = useApp.getState().courses;
  const train = lib.find((c) => c.role === "train");
  if (train) return { kind: "library", id: train.id };
  return { kind: "generated", difficulty: run?.summary.difficulty ?? 0, seed: randomSeed() };
}

export const randomSeed = () => Math.floor(Math.random() * 1_000_000);

let lastFetch = 0;

/** Request the replay the arena settings describe (cache first). */
export function requestReplay(): void {
  const run = trainStore.getState().run?.detail;
  const a = useArena.getState();
  if (!run || !a.course) return;
  const course = courseRefFor(a.course);
  if (!course) return;
  let generation = a.generation;
  // "Newest" on a run that is not training is just its last checkpoint: cacheable.
  if (generation === null && run.summary.status === "stopped") generation = run.summary.last_checkpoint;
  if (generation === null && run.summary.status === "stopped") {
    a.set({ error: "This run has no checkpoint yet.", loading: false });
    return;
  }
  const r = replayClient().request({ runId: run.summary.id, generation, course, who: whoFor(a) });
  lastFetch = Date.now();
  if (r.cached) showReplay(r.cached);
  else a.set({ loading: r.sent, error: r.sent ? null : "Not connected to the server." });
}

/** Debounced variant for drags (timeline, sliders). */
let debounce: ReturnType<typeof setTimeout> | null = null;
export function requestReplaySoon(ms = 110): void {
  if (debounce) clearTimeout(debounce);
  debounce = setTimeout(() => {
    debounce = null;
    requestReplay();
  }, ms);
}

/** Minimum wall time between follow-training refreshes. */
export const FOLLOW_MIN_INTERVAL_MS = 2500;

/** Seconds of a failed replay shown before following training moves on. */
export const FOLLOW_FAILED_MIN_SECS = 5;

/**
 * Called every frame while following training: a replay whose robot failed
 * (stalled, fell, ran out of time) is not worth watching to its dull end once
 * a newer brain exists, so after a few seconds switch to the newest one.
 * Successful replays always play through.
 */
export function maybeSkipFailedReplay(): void {
  const a = useArena.getState();
  const run = trainStore.getState().run?.detail;
  if (!a.follow || !a.replay || !run || run.summary.status !== "running") return;
  if (a.replay.header.robots[0]?.result.reached) return;
  if (clock.t < FOLLOW_FAILED_MIN_SECS || clock.atEnd) return;
  if (run.summary.generation <= a.replay.header.generation) return;
  if (replayClient().isLoading || Date.now() - lastFetch < FOLLOW_MIN_INTERVAL_MS) return;
  requestReplay();
}

/** Called by the canvas when the clock reaches the end (or loops). */
export function onPlaybackEnd(): void {
  const a = useArena.getState();
  const run = trainStore.getState().run?.detail;
  if (!a.follow || !run || run.summary.status !== "running") return;
  if (replayClient().isLoading) return;
  const shown = a.replay?.header.generation ?? -1;
  if (Date.now() - lastFetch < FOLLOW_MIN_INTERVAL_MS || run.summary.generation <= shown) {
    // Nothing newer yet (or we only just fetched): play this one again, or
    // with loop off keep holding and look again shortly.
    if (clock.loop) seekClock(0);
    else setTimeout(onPlaybackEnd, 1000);
    return;
  }
  requestReplay();
}

/** Change arena settings and fetch what they describe. */
export function updateArena(p: Partial<ArenaState>, debounced = false): void {
  useArena.getState().set(p);
  if (debounced) requestReplaySoon();
  else requestReplay();
}

/** Pick a checkpoint generation (stops following training). */
export function pickGeneration(g: number | null, debounced = false): void {
  updateArena({ generation: g, follow: g === null ? useArena.getState().follow : false }, debounced);
}

export function seekClock(t: number): void {
  clock.seek(t);
  const a = useArena.getState();
  a.set({ clockVersion: a.clockVersion + 1 });
}

/** Reset arena state for a newly selected run. */
export function resetArenaForRun(run: RunDetail): void {
  const a = useArena.getState();
  replayClient().cancel();
  const course = a.course && (a.course.kind !== "library" || useApp.getState().courses.some((c) => c.id === (a.course as { id: string }).id)) ? a.course : defaultCourse(run);
  a.set({ replay: null, error: null, loading: false, generation: null, follow: run.summary.status === "running", course });
  requestReplay();
}
