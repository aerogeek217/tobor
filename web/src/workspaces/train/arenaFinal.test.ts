import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RunDetail, RunSummary } from "../../api/types";
import { ws } from "../../state/appStore";
import { createArena, FOLLOW_MIN_INTERVAL_MS, type ArenaHandle } from "./arenaStore";
import { replayKey, type Replay } from "./replay";

// The rule for automatic changes: a replay on screen is never replaced before
// it has played to its end. Live moving on to a newer brain, and the final
// brain once training stops, wait for the end (or act at once when it has
// already ended). The clock only moves here when a test seeks it.

const COURSE = { type: "library" as const, id: "c1" };
const WHO = { type: "champion" as const };

function fakeReplay(runId: string, generation: number): Replay {
  return {
    key: replayKey(runId, generation, COURSE, WHO),
    header: { generation, fps: 60, robots: [{ frames: 600, result: { reached: false } }] },
    traj: { data: new ArrayBuffer(8) },
    bytes: 8,
  } as unknown as Replay;
}

let run: { summary: Partial<RunSummary> };
let arena: ArenaHandle;
let sent: number;

beforeEach(() => {
  vi.useFakeTimers();
  sent = 0;
  vi.spyOn(ws, "send").mockImplementation(() => {
    sent++;
    return true;
  });
  run = { summary: { id: "r1", status: "running", generation: 5, last_checkpoint: 4 } };
  arena = createArena({ getRun: () => run as unknown as RunDetail, useRunMeta: () => ({ status: null, generation: null }), idBase: 90_000 });
  // On screen: generation 5 (an attempt that did not reach the goal), live, part way through.
  arena.replayClient().cache.put(fakeReplay("r1", 5));
  arena.useArena.getState().set({ course: { kind: "library", id: "c1" } });
  arena.updateArena({ generation: 5 });
  arena.useArena.getState().set({ generation: null, follow: true });
  arena.seekClock(6);
  sent = 0;
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

const shown = () => arena.useArena.getState().replay?.header.generation;
/** Play to the end and hold the last frame, as the arena's draw loop does. */
const toEnd = () => {
  arena.seekClock(arena.clock.duration);
  for (let i = 0; i < 10; i++) arena.clock.tick(0.25, false);
  expect(arena.clock.ended).toBe(true);
};

describe("PlaybackClock.ended", () => {
  it("is true once the last frame has been held, or when paused at the end", () => {
    expect(arena.clock.ended).toBe(false);
    arena.seekClock(arena.clock.duration);
    expect(arena.clock.atEnd).toBe(true);
    expect(arena.clock.ended).toBe(false); // still holding the last frame
    arena.clock.playing = false;
    expect(arena.clock.ended).toBe(true);
    arena.clock.playing = true;
    for (let i = 0; i < 10; i++) arena.clock.tick(0.25, false);
    expect(arena.clock.ended).toBe(true);
    arena.seekClock(1);
    expect(arena.clock.ended).toBe(false);
  });
});

describe("Live while training", () => {
  it("does not cut a failed replay short when a newer brain exists", () => {
    run.summary = { ...run.summary, generation: 8 };
    expect(arena.autoChangePending()).toBe(true);
    arena.onRunChanged();
    arena.onPlaybackEnd(); // as on a loop: not at the end, so nothing happens
    vi.advanceTimersByTime(20_000);
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
    expect(arena.clock.t).toBe(6);
  });

  it("does not cut the held last frame short either", () => {
    run.summary = { ...run.summary, generation: 8 };
    vi.advanceTimersByTime(FOLLOW_MIN_INTERVAL_MS);
    arena.seekClock(arena.clock.duration);
    arena.onRunChanged();
    expect(sent).toBe(0);
    for (let i = 0; i < 10; i++) if (arena.clock.tick(0.25, false)) arena.onPlaybackEnd();
    expect(sent).toBe(1);
  });

  it("moves on to the newest brain when the replay ends", () => {
    run.summary = { ...run.summary, generation: 8 };
    vi.advanceTimersByTime(FOLLOW_MIN_INTERVAL_MS);
    toEnd();
    arena.onPlaybackEnd();
    expect(sent).toBe(1);
    expect(arena.useArena.getState().loading).toBe(true);
  });

  it("at the end, still waits out the minimum time between refreshes", () => {
    run.summary = { ...run.summary, generation: 8 };
    toEnd();
    arena.onPlaybackEnd();
    expect(sent).toBe(0);
    vi.advanceTimersByTime(FOLLOW_MIN_INTERVAL_MS);
    expect(sent).toBe(1);
  });

  it("holds at the end until a newer brain exists, then shows it", () => {
    vi.advanceTimersByTime(FOLLOW_MIN_INTERVAL_MS);
    toEnd();
    arena.onPlaybackEnd();
    vi.advanceTimersByTime(5000);
    expect(sent).toBe(0);
    run.summary = { ...run.summary, generation: 8 };
    arena.onRunChanged();
    expect(sent).toBe(1);
  });

  it("with Live off never moves on by itself", () => {
    run.summary = { ...run.summary, generation: 8 };
    arena.useArena.getState().set({ follow: false });
    expect(arena.autoChangePending()).toBe(false);
    vi.advanceTimersByTime(FOLLOW_MIN_INTERVAL_MS);
    toEnd();
    arena.onPlaybackEnd();
    arena.onRunChanged();
    vi.advanceTimersByTime(5000);
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
  });

  it("a brain rolled back (server restart) is replaced at the end, not before", () => {
    run.summary = { ...run.summary, generation: 3 };
    arena.useArena.getState().set({ generation: 5, follow: false });
    arena.onRunChanged();
    expect(sent).toBe(0);
    vi.advanceTimersByTime(FOLLOW_MIN_INTERVAL_MS);
    toEnd();
    arena.onPlaybackEnd();
    expect(sent).toBe(1);
    expect(arena.useArena.getState().generation).toBe(null);
  });
});

describe("training stops while the arena is live", () => {
  it("lets the replay on screen finish, then shows the final brain from the start", () => {
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: 8 };
    arena.replayClient().cache.put(fakeReplay("r1", 8));
    arena.onRunChanged();
    expect(shown()).toBe(5);
    expect(arena.clock.t).toBe(6);
    expect(arena.autoChangePending()).toBe(true);
    toEnd();
    arena.onPlaybackEnd();
    expect(shown()).toBe(8);
    expect(arena.clock.t).toBe(0);
    expect(arena.autoChangePending()).toBe(false);
  });

  it("shows the final brain at once when the replay had already ended", () => {
    toEnd();
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: 8 };
    arena.replayClient().cache.put(fakeReplay("r1", 8));
    arena.onRunChanged();
    expect(shown()).toBe(8);
    expect(arena.clock.t).toBe(0);
  });

  it("asks the server for it when it is not cached yet", () => {
    toEnd();
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: 8 };
    arena.onRunChanged();
    expect(sent).toBe(1);
    expect(arena.useArena.getState().loading).toBe(true);
  });

  it("waits for the final brain to be saved, then shows it", () => {
    toEnd();
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: null };
    arena.onRunChanged();
    arena.onPlaybackEnd();
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
    run.summary = { ...run.summary, last_checkpoint: 8 };
    arena.replayClient().cache.put(fakeReplay("r1", 8));
    arena.onRunChanged();
    expect(shown()).toBe(8);
  });

  it("leaves it alone when the final brain is the one shown, or a chosen generation is shown", () => {
    toEnd();
    run.summary = { ...run.summary, status: "stopped", generation: 5, last_checkpoint: 5 };
    arena.onRunChanged();
    arena.onPlaybackEnd();
    expect(sent).toBe(0);

    run.summary = { ...run.summary, generation: 8, last_checkpoint: 8 };
    arena.useArena.getState().set({ generation: 5, follow: false });
    arena.onRunChanged();
    arena.onPlaybackEnd();
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
  });

  it("while paused, a newer brain also waits for the end", () => {
    run.summary = { ...run.summary, status: "paused", generation: 8, last_checkpoint: 8 };
    arena.replayClient().cache.put(fakeReplay("r1", 8));
    arena.onRunChanged();
    vi.advanceTimersByTime(5000);
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
  });
});

describe("Skip to newest", () => {
  it("offers nothing while the newest brain is the one playing", () => {
    expect(arena.skipTarget()).toBeNull();
  });

  it("plays a newer brain at once, without waiting for the attempt on screen to end", () => {
    run.summary = { ...run.summary, generation: 8 };
    expect(arena.skipTarget()).toEqual({ kind: "generation", generation: 8 });
    arena.skipToNewest();
    expect(sent).toBe(1);
    expect(arena.useArena.getState().generation).toBeNull();
  });

  it("lets a held generation go, and follows again only when asked to", () => {
    run.summary = { ...run.summary, generation: 8 };
    arena.pickGeneration(5);
    expect(arena.useArena.getState().follow).toBe(false);
    sent = 0;
    arena.skipToNewest();
    expect(arena.useArena.getState()).toMatchObject({ generation: null, follow: false });
    expect(sent).toBe(1);
    arena.pickGeneration(5);
    arena.skipToNewest(true);
    expect(arena.useArena.getState()).toMatchObject({ generation: null, follow: true });
  });

  it("goes to the final saved brain once training has stopped", () => {
    run.summary = { ...run.summary, status: "stopped", generation: 5, last_checkpoint: 4 };
    expect(arena.skipTarget()).toEqual({ kind: "generation", generation: 4 });
    run.summary = { ...run.summary, last_checkpoint: 5 };
    expect(arena.skipTarget()).toBeNull();
  });
});

describe("Live in a body search: moving on to the body in training", () => {
  let want: boolean;
  let went: number;
  beforeEach(() => {
    want = false;
    went = 0;
    arena = createArena({
      getRun: () => run as unknown as RunDetail,
      useRunMeta: () => ({ status: null, generation: null }),
      idBase: 95_000,
      next: {
        pending: () => want,
        go: () => {
          went++;
          want = false;
        },
      },
    });
    // On screen: the final brain of a body whose training for the round is over, part way through.
    run.summary = { ...run.summary, status: "stopped", generation: 5, last_checkpoint: 5 };
    arena.replayClient().cache.put(fakeReplay("r1", 5));
    arena.useArena.getState().set({ course: { kind: "library", id: "c1" } });
    arena.updateArena({ generation: null });
    arena.seekClock(6);
    sent = 0;
  });

  it("lets the attempt on screen play to its end first", () => {
    expect(arena.autoChangePending()).toBe(false);
    want = true;
    expect(arena.autoChangePending()).toBe(true);
    arena.onRunChanged();
    arena.onPlaybackEnd(); // as on a loop: not at the end
    vi.advanceTimersByTime(20_000);
    expect(went).toBe(0);
    toEnd();
    arena.onPlaybackEnd();
    expect(went).toBe(1);
    expect(sent).toBe(0); // the body's own arena asks for its attempt, not this one
    expect(arena.autoChangePending()).toBe(false);
  });

  it("moves on at once when the attempt had already ended", () => {
    toEnd();
    arena.onPlaybackEnd();
    expect(went).toBe(0);
    want = true;
    arena.onRunChanged();
    expect(went).toBe(1);
  });

  it("does not move on from a brain picked by hand, until the newest is asked for", () => {
    arena.pickGeneration(3);
    want = true;
    expect(arena.autoChangePending()).toBe(false);
    toEnd();
    arena.onPlaybackEnd();
    arena.onRunChanged();
    vi.advanceTimersByTime(20_000);
    expect(went).toBe(0);
    // Skip to newest is the body in training, at once.
    expect(arena.skipTarget()).toEqual({ kind: "body" });
    arena.skipToNewest(true);
    expect(went).toBe(1);
  });

  it("moves on again once a held brain is let go", () => {
    arena.pickGeneration(3);
    want = true;
    toEnd();
    arena.onPlaybackEnd();
    expect(went).toBe(0);
    arena.useArena.getState().set({ generation: null, follow: true });
    expect(arena.autoChangePending()).toBe(true);
    arena.onRunChanged();
    expect(went).toBe(1);
  });

  it("is where skip to newest goes, at once", () => {
    expect(arena.skipTarget()).toBeNull();
    want = true;
    expect(arena.skipTarget()).toEqual({ kind: "body" });
    arena.skipToNewest();
    expect(went).toBe(1);
    expect(sent).toBe(0);
  });

  it("goes before a newer brain of the body on screen", () => {
    run.summary = { ...run.summary, status: "running", generation: 9 };
    arena.useArena.getState().set({ follow: true });
    want = true;
    toEnd();
    arena.onPlaybackEnd();
    expect(went).toBe(1);
    expect(sent).toBe(0);
  });
});
