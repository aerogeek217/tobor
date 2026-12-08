import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RunDetail, RunSummary } from "../../api/types";
import { ws } from "../../state/appStore";
import { createArena, type ArenaHandle } from "./arenaStore";
import { replayKey, type Replay } from "./replay";

// The Train arena when training stops while it shows the newest brain ("live").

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
  // On screen: generation 5, live, part way through.
  arena.replayClient().cache.put(fakeReplay("r1", 5));
  arena.useArena.getState().set({ course: { kind: "library", id: "c1" } });
  arena.updateArena({ generation: 5 });
  arena.useArena.getState().set({ generation: null, follow: true });
  arena.seekClock(3);
  sent = 0;
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

const shown = () => arena.useArena.getState().replay?.header.generation;

describe("training stops while the arena is live", () => {
  it("the playback hooks alone never move on once training has stopped", () => {
    // What the arena did before `onRunChanged`: its only ways forward act
    // while training runs, so it stayed on the old brain even after the
    // replay had played out.
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: 8 };
    arena.replayClient().cache.put(fakeReplay("r1", 8));
    arena.maybeSkipFailedReplay();
    arena.seekClock(arena.clock.duration);
    arena.onPlaybackEnd();
    vi.advanceTimersByTime(5000);
    expect(shown()).toBe(5);
  });

  it("shows the final brain at once, from the start, without waiting for the replay to end", () => {
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: 8 };
    arena.replayClient().cache.put(fakeReplay("r1", 8));
    expect(arena.clock.t).toBe(3);
    arena.onRunChanged();
    expect(shown()).toBe(8);
    expect(arena.clock.t).toBe(0);
  });

  it("asks the server for it when it is not cached yet", () => {
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: 8 };
    arena.onRunChanged();
    expect(sent).toBe(1);
    expect(arena.useArena.getState().loading).toBe(true);
  });

  it("waits for the final brain to be saved, then shows it", () => {
    run.summary = { ...run.summary, status: "stopped", generation: 8, last_checkpoint: null };
    arena.onRunChanged();
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
    run.summary = { ...run.summary, last_checkpoint: 8 };
    arena.replayClient().cache.put(fakeReplay("r1", 8));
    arena.onRunChanged();
    expect(shown()).toBe(8);
  });

  it("leaves it alone when the final brain is the one shown, or a chosen generation is shown", () => {
    run.summary = { ...run.summary, status: "stopped", generation: 5, last_checkpoint: 5 };
    arena.onRunChanged();
    expect(sent).toBe(0);
    expect(arena.clock.t).toBe(3);

    run.summary = { ...run.summary, generation: 8, last_checkpoint: 8 };
    arena.useArena.getState().set({ generation: 5, follow: false });
    arena.onRunChanged();
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
  });

  it("does nothing while training runs or is paused", () => {
    run.summary = { ...run.summary, status: "paused", generation: 8, last_checkpoint: 8 };
    arena.onRunChanged();
    run.summary = { ...run.summary, status: "running" };
    arena.onRunChanged();
    expect(sent).toBe(0);
    expect(shown()).toBe(5);
  });
});
