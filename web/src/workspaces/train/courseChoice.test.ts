import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ClientMsg, CourseSpec, RunDetail } from "../../api/types";
import { useApp, ws } from "../../state/appStore";
import { useSelections } from "../../state/selections";
import { trainArena } from "./arenaStore";
import { startCourseSync, useTryAll } from "./courseChoice";
import { replayKey, type Replay } from "./replay";
import { trainStore } from "./trainStore";

// A replay shows the course as it was when the attempt was made (its header
// carries the course), and replays are cached by the saved course's id. So a
// saved course that is edited must drop its replays and be asked for again.

const course = (id: string, goalX: number): CourseSpec => ({
  id,
  name: id,
  terrain: [{ points: [{ x: -1, y: 0 }, { x: 30, y: 0 }] }],
  start: { x: 0, y: 0 },
  goal: { x: goalX, y: 0 },
  goal_radius: 0.5,
  role: "train",
  movers: [],
});

const WHO = { type: "champion" as const };
const lib = (id: string) => ({ type: "library" as const, id });

function cached(courseId: string, generation: number): Replay {
  return {
    key: replayKey("r1", generation, lib(courseId), WHO),
    course: `lib:${courseId}`,
    header: { generation, fps: 60, course: course(courseId, 8), robots: [{ frames: 600, result: { reached: true } }] },
    traj: { data: new ArrayBuffer(8) },
    bytes: 8,
  } as unknown as Replay;
}

let sent: ClientMsg[];
const requests = () => sent.filter((m) => m.type === "replay_request");

beforeEach(() => {
  sent = [];
  vi.spyOn(ws, "send").mockImplementation((m) => {
    sent.push(m);
    return true;
  });
  useApp.setState({ courses: [course("c1", 8), course("c2", 8)] });
  useSelections.setState({ courseId: "c1" });
  const detail = { summary: { id: "r1", status: "stopped", generation: 5, last_checkpoint: 5 }, config: { practice_courses: ["c1", "c2"], courses_per_gen: 0 } };
  trainStore.setState({ run: { detail: detail as unknown as RunDetail, version: 1 } });
  startCourseSync();
  // On screen: the stopped brain's last attempt on c1, from the cache.
  const cache = trainArena.replayClient().cache;
  cache.clear();
  cache.put(cached("c1", 5));
  cache.put(cached("c2", 5));
  trainArena.updateArena({ course: { kind: "library", id: "c1" }, generation: null });
  expect(trainArena.useArena.getState().replay?.key).toBe(replayKey("r1", 5, lib("c1"), WHO));
  sent = []; // whatever setting the library up asked for
});

afterEach(() => {
  vi.restoreAllMocks();
  useTryAll.setState({ batch: null });
});

describe("a saved course that is edited and saved", () => {
  it("is played again in the arena instead of the attempt on the course as it was", () => {
    useApp.setState({ courses: [course("c1", 20), course("c2", 8)] });
    expect(requests()).toHaveLength(1);
    expect(requests()[0]).toMatchObject({ run_id: "r1", generation: 5, course: lib("c1") });
    expect(trainArena.useArena.getState().loading).toBe(true);
    // The other course's replay is still good.
    const cache = trainArena.replayClient().cache;
    expect(cache.has(replayKey("r1", 5, lib("c1"), WHO))).toBe(false);
    expect(cache.has(replayKey("r1", 5, lib("c2"), WHO))).toBe(true);
  });

  it("leaves the arena alone when another course changed, or the list was only fetched again", () => {
    useApp.setState({ courses: [course("c1", 8), course("c2", 8)] });
    useApp.setState({ courses: [course("c1", 8), course("c2", 20)] });
    expect(requests()).toHaveLength(0);
    const cache = trainArena.replayClient().cache;
    expect(cache.has(replayKey("r1", 5, lib("c1"), WHO))).toBe(true);
    expect(cache.has(replayKey("r1", 5, lib("c2"), WHO))).toBe(false);
  });

  it("clears the results of Try them all, which were for the course as it was", () => {
    const row = (courseId: string) => ({ courseId, name: courseId, result: null, error: null });
    useTryAll.setState({ batch: { running: false, rows: [row("c1"), row("c2")], generation: 5, sessionId: "r1", following: true } });
    useApp.setState({ courses: [course("c1", 8), course("c2", 8)] });
    expect(useTryAll.getState().batch).not.toBeNull();
    useApp.setState({ courses: [course("c1", 8), course("c2", 20)] });
    expect(useTryAll.getState().batch).toBeNull();
  });
});
