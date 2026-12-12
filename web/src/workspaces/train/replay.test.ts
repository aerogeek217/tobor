import { describe, expect, it } from "vitest";
import type { ClientMsg, CourseSpec, ReplayHeader, ServerMsg } from "../../api/types";
import { encodeTrajectory } from "../../api/trajectory";
import { WsClient, type SocketLike } from "../../api/wsClient";
import { ReplayCache, ReplayClient, courseKey, replayKey, type Replay, type ReplayResult } from "./replay";
import { decodeTrajectory } from "../../api/trajectory";

class FakeSocket implements SocketLike {
  binaryType = "blob";
  readyState = 1;
  sent: ClientMsg[] = [];
  onopen: SocketLike["onopen"] = null;
  onclose: SocketLike["onclose"] = null;
  onerror: SocketLike["onerror"] = null;
  onmessage: SocketLike["onmessage"] = null;
  send(d: string) {
    this.sent.push(JSON.parse(d) as ClientMsg);
  }
  push(m: ServerMsg) {
    this.onmessage?.({ data: JSON.stringify(m) });
  }
  bin(b: ArrayBuffer) {
    this.onmessage?.({ data: b });
  }
  close() {}
}

const course: CourseSpec = {
  id: "c",
  name: "c",
  terrain: [{ points: [{ x: -1, y: 0 }, { x: 10, y: 0 }] }],
  start: { x: 0, y: 0 },
  goal: { x: 8, y: 0 },
  goal_radius: 0.5,
  role: "train",
  movers: [],
};

function header(replayId: number, generation: number, nFrames = 3): ReplayHeader {
  return {
    replay_id: replayId,
    run_id: "r1",
    generation,
    course,
    mirrored: false,
    fps: 60,
    n_parts: 1,
    n_movers: 0,
    n_frames: nFrames,
    extra: 0,
    robots: [{ frames: nFrames, fitness: 1, result: { end: "reached", reached: true, progress: 1, secs: 1, effort: 0.1, final_x: 8, final_y: 0, posture: 0.1, slip: 0.2, action_change: 0.05 } }],
    brain: null,
    bodies: [],
  };
}

const bin = (id: number, nFrames = 3) =>
  encodeTrajectory({ id, nRobots: 1, nParts: 1, nFrames, extra: 0, fps: 60, kind: 0 }, new Array(3 * nFrames).fill(0));

function setup() {
  const sock = new FakeSocket();
  const ws = new WsClient({ factory: () => sock });
  ws.connect();
  sock.onopen?.({});
  const client = new ReplayClient(ws);
  const results: ReplayResult[] = [];
  client.onResult((r) => results.push(r));
  return { sock, client, results };
}

const lib = { type: "library" as const, id: "c" };

describe("replay client", () => {
  it("matches the header to its binary message and caches the result", () => {
    const { sock, client, results } = setup();
    const { requestId } = client.request({ runId: "r1", generation: 10, course: lib, who: { type: "champion" } });
    expect(sock.sent[0]).toMatchObject({ type: "replay_request", request_id: requestId, generation: 10, course: lib });
    expect(client.isLoading).toBe(true);
    sock.push({ type: "replay", request_id: requestId, header: header(500, 10) });
    sock.bin(bin(500));
    expect(results).toHaveLength(1);
    expect(results[0].ok).toBe(true);
    expect(client.isLoading).toBe(false);
    // Second request for the same thing is served from the cache, nothing sent.
    const again = client.request({ runId: "r1", generation: 10, course: lib, who: { type: "champion" } });
    expect(again.cached).not.toBeNull();
    expect(sock.sent).toHaveLength(1);
  });

  it("rejects stale answers but still caches them", () => {
    const { sock, client, results } = setup();
    const a = client.request({ runId: "r1", generation: 0, course: lib, who: { type: "champion" } }).requestId;
    const b = client.request({ runId: "r1", generation: 20, course: lib, who: { type: "champion" } }).requestId;
    // The older answer arrives last-requested-first? No: it arrives first, and must be ignored.
    sock.push({ type: "replay", request_id: a, header: header(1, 0) });
    sock.bin(bin(1));
    expect(results).toHaveLength(0);
    expect(client.cache.has(replayKey("r1", 0, lib, { type: "champion" }))).toBe(true);
    sock.push({ type: "replay", request_id: b, header: header(2, 20) });
    sock.bin(bin(2));
    expect(results).toHaveLength(1);
    expect(results[0].ok && results[0].replay.header.generation).toBe(20);
  });

  it("delivers errors only for the current request, and flags inconsistent data", () => {
    const { sock, client, results } = setup();
    const a = client.request({ runId: "r1", generation: 5, course: lib, who: { type: "champion" } }).requestId;
    const b = client.request({ runId: "r1", generation: 6, course: lib, who: { type: "champion" } }).requestId;
    sock.push({ type: "error", message: "old", request_id: a, issues: [] });
    expect(results).toHaveLength(0);
    sock.push({ type: "error", message: "no checkpoint 6", request_id: b, issues: [] });
    expect(results).toEqual([{ ok: false, error: "no checkpoint 6", requestId: b }]);
    const c = client.request({ runId: "r1", generation: 7, course: lib, who: { type: "champion" } }).requestId;
    sock.push({ type: "replay", request_id: c, header: header(9, 7, 4) });
    sock.bin(bin(9, 3));
    expect(results.at(-1)!.ok).toBe(false);
  });

  it("caches a 'newest' request under the generation the server used", () => {
    const { sock, client, results } = setup();
    const r = client.request({ runId: "r1", generation: null, course: lib, who: { type: "swarm", count: 1 } });
    expect(r.cached).toBeNull();
    sock.push({ type: "replay", request_id: r.requestId, header: header(3, 42) });
    sock.bin(bin(3));
    expect(results[0].ok && results[0].replay.key).toBe(replayKey("r1", 42, lib, { type: "swarm", count: 1 }));
  });
});

describe("a saved course that was edited", () => {
  const key = replayKey("r1", 10, lib, { type: "champion" });

  it("is asked for again: its cached replays showed the course as it was", () => {
    const { sock, client } = setup();
    const first = client.request({ runId: "r1", generation: 10, course: lib, who: { type: "champion" } });
    sock.push({ type: "replay", request_id: first.requestId, header: header(500, 10) });
    sock.bin(bin(500));
    // Another saved course's replay stays.
    const other = { type: "library" as const, id: "other" };
    const o = client.request({ runId: "r1", generation: 10, course: other, who: { type: "champion" } });
    sock.push({ type: "replay", request_id: o.requestId, header: header(501, 10) });
    sock.bin(bin(501));
    expect(client.cache.has(key)).toBe(true);

    client.forgetCourse("c");
    expect(client.cache.has(key)).toBe(false);
    const again = client.request({ runId: "r1", generation: 10, course: lib, who: { type: "champion" } });
    expect(again.cached).toBeNull();
    expect(sock.sent.at(-1)).toMatchObject({ type: "replay_request", request_id: again.requestId, course: lib });
    expect(client.request({ runId: "r1", generation: 10, course: other, who: { type: "champion" } }).cached).not.toBeNull();
  });

  it("does not keep or show an answer that was already on its way", () => {
    const { sock, client, results } = setup();
    const r = client.request({ runId: "r1", generation: 10, course: lib, who: { type: "champion" } });
    sock.push({ type: "replay", request_id: r.requestId, header: header(500, 10) });
    client.forgetCourse("c");
    // Whoever waits for it is told, so nothing waits for ever.
    expect(results).toEqual([{ ok: false, error: "The course was changed.", requestId: r.requestId }]);
    expect(client.isLoading).toBe(false);
    sock.bin(bin(500));
    expect(results).toHaveLength(1);
    expect(client.cache.has(key)).toBe(false);
  });
});

describe("two replay clients on one socket", () => {
  it("never take each other's answers (separate request-id ranges)", () => {
    const sock = new FakeSocket();
    const ws = new WsClient({ factory: () => sock });
    ws.connect();
    sock.onopen?.({});
    const train = new ReplayClient(ws, undefined, { idBase: 1 });
    const run = new ReplayClient(ws, undefined, { idBase: 1_000_000_000 });
    const got: string[] = [];
    train.onResult(() => got.push("train"));
    run.onResult(() => got.push("run"));
    const a = train.request({ runId: "r1", generation: 1, course: lib, who: { type: "champion" } }).requestId;
    const b = run.request({ runId: "r1", generation: 2, course: lib, who: { type: "champion" } }).requestId;
    expect(a).not.toBe(b);
    sock.push({ type: "replay", request_id: b, header: header(77, 2) });
    sock.bin(bin(77));
    expect(got).toEqual(["run"]);
    sock.push({ type: "replay", request_id: a, header: header(78, 1) });
    sock.bin(bin(78));
    expect(got).toEqual(["run", "train"]);
  });
});

describe("replay cache", () => {
  const entry = (key: string, bytes: number): Replay => ({
    key,
    course: "lib:c",
    bytes,
    header: header(1, 0),
    traj: decodeTrajectory(bin(1)),
  });

  it("evicts least recently used entries over the byte cap, keeping the newest", () => {
    const c = new ReplayCache(100);
    c.put(entry("a", 40));
    c.put(entry("b", 40));
    c.get("a"); // a is now most recent
    c.put(entry("c", 40));
    expect(c.keys()).toEqual(["a", "c"]);
    expect(c.bytes).toBe(80);
    c.put(entry("huge", 500));
    expect(c.keys()).toEqual(["huge"]);
    c.put(entry("huge", 10));
    expect(c.bytes).toBe(10);
  });

  it("keys courses stably", () => {
    expect(courseKey({ type: "library", id: "x" })).toBe("lib:x");
    const g = { type: "generated" as const, params: { seed: 1, difficulty: 0.5, scale: 1, length: 30, features: ["flat" as const] } };
    expect(courseKey(g)).toBe(courseKey(JSON.parse(JSON.stringify(g))));
    expect(courseKey({ type: "inline", course })).toBe(courseKey({ type: "inline", course: { ...course } }));
    expect(courseKey({ type: "inline", course })).not.toBe(courseKey({ type: "inline", course: { ...course, goal: { x: 9, y: 0 } } }));
  });
});
