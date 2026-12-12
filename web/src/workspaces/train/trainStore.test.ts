import { describe, expect, it } from "vitest";
import type { ClientMsg, GenStats, RunDetail, RunSummary, ServerMsg } from "../../api/types";
import { WsClient, type SocketLike } from "../../api/wsClient";
import { BackendError, type Backend } from "../../api/backend";
import { presetRobots } from "../../api/presets";
import { ioLayout } from "../../model/layout";
import { FALLBACK_TRAIN_DEFAULTS } from "./configForm";
import { connectTrainSync, createTrainStore } from "./trainStore";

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
  close() {}
}

const rover = presetRobots().find((r) => r.id === "rover")!;
const summary = (p: Partial<RunSummary> = {}): RunSummary => ({
  id: "r1",
  robot_id: "rover",
  robot_name: "Rover",
  status: "running",
  generation: 0,
  created_at: 1,
  elapsed_secs: 0,
  difficulty: 0,
  last_checkpoint: null,
  validation_completion: null,
  test_completion: null,
  champion_completion: null,
  robot_current: true,
  tunes_body: false,
  search: null,
  benchmark: null,
  settings_changes: 0,
  learner: "evolution",
  ...p,
});
const gen = (g: number, run_id = "r1"): GenStats => ({
  run_id,
  generation: g,
  elapsed_secs: g,
  fitness_best: 1,
  fitness_mean: 0.5,
  fitness_median: 0.5,
  champion_fitness: 0.7,
  champion_completion: 0.2,
  population_completion: 0.1,
  difficulty: 0.05,
  episodes: 10,
  sim_steps: 1000,
  steps_per_sec: 1e5,
  sim_secs: 300,
});
const detail = (gens: number[], p: Partial<RunDetail> = {}): RunDetail => ({
  summary: summary({ generation: gens.length ? Math.max(...gens) : 0 }),
  config: FALLBACK_TRAIN_DEFAULTS,
  robot: rover,
  body: null,
  layout: ioLayout(rover),
  gens: gens.map((g) => gen(g)),
  evals: [],
  checkpoints: [0],
  config_changes: [],
  ...p,
});

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((r, j) => ((resolve = r), (reject = j)));
  return { promise, resolve, reject };
}

function setup(runs: RunSummary[] = [summary()]) {
  const sock = new FakeSocket();
  const ws = new WsClient({ factory: () => sock });
  ws.connect();
  sock.onopen?.({});
  let pendingDetail = deferred<RunDetail>();
  const backend = {
    kind: "server",
    listRuns: async () => runs,
    getRun: () => pendingDetail.promise,
    deleteRun: async (id: string) => {
      if (id === "locked") throw new BackendError("Run is training", 409);
      // The server's list after the delete.
      runs = runs.filter((r) => r.id !== id);
    },
    trainDefaults: async () => FALLBACK_TRAIN_DEFAULTS,
  } as unknown as Backend;
  const store = createTrainStore();
  const sync = connectTrainSync(store, ws, () => backend);
  return {
    sock,
    ws,
    backend,
    store,
    sync,
    nextDetail: () => {
      pendingDetail = deferred<RunDetail>();
      return pendingDetail;
    },
    get detail() {
      return pendingDetail;
    },
  };
}

const flush = () => new Promise((r) => setTimeout(r, 0));

describe("train sync", () => {
  it("lists the active run from Hello, and applies live messages that arrive while a brain's detail loads", async () => {
    const t = setup();
    const d = t.detail;
    t.sock.push({ type: "hello", protocol_version: 1, threads: 8, active_run: summary(), active_search: null });
    // The store does not pick a brain by itself any more: Train picks the current robot's.
    expect(t.store.getState().selectedId).toBeNull();
    expect(t.store.getState().runs.map((r) => r.id)).toEqual(["r1"]);
    t.sync.select("r1");
    expect(t.store.getState().runLoading).toBe(true);
    // Live gens 2 and 3 arrive before the detail (which has 0..2).
    t.sock.push({ type: "gen", stats: gen(2) });
    t.sock.push({ type: "gen", stats: gen(3) });
    d.resolve(detail([0, 1, 2]));
    await flush();
    const run = t.store.getState().run!;
    expect(run.detail.gens.map((g) => g.generation)).toEqual([0, 1, 2, 3]);
    expect(t.store.getState().runLoading).toBe(false);
    // Then live messages apply directly.
    t.sock.push({ type: "gen", stats: gen(4) });
    t.sock.push({ type: "eval", stats: { run_id: "r1", generation: 4, validation: { n: 5, completion: 0.4, progress: 0.6, tries: 0, always: 0, ever: 0 }, validation_trained: { n: 4, completion: 0.5, progress: 0.7, tries: 0, always: 0, ever: 0 }, validation_bins: [], practice_courses: [], test: null, test_courses: [], body: null, benchmark: null } });
    t.sock.push({ type: "run_update", run: summary({ generation: 5, last_checkpoint: 4, status: "paused" }) });
    const s = t.store.getState();
    expect(s.run!.detail.gens).toHaveLength(5);
    expect(s.run!.detail.evals).toHaveLength(1);
    expect(s.run!.detail.checkpoints).toEqual([0, 4]);
    expect(s.runs[0].status).toBe("paused");
  });

  it("re-syncs from RunDetail after a reconnect", async () => {
    const t = setup();
    t.sync.select("r1");
    t.detail.resolve(detail([0, 1]));
    await flush();
    // Socket drops; generations 2..4 are missed. On reconnect the server says hello again.
    const d2 = t.nextDetail();
    t.sock.push({ type: "hello", protocol_version: 1, threads: 8, active_run: summary({ generation: 5 }), active_search: null });
    t.sock.push({ type: "gen", stats: gen(5) });
    d2.resolve(detail([0, 1, 2, 3, 4], { checkpoints: [0, 4] }));
    await flush();
    const run = t.store.getState().run!;
    expect(run.detail.gens.map((g) => g.generation)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(run.detail.checkpoints).toEqual([0, 4]);
  });

  it("after a server restart, the re-fetched run replaces stale live state", async () => {
    const t = setup();
    t.sync.select("r1");
    t.detail.resolve(detail([1, 2, 3]));
    await flush();
    t.sock.push({ type: "gen", stats: gen(4) });
    t.sock.push({ type: "gen", stats: gen(5) });
    // Server crashes and comes back: run rolled back to checkpoint 3, stopped.
    const d2 = t.nextDetail();
    t.sock.push({ type: "hello", protocol_version: 1, threads: 8, active_run: null, active_search: null });
    d2.resolve(detail([1, 2, 3], { summary: summary({ generation: 3, status: "stopped", last_checkpoint: 3 }) }));
    await flush();
    const s = t.store.getState();
    expect(s.run!.detail.gens.map((g) => g.generation)).toEqual([1, 2, 3]);
    expect(s.run!.detail.summary.status).toBe("stopped");
    expect(s.runs.find((r) => r.id === "r1")!.status).toBe("stopped");
  });

  it("coalesces a burst of generations into one store update", async () => {
    const t = setup();
    t.sync.dispose();
    const sync = connectTrainSync(t.store, t.ws, () => t.backend, undefined, 40);
    sync.select("r1");
    t.detail.resolve(detail([1]));
    await flush();
    let updates = 0;
    const unsub = t.store.subscribe(() => updates++);
    for (let g = 2; g <= 21; g++) t.sock.push({ type: "gen", stats: gen(g) });
    expect(t.store.getState().run!.detail.gens).toHaveLength(1); // not yet
    await new Promise((r) => setTimeout(r, 80));
    expect(t.store.getState().run!.detail.gens).toHaveLength(21);
    expect(t.store.getState().runs[0].generation).toBe(21);
    expect(updates).toBe(1);
    // A status change is not delayed.
    t.sock.push({ type: "run_update", run: summary({ generation: 21, status: "paused" }) });
    expect(t.store.getState().run!.detail.summary.status).toBe("paused");
    unsub();
    sync.dispose();
  });

  it("ignores live messages for other runs except to update the list", async () => {
    const t = setup([summary(), summary({ id: "r2", created_at: 0, status: "stopped" })]);
    await t.sync.refreshRuns();
    t.sync.select("r1");
    t.detail.resolve(detail([0]));
    await flush();
    t.sock.push({ type: "gen", stats: gen(7, "r2") });
    expect(t.store.getState().run!.detail.gens).toHaveLength(1);
    // Generation numbers count generations completed: the list shows 7.
    expect(t.store.getState().runs.find((r) => r.id === "r2")!.generation).toBe(7);
  });

  it("starts a run, selects it when it appears, and reports start errors inline", async () => {
    const t = setup([]);
    const claimed: object[] = [];
    t.sync.dispose();
    const sync2 = connectTrainSync(t.store, t.ws, () => null, (m) => claimed.push(m));
    Object.assign(t, { sync: sync2 });
    expect(t.sync.start("rover", FALLBACK_TRAIN_DEFAULTS)).toBe(true);
    expect(t.sock.sent.at(-1)).toMatchObject({ type: "train_start", robot_id: "rover" });
    t.sock.push({ type: "error", message: "population must be even", request_id: null, issues: [{ severity: "error", target: { type: "config" }, message: "odd" }] });
    expect(t.store.getState().startError?.issues).toHaveLength(1);
    expect(claimed).toHaveLength(1); // so the shell does not also toast it
    expect(t.store.getState().startPending).toBeNull();
    t.sync.start("rover", FALLBACK_TRAIN_DEFAULTS);
    t.sock.push({ type: "run_update", run: summary({ id: "new" }) });
    expect(t.store.getState().selectedId).toBe("new");
    expect(t.store.getState().startError).toBeNull();
  });

  it("treats the server's list as authoritative and drops a selected run that is gone", async () => {
    const t = setup([summary({ id: "r2", created_at: 0, status: "stopped" })]);
    // We know r1 from earlier (e.g. before the server restarted).
    t.store.getState().set({ runs: [summary()] });
    t.sync.select("r1");
    t.detail.reject(new BackendError("No run", 404));
    await flush();
    t.nextDetail();
    await t.sync.refreshRuns();
    await flush();
    const s = t.store.getState();
    expect(s.runs.map((r) => r.id)).toEqual(["r2"]);
    // The gone brain is deselected; Train then picks one for the current robot.
    expect(s.selectedId).toBeNull();
  });

  it("stops the brain that is training, waits until it reports stopped, then starts the new one", async () => {
    const t = setup([summary({ id: "busy", status: "running" })]);
    await t.sync.refreshRuns();
    const p = t.sync.startReplacing("busy", "rover", FALLBACK_TRAIN_DEFAULTS);
    await flush();
    // Only the stop has been sent so far.
    expect(t.sock.sent.map((m) => m.type)).toEqual(["train_stop"]);
    t.sock.push({ type: "run_update", run: summary({ id: "busy", status: "stopped" }) });
    expect(await p).toBeNull();
    expect(t.sock.sent.map((m) => m.type)).toEqual(["train_stop", "train_start"]);
    // The old brain is still listed.
    expect(t.store.getState().runs.some((r) => r.id === "busy")).toBe(true);
  });

  it("leaves the start unsent and reports the error when the stop fails", async () => {
    const t = setup([summary({ id: "busy", status: "running" })]);
    await t.sync.refreshRuns();
    const p = t.sync.startReplacing("busy", "rover", FALLBACK_TRAIN_DEFAULTS);
    await flush();
    t.sock.push({ type: "error", message: "cannot stop", request_id: null, issues: [] });
    expect(await p).toBe("cannot stop");
    expect(t.sock.sent.map((m) => m.type)).toEqual(["train_stop"]);
  });

  it("trains a stopped brain more after stopping the other one", async () => {
    const t = setup([summary({ id: "busy", status: "paused" }), summary({ id: "old", status: "stopped", created_at: 0 })]);
    await t.sync.refreshRuns();
    const p = t.sync.resumeReplacing("busy", "old");
    await flush();
    t.sock.push({ type: "run_update", run: summary({ id: "busy", status: "stopped" }) });
    expect(await p).toBeNull();
    expect(t.sock.sent.at(-1)).toEqual({ type: "train_resume", run_id: "old" });
  });

  it("sends run controls and deletes runs", async () => {
    const t = setup();
    await t.sync.refreshRuns();
    t.sync.pause("r1");
    t.sync.unpause("r1");
    t.sync.stop("r1");
    t.sync.resume("r1");
    expect(t.sock.sent.map((m) => m.type)).toEqual(["train_pause", "train_unpause", "train_stop", "train_resume"]);
    expect(await t.sync.deleteRun("locked")).toBe("Run is training");
    expect(await t.sync.deleteRun("r1")).toBeNull();
    expect(t.store.getState().runs).toEqual([]);
  });
});

describe("changing a brain's settings", () => {
  it("puts the run the server answers in the store at once; an error carries its issues", async () => {
    const t = setup([summary({ status: "stopped" })]);
    await t.sync.refreshRuns();
    t.sync.select("r1");
    t.detail.resolve(detail([0, 1, 2], { summary: summary({ status: "stopped", generation: 2 }) }));
    await flush();
    const sent: unknown[] = [];
    const config = { ...FALLBACK_TRAIN_DEFAULTS, max_episode_secs: 60 };
    Object.assign(t.backend, {
      changeRunConfig: async (id: string, c: unknown) => {
        sent.push([id, c]);
        if (id === "body") throw new BackendError("This run is a body of a body search: change the search's settings instead.", 409);
        return detail([0, 1, 2], { summary: summary({ status: "stopped", generation: 2 }), config, config_changes: [2] });
      },
    });
    expect(await t.sync.changeConfig("r1", config)).toBeNull();
    expect(sent).toEqual([["r1", config]]);
    const run = t.store.getState().run!;
    expect(run.detail.config.max_episode_secs).toBe(60);
    expect(run.detail.config_changes).toEqual([2]);
    expect(await t.sync.changeConfig("body", config)).toEqual({ message: "This run is a body of a body search: change the search's settings instead.", issues: [] });
  });

  it("reads the run on screen again on a RunUpdate that changes nothing (another window changed its settings)", async () => {
    const t = setup([summary({ status: "stopped", generation: 2 })]);
    await t.sync.refreshRuns();
    t.sync.select("r1");
    t.detail.resolve(detail([0, 1, 2], { summary: summary({ status: "stopped", generation: 2 }) }));
    await flush();
    const again = t.nextDetail();
    t.sock.push({ type: "run_update", run: summary({ status: "stopped", generation: 2 }) });
    again.resolve(detail([0, 1, 2], { summary: summary({ status: "stopped", generation: 2 }), config: { ...FALLBACK_TRAIN_DEFAULTS, eval_tries: 3 } }));
    await flush();
    expect(t.store.getState().run!.detail.config.eval_tries).toBe(3);
    // An update that changes something is applied as it is, without a fetch.
    const none = t.nextDetail();
    t.sock.push({ type: "run_update", run: summary({ status: "running", generation: 2 }) });
    none.resolve(detail([], { config: { ...FALLBACK_TRAIN_DEFAULTS, eval_tries: 9 } }));
    await flush();
    expect(t.store.getState().run!.detail.config.eval_tries).toBe(3);
    expect(t.store.getState().run!.detail.summary.status).toBe("running");
  });

  it("reads the run on screen again when new settings took hold while it trains (the update carries other news too)", async () => {
    const t = setup([summary({ status: "running", generation: 2 })]);
    await t.sync.refreshRuns();
    t.sync.select("r1");
    t.detail.resolve(detail([0, 1, 2], { summary: summary({ status: "running", generation: 2 }) }));
    await flush();
    expect(t.store.getState().run!.detail.config_changes).toEqual([]);
    const again = t.nextDetail();
    const now = summary({ status: "running", generation: 3, settings_changes: 1 });
    t.sock.push({ type: "run_update", run: now });
    again.resolve(detail([0, 1, 2, 3], { summary: now, config_changes: [3] }));
    await flush();
    expect(t.store.getState().run!.detail.config_changes).toEqual([3]);
    expect(t.store.getState().run!.detail.summary.settings_changes).toBe(1);
    // The next update has the same count: applied as it is, without a fetch.
    const none = t.nextDetail();
    t.sock.push({ type: "run_update", run: summary({ status: "running", generation: 4, settings_changes: 1 }) });
    none.resolve(detail([], { config_changes: [] }));
    await flush();
    expect(t.store.getState().run!.detail.config_changes).toEqual([3]);
    expect(t.store.getState().run!.detail.summary.generation).toBe(4);
  });
});
