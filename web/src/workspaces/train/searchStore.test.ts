import { describe, expect, it } from "vitest";
import type { ClientMsg, SearchDetail, SearchInfo, ServerMsg } from "../../api/types";
import { BackendError } from "../../api/backend";
import { WsClient, type SocketLike } from "../../api/wsClient";
import type { Backend } from "../../api/backend";
import { presetRobots } from "../../api/presets";
import { FALLBACK_TRAIN_DEFAULTS } from "./configForm";
import { FALLBACK_SEARCH_DEFAULTS } from "./searchModel";
import { connectSearchSync, createSearchStore, nextBody } from "./searchStore";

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

const dog = presetRobots().find((r) => r.id === "dog") ?? presetRobots()[0];
const info = (p: Partial<SearchInfo> = {}): SearchInfo => ({
  id: "s1",
  robot_id: dog.id,
  robot_name: dog.name,
  status: "running",
  created_at: 10,
  learner: "evolution",
  round: 0,
  training: 0,
  bodies: 2,
  living: 2,
  best: null,
  best_completion: null,
  design_completion: null,
  courses: 32,
  robot_current: true,
  stop_at_round: null,
  evolving: true,
  ...p,
});
const detail = (i: SearchInfo, n = 32): SearchDetail => ({
  info: i,
  config: FALLBACK_TRAIN_DEFAULTS,
  design: dog,
  summary: {
    config: FALLBACK_SEARCH_DEFAULTS,
    round: i.round,
    best: i.best ?? 0,
    start_generation: 0,
    round_end: 0,
    evolving: true,
    variants: [0, 1].map((id) => ({
      id,
      parent: id === 0 ? null : 0,
      born: 0,
      changes: id === 0 ? [] : [{ type: "remove" as const, part: 3 }],
      retired: null,
      removed: false,
      restored: null,
      generations: 50 * i.round,
      stats: { mass: 1, width: 1, height: 1, power: 1, change: 0 },
      parts: 9,
      joints: 8,
      sensors: 3,
      scores: i.round ? [{ round: 1, generations: 50, rank: id + 1, score: { n, completion: 0.5, progress: 0.5, tries: 9, always: 0.4, ever: 0.6 } }] : [],
    })),
  },
  bodies: [0, 1].map((variant) => ({ variant, run_id: `s1-body${variant}`, robot: dog })),
});

const flush = () => new Promise((r) => setTimeout(r, 0));

function setup(list: SearchInfo[] = []) {
  const sock = new FakeSocket();
  const ws = new WsClient({ factory: () => sock });
  ws.connect();
  sock.onopen?.({});
  const details = new Map<string, SearchDetail>();
  let fetches = 0;
  const backend = {
    kind: "server",
    listSearches: async () => list,
    getSearch: async (id: string) => {
      fetches++;
      return details.get(id)!;
    },
    searchDefaults: async () => ({ ...FALLBACK_SEARCH_DEFAULTS, variants: 8 }),
    deleteSearch: async (id: string) => {
      list = list.filter((s) => s.id !== id);
    },
    revertBody: async (id: string, body: number) => {
      reverts.push([id, body]);
      if (refuse) throw new Error(refuse);
      return details.get(id)!;
    },
  } as unknown as Backend;
  const reverts: Array<[string, number]> = [];
  let refuse: string | null = null;
  const store = createSearchStore();
  const selected: Array<string | null> = [];
  let started = 0;
  let refreshed = 0;
  const sync = connectSearchSync(store, ws, () => backend, { selectRun: (id) => selected.push(id), onStarted: () => started++, refreshRun: () => refreshed++ });
  return { sock, store, sync, backend, details, selected, reverts, refuseWith: (m: string | null) => (refuse = m), get fetches() {
    return fetches;
  }, get started() {
    return started;
  }, get refreshed() {
    return refreshed;
  } };
}

describe("search sync", () => {
  it("starts a search, then selects it and shows its design's run when it appears", async () => {
    const t = setup();
    expect(t.sync.start(dog.id, { ...FALLBACK_TRAIN_DEFAULTS, body: { range: 0.3 } as never }, FALLBACK_SEARCH_DEFAULTS, 4)).toBe(true);
    const sent = t.sock.sent.at(-1)!;
    expect(sent.type).toBe("search_start");
    // A search never also tunes the body.
    expect(sent.type === "search_start" && sent.config?.body).toBeNull();
    expect(sent.type === "search_start" && sent.rounds).toBe(4);
    t.details.set("s1", detail(info()));
    t.sock.push({ type: "search_update", search: info() });
    await flush();
    expect(t.started).toBe(1);
    expect(t.store.getState().selected).toBe("s1");
    expect(t.store.getState().body).toBe(0);
    expect(t.selected.at(-1)).toBe("s1-body0");
  });

  it("starts a search from the robot's brain without training settings", () => {
    const t = setup();
    expect(t.sync.start(dog.id, null, FALLBACK_SEARCH_DEFAULTS, null)).toBe(true);
    const sent = t.sock.sent.at(-1)!;
    expect(sent).toEqual({ type: "search_start", robot_id: dog.id, config: null, search: FALLBACK_SEARCH_DEFAULTS, rounds: null });
    expect(t.store.getState().pending?.robotId).toBe(dog.id);
  });

  it("shows the server's refusal of a start from a brain", () => {
    const t = setup();
    t.sync.start(dog.id, null, FALLBACK_SEARCH_DEFAULTS, null);
    t.sock.push({ type: "error", message: "Robot \"dog\"'s brain tunes its body's proportions; a body search cannot start from it", request_id: null, issues: [] });
    expect(t.store.getState().pending).toBeNull();
    expect(t.store.getState().startError?.message).toMatch(/tunes its body/);
  });

  it("fetches the family tree again when a round completes, and learns the set's size", async () => {
    const t = setup([info()]);
    t.details.set("s1", detail(info()));
    await t.sync.refresh();
    t.sync.select("s1");
    await flush();
    const before = t.fetches;
    // Moving on to another body only updates the header.
    t.sock.push({ type: "search_update", search: info({ training: 1 }) });
    await new Promise((r) => setTimeout(r, 200));
    expect(t.fetches).toBe(before);
    expect(t.store.getState().detail?.info.training).toBe(1);
    const done = info({ round: 1, training: null, best: 1, best_completion: 0.6, design_completion: 0.5 });
    t.details.set("s1", detail(done));
    t.sock.push({ type: "search_update", search: done });
    await new Promise((r) => setTimeout(r, 200));
    expect(t.fetches).toBe(before + 1);
    expect(t.store.getState().detail?.summary.round).toBe(1);
    expect(t.store.getState().sizes.s1).toBe(32);
  });

  it("lists the active search from Hello, loads defaults, and forgets a deleted search", async () => {
    const t = setup([info({ status: "stopped" })]);
    t.sock.push({ type: "hello", protocol_version: 2, threads: 8, active_run: null, active_search: info({ id: "s2", created_at: 20 }) });
    expect(t.store.getState().searches.map((s) => s.id)).toContain("s2");
    await t.sync.loadDefaults();
    expect(t.store.getState().defaults?.variants).toBe(8);
    await t.sync.refresh();
    t.details.set("s1", detail(info({ status: "stopped" })));
    t.sync.select("s1");
    await flush();
    expect(await t.sync.deleteSearch("s1")).toBeNull();
    expect(t.store.getState().selected).toBeNull();
    expect(t.selected.at(-1)).toBeNull();
    expect(t.store.getState().searches.some((s) => s.id === "s1")).toBe(false);
  });

  it("keeps a search announced while an older list was in flight, and its selection", async () => {
    const t = setup([]);
    t.details.set("s1", detail(info()));
    const listing = t.sync.refresh(); // answers with the list from before the search existed
    t.sync.start(dog.id, FALLBACK_TRAIN_DEFAULTS, FALLBACK_SEARCH_DEFAULTS, null);
    t.sock.push({ type: "search_update", search: info() });
    await listing;
    await flush();
    expect(t.store.getState().searches.map((s) => s.id)).toEqual(["s1"]);
    expect(t.store.getState().selected).toBe("s1");
  });

  it("reverts to a body: shows the search as the server answers, with that body chosen, or says why not", async () => {
    const stopped = info({ status: "stopped", round: 2, training: null, best: 0 });
    const t = setup([stopped]);
    t.details.set("s1", detail(stopped));
    await t.sync.refresh();
    t.sync.select("s1");
    await flush();
    t.sync.showBody(0);
    // The server's answer: body 1 lives on, reverted to after round 2, nothing else changed here.
    const after = detail({ ...stopped, living: 2 });
    after.summary.variants[1] = { ...after.summary.variants[1], restored: 2 };
    t.details.set("s1", after);
    const fetches = t.fetches;
    expect(await t.sync.revert("s1", 1)).toBeNull();
    expect(t.reverts).toEqual([["s1", 1]]);
    expect(t.fetches).toBe(fetches);
    expect(t.store.getState().detail?.summary.variants[1].restored).toBe(2);
    expect(t.store.getState().body).toBe(1);
    expect(t.selected.at(-1)).toBe("s1-body1");
    t.refuseWith("Stop the body search before reverting it to a body.");
    expect(await t.sync.revert("s1", 1)).toMatch(/Stop the body search/);
    expect(t.store.getState().detail?.summary.variants[1].restored).toBe(2);
  });

  it("switches Body search on or off for a search, and shows the change without fetching again", async () => {
    const t = setup([info()]);
    t.details.set("s1", detail(info()));
    await t.sync.refresh();
    t.sync.select("s1");
    await flush();
    expect(t.sync.evolve("s1", false)).toBe(true);
    expect(t.sock.sent.at(-1)).toEqual({ type: "search_evolve", search_id: "s1", on: false });
    const before = t.fetches;
    t.sock.push({ type: "search_update", search: info({ evolving: false }) });
    expect(t.store.getState().searches[0].evolving).toBe(false);
    expect(t.store.getState().detail?.info.evolving).toBe(false);
    expect(t.store.getState().detail?.summary.evolving).toBe(false);
    await new Promise((r) => setTimeout(r, 200));
    expect(t.fetches).toBe(before);
  });

  it("reports a refused start", () => {
    const t = setup();
    t.sync.start(dog.id, FALLBACK_TRAIN_DEFAULTS, FALLBACK_SEARCH_DEFAULTS, null);
    t.sock.push({ type: "error", message: "Run r1 is running; stop it before starting a body search", request_id: null, issues: [] });
    expect(t.store.getState().pending).toBeNull();
    expect(t.store.getState().startError?.message).toMatch(/stop it/);
  });
});

describe("Live in a search", () => {
  const open = async (i: SearchInfo) => {
    const t = setup([i]);
    t.details.set("s1", detail(i));
    await t.sync.refresh();
    t.sync.select("s1");
    await flush();
    return t;
  };

  it("opens a running search on the body in training, live", async () => {
    const t = await open(info({ training: 1 }));
    expect(t.store.getState().body).toBe(1);
    expect(t.store.getState().live).toBe(true);
    expect(t.selected.at(-1)).toBe("s1-body1");
    expect(nextBody(t.store.getState())).toBeNull();
  });

  it("moves on with the search from body to body", async () => {
    const t = await open(info({ training: 0 }));
    expect(t.store.getState().body).toBe(0);
    // Between two bodies there is nothing to move on to.
    t.sock.push({ type: "search_update", search: info({ training: null }) });
    expect(nextBody(t.store.getState())).toBeNull();
    expect(t.sync.followTraining()).toBe(false);
    t.sock.push({ type: "search_update", search: info({ training: 1 }) });
    expect(nextBody(t.store.getState())).toBe(1);
    expect(t.sync.followTraining()).toBe(true);
    expect(t.store.getState().body).toBe(1);
    expect(t.store.getState().live).toBe(true);
    expect(t.selected.at(-1)).toBe("s1-body1");
  });

  it("holds a body chosen by hand until Live is turned on again", async () => {
    const t = await open(info({ training: 1 }));
    t.sync.showBody(0);
    expect(t.store.getState().body).toBe(0);
    expect(t.store.getState().live).toBe(false);
    expect(nextBody(t.store.getState())).toBeNull();
    expect(t.sync.followTraining()).toBe(false);
    expect(t.store.getState().body).toBe(0);
    t.sync.setLive(true);
    expect(nextBody(t.store.getState())).toBe(1);
    // Choosing the body in training by hand is going live.
    t.sync.setLive(false);
    t.sync.showBody(1);
    expect(t.store.getState().live).toBe(true);
  });

  it("opens a stopped search on its best body, not live, and goes live when it is resumed", async () => {
    const stopped = info({ status: "stopped", round: 1, training: null, best: 1, best_completion: 0.6, design_completion: 0.5 });
    const t = await open(stopped);
    expect(t.store.getState().body).toBe(1);
    expect(t.store.getState().live).toBe(false);
    const resumed = { ...stopped, status: "running" as const, training: 0 };
    t.details.set("s1", detail(resumed));
    t.sock.push({ type: "search_update", search: resumed });
    expect(t.store.getState().live).toBe(true);
    expect(nextBody(t.store.getState())).toBe(0);
    // The family tree fetched again keeps the body on screen and Live.
    await new Promise((r) => setTimeout(r, 200));
    expect(t.store.getState().body).toBe(1);
    expect(t.store.getState().live).toBe(true);
  });

  it("opens a running search live when it reports while its family tree is still on the way", async () => {
    const i = info({ training: 1 });
    const t = setup([i]);
    t.details.set("s1", detail(i));
    await t.sync.refresh();
    // The server is slow to answer: every request for the tree waits.
    const waiting: Array<() => void> = [];
    (t.backend as unknown as { getSearch(id: string): Promise<SearchDetail> }).getSearch = (id) => new Promise((res) => waiting.push(() => res(t.details.get(id)!)));
    t.sync.select("s1");
    // Meanwhile the search reports (it entered a body): the tree is asked for again, and that request is the one shown.
    t.sock.push({ type: "search_update", search: info({ training: 1, living: 3 }) });
    await new Promise((r) => setTimeout(r, 200));
    expect(waiting.length).toBe(2);
    for (const w of waiting) w();
    await flush();
    expect(t.store.getState().body).toBe(1);
    expect(t.store.getState().live).toBe(true);
    expect(t.selected.at(-1)).toBe("s1-body1");
  });

  it("does not move on to a body the loaded family tree does not have yet", async () => {
    const t = await open(info({ training: 0 }));
    t.sock.push({ type: "search_update", search: info({ training: 7 }) });
    expect(nextBody(t.store.getState())).toBeNull();
  });
});

describe("changing a search's settings", () => {
  it("shows the search as the server answers at once and reads the body on screen again; an error carries its issues", async () => {
    const t = setup([info({ status: "running", training: 1 })]);
    await t.sync.refresh();
    t.details.set("s1", detail(info({ status: "running", training: 1 })));
    t.sync.select("s1");
    await flush();
    const sent: unknown[] = [];
    const answer = detail(info({ status: "running", training: 1 }));
    answer.summary = { ...answer.summary, config: { ...FALLBACK_SEARCH_DEFAULTS, stage_generations: 80 } };
    Object.assign(t.backend, {
      changeSearchConfig: async (id: string, settings: unknown) => {
        sent.push([id, settings]);
        if (id === "bad") throw new BackendError("The body search settings are not valid.", 400, [{ severity: "error", target: { type: "config" }, message: "The seed cannot be changed once training has started. Reset the brain to train with another." }]);
        return answer;
      },
    });
    const settings = { train: FALLBACK_TRAIN_DEFAULTS, search: answer.summary.config };
    expect(await t.sync.changeConfig("s1", settings)).toBeNull();
    expect(sent).toEqual([["s1", settings]]);
    expect(t.store.getState().detail?.summary.config.stage_generations).toBe(80);
    expect(t.refreshed).toBe(1);
    const err = await t.sync.changeConfig("bad", settings);
    expect(err?.message).toMatch(/not valid/);
    expect(err?.issues[0].message).toMatch(/seed/);
  });

  it("reads the detail again on an update that changes nothing (another window changed the settings)", async () => {
    const i = info({ status: "running", training: 1 });
    const t = setup([i]);
    await t.sync.refresh();
    t.details.set("s1", detail(i));
    t.sync.select("s1");
    await flush();
    const before = t.fetches;
    t.sock.push({ type: "search_update", search: { ...i } });
    await new Promise((r) => setTimeout(r, 200));
    expect(t.fetches).toBe(before + 1);
    expect(t.refreshed).toBe(1);
  });
});
