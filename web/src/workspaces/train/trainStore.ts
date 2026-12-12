// Train workspace state: the runs list, the selected run's full data, the
// "New run" flow, and the live sync that applies Gen / Eval / RunUpdate /
// Hello messages and re-fetches RunDetail on (re)connect. The sync is
// framework-free and takes its transport and backend as arguments so it can
// be tested with a fake socket.
import { createStore, type StoreApi } from "zustand/vanilla";
import { useStore } from "zustand";
import type { ClientMsg, Issue, RunDetail, RunSummary, ServerMsg, TrainConfig } from "../../api/types";
import type { Backend, BackendError } from "../../api/backend";
import { applyEval, applyGen, applyRunUpdate, mergeDetail, sortRuns, upsertSummary, type RunData } from "./runModel";
import { sameValue } from "./settingsChange";

export interface StartError {
  message: string;
  issues: Issue[];
}

export interface TrainState {
  runs: RunSummary[];
  runsLoaded: boolean;
  runsError: string | null;
  selectedId: string | null;
  run: RunData | null;
  runLoading: boolean;
  runError: string | null;
  /**
   * A settings dialog over the screen: to start training ("train") or a body
   * search ("search"), or to change the settings of the robot's training
   * ("change"); "run" = none.
   */
  panel: "run" | "train" | "search" | "change";
  defaults: TrainConfig | null;
  defaultsFromServer: boolean;
  /** Set between sending TrainStart and seeing the new run (or an error). */
  startPending: { robotId: string; at: number; knownIds: string[] } | null;
  startError: StartError | null;
  /** Shared chart hover position (generation), null when not hovering. */
  hoverGen: number | null;
  set(p: Partial<TrainState>): void;
}

export type TrainStore = StoreApi<TrainState>;

export function createTrainStore(): TrainStore {
  return createStore<TrainState>()((set) => ({
    runs: [],
    runsLoaded: false,
    runsError: null,
    selectedId: null,
    run: null,
    runLoading: false,
    runError: null,
    panel: "run",
    defaults: null,
    defaultsFromServer: false,
    startPending: null,
    startError: null,
    hoverGen: null,
    set: (p) => set(p),
  }));
}

export interface SyncTransport {
  send(msg: ClientMsg): boolean;
  on<T extends ServerMsg["type"]>(type: T, fn: (m: Extract<ServerMsg, { type: T }>) => void): () => void;
}

type LiveMsg = Extract<ServerMsg, { type: "gen" | "eval" | "run_update" }>;

/**
 * Wires a store to the socket and the REST backend. Returns an object with the
 * user actions and a `dispose`.
 */
export function connectTrainSync(
  store: TrainStore,
  t: SyncTransport,
  getBackend: () => Backend | null,
  onStartError?: (msg: object) => void,
  /** Coalesce live Gen/Eval messages into one update per this many ms (0 = apply each at once). */
  batchMs = 0,
) {
  // Live messages for the selected run that arrive while its detail is being
  // fetched for the first time; applied after the fetch.
  let buffer: LiveMsg[] = [];
  let fetchSeq = 0;
  /** Run whose RunDetail is being fetched (live messages for it are buffered). */
  let fetching: string | null = null;
  let listing = 0;
  let liveDuringList = new Set<string>();
  const get = store.getState;
  const set = (p: Partial<TrainState>) => store.setState(p);

  /** Apply live messages to a draft of the state, then commit once. */
  const commit = (msgs: LiveMsg[]) => {
    if (!msgs.length) return;
    let runs = get().runs;
    let run = get().run;
    const selectedId = get().selectedId;
    for (const m of msgs) {
      if (m.type === "run_update") {
        runs = upsertSummary(runs, m.run);
        if (listing > 0) liveDuringList.add(m.run.id);
      }
      const runId = m.type === "run_update" ? m.run.id : m.stats.run_id;
      if (runId !== selectedId) {
        // Keep the list's generation counter roughly live for other runs too.
        if (m.type === "gen") {
          const r = runs.find((x) => x.id === runId);
          if (r && m.stats.generation > r.generation) runs = upsertSummary(runs, { ...r, generation: m.stats.generation, elapsed_secs: m.stats.elapsed_secs, difficulty: m.stats.difficulty });
        }
        continue;
      }
      // While RunDetail is being (re)fetched, keep the message to re-apply on top of it.
      if (fetching === runId) buffer.push(m);
      if (!run || run.detail.summary.id !== runId) continue;
      run = m.type === "gen" ? applyGen(run, m.stats) : m.type === "eval" ? applyEval(run, m.stats) : applyRunUpdate(run, m.run);
      if (m.type === "gen") {
        // Mirror the newest numbers into the list entry.
        const r = runs.find((x) => x.id === runId);
        const sm = run.detail.summary;
        if (r) runs = upsertSummary(runs, { ...r, generation: sm.generation, elapsed_secs: sm.elapsed_secs, difficulty: sm.difficulty });
      }
    }
    const patch: Partial<TrainState> = {};
    if (runs !== get().runs) patch.runs = runs;
    if (run !== get().run) patch.run = run;
    if (patch.runs || patch.run) set(patch);
  };

  // Generations can arrive several times a second: coalesce Gen/Eval into one
  // store update per `batchMs` (RunUpdates, which change status, go at once).
  let queue: LiveMsg[] = [];
  let timer: ReturnType<typeof setTimeout> | null = null;
  const flush = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    const q = queue;
    queue = [];
    commit(q);
  };
  const applyLive = (m: LiveMsg) => {
    if (batchMs <= 0 || m.type === "run_update") {
      flush();
      commit([m]);
      return;
    }
    queue.push(m);
    if (!timer) timer = setTimeout(flush, batchMs);
  };

  const refreshRuns = async () => {
    const b = getBackend();
    if (!b) return;
    // The server's list is authoritative, except for runs announced live
    // while the request was in flight.
    liveDuringList = new Set();
    listing++;
    try {
      const runs = await b.listRuns();
      let merged = sortRuns(runs);
      for (const r of get().runs) if (liveDuringList.has(r.id) && !merged.some((x) => x.id === r.id)) merged = upsertSummary(merged, r);
      set({ runs: merged, runsLoaded: true, runsError: null });
    } catch (e) {
      set({ runsLoaded: true, runsError: (e as Error).message });
    } finally {
      listing--;
    }
  };

  const loadRun = async (id: string) => {
    const b = getBackend();
    if (!b || b.kind !== "server") return;
    const seq = ++fetchSeq;
    fetching = id;
    buffer = []; // anything older is already in the detail we are about to fetch
    const had = get().run?.detail.summary.id === id;
    set({ runLoading: !had, runError: null });
    let detail: RunDetail;
    try {
      detail = await b.getRun(id);
    } catch (e) {
      if (seq !== fetchSeq || get().selectedId !== id) return;
      fetching = null;
      if ((e as BackendError).status === 404) {
        // The run is gone (deleted elsewhere, or the server lost it).
        const runs = get().runs.filter((r) => r.id !== id);
        set({ runs, selectedId: null, run: null, runLoading: false, runError: null });
        return;
      }
      set({ runLoading: false, runError: (e as Error).message });
      return;
    }
    if (seq !== fetchSeq || get().selectedId !== id) return;
    flush();
    fetching = null;
    let data = mergeDetail(get().run, detail);
    const pending = buffer.filter((m) => (m.type === "run_update" ? m.run.id : m.stats.run_id) === id);
    buffer = [];
    for (const m of pending) data = m.type === "gen" ? applyGen(data, m.stats) : m.type === "eval" ? applyEval(data, m.stats) : applyRunUpdate(data, m.run);
    set({ run: data, runLoading: false, runError: null, runs: upsertSummary(get().runs, data.detail.summary) });
  };

  const select = (id: string | null) => {
    // Selecting never changes which panel is open (the user may be filling in
    // New run while the list auto-selects); clicking a run does that itself.
    if (id === get().selectedId && get().run) return;
    buffer = [];
    set({ selectedId: id, run: null, runError: null, hoverGen: null });
    if (id) void loadRun(id);
  };

  const loadDefaults = async (fallback: TrainConfig) => {
    const b = getBackend();
    if (b && b.kind === "server") {
      try {
        const d = await b.trainDefaults();
        set({ defaults: d, defaultsFromServer: true });
        return;
      } catch {
        /* fall through */
      }
    }
    if (!get().defaults) set({ defaults: fallback, defaultsFromServer: false });
  };

  /** (Re)connected: refresh the list and re-sync the selected run. */
  const resync = () => {
    void refreshRuns();
    const id = get().selectedId;
    if (id) void loadRun(id);
  };

  const unsub = [
    t.on("gen", applyLive),
    t.on("eval", applyLive),
    t.on("run_update", (m) => {
      // The settings of the run on screen changed (protocol.rs, "Changing the
      // settings"): read its detail again. Either new settings took hold,
      // which the summary counts, or the update changes nothing in the
      // summary, which says that new settings were asked for.
      flush();
      const cur = get().run?.detail.summary;
      const settingsChanged =
        !!cur && cur.id === m.run.id && get().selectedId === m.run.id && (cur.settings_changes !== m.run.settings_changes || sameValue(cur, m.run));
      applyLive(m);
      if (settingsChanged) void loadRun(m.run.id);
      const sp = get().startPending;
      if (sp && m.run.robot_id === sp.robotId && !sp.knownIds.includes(m.run.id)) {
        set({ startPending: null, startError: null, panel: "run" });
        select(m.run.id);
      }
    }),
    t.on("hello", (m) => {
      if (m.active_run) {
        set({ runs: upsertSummary(get().runs, m.active_run) });
      }
      resync();
    }),
    t.on("error", (m) => {
      if (m.request_id !== null || !get().startPending) return;
      onStartError?.(m);
      set({ startPending: null, startError: { message: m.message, issues: m.issues } });
    }),
  ];

  const send = (msg: ClientMsg) => t.send(msg);

  /**
   * Stop a brain that is training (or paused) and wait until the server
   * reports it stopped. Resolves null when stopped, else an error message
   * (a server error, a lost connection, or no answer in time).
   */
  const stopAndWait = (runId: string, timeoutMs = 20_000): Promise<string | null> =>
    new Promise((resolve) => {
      const isStopped = () => get().runs.find((r) => r.id === runId)?.status === "stopped";
      if (isStopped()) return resolve(null);
      let done = false;
      const finish = (v: string | null) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        unsubStore();
        offErr();
        resolve(v);
      };
      const unsubStore = store.subscribe(() => isStopped() && finish(null));
      const offErr = t.on("error", (m) => m.request_id === null && finish(m.message));
      const timer = setTimeout(() => finish("The other brain did not stop in time. Try again."), timeoutMs);
      if (!send({ type: "train_stop", run_id: runId })) finish("Not connected to the server.");
    });

  return {
    refreshRuns,
    loadRun,
    select,
    loadDefaults,
    resync,
    start(robotId: string, config: TrainConfig): boolean {
      set({ startError: null });
      const ok = send({ type: "train_start", robot_id: robotId, config });
      if (!ok) {
        set({ startError: { message: "Not connected to the server.", issues: [] } });
        return false;
      }
      set({ startPending: { robotId, at: Date.now(), knownIds: get().runs.map((r) => r.id) } });
      return true;
    },
    pause: (runId: string) => send({ type: "train_pause", run_id: runId }),
    unpause: (runId: string) => send({ type: "train_unpause", run_id: runId }),
    stop: (runId: string) => send({ type: "train_stop", run_id: runId }),
    resume: (runId: string) => send({ type: "train_resume", run_id: runId }),
    stopAndWait,
    /**
     * Only one brain trains at a time: stop `otherId` (if given), wait for it,
     * then start. Resolves null once the start is sent, else the error (the
     * caller keeps its dialog open and shows it).
     */
    async startReplacing(otherId: string | null, robotId: string, config: TrainConfig): Promise<string | null> {
      if (otherId) {
        const err = await stopAndWait(otherId);
        if (err) return err;
      }
      return this.start(robotId, config) ? null : (get().startError?.message ?? "Not connected to the server.");
    },
    /** Train a stopped brain more, stopping `otherId` first (see startReplacing). */
    async resumeReplacing(otherId: string | null, runId: string): Promise<string | null> {
      if (otherId && otherId !== runId) {
        const err = await stopAndWait(otherId);
        if (err) return err;
      }
      return send({ type: "train_resume", run_id: runId }) ? null : "Not connected to the server.";
    },
    /**
     * Score a stopped brain on the standard test. Resolves null once the
     * list (and the shown brain) carry the result, else the error message.
     */
    async measureBenchmark(runId: string): Promise<string | null> {
      const b = getBackend();
      if (!b) return "No backend.";
      let summary: RunSummary;
      try {
        summary = await b.benchmarkRun(runId);
      } catch (e) {
        return (e as Error).message;
      }
      const run = get().run;
      set({ runs: upsertSummary(get().runs, summary), ...(run && run.detail.summary.id === summary.id ? { run: applyRunUpdate(run, summary) } : {}) });
      return null;
    },
    /**
     * Change the settings of a brain without a search (`PUT /runs/{id}/config`).
     * The run as the server answers is put in the store, so the new settings
     * show at once. Null when done, else the message and the issues.
     */
    async changeConfig(runId: string, config: TrainConfig): Promise<StartError | null> {
      const b = getBackend();
      if (!b) return { message: "No backend.", issues: [] };
      let detail: RunDetail;
      try {
        detail = await b.changeRunConfig(runId, config);
      } catch (e) {
        return { message: (e as Error).message, issues: (e as BackendError).issues ?? [] };
      }
      flush();
      const run = get().run;
      set({ runs: upsertSummary(get().runs, detail.summary), ...(get().selectedId === runId ? { run: mergeDetail(run, detail) } : {}) });
      return null;
    },
    async deleteRun(runId: string): Promise<string | null> {
      const b = getBackend();
      if (!b) return "No backend.";
      try {
        await b.deleteRun(runId);
      } catch (e) {
        return (e as Error).message;
      }
      const runs = get().runs.filter((r) => r.id !== runId);
      set({ runs });
      if (get().selectedId === runId) select(null);
      // The server does not announce deletions: the list is fetched again.
      await refreshRuns();
      return null;
    },
    dispose() {
      if (timer) clearTimeout(timer);
      for (const u of unsub) u();
    },
  };
}

export type TrainSync = ReturnType<typeof connectTrainSync>;

// ---------------------------------------------------------------- app singleton

export const trainStore = createTrainStore();
export function useTrain<T>(selector: (s: TrainState) => T): T {
  return useStore(trainStore, selector);
}

let sync: TrainSync | null = null;
/** The app-wide sync, created on first use and kept for the page's lifetime. */
export function trainSync(make: () => TrainSync): TrainSync {
  if (!sync) sync = make();
  return sync;
}

/**
 * The ordinary run that is currently training or paused, if any (one at a
 * time). A body search's runs are left out: while a search trains, the search
 * is the one thing training (see `activeSearch`).
 */
export const activeRun = (runs: RunSummary[]): RunSummary | undefined => runs.find((r) => !r.search && (r.status === "running" || r.status === "paused"));

