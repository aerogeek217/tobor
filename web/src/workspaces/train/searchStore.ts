// Body searches: the list, the selected search's detail (its bodies and
// comparisons), the chosen body, starting one, and the live sync that applies
// SearchUpdate / Hello. Like trainStore, the sync is framework-free and takes
// its transport and backend as arguments so it can be tested with a fake
// socket. A body of a search is an ordinary run: choosing a body selects its
// run in the train store, so the usual arena, replays and charts show it.
import { createStore, type StoreApi } from "zustand/vanilla";
import { useStore } from "zustand";
import type { AdoptResponse, BodySearchConfig, Issue, SearchDetail, SearchInfo, SearchSettings, TrainConfig } from "../../api/types";
import type { Backend, BackendError } from "../../api/backend";
import type { SyncTransport } from "./trainStore";
import { FALLBACK_SEARCH_DEFAULTS, bodyToFollow, copySearch, searchSetSize } from "./searchModel";
import { sameValue } from "./settingsChange";

export interface SearchState {
  searches: SearchInfo[];
  loaded: boolean;
  error: string | null;
  /** The search shown on the Train tab; null = an ordinary brain is shown. */
  selected: string | null;
  detail: SearchDetail | null;
  detailLoading: boolean;
  detailError: string | null;
  /** The body chosen in the selected search. */
  body: number | null;
  /**
   * Live: the body on screen is the one in training, and the view moves on
   * with the search. Off once another body is chosen by hand.
   */
  live: boolean;
  /** Validation set size per search id, learned from its detail (for leads in courses). */
  sizes: Record<string, number>;
  defaults: BodySearchConfig | null;
  defaultsFromServer: boolean;
  /** Set between sending SearchStart and seeing the new search (or an error). */
  pending: { robotId: string; knownIds: string[] } | null;
  startError: { message: string; issues: Issue[] } | null;
  set(p: Partial<SearchState>): void;
}

export type SearchStore = StoreApi<SearchState>;

export function createSearchStore(): SearchStore {
  return createStore<SearchState>()((set) => ({
    searches: [],
    loaded: false,
    error: null,
    selected: null,
    detail: null,
    detailLoading: false,
    detailError: null,
    body: null,
    live: false,
    sizes: {},
    defaults: null,
    defaultsFromServer: false,
    pending: null,
    startError: null,
    set: (p) => set(p),
  }));
}

/** With Live on: the body the selected search has moved on to, if it is not the one on screen. */
export function nextBody(s: Pick<SearchState, "live" | "selected" | "detail" | "body" | "searches">): number | null {
  if (s.selected === null || !s.detail) return null;
  const info = s.searches.find((x) => x.id === s.selected) ?? s.detail.info;
  return bodyToFollow({ live: s.live, shown: s.body, info, known: s.detail.bodies.map((b) => b.variant) });
}

export function upsertSearch(list: SearchInfo[], s: SearchInfo): SearchInfo[] {
  const i = list.findIndex((x) => x.id === s.id);
  const out = i >= 0 ? list.map((x, k) => (k === i ? s : x)) : [...list, s];
  return out.sort((a, b) => b.created_at - a.created_at);
}

export interface SearchSyncHooks {
  /** Show a run in the arena (the train store's selection); null = nothing. */
  selectRun(runId: string | null): void;
  /** A search the user started has appeared: close the settings dialog and show it. */
  onStarted?(info: SearchInfo): void;
  /** An error message the start answered with was handled here. */
  onStartError?(msg: object): void;
  /** Read the run on screen again (its settings changed with its search's). */
  refreshRun?(): void;
}

export function connectSearchSync(store: SearchStore, t: SyncTransport, getBackend: () => Backend | null, hooks: SearchSyncHooks) {
  const get = store.getState;
  const set = (p: Partial<SearchState>) => store.setState(p);
  let detailSeq = 0;
  let listing = 0;
  let liveDuring = new Set<string>();
  let reloadTimer: ReturnType<typeof setTimeout> | null = null;

  const learnSize = (d: SearchDetail) => {
    const n = searchSetSize(d.summary);
    if (n !== null && get().sizes[d.info.id] !== n) set({ sizes: { ...get().sizes, [d.info.id]: n } });
  };

  const refresh = async () => {
    const b = getBackend();
    if (!b || b.kind !== "server") return;
    // The server's list is authoritative, except for searches announced live while it was in flight.
    liveDuring = new Set();
    listing++;
    try {
      const list = await b.listSearches();
      let merged = list.slice();
      for (const s of get().searches) if (liveDuring.has(s.id) && !merged.some((x) => x.id === s.id)) merged.push(s);
      set({ searches: merged.sort((a, b) => b.created_at - a.created_at), loaded: true, error: null });
    } catch (e) {
      set({ loaded: true, error: (e as Error).message });
    } finally {
      listing--;
    }
  };

  /** Fetch a search's detail only to learn its set size (for the list's lead in courses). */
  const loadSize = async (id: string) => {
    const b = getBackend();
    if (!b || b.kind !== "server" || get().sizes[id] !== undefined) return;
    try {
      learnSize(await b.getSearch(id));
    } catch {
      /* the entry then shows the lead without a number */
    }
  };

  /**
   * Show a body. Chosen by hand (no `live`), Live stays on only when it is
   * the body in training: any other body is held until Live is turned on.
   */
  const showBody = (id: number | null, live?: boolean) => {
    const d = get().detail;
    const body = d && id !== null ? d.bodies.find((b) => b.variant === id) : undefined;
    const info = get().searches.find((s) => s.id === get().selected) ?? d?.info;
    const inTraining = !!body && !!info && info.status !== "stopped" && info.training === id;
    set({ body: body ? id : null, live: !!body && (live ?? inTraining) });
    hooks.selectRun(body ? body.run_id : null);
  };

  const loadDetail = async (id: string, keepBody = true) => {
    const b = getBackend();
    if (!b || b.kind !== "server") return;
    const seq = ++detailSeq;
    const had = get().detail?.info.id === id;
    set({ detailLoading: !had, detailError: null });
    try {
      const d = await b.getSearch(id);
      if (seq !== detailSeq || get().selected !== id) return;
      learnSize(d);
      // The first detail of a search since it was selected opens it, whichever
      // request brought it: an update that arrives while the first request is
      // on its way asks again, and that later request is the one shown.
      const opening = !keepBody || get().detail?.info.id !== id;
      set({ detail: d, detailLoading: false, searches: upsertSearch(get().searches, d.info) });
      const cur = get().body;
      const keep = !opening && cur !== null && d.bodies.some((x) => x.variant === cur);
      // A search just opened is live while it searches: it shows the body
      // in training. Not searching (or between two bodies): its best body.
      const searching = d.info.status !== "stopped";
      const want = keep ? cur : opening && searching && d.info.training !== null ? d.info.training : (d.info.best ?? 0);
      if (want !== cur || opening) showBody(want, opening ? searching : get().live);
    } catch (e) {
      if (seq !== detailSeq || get().selected !== id) return;
      if ((e as BackendError).status === 404) {
        set({ searches: get().searches.filter((s) => s.id !== id), selected: null, detail: null, body: null, live: false, detailLoading: false });
        return;
      }
      set({ detailLoading: false, detailError: (e as Error).message });
    }
  };

  const select = (id: string | null) => {
    if (id === get().selected && (id === null || get().detail)) return;
    set({ selected: id, detail: null, body: null, live: false, detailError: null });
    if (id) void loadDetail(id, false);
  };

  const scheduleReload = (id: string) => {
    if (reloadTimer) clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => {
      reloadTimer = null;
      if (get().selected === id) void loadDetail(id);
    }, 150);
  };

  const onUpdate = (info: SearchInfo) => {
    const prev = get().searches.find((s) => s.id === info.id);
    if (listing > 0) liveDuring.add(info.id);
    set({ searches: upsertSearch(get().searches, info) });
    const p = get().pending;
    if (p && info.robot_id === p.robotId && !p.knownIds.includes(info.id)) {
      set({ pending: null, startError: null });
      hooks.onStarted?.(info);
      select(info.id);
      return;
    }
    if (get().selected !== info.id) return;
    // Resumed: follow the training again.
    if (prev && prev.status === "stopped" && info.status !== "stopped") set({ live: true });
    const d = get().detail;
    // An update that changes nothing says the search's settings changed (protocol.rs,
    // "Changing the settings"): its detail and the body on screen are read again.
    if (prev && sameValue(prev, info)) {
      scheduleReload(info.id);
      hooks.refreshRun?.();
      return;
    }
    // A finished comparison (new scores, new bodies) or a status change: fetch the detail again.
    if (!d || !prev || prev.round !== info.round || prev.bodies !== info.bodies || prev.status !== info.status || d.info.round !== info.round) scheduleReload(info.id);
    // Body search switched on or off: the summary says it too, without a fetch.
    else set({ detail: { ...d, info, summary: d.summary.evolving === info.evolving ? d.summary : { ...d.summary, evolving: info.evolving } } });
  };

  const loadDefaults = async () => {
    const b = getBackend();
    if (b && b.kind === "server") {
      try {
        set({ defaults: await b.searchDefaults(), defaultsFromServer: true });
        return;
      } catch {
        /* fall through */
      }
    }
    if (!get().defaults) set({ defaults: copySearch(FALLBACK_SEARCH_DEFAULTS), defaultsFromServer: false });
  };

  const unsub = [
    t.on("search_update", (m) => onUpdate(m.search)),
    t.on("hello", (m) => {
      if (m.active_search) set({ searches: upsertSearch(get().searches, m.active_search) });
      void refresh();
      const sel = get().selected;
      if (sel) void loadDetail(sel);
    }),
    t.on("error", (m) => {
      if (m.request_id !== null || !get().pending) return;
      hooks.onStartError?.(m);
      set({ pending: null, startError: { message: m.message, issues: m.issues } });
    }),
  ];

  const send = t.send.bind(t);

  /** Stop a search and wait until it reports stopped: null when stopped, else an error message. */
  const stopAndWait = (searchId: string, timeoutMs = 20_000): Promise<string | null> =>
    new Promise((resolve) => {
      const isStopped = () => get().searches.find((s) => s.id === searchId)?.status === "stopped";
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
      const timer = setTimeout(() => finish("Evolution did not stop in time. Try again."), timeoutMs);
      if (!send({ type: "search_stop", search_id: searchId })) finish("Not connected to the server.");
    });

  return {
    refresh,
    loadSize,
    loadDetail,
    select,
    showBody,
    /** Live on or off: on, the view moves on with the search; off, it holds the body shown. */
    setLive: (on: boolean) => set({ live: on }),
    /** Live: show the body the search trains now, if it is not the one shown. True when it moved on. */
    followTraining(): boolean {
      const next = nextBody(get());
      if (next === null) return false;
      showBody(next, true);
      return true;
    },
    loadDefaults,
    stopAndWait,
    /**
     * Start the robot's body search. `config` null: the robot has a brain and
     * the search starts from it, with its settings; otherwise the settings of
     * the brain the search makes (never also tuning the body).
     */
    start(robotId: string, config: TrainConfig | null, search: BodySearchConfig, rounds: number | null): boolean {
      set({ startError: null });
      if (!send({ type: "search_start", robot_id: robotId, config: config ? { ...config, body: null } : null, search, rounds })) {
        set({ startError: { message: "Not connected to the server.", issues: [] } });
        return false;
      }
      set({ pending: { robotId, knownIds: get().searches.map((s) => s.id) } });
      return true;
    },
    pause: (id: string) => send({ type: "search_pause", search_id: id }),
    unpause: (id: string) => send({ type: "search_unpause", search_id: id }),
    stop: (id: string) => send({ type: "search_stop", search_id: id }),
    /** Body search on or off for one search: off, its rounds keep the bodies as they are. In every state. */
    evolve: (id: string, on: boolean) => send({ type: "search_evolve", search_id: id, on }),
    resume: (id: string, rounds: number | null) => send({ type: "search_resume", search_id: id, rounds }),
    async deleteSearch(id: string): Promise<string | null> {
      const b = getBackend();
      if (!b) return "No backend.";
      try {
        await b.deleteSearch(id);
      } catch (e) {
        return (e as Error).message;
      }
      set({ searches: get().searches.filter((s) => s.id !== id) });
      if (get().selected === id) {
        set({ selected: null, detail: null, body: null, live: false });
        hooks.selectRun(null);
      }
      // The server does not announce deletions: the list is fetched again.
      await refresh();
      return null;
    },
    /** "Save as" on a changed body: a new robot with that body and its brain. */
    async adopt(id: string, body: number, name: string): Promise<AdoptResponse> {
      const b = getBackend();
      if (!b) throw new Error("No backend.");
      return b.adoptBody(id, body, name);
    },
    /**
     * "Revert to this body" on a stopped search: the bodies made from it go,
     * and the search carries on from it. The answer is the search as it now
     * is, shown at once with that body chosen. Null when done, else an error
     * message. (The runs of the bodies that went are dropped by fetching the
     * runs again: `refreshTraining`.)
     */
    async revert(id: string, body: number): Promise<string | null> {
      const b = getBackend();
      if (!b) return "No backend.";
      let d: SearchDetail;
      try {
        d = await b.revertBody(id, body);
      } catch (e) {
        return (e as Error).message;
      }
      set({ searches: upsertSearch(get().searches, d.info) });
      if (get().selected !== id) return null;
      // A detail still being fetched is older than this answer: it is not shown.
      detailSeq++;
      learnSize(d);
      set({ detail: d, detailLoading: false, detailError: null });
      if (get().body !== body) showBody(body, false);
      return null;
    },
    /**
     * Change the search's settings and the training settings of its bodies
     * (`PUT /searches/{id}/config`). The search as the server answers is
     * shown at once, and the body on screen is read again (its settings
     * changed too). Null when done, else the message and the issues.
     */
    async changeConfig(id: string, settings: SearchSettings): Promise<{ message: string; issues: Issue[] } | null> {
      const b = getBackend();
      if (!b) return { message: "No backend.", issues: [] };
      let d: SearchDetail;
      try {
        d = await b.changeSearchConfig(id, settings);
      } catch (e) {
        return { message: (e as Error).message, issues: (e as BackendError).issues ?? [] };
      }
      set({ searches: upsertSearch(get().searches, d.info) });
      if (get().selected !== id) return null;
      detailSeq++;
      learnSize(d);
      set({ detail: d, detailLoading: false, detailError: null });
      hooks.refreshRun?.();
      return null;
    },
    dispose() {
      if (reloadTimer) clearTimeout(reloadTimer);
      for (const u of unsub) u();
    },
  };
}

export type SearchSync = ReturnType<typeof connectSearchSync>;

// ---------------------------------------------------------------- app singleton

export const searchStore = createSearchStore();
export function useSearch<T>(selector: (s: SearchState) => T): T {
  return useStore(searchStore, selector);
}
