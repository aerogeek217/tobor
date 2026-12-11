// App-wide state: the tab (Train or Race), the editor open over it, backend
// mode, library lists, WebSocket status, toasts.
import { create } from "zustand";
import type { CourseSpec, RobotSpec } from "../api/types";
import { BackendError, detectBackend, type Backend, type BackendKind } from "../api/backend";
import { WsClient, type HelloMsg, type WsStatus } from "../api/wsClient";

/** The two tabs. */
export type Workspace = "train" | "race";
/** A full-screen editor opened from a picker, over the tab it was opened from. */
export type EditorKind = "robot" | "course";

export interface Toast {
  id: number;
  kind: "info" | "ok" | "error";
  text: string;
}

export interface AppState {
  workspace: Workspace;
  backend: Backend | null;
  backendKind: BackendKind | "probing";
  robots: RobotSpec[];
  courses: CourseSpec[];
  libraryLoading: boolean;
  /** True once the library has been listed (until then the lists are empty, not known to be empty). */
  libraryLoaded: boolean;
  wsStatus: WsStatus;
  hello: HelloMsg | null;
  versionMismatch: string | null;
  toasts: Toast[];
  /** The editor open over the tab, if any (see state/editor.ts). */
  editor: EditorKind | null;

  init(): Promise<void>;
  reprobe(): Promise<void>;
  setWorkspace(w: Workspace): void;
  refreshLibrary(): Promise<void>;
  toast(text: string, kind?: Toast["kind"]): void;
  dismissToast(id: number): void;
  set(p: Partial<AppState>): void;
}

const TAB_KEY = "tobor.tab";
function readTab(): Workspace {
  try {
    return globalThis.localStorage?.getItem(TAB_KEY) === "race" ? "race" : "train";
  } catch {
    return "train";
  }
}

/** The one WebSocket connection, shared by every workspace. */
export const ws = new WsClient();

/**
 * Server errors a workspace has already shown inline (e.g. a failed
 * TrainStart, a playground fault), so the shell does not toast them as well.
 * Listeners mark the message object; the shell's toast waits a microtask.
 */
const handledErrors = new WeakSet<object>();
export function markErrorHandled(msg: object): void {
  handledErrors.add(msg);
}

let toastSeq = 1;
let initDone = false;

export const useApp = create<AppState>()((set, get) => ({
  workspace: readTab(),
  backend: null,
  backendKind: "probing",
  robots: [],
  courses: [],
  libraryLoading: false,
  libraryLoaded: false,
  wsStatus: "idle",
  hello: null,
  versionMismatch: null,
  toasts: [],
  editor: null,

  async init() {
    if (initDone) return;
    initDone = true;
    ws.onStatus((s) => set({ wsStatus: s, hello: ws.hello, versionMismatch: ws.versionMismatch }));
    ws.on("hello", () => {
      set({ hello: ws.hello, versionMismatch: ws.versionMismatch });
      // The server came up after we fell back to local mode: switch over.
      if (get().backendKind === "local") void get().reprobe();
    });
    ws.on("error", (m) => {
      if (m.request_id !== null) return;
      queueMicrotask(() => {
        if (!handledErrors.has(m)) get().toast(m.message, "error");
      });
    });
    await get().reprobe();
    ws.connect();
  },

  async reprobe() {
    const prev = get().backendKind;
    set({ backendKind: prev === "local" ? "local" : "probing" });
    const backend = await detectBackend();
    set({ backend, backendKind: backend.kind });
    if (prev === "local" && backend.kind === "server") get().toast("Server found: library now saved on the server.", "ok");
    await get().refreshLibrary();
  },

  setWorkspace: (workspace) => {
    try {
      globalThis.localStorage?.setItem(TAB_KEY, workspace);
    } catch {
      /* private mode */
    }
    set({ workspace });
  },

  async refreshLibrary() {
    const b = get().backend;
    if (!b) return;
    set({ libraryLoading: true });
    try {
      const [robots, courses] = await Promise.all([b.listRobots(), b.listCourses()]);
      const byName = <T extends { name: string }>(a: T, c: T) => a.name.localeCompare(c.name);
      set({ robots: robots.sort(byName), courses: courses.sort(byName), libraryLoaded: true });
    } catch (e) {
      get().toast(e instanceof BackendError ? e.message : String(e), "error");
    } finally {
      set({ libraryLoading: false });
    }
  },

  toast(text, kind = "info") {
    const id = toastSeq++;
    set({ toasts: [...get().toasts, { id, kind, text }] });
    setTimeout(() => get().dismissToast(id), kind === "error" ? 7000 : 3500);
  },
  dismissToast: (id) => set({ toasts: get().toasts.filter((t) => t.id !== id) }),
  set: (p) => set(p),
}));

/** True when the server is reachable over both REST and the WebSocket. */
export const selectServerReady = (s: AppState): boolean =>
  s.backendKind === "server" && s.wsStatus === "open" && s.hello !== null && s.versionMismatch === null;
