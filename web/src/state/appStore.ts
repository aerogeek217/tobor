// App-wide state: workspace, backend mode, library lists, WebSocket status,
// toasts. The Train workspace (wave 3) reads `ws`, `backend`, `robots`,
// `courses` and `serverReady` from here.
import { create } from "zustand";
import type { CourseSpec, RobotSpec } from "../api/types";
import { BackendError, detectBackend, type Backend, type BackendKind } from "../api/backend";
import { WsClient, type HelloMsg, type WsStatus } from "../api/wsClient";

export type Workspace = "build" | "course" | "train" | "run";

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
  wsStatus: WsStatus;
  hello: HelloMsg | null;
  versionMismatch: string | null;
  toasts: Toast[];
  libraryOpen: boolean;

  init(): Promise<void>;
  reprobe(): Promise<void>;
  setWorkspace(w: Workspace): void;
  refreshLibrary(): Promise<void>;
  toast(text: string, kind?: Toast["kind"]): void;
  dismissToast(id: number): void;
  set(p: Partial<AppState>): void;
}

const LIBRARY_KEY = "tobor.libraryOpen";
function readLibraryOpen(): boolean {
  try {
    return globalThis.localStorage?.getItem(LIBRARY_KEY) !== "0";
  } catch {
    return true;
  }
}
/** Show or hide the library panel, remembering the choice. */
export function setLibraryOpen(open: boolean): void {
  try {
    globalThis.localStorage?.setItem(LIBRARY_KEY, open ? "1" : "0");
  } catch {
    /* private mode */
  }
  useApp.getState().set({ libraryOpen: open });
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
  workspace: "build",
  backend: null,
  backendKind: "probing",
  robots: [],
  courses: [],
  libraryLoading: false,
  wsStatus: "idle",
  hello: null,
  versionMismatch: null,
  toasts: [],
  // Expanded by default at every width; collapsing is the user's choice and is remembered.
  libraryOpen: readLibraryOpen(),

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

  setWorkspace: (workspace) => set({ workspace }),

  async refreshLibrary() {
    const b = get().backend;
    if (!b) return;
    set({ libraryLoading: true });
    try {
      const [robots, courses] = await Promise.all([b.listRobots(), b.listCourses()]);
      const byName = <T extends { name: string }>(a: T, c: T) => a.name.localeCompare(c.name);
      set({ robots: robots.sort(byName), courses: courses.sort(byName) });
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
