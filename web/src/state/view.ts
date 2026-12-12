// Play or Lab, for both tabs: Play is for watching and deciding what to do
// next; Lab shows every number. Remembered between visits; starts on Play.
import { create } from "zustand";

export type View = "play" | "lab";

export const VIEW_KEY = "tobor.view";

export function readView(): View {
  try {
    return globalThis.localStorage?.getItem(VIEW_KEY) === "lab" ? "lab" : "play";
  } catch {
    return "play";
  }
}

interface ViewState {
  view: View;
  setView(v: View): void;
}

export const useView = create<ViewState>()((set) => ({
  view: readView(),
  setView: (view) => {
    try {
      globalThis.localStorage?.setItem(VIEW_KEY, view);
    } catch {
      /* private mode: just switch */
    }
    set({ view });
  },
}));

export const setView = (v: View) => useView.getState().setView(v);

// ---------------------------------------------------------------- body search

/**
 * "Body search" in the top bar: one switch for the whole app, on unless the
 * user turned it off. On, training also tries changed bodies; off, it
 * changes no body (a search keeps the bodies it has).
 */
export const EVOLVE_KEY = "tobor.bodySearch";

export function readEvolve(): boolean {
  try {
    return globalThis.localStorage?.getItem(EVOLVE_KEY) !== "off";
  } catch {
    return true;
  }
}

interface EvolveState {
  on: boolean;
  setOn(on: boolean): void;
}

export const useEvolve = create<EvolveState>()((set) => ({
  on: readEvolve(),
  setOn: (on) => {
    try {
      globalThis.localStorage?.setItem(EVOLVE_KEY, on ? "on" : "off");
    } catch {
      /* private mode: just switch */
    }
    set({ on });
  },
}));

// ---------------------------------------------------------------- Play's details

/**
 * "Details" on Play's arena: a small palette with the New courses numbers,
 * closed unless the user opened it, remembered.
 */
export const DETAILS_KEY = "tobor.playDetails";

export function readDetails(): boolean {
  try {
    return globalThis.localStorage?.getItem(DETAILS_KEY) === "open";
  } catch {
    return false;
  }
}

interface DetailsState {
  open: boolean;
  setOpen(open: boolean): void;
}

export const useDetails = create<DetailsState>()((set) => ({
  open: readDetails(),
  setOpen: (open) => {
    try {
      globalThis.localStorage?.setItem(DETAILS_KEY, open ? "open" : "closed");
    } catch {
      /* private mode: just switch */
    }
    set({ open });
  },
}));

// ---------------------------------------------------------------- panels

/** Which Lab panels are open, by id. Missing ids use the panel's own default. */
export const PANELS_KEY = "tobor.panels";

function readPanels(): Record<string, boolean> {
  try {
    const raw = globalThis.localStorage?.getItem(PANELS_KEY);
    const v: unknown = raw ? JSON.parse(raw) : {};
    if (!v || typeof v !== "object" || Array.isArray(v)) return {};
    const out: Record<string, boolean> = {};
    for (const [k, b] of Object.entries(v as Record<string, unknown>)) if (typeof b === "boolean") out[k] = b;
    return out;
  } catch {
    return {};
  }
}

interface PanelsState {
  open: Record<string, boolean>;
  setOpen(id: string, open: boolean): void;
  reload(): void;
}

export const usePanels = create<PanelsState>()((set, get) => ({
  open: readPanels(),
  setOpen: (id, open) => {
    const next = { ...get().open, [id]: open };
    try {
      globalThis.localStorage?.setItem(PANELS_KEY, JSON.stringify(next));
    } catch {
      /* not remembered */
    }
    set({ open: next });
  },
  reload: () => set({ open: readPanels() }),
}));

/** A panel's open state: remembered when it has an id. */
export function panelOpen(open: Record<string, boolean>, id: string | undefined, fallback: boolean): boolean {
  return id !== undefined && typeof open[id] === "boolean" ? open[id] : fallback;
}

// ---------------------------------------------------------------- sizes

/** Heights the user set by dragging a divider, px, by id. Missing ids use the usual height. */
export const SIZES_KEY = "tobor.sizes";

function readSizes(): Record<string, number> {
  try {
    const raw = globalThis.localStorage?.getItem(SIZES_KEY);
    const v: unknown = raw ? JSON.parse(raw) : {};
    if (!v || typeof v !== "object" || Array.isArray(v)) return {};
    const out: Record<string, number> = {};
    for (const [k, n] of Object.entries(v as Record<string, unknown>)) if (typeof n === "number" && Number.isFinite(n) && n > 0) out[k] = n;
    return out;
  } catch {
    return {};
  }
}

interface SizesState {
  sizes: Record<string, number>;
  /** Keep a height; null forgets it (the usual height again). */
  setSize(id: string, px: number | null): void;
  reload(): void;
}

export const useSizes = create<SizesState>()((set, get) => ({
  sizes: readSizes(),
  setSize: (id, px) => {
    const next = { ...get().sizes };
    if (px === null) delete next[id];
    else next[id] = Math.round(px);
    try {
      globalThis.localStorage?.setItem(SIZES_KEY, JSON.stringify(next));
    } catch {
      /* not remembered */
    }
    set({ sizes: next });
  },
  reload: () => set({ sizes: readSizes() }),
}));
