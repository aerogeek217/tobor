// Shared "document with history" slice for the two editors.
import type { StoreApi } from "zustand";
import * as H from "./history";

export interface DocSlice<T> {
  history: H.History<T>;
  /** JSON of the last saved/loaded version; null if never saved. */
  savedJson: string | null;
  /** Bumped on every load so views can refit. */
  loadCount: number;
  load(doc: T, saved: boolean): void;
  /** Apply an edit as one undoable step (folded into an active gesture). */
  apply(fn: (doc: T) => T): void;
  beginGesture(): void;
  /** During a gesture: replace the document using the gesture's base. */
  previewFromBase(fn: (base: T) => T): void;
  endGesture(): void;
  cancelGesture(): void;
  undo(): void;
  redo(): void;
  markSaved(doc?: T): void;
  /**
   * Go back to the saved version as one undoable step (Ctrl+Z brings the
   * edits back). Does nothing for a never-saved or unchanged document.
   */
  revert(): void;
}

/** True when there is a saved version to go back to and the document differs from it. */
export function canRevert<T>(s: DocSlice<T>): boolean {
  return s.savedJson !== null && isDirty(s);
}

export function docSlice<T, S extends DocSlice<T>>(
  set: StoreApi<S>["setState"],
  get: StoreApi<S>["getState"],
  initial: T,
): DocSlice<T> {
  const setH = (h: H.History<T>) => set({ history: h } as Partial<S>);
  return {
    history: H.createHistory(initial),
    savedJson: null,
    loadCount: 0,
    load(doc, saved) {
      set({
        history: H.createHistory(doc),
        savedJson: saved ? JSON.stringify(doc) : null,
        loadCount: get().loadCount + 1,
      } as Partial<S>);
    },
    apply(fn) {
      const h = get().history;
      setH(H.commit(h, fn(h.present)));
    },
    beginGesture() {
      setH(H.beginGesture(get().history));
    },
    previewFromBase(fn) {
      const h = get().history;
      setH(H.preview(h, fn(h.gestureBase ?? h.present)));
    },
    endGesture() {
      setH(H.endGesture(get().history));
    },
    cancelGesture() {
      setH(H.cancelGesture(get().history));
    },
    undo() {
      setH(H.undo(get().history));
    },
    redo() {
      setH(H.redo(get().history));
    },
    revert() {
      const s = get();
      if (!canRevert(s)) return;
      setH(H.commit(H.cancelGesture(s.history), JSON.parse(s.savedJson!) as T));
    },
    markSaved(doc) {
      const d = doc ?? get().history.present;
      set({ savedJson: JSON.stringify(d) } as Partial<S>);
    },
  };
}

export function isDirty<T>(s: DocSlice<T>): boolean {
  return s.savedJson !== JSON.stringify(s.history.present);
}
