// Undo/redo over immutable documents. Gestures (drags) preview changes on
// `present` without recording them and commit one history entry at the end.

export interface History<T> {
  past: T[];
  present: T;
  future: T[];
  /** Document at the start of the current gesture, if one is active. */
  gestureBase: T | null;
}

export const HISTORY_LIMIT = 300;

export const createHistory = <T>(present: T): History<T> => ({ past: [], present, future: [], gestureBase: null });

/** Record a new state. No-op if `next` is the current state. */
export function commit<T>(h: History<T>, next: T): History<T> {
  if (h.gestureBase !== null) return { ...h, present: next }; // inside a gesture: folded into it
  if (next === h.present) return h;
  const past = [...h.past, h.present];
  if (past.length > HISTORY_LIMIT) past.shift();
  return { past, present: next, future: [], gestureBase: null };
}

export function beginGesture<T>(h: History<T>): History<T> {
  return h.gestureBase !== null ? h : { ...h, gestureBase: h.present };
}

/** Replace the present during a gesture (not recorded). */
export function preview<T>(h: History<T>, next: T): History<T> {
  return { ...h, present: next };
}

export function endGesture<T>(h: History<T>): History<T> {
  const base = h.gestureBase;
  if (base === null) return h;
  if (base === h.present) return { ...h, gestureBase: null };
  const past = [...h.past, base];
  if (past.length > HISTORY_LIMIT) past.shift();
  return { past, present: h.present, future: [], gestureBase: null };
}

export function cancelGesture<T>(h: History<T>): History<T> {
  return h.gestureBase === null ? h : { ...h, present: h.gestureBase, gestureBase: null };
}

export function undo<T>(h: History<T>): History<T> {
  if (h.gestureBase !== null) h = endGesture(h);
  if (!h.past.length) return h;
  const prev = h.past[h.past.length - 1];
  return { past: h.past.slice(0, -1), present: prev, future: [h.present, ...h.future], gestureBase: null };
}

export function redo<T>(h: History<T>): History<T> {
  if (!h.future.length) return h;
  const [next, ...rest] = h.future;
  return { past: [...h.past, h.present], present: next, future: rest, gestureBase: null };
}

export const canUndo = <T>(h: History<T>) => h.past.length > 0;
export const canRedo = <T>(h: History<T>) => h.future.length > 0;
