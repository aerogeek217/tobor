// The family tree's view: where the tree sits in its place in the panel and
// at what size. A point of the tree at (x, y) is drawn at (x * k + view.x,
// y * k + view.y). Pure numbers; the panel applies them as a CSS transform.

export interface TreeView {
  x: number;
  y: number;
  k: number;
}
export interface Size {
  w: number;
  h: number;
}
export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const TREE_ZOOM_MIN = 0.3;
export const TREE_ZOOM_MAX = 1.6;
/** The usual view does not shrink the tree below this: smaller, the words cannot be read. */
export const TREE_FIT_MIN = 0.75;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/**
 * The usual view (what "Reset view" returns to): the whole tree in the
 * middle, shrunk to fit down to TREE_FIT_MIN. Along a side where it still
 * does not fit, the tree stays where it was (`prev`, the usual view before)
 * and moves only as far as it takes to keep `keep` (the body on screen) in
 * view, without leaving a gap at either end.
 */
export function usualTreeView(view: Size, tree: Size, keep: Rect | null, pad: number, prev: TreeView | null = null): TreeView {
  const tw = Math.max(1, tree.w);
  const th = Math.max(1, tree.h);
  const k = clamp(Math.min((view.w - 2 * pad) / tw, (view.h - 2 * pad) / th), TREE_FIT_MIN, 1);
  const side = (room: number, length: number, was: number | null, a: number | null, b: number | null): number => {
    const len = length * k;
    if (len <= room - 2 * pad) return (room - len) / 2;
    let at = was ?? (a !== null && b !== null ? room / 2 - ((a + b) / 2) * k : pad);
    if (a !== null && b !== null) {
      // The kept body inside the padding: its start first, so a body wider than the place shows its start.
      if (b * k + at > room - pad) at = room - pad - b * k;
      if (a * k + at < pad) at = pad - a * k;
    }
    return clamp(at, room - pad - len, pad);
  };
  const same = prev !== null && prev.k === k;
  return {
    k,
    x: side(view.w, tw, same ? prev.x : null, keep ? keep.x : null, keep ? keep.x + keep.w : null),
    y: side(view.h, th, same ? prev.y : null, keep ? keep.y : null, keep ? keep.y + keep.h : null),
  };
}

/** Zoom by `factor`, the point of the tree under `at` staying where it is. */
export function zoomTreeAt(t: TreeView, at: { x: number; y: number }, factor: number): TreeView {
  const k = clamp(t.k * factor, TREE_ZOOM_MIN, TREE_ZOOM_MAX);
  const r = k / t.k;
  return { k, x: at.x - (at.x - t.x) * r, y: at.y - (at.y - t.y) * r };
}

/** A moved view keeps at least `margin` pixels of the tree in its place, so the tree cannot be lost. */
export function holdTreeView(t: TreeView, view: Size, tree: Size, margin = 60): TreeView {
  const mx = Math.min(margin, view.w / 2);
  const my = Math.min(margin, view.h / 2);
  return {
    k: t.k,
    x: clamp(t.x, mx - tree.w * t.k, view.w - mx),
    y: clamp(t.y, my - tree.h * t.k, view.h - my),
  };
}

/** The lowest and tallest the tree's place may be dragged: the arena below keeps `arenaMin` of a window `windowH` tall. */
export function treeHeightRange(windowH: number, chrome: number, arenaMin: number, now: number): { min: number; max: number } {
  const min = 96;
  return { min, max: Math.max(min, now, windowH - chrome - arenaMin) };
}
