import { describe, expect, it } from "vitest";
import { TREE_FIT_MIN, TREE_ZOOM_MAX, TREE_ZOOM_MIN, holdTreeView, treeHeightRange, usualTreeView, zoomTreeAt, type Rect } from "./treeView";

const PAD = 11;
const view = { w: 1000, h: 252 };

/** Where a rectangle of the tree is drawn. */
const drawn = (t: { x: number; y: number; k: number }, r: Rect) => ({ x1: r.x * t.k + t.x, y1: r.y * t.k + t.y, x2: (r.x + r.w) * t.k + t.x, y2: (r.y + r.h) * t.k + t.y });
const inView = (t: { x: number; y: number; k: number }, r: Rect) => {
  const d = drawn(t, r);
  return d.x1 >= PAD - 1e-6 && d.y1 >= PAD - 1e-6 && d.x2 <= view.w - PAD + 1e-6 && d.y2 <= view.h - PAD + 1e-6;
};

describe("the usual view of the family tree", () => {
  it("shows a tree that fits at full size, in the middle", () => {
    expect(usualTreeView(view, { w: 600, h: 184 }, null, PAD)).toEqual({ k: 1, x: 200, y: 34 });
  });

  it("shrinks a larger tree to fit, as long as it can still be read", () => {
    const t = usualTreeView(view, { w: 1100, h: 184 }, null, PAD);
    expect(t.k).toBeCloseTo(978 / 1100);
    expect(t.x).toBeCloseTo(PAD);
    expect(1100 * t.k + t.x).toBeCloseTo(view.w - PAD);
    // The side that fits is centred.
    expect(t.y).toBeCloseTo((252 - 184 * t.k) / 2);
  });

  it("shrinks no further than can be read, and then keeps the body on screen in view", () => {
    const tree = { w: 2400, h: 1886 };
    const far: Rect = { x: 2186, y: 1800, w: 214, h: 40 };
    const t = usualTreeView(view, tree, far, PAD);
    expect(t.k).toBe(TREE_FIT_MIN);
    expect(inView(t, far)).toBe(true);
    // No gap at the end the tree is pushed to.
    expect(tree.w * t.k + t.x).toBeGreaterThanOrEqual(view.w - PAD - 1e-6);
    const near: Rect = { x: 0, y: 3, w: 214, h: 40 };
    const s = usualTreeView(view, tree, near, PAD);
    expect(inView(s, near)).toBe(true);
    expect(s.x).toBeLessThanOrEqual(PAD);
    expect(s.y).toBeLessThanOrEqual(PAD);
  });

  it("stays where it was while the body on screen is in view, and moves only as far as it must", () => {
    const tree = { w: 2400, h: 1886 };
    const a: Rect = { x: 484, y: 900, w: 214, h: 40 };
    const first = usualTreeView(view, tree, a, PAD);
    // Another body beside it, already in view: nothing moves.
    const b: Rect = { x: 726, y: 946, w: 214, h: 40 };
    expect(inView(first, b)).toBe(true);
    expect(usualTreeView(view, tree, b, PAD, first)).toEqual(first);
    // One out of view below: the tree moves up just enough to show it, and not sideways.
    const c: Rect = { x: 726, y: 1200, w: 214, h: 40 };
    expect(inView(first, c)).toBe(false);
    const next = usualTreeView(view, tree, c, PAD, first);
    expect(next.x).toBe(first.x);
    expect(drawn(next, c).y2).toBeCloseTo(view.h - PAD);
  });

  it("does not keep a place found at another size", () => {
    const small = usualTreeView(view, { w: 600, h: 184 }, null, PAD);
    const grown = usualTreeView(view, { w: 2400, h: 184 }, { x: 2186, y: 3, w: 214, h: 40 }, PAD, small);
    expect(grown.k).toBe(TREE_FIT_MIN);
    expect(inView(grown, { x: 2186, y: 3, w: 214, h: 40 })).toBe(true);
  });
});

describe("zooming and moving the family tree", () => {
  it("zooms about the pointer", () => {
    const t = { x: 40, y: 20, k: 1 };
    const at = { x: 300, y: 100 };
    const z = zoomTreeAt(t, at, 1.25);
    expect(z.k).toBeCloseTo(1.25);
    // The point of the tree under the pointer has not moved.
    expect((at.x - z.x) / z.k).toBeCloseTo((at.x - t.x) / t.k);
    expect((at.y - z.y) / z.k).toBeCloseTo((at.y - t.y) / t.k);
  });

  it("stops at the smallest and the largest size", () => {
    const t = { x: 0, y: 0, k: 1 };
    expect(zoomTreeAt(t, { x: 0, y: 0 }, 0.01).k).toBe(TREE_ZOOM_MIN);
    expect(zoomTreeAt(t, { x: 0, y: 0 }, 100).k).toBe(TREE_ZOOM_MAX);
  });

  it("never lets the tree be moved out of its place altogether", () => {
    const tree = { w: 940, h: 184 };
    const gone = holdTreeView({ x: 5000, y: -5000, k: 1 }, view, tree);
    expect(gone.x).toBe(view.w - 60);
    expect(gone.y).toBe(60 - 184);
    const fine = { x: 30, y: 20, k: 0.8 };
    expect(holdTreeView(fine, view, tree)).toEqual(fine);
  });
});

describe("the divider between the tree and the arena", () => {
  it("lets the tree grow until the arena is at its least", () => {
    expect(treeHeightRange(1000, 326, 224, 252)).toEqual({ min: 96, max: 450 });
  });

  it("never asks a tree that is already taller to jump back", () => {
    expect(treeHeightRange(800, 326, 224, 252).max).toBe(252);
    expect(treeHeightRange(500, 326, 224, 120)).toEqual({ min: 96, max: 120 });
  });
});
