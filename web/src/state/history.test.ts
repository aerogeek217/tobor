import { describe, expect, it } from "vitest";
import * as H from "./history";

describe("history", () => {
  it("commits, undoes and redoes", () => {
    let h = H.createHistory(1);
    h = H.commit(h, 2);
    h = H.commit(h, 3);
    expect(h.past).toEqual([1, 2]);
    h = H.undo(h);
    expect(h.present).toBe(2);
    h = H.undo(h);
    h = H.undo(h);
    expect(h.present).toBe(1);
    h = H.redo(h);
    expect(h.present).toBe(2);
    h = H.commit(h, 9);
    expect(h.future).toEqual([]);
    expect(H.canRedo(h)).toBe(false);
  });
  it("ignores no-op commits", () => {
    const h = H.createHistory({ a: 1 });
    expect(H.commit(h, h.present)).toBe(h);
  });
  it("folds a gesture into one entry", () => {
    let h = H.createHistory(0);
    h = H.beginGesture(h);
    h = H.preview(h, 1);
    h = H.preview(h, 2);
    h = H.commit(h, 3); // commits during a gesture are folded in
    h = H.endGesture(h);
    expect(h.present).toBe(3);
    expect(h.past).toEqual([0]);
    expect(H.undo(h).present).toBe(0);
  });
  it("records nothing for an empty gesture and cancels cleanly", () => {
    let h = H.createHistory(0);
    h = H.endGesture(H.beginGesture(h));
    expect(h.past).toEqual([]);
    h = H.cancelGesture(H.preview(H.beginGesture(h), 5));
    expect(h.present).toBe(0);
    expect(h.gestureBase).toBeNull();
  });
  it("caps its length", () => {
    let h = H.createHistory(0);
    for (let i = 1; i <= H.HISTORY_LIMIT + 50; i++) h = H.commit(h, i);
    expect(h.past.length).toBe(H.HISTORY_LIMIT);
  });
});
