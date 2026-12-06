import { describe, expect, it } from "vitest";
import { createStore } from "zustand/vanilla";
import { canRevert, docSlice, type DocSlice } from "./docStore";

type Doc = { name: string };
const make = () => createStore<DocSlice<Doc>>()((set, get) => docSlice<Doc, DocSlice<Doc>>(set, get, { name: "a" }));

describe("Revert to the saved version", () => {
  it("is hidden for never-saved and unchanged documents", () => {
    const s = make();
    expect(canRevert(s.getState())).toBe(false); // never saved
    s.getState().load({ name: "saved" }, true);
    expect(canRevert(s.getState())).toBe(false); // unchanged
    s.getState().revert();
    expect(s.getState().history.past).toHaveLength(0);
  });

  it("restores the saved version in one step, and Ctrl+Z brings the edits back", () => {
    const s = make();
    s.getState().load({ name: "saved" }, true);
    s.getState().apply(() => ({ name: "edit 1" }));
    s.getState().apply(() => ({ name: "edit 2" }));
    expect(canRevert(s.getState())).toBe(true);
    s.getState().revert();
    expect(s.getState().history.present).toEqual({ name: "saved" });
    expect(canRevert(s.getState())).toBe(false);
    s.getState().undo();
    expect(s.getState().history.present).toEqual({ name: "edit 2" });
    s.getState().redo();
    expect(s.getState().history.present).toEqual({ name: "saved" });
  });
});
