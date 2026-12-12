import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { assignKeys } from "../../api/playground";
import { isTyping } from "../../components/WorldCanvas";
import { presetRobots } from "../../api/presets";
import { ioLayout } from "../../model/layout";
import { followDriveKeys, panelLayout, useDrive } from "./TestDrive";

const held = () => [...useDrive.getState().held];
const key = (type: "keydown" | "keyup", k: string) => Object.assign(new Event(type), { key: k, ctrlKey: false, metaKey: false, altKey: false });
/** What has the keyboard focus, as far as the page can tell. */
const focus = (el: { tagName: string; type?: string } | null) => vi.stubGlobal("document", { activeElement: el });

/** The window, as far as its key listeners go. */
class Keyboard {
  private listeners = new Map<string, Set<(e: Event) => void>>();
  addEventListener(type: string, fn: (e: Event) => void) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(fn);
  }
  removeEventListener(type: string, fn: (e: Event) => void) {
    this.listeners.get(type)?.delete(fn);
  }
  dispatchEvent(e: Event) {
    for (const fn of this.listeners.get(e.type) ?? []) fn(e);
  }
}

let target: Keyboard;
let stop: () => void;

beforeEach(() => {
  focus(null);
  useDrive.setState({ held: new Set() });
  target = new Keyboard();
  stop = followDriveKeys(target as unknown as Window, assignKeys(2));
});

afterEach(() => {
  stop();
  vi.unstubAllGlobals();
});

describe("the drive keys", () => {
  it("are held while down", () => {
    target.dispatchEvent(key("keydown", "e"));
    target.dispatchEvent(key("keydown", "f"));
    expect(held()).toEqual(["e", "f"]);
    target.dispatchEvent(key("keyup", "e"));
    expect(held()).toEqual(["f"]);
  });

  it("are all let go when Test drive is left with one down: its release is not seen", () => {
    target.dispatchEvent(key("keydown", "e"));
    stop(); // Design is clicked with E still down
    target.dispatchEvent(key("keyup", "e"));
    expect(held()).toEqual([]);
  });

  it("still drive after a slider was touched and has the focus", () => {
    focus({ tagName: "INPUT", type: "range" });
    expect(isTyping()).toBe(false);
    target.dispatchEvent(key("keydown", "e"));
    expect(held()).toEqual(["e"]);
  });

  it("are left alone while a text field has the focus", () => {
    for (const el of [{ tagName: "INPUT", type: "text" }, { tagName: "INPUT", type: "number" }, { tagName: "TEXTAREA" }, { tagName: "SELECT" }]) {
      focus(el);
      expect(isTyping()).toBe(true);
      target.dispatchEvent(key("keydown", "e"));
      expect(held()).toEqual([]);
    }
  });
});

describe("the panel's list of joints and readings", () => {
  const driven = presetRobots().find((r) => r.id === "rover")!;
  // The robot as it is in the editor now: one joint fewer than the one that was driven.
  const edited = { ...driven, joints: driven.joints.slice(1) };

  it("is the driven robot's while a session runs", () => {
    expect(panelLayout({ state: "running", layout: ioLayout(driven) }, edited)).toEqual(ioLayout(driven));
  });

  it("is the editor's robot once the session has ended, and before the next has started", () => {
    expect(ioLayout(edited)).not.toEqual(ioLayout(driven));
    for (const state of ["stopped", "error", "starting", "idle"] as const) {
      expect(panelLayout({ state, layout: ioLayout(driven) }, edited)).toEqual(ioLayout(edited));
    }
  });
});
