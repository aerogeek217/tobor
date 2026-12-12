import { beforeEach, describe, expect, it, vi } from "vitest";
import type { RobotSpec, Vec2 } from "../../api/types";
import type { CanvasPointer } from "../../components/WorldCanvas";

const unmount = vi.hoisted(() => ({ cleanups: [] as Array<() => void> }));

// The controller is a hook only to keep its refs between renders and to
// clean up when its canvas goes away: here it runs once, outside a component.
vi.mock("react", async (original) => ({
  ...(await original<typeof import("react")>()),
  useRef: (value: unknown) => ({ current: value }),
  useMemo: (make: () => unknown) => make(),
  useState: (value: unknown) => [value, () => {}],
  useEffect: (effect: () => void | (() => void)) => {
    const cleanup = effect();
    if (cleanup) unmount.cleanups.push(cleanup);
  },
}));

import { useRobotEditor } from "../../state/robotStore";
import { makeViewport, worldToScreen } from "../../render/viewport";
import { moveSelection } from "../../model/robotEdits";
import { useBuildController } from "./useBuildController";

const st = () => useRobotEditor.getState();
const doc = () => st().history.present;
const view = makeViewport({ scale: 200, cx: 0.5, cy: 0.5 });

const robot = (): RobotSpec => ({
  id: "r",
  name: "r",
  parts: [{ id: 1, shape: { type: "capsule", a: { x: 0, y: 0 }, b: { x: 1, y: 0 }, radius: 0.1 }, density: 1, friction: 0.8, fragile: false }],
  joints: [],
  sensors: [],
  core: 1,
});

const at = (x: number, y: number): CanvasPointer => {
  const world: Vec2 = { x, y };
  return { world, screen: worldToScreen(view, world), event: { altKey: false, shiftKey: false } as PointerEvent };
};

/** What the editor's key handler does on Escape (BuildWorkspace). */
const pressEscape = () => {
  st().cancelGesture();
  st().set({ jointPicker: null, selection: [], tool: "select" });
};

/** Where the one bone starts. */
const boneStart = () => {
  const s = doc().parts[0].shape;
  return s.type === "capsule" ? s.a : s.center;
};

let h: ReturnType<typeof useBuildController>["handlers"];

beforeEach(() => {
  unmount.cleanups.length = 0;
  st().load(robot(), true);
  st().set({ tool: "select", mode: "design", snap: false, autoHinge: false, selection: [], jointPicker: null, view });
  h = useBuildController().handlers;
});

describe("a drag in the robot editor ends with its gesture", () => {
  it("Escape while drawing a bone draws nothing", () => {
    st().set({ tool: "bone" });
    h.down!(at(0, 1));
    h.move!(at(1, 1));
    pressEscape();
    h.move!(at(1, 1.2));
    h.up!(at(1, 1.2));
    expect(doc().parts).toHaveLength(1);
    expect(st().history.past).toHaveLength(0);
  });

  it("a finished bone is still one undo step", () => {
    st().set({ tool: "bone" });
    h.down!(at(0, 1));
    h.move!(at(1, 1));
    h.up!(at(1, 1));
    expect(doc().parts).toHaveLength(2);
    expect(st().history.gestureBase).toBeNull();
    st().undo();
    expect(doc().parts).toHaveLength(1);
    expect(st().history.past).toHaveLength(0);
  });

  it("Escape while moving a part puts it back, and the rest of the drag does nothing", () => {
    h.down!(at(0.5, 0));
    h.move!(at(0.5, 0.5));
    expect(boneStart()).toEqual({ x: 0, y: 0.5 });
    pressEscape();
    h.move!(at(0.5, 0.75));
    h.move!(at(0.5, 1));
    h.up!(at(0.5, 1));
    expect(boneStart()).toEqual({ x: 0, y: 0 });
    expect(st().history.past).toHaveLength(0);
  });

  it("undo while moving a part ends the drag: later moves change nothing, and redo brings the drag back", () => {
    h.down!(at(0.5, 0));
    h.move!(at(0.5, 0.5));
    st().undo();
    expect(boneStart()).toEqual({ x: 0, y: 0 });
    h.move!(at(0.5, 1));
    h.move!(at(0.5, 1.5));
    h.up!(at(0.5, 1.5));
    expect(boneStart()).toEqual({ x: 0, y: 0 });
    st().redo();
    expect(boneStart()).toEqual({ x: 0, y: 0.5 });
  });
});

describe("the canvas going away in the middle of a drag (T to Test drive)", () => {
  it("ends the drag's gesture, so later edits are undo steps of their own", () => {
    h.down!(at(0.5, 0));
    h.move!(at(0.5, 0.5));
    // T: Test drive replaces the design canvas, and no pointer-up reaches the controller.
    st().set({ mode: "drive" });
    for (const cleanup of unmount.cleanups) cleanup();
    expect(st().history.gestureBase).toBeNull();
    expect(st().history.past).toHaveLength(1);
    // T again, then three edits.
    st().set({ mode: "design" });
    for (let i = 0; i < 3; i++) st().apply((r) => moveSelection(r, ["part:1"], { x: 1, y: 0 }));
    expect(boneStart()).toEqual({ x: 3, y: 0.5 });
    st().undo();
    expect(boneStart()).toEqual({ x: 2, y: 0.5 });
  });
});
