import { beforeEach, describe, expect, it, vi } from "vitest";
import type { CourseSpec, Vec2 } from "../../api/types";
import type { CanvasPointer } from "../../components/WorldCanvas";

// The controller is a hook only to keep its refs between renders: here it
// runs once, outside a component.
vi.mock("react", async (original) => ({
  ...(await original<typeof import("react")>()),
  useRef: (value: unknown) => ({ current: value }),
  useMemo: (make: () => unknown) => make(),
  useState: (value: unknown) => [value, () => {}],
}));

import { useCourseEditor } from "../../state/courseStore";
import { makeViewport, worldToScreen } from "../../render/viewport";
import { useCourseController } from "./useCourseController";

const st = () => useCourseEditor.getState();
const doc = () => st().history.present;
const view = makeViewport({ scale: 40, cx: 5, cy: 0 });

const course = (): CourseSpec => ({
  id: "c",
  name: "c",
  terrain: [{ points: [{ x: 0, y: 0 }, { x: 5, y: 0 }, { x: 10, y: 0 }] }],
  start: { x: 1, y: 0 },
  goal: { x: 9, y: 0 },
  goal_radius: 0.5,
  role: "train",
  movers: [],
});

const at = (x: number, y: number): CanvasPointer => {
  const world: Vec2 = { x, y };
  return { world, screen: worldToScreen(view, world), event: { altKey: false, shiftKey: false } as PointerEvent };
};

/** What the editor's key handler does on Escape (CourseWorkspace). */
const pressEscape = () => {
  st().cancelGesture();
  st().set({ selection: [], moverSelection: [] });
};

let h: ReturnType<typeof useCourseController>["handlers"];

beforeEach(() => {
  st().load(course(), true);
  st().set({ tool: "edit", snap: false, selection: [], moverSelection: [], view });
  h = useCourseController().handlers;
});

describe("a drag in the course editor ends with its gesture", () => {
  it("Escape during a point drag puts the point back, and the rest of the drag does nothing", () => {
    h.down!(at(5, 0));
    h.move!(at(5, 1));
    expect(doc().terrain[0].points[1]).toEqual({ x: 5, y: 1 });
    pressEscape();
    expect(doc().terrain[0].points[1]).toEqual({ x: 5, y: 0 });
    h.move!(at(5, 1.5));
    h.move!(at(5, 2));
    h.up!(at(5, 2));
    expect(doc().terrain[0].points[1]).toEqual({ x: 5, y: 0 });
    expect(st().history.past).toHaveLength(0);
  });

  it("undo during a point drag ends the drag: later moves change nothing, and redo brings the drag back", () => {
    h.down!(at(5, 0));
    h.move!(at(5, 1));
    st().undo();
    expect(doc().terrain[0].points[1]).toEqual({ x: 5, y: 0 });
    h.move!(at(5, 2));
    h.move!(at(5, 3));
    h.up!(at(5, 3));
    expect(doc().terrain[0].points[1]).toEqual({ x: 5, y: 0 });
    st().redo();
    expect(doc().terrain[0].points[1]).toEqual({ x: 5, y: 1 });
  });

  it("Escape during a freehand stroke draws nothing", () => {
    st().set({ tool: "draw" });
    h.down!(at(2, 3));
    h.move!(at(3, 3));
    h.move!(at(4, 3));
    pressEscape();
    h.move!(at(5, 3));
    h.up!(at(5, 3));
    expect(doc().terrain).toHaveLength(1);
    expect(st().history.past).toHaveLength(0);
  });

  it("a finished stroke is still one undo step", () => {
    st().set({ tool: "draw" });
    h.down!(at(2, 3));
    h.move!(at(3, 3));
    h.move!(at(4, 3));
    h.up!(at(4, 3));
    expect(doc().terrain).toHaveLength(2);
    expect(st().history.gestureBase).toBeNull();
    st().undo();
    expect(doc().terrain).toHaveLength(1);
    expect(st().history.past).toHaveLength(0);
  });

  it("Escape during a box selection stops it selecting", () => {
    h.down!(at(4, 2));
    h.move!(at(6, -1));
    expect(st().selection).toEqual(["0:1"]);
    pressEscape();
    h.move!(at(11, -1));
    expect(st().selection).toEqual([]);
    h.up!(at(11, -1));
    expect(st().history.gestureBase).toBeNull();
  });
});
