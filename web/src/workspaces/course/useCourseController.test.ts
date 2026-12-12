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
import { deletePoints } from "../../model/course";
import { parseRef, useCourseController } from "./useCourseController";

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

/** What the editor's key handler does on Delete with no moving part selected (CourseWorkspace). */
const pressDelete = () => {
  const s = st();
  if (!s.selection.length) return;
  s.apply((d) => deletePoints(d, s.selection.map(parseRef)));
  s.set({ selection: [] });
};

const click = (x: number, y: number) => {
  h.down!(at(x, y));
  h.up!(at(x, y));
};

/** The points the selection names now. */
const selectedPoints = () => st().selection.map(parseRef).map((r) => doc().terrain[r.line]?.points[r.index]);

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

describe("a point selection never comes to name another point", () => {
  it("a stroke that extends the line at its start drops the selection, so Delete removes nothing else", () => {
    click(5, 0);
    expect(selectedPoints()).toEqual([{ x: 5, y: 0 }]);
    st().setTool("draw");
    h.down!(at(0, 0));
    h.move!(at(-1, 0));
    h.move!(at(-2, 0));
    h.up!(at(-2, 0));
    expect(doc().terrain[0].points).toEqual([{ x: -2, y: 0 }, { x: 0, y: 0 }, { x: 5, y: 0 }, { x: 10, y: 0 }]);
    expect(selectedPoints()).toEqual([]);
    pressDelete();
    expect(doc().terrain[0].points).toHaveLength(4);
  });

  it("undoing an inserted point drops the selection, so Delete removes nothing else", () => {
    click(2.5, 0); // on the segment: inserts a point there
    expect(doc().terrain[0].points).toHaveLength(4);
    click(5, 0);
    expect(selectedPoints()).toEqual([{ x: 5, y: 0 }]);
    st().undo();
    expect(doc().terrain[0].points).toEqual([{ x: 0, y: 0 }, { x: 5, y: 0 }, { x: 10, y: 0 }]);
    expect(selectedPoints()).toEqual([]);
    pressDelete();
    expect(doc().terrain[0].points).toHaveLength(3);
  });

  it("the eraser and going back to the saved version drop it too", () => {
    click(5, 0);
    st().setTool("erase");
    click(2.5, 0); // cuts the line in two: "0:1" is now the cut's left edge
    expect(doc().terrain.map((pl) => pl.points.length)).toEqual([2, 3]);
    expect(selectedPoints()).toEqual([]);
    st().setTool("edit");
    click(5, 0);
    expect(selectedPoints()).toEqual([{ x: 5, y: 0 }]);
    st().revert();
    expect(selectedPoints()).toEqual([]);
  });

  it("moving the selected points, and undoing the move, keeps them selected", () => {
    h.down!(at(5, 0));
    h.move!(at(5, 1));
    h.up!(at(5, 1));
    expect(selectedPoints()).toEqual([{ x: 5, y: 1 }]);
    st().undo();
    expect(selectedPoints()).toEqual([{ x: 5, y: 0 }]);
    // Edits elsewhere in the course leave the terrain, and so the selection, alone.
    st().apply((d) => ({ ...d, goal_radius: 1 }));
    expect(selectedPoints()).toEqual([{ x: 5, y: 0 }]);
  });
});
