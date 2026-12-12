// Course workspace state: the course being edited plus editor UI state.
import { create } from "zustand";
import type { CourseSpec, Issue } from "../api/types";
import { docSlice, type DocSlice } from "./docStore";
import { emptyCourse, samePointsExcept, type StampKind, type StampParams } from "../model/course";
import { newCourseId } from "../model/robot";
import type { MotionKind, MoverShapeKind } from "../model/movers";
import { makeViewport, type Viewport } from "../render/viewport";

export type CourseTool = "draw" | "line" | "edit" | "erase" | "stamp" | "start" | "goal" | "mover";

export interface CourseEditorState extends DocSlice<CourseSpec> {
  tool: CourseTool;
  /** Selected terrain points as "line:index". */
  selection: string[];
  hoverPoint: string | null;
  hoverLine: number | null;
  /** Selected moving parts, by id (a selection is either points or parts). */
  moverSelection: number[];
  hoverMover: number | null;
  /** What the moving-part tool places. */
  moverKind: MotionKind;
  moverShape: MoverShapeKind;
  /** Playing the scheduled motions (slide, turn) in the editor. */
  previewing: boolean;
  stamp: StampKind;
  stampParams: StampParams;
  eraserPx: number;
  snap: boolean;
  snapStep: number;
  /** Library robot drawn at the start for scale ("" = none). */
  silhouetteId: string;
  view: Viewport;
  serverIssues: Issue[];
  setTool(t: CourseTool): void;
  set(p: Partial<CourseEditorState>): void;
  setView(v: Viewport): void;
}

export const useCourseEditor = create<CourseEditorState>()((set, get) => ({
  ...docSlice<CourseSpec, CourseEditorState>(set, get, emptyCourse(newCourseId(), "Untitled course")),
  tool: "draw",
  selection: [],
  hoverPoint: null,
  hoverLine: null,
  moverSelection: [],
  hoverMover: null,
  moverKind: "slide",
  moverShape: "capsule",
  previewing: false,
  stamp: "stairs_up",
  stampParams: { width: 2, height: 0.6, count: 4 },
  eraserPx: 18,
  snap: false,
  snapStep: 0.1,
  silhouetteId: "",
  view: makeViewport({ scale: 40, cx: 10, cy: 1, width: 0, height: 0 }),
  serverIssues: [],
  setTool: (tool) => set({ tool }),
  set: (p) => set(p),
  setView: (view) => set({ view }),
}));

export const courseDoc = () => useCourseEditor.getState().history.present;

// Issues from a failed save describe that version; drop them once it is edited.
useCourseEditor.subscribe((s, prev) => {
  if (s.history.present !== prev.history.present && s.serverIssues.length && s.serverIssues === prev.serverIssues) {
    useCourseEditor.setState({ serverIssues: [] });
  }
});

// A point selection is places in the terrain's lines ("line:index"), so it
// holds only while each place is the same point. Moving the selected points
// keeps that. Any other change to the terrain (a stroke, the eraser, a stamp,
// undo, redo, going back to the saved version) can put another point in a
// selected place, and Delete would then remove that one: drop the selection.
useCourseEditor.subscribe((s, prev) => {
  const [terrain, before] = [s.history.present.terrain, prev.history.present.terrain];
  if (terrain === before || !s.selection.length || s.selection !== prev.selection) return;
  if (!samePointsExcept(before, terrain, new Set(s.selection))) useCourseEditor.setState({ selection: [] });
});

/**
 * The editor's motion preview clock, seconds since the preview started (kept
 * out of the store so playing it does not re-render the panels).
 */
export const coursePreview = { t: 0, last: 0 };

export function setPreviewing(on: boolean): void {
  coursePreview.t = 0;
  coursePreview.last = performance.now();
  useCourseEditor.setState({ previewing: on });
}

/** Advance the preview clock to now and return its time. */
export function previewTime(): number {
  const now = performance.now();
  coursePreview.t += Math.min(0.25, Math.max(0, (now - coursePreview.last) / 1000));
  coursePreview.last = now;
  return coursePreview.t;
}
