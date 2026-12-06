// Course workspace state: the course being edited plus editor UI state.
import { create } from "zustand";
import type { CourseSpec, Issue } from "../api/types";
import { docSlice, type DocSlice } from "./docStore";
import { emptyCourse, type StampKind, type StampParams } from "../model/course";
import { newCourseId } from "../model/robot";
import { makeViewport, type Viewport } from "../render/viewport";

export type CourseTool = "draw" | "line" | "edit" | "erase" | "stamp" | "start" | "goal";

export interface CourseEditorState extends DocSlice<CourseSpec> {
  tool: CourseTool;
  /** Selected terrain points as "line:index". */
  selection: string[];
  hoverPoint: string | null;
  hoverLine: number | null;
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
