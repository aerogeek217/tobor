// Build workspace state: the robot being edited plus editor UI state.
import { create } from "zustand";
import type { Issue, RobotSpec, Vec2 } from "../api/types";
import { docSlice, type DocSlice } from "./docStore";
import { emptyRobot, newRobotId, DEFAULTS } from "../model/robot";
import { makeViewport, type Viewport } from "../render/viewport";

export type BuildTool = "select" | "bone" | "wheel" | "joint" | "sensor";
export type SensorKind = "rangefinder" | "contact";

export interface JointPicker {
  anchor: Vec2;
  candidates: number[];
  screen: Vec2;
}

export interface RobotEditorState extends DocSlice<RobotSpec> {
  selection: string[];
  hover: string | null;
  tool: BuildTool;
  boneRadius: number;
  wheelRadius: number;
  sensorKind: SensorKind;
  /** Starting a bone on an existing part hinges it there. */
  autoHinge: boolean;
  snap: boolean;
  snapStep: number;
  view: Viewport;
  mode: "design" | "drive";
  jointPicker: JointPicker | null;
  /** Issues returned by the backend on the last failed save. */
  serverIssues: Issue[];
  setSelection(keys: string[]): void;
  setHover(key: string | null): void;
  setTool(t: BuildTool): void;
  set(p: Partial<RobotEditorState>): void;
  setView(v: Viewport): void;
}

export const useRobotEditor = create<RobotEditorState>()((set, get) => ({
  ...docSlice<RobotSpec, RobotEditorState>(set, get, emptyRobot(newRobotId(), "Untitled robot")),
  selection: [],
  hover: null,
  tool: "select",
  boneRadius: DEFAULTS.boneRadius,
  wheelRadius: DEFAULTS.wheelRadius,
  sensorKind: "rangefinder",
  autoHinge: true,
  snap: true,
  snapStep: 0.05,
  view: makeViewport({ scale: 260, cy: 0.5, width: 0, height: 0 }),
  mode: "design",
  jointPicker: null,
  serverIssues: [],
  setSelection: (selection) => set({ selection }),
  setHover: (hover) => (get().hover === hover ? undefined : set({ hover })),
  setTool: (tool) => set({ tool, jointPicker: null }),
  set: (p) => set(p),
  setView: (view) => set({ view }),
}));

export const robotDoc = () => useRobotEditor.getState().history.present;

// Issues from a failed save describe that version; drop them once it is edited.
useRobotEditor.subscribe((s, prev) => {
  if (s.history.present !== prev.history.present && s.serverIssues.length && s.serverIssues === prev.serverIssues) {
    useRobotEditor.setState({ serverIssues: [] });
  }
});
