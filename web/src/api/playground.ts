// Client side of the live playground (protocol.rs: PlaygroundStart / Input /
// Reset / Stop, PlaygroundStarted / Stopped, binary kind-1 frames at 60 Hz).
// Framework-free so it can be unit-tested with a fake socket.
import type { ClientMsg, CourseSpec, IoLayout, Issue, RobotSpec, ServerMsg } from "./types";
import type { Trajectory } from "./trajectory";
import type { WsStatus } from "./wsClient";

export interface PlaygroundTransport {
  send(msg: ClientMsg): boolean;
  on<T extends ServerMsg["type"]>(type: T, fn: (m: Extract<ServerMsg, { type: T }>) => void): () => void;
  onBinary(fn: (t: Trajectory) => void): () => void;
  onStatus(fn: (s: WsStatus) => void): () => void;
}

export type PlaygroundState = "idle" | "starting" | "running" | "stopped" | "error";

export class PlaygroundSession {
  state: PlaygroundState = "idle";
  layout: IoLayout | null = null;
  nParts = 0;
  /** Moving parts of the course, each with a transform in every frame. */
  nMovers = 0;
  mirrored = false;
  /** Latest frame. */
  frame: Trajectory | null = null;
  frameCount = 0;
  error: string | null = null;
  issues: Issue[] = [];
  /** Commands per driven joint, in layout order, each in [−1, 1]. */
  actions: number[] = [];
  /** The robot that was started (for drawing). */
  robot: RobotSpec | null = null;
  course: CourseSpec | null = null;

  /** Called with the server's error message when this session shows it (to suppress duplicate toasts). */
  onError: ((msg: object) => void) | null = null;
  private sentActions = "";
  private unsub: Array<() => void> = [];
  private listeners = new Set<() => void>();
  private frameListeners = new Set<() => void>();
  private readonly t: PlaygroundTransport;

  constructor(transport: PlaygroundTransport) {
    this.t = transport;
    this.unsub.push(
      transport.on("playground_started", (m) => {
        if (this.state !== "starting" && this.state !== "running") return;
        this.layout = m.layout;
        this.nParts = m.n_parts;
        this.nMovers = m.n_movers ?? 0;
        this.mirrored = m.mirrored;
        this.actions = m.layout.outputs.map(() => 0);
        this.sentActions = JSON.stringify(this.actions);
        this.state = "running";
        this.emit();
      }),
      transport.on("playground_stopped", () => {
        if (this.state === "idle") return;
        // Keep an error that arrived just before the stop visible.
        this.state = this.state === "error" ? "error" : "stopped";
        this.emit();
      }),
      transport.on("error", (m) => {
        // Errors while starting (invalid robot/course) and while running
        // (wrong input length, a simulation fault: the server then also
        // sends PlaygroundStopped) both end this session.
        if (m.request_id !== null || (this.state !== "starting" && this.state !== "running")) return;
        this.state = "error";
        this.error = m.message;
        this.issues = m.issues;
        this.onError?.(m);
        this.emit();
      }),
      transport.onBinary((traj) => {
        if (!traj.isPlayground || this.state !== "running") return;
        if (traj.header.nParts !== this.nParts && this.nParts !== 0) return;
        this.frame = traj;
        this.frameCount++;
        for (const fn of this.frameListeners) fn();
      }),
      // The server's playground belongs to the connection and ends with it:
      // no more frames will come, and a new connection has none running.
      transport.onStatus((status) => {
        if (status === "open" || (this.state !== "starting" && this.state !== "running")) return;
        this.state = "error";
        this.error = "The connection to the server was lost. Start again when it is back.";
        this.issues = [];
        this.emit();
      }),
    );
  }

  dispose(): void {
    if (this.state === "running" || this.state === "starting") this.stop();
    for (const u of this.unsub) u();
    this.unsub = [];
    this.listeners.clear();
    this.frameListeners.clear();
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
  onFrame(fn: () => void): () => void {
    this.frameListeners.add(fn);
    return () => this.frameListeners.delete(fn);
  }
  private emit() {
    for (const fn of this.listeners) fn();
  }

  start(robot: RobotSpec, course: CourseSpec): boolean {
    this.robot = robot;
    this.course = course;
    this.frame = null;
    this.frameCount = 0;
    this.error = null;
    this.issues = [];
    this.state = "starting";
    const ok = this.t.send({ type: "playground_start", robot, course });
    if (!ok) {
      this.state = "error";
      this.error = "Not connected to the server.";
    }
    this.emit();
    return ok;
  }

  reset(): void {
    this.t.send({ type: "playground_reset" });
  }

  stop(): void {
    this.t.send({ type: "playground_stop" });
    this.state = "stopped";
    this.emit();
  }

  setAction(i: number, value: number): void {
    if (i < 0 || i >= this.actions.length) return;
    this.actions[i] = Math.max(-1, Math.min(1, value));
  }

  /** Send the current actions if they changed since the last send. */
  flush(): boolean {
    if (this.state !== "running") return false;
    const json = JSON.stringify(this.actions);
    if (json === this.sentActions) return false;
    // Only what was sent counts as sent: a failed send is tried again.
    if (!this.t.send({ type: "playground_input", actions: this.actions.slice() })) return false;
    this.sentActions = json;
    return true;
  }

  /**
   * The moving parts' transforms in the latest frame (`x, y, angle` each, in
   * the simulator's frame: see `moverShapeAt` for mirrored sessions), or null
   * when the frame does not carry the course's moving parts.
   */
  moverPose(): Float32Array | null {
    if (!this.frame || !this.course) return null;
    const n = this.course.movers?.length ?? 0;
    if (n === 0 || this.frame.header.nMovers !== n) return null;
    return this.frame.movers(0, 0);
  }

  /**
   * Observation vector and applied actions from the latest frame's extra
   * block, while the session runs (its last frame is kept after it ends).
   */
  readings(): { observations: Float32Array; actions: Float32Array } | null {
    if (this.state !== "running" || !this.frame || !this.layout) return null;
    const extra = this.frame.extra(0, 0);
    const n = this.layout.inputs.length;
    return { observations: extra.subarray(0, n), actions: extra.subarray(n, n + this.layout.outputs.length) };
  }

  /** Sensor id → reading (rangefinder proximity / contact touch) from the latest frame. */
  sensorReadings(): Map<number, number> {
    const out = new Map<number, number>();
    const r = this.readings();
    if (!r || !this.layout) return out;
    this.layout.inputs.forEach((l, i) => {
      if ((l.group === "rangefinder" || l.group === "contact") && l.target !== null && i < r.observations.length) {
        out.set(l.target, r.observations[i]);
      }
    });
    return out;
  }
}

/** The key that switches between Design and Test drive: never a drive key. */
export const MODE_KEY = "t";

/** Keyboard pairs (+, −) for driven joints, in output order. */
const KEY_PAIRS: Array<[string, string]> = [
  ["e", "d"],
  ["r", "f"],
  ["y", "h"],
  ["u", "j"],
  ["i", "k"],
  ["o", "l"],
  ["w", "s"],
  ["q", "a"],
  ["p", ";"],
  ["2", "1"],
  ["4", "3"],
  ["6", "5"],
  ["8", "7"],
  ["0", "9"],
];

export interface KeyBinding {
  output: number;
  plus: string;
  minus: string;
}

export function assignKeys(nOutputs: number): KeyBinding[] {
  return Array.from({ length: nOutputs }, (_, i) =>
    i < KEY_PAIRS.length ? { output: i, plus: KEY_PAIRS[i][0], minus: KEY_PAIRS[i][1] } : { output: i, plus: "", minus: "" },
  );
}
