// Test drive: run the robot in the server playground and drive its motors by
// keyboard or sliders. Built strictly to protocol.rs; the server side is
// integration-tested later.
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { create } from "zustand";
import type { CourseSpec, IoLayout, RobotSpec } from "../../api/types";
import { PlaygroundSession, assignKeys, type KeyBinding } from "../../api/playground";
import { markErrorHandled, selectServerReady, useApp, ws } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { WorldCanvas } from "../../components/WorldCanvas";
import { isTyping } from "../../components/WorldCanvas";
import { Icon } from "../../components/icons";
import { Section, Switch } from "../../components/fields";
import { InfoTip } from "../../components/Tip";
import { IssuesList } from "../../components/IssuesList";
import { drawGrid } from "../../render/grid";
import { drawCourse } from "../../render/drawCourse";
import { drawRobot, restPoseAt, applyPartTransform } from "../../render/drawRobot";
import { makeViewport, type Viewport } from "../../render/viewport";
import { hasErrors, validateCourse, validateRobot } from "../../model/validate";
import { ioLayout } from "../../model/layout";
import { robotScale, shapeCenter } from "../../model/robot";
import { FollowCamera } from "../../render/followCamera";
import { hasScheduled, scheduledPose } from "../../model/movers";
import { BrainIoList } from "./BrainIoPanel";

let session: PlaygroundSession | null = null;
/** The one playground session for this connection (the server allows one). */
export function playground(): PlaygroundSession {
  if (!session) {
    session = new PlaygroundSession(ws);
    session.onError = markErrorHandled;
  }
  return session;
}

interface DriveUi {
  courseId: string;
  follow: boolean;
  latch: boolean;
  slider: number[];
  held: Set<string>;
  set(p: Partial<DriveUi>): void;
}
export const useDrive = create<DriveUi>()((set) => ({
  courseId: "",
  follow: true,
  latch: false,
  slider: [],
  held: new Set(),
  set: (p) => set(p),
}));

function useSession() {
  const s = playground();
  useSyncExternalStore(
    (fn) => s.subscribe(fn),
    () => `${s.state}|${s.layout ? 1 : 0}|${s.error}|${s.mirrored}`,
  );
  return s;
}

/** Re-render at most ~`hz` times a second while frames arrive. */
function useFrameTick(hz = 12) {
  const [, setN] = useState(0);
  useEffect(() => {
    let last = 0;
    return playground().onFrame(() => {
      const now = performance.now();
      if (now - last > 1000 / hz) {
        last = now;
        setN((n) => n + 1);
      }
    });
  }, [hz]);
}

/** The saved course to drive on: the one chosen, else Flat run, else the first. */
function selectedCourse(courseId: string, library: CourseSpec[]): CourseSpec | undefined {
  return library.find((c) => c.id === courseId) ?? library.find((c) => c.id === "flat-run") ?? library[0];
}

/**
 * Follow the drive keys on `target` into `useDrive`'s `held`, until the
 * returned function is called. No key stays held after that: with nothing
 * listening its release would be missed, and the next session would start
 * with that joint driven and no key down.
 */
export function followDriveKeys(target: Pick<Window, "addEventListener" | "removeEventListener">, keys: KeyBinding[]): () => void {
  const down = (e: KeyboardEvent) => {
    if (isTyping() || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (keys.some((b) => b.plus === k || b.minus === k)) {
      e.preventDefault();
      e.stopPropagation();
      if (!useDrive.getState().held.has(k)) useDrive.getState().set({ held: new Set([...useDrive.getState().held, k]) });
    }
  };
  const up = (e: KeyboardEvent) => {
    const k = e.key.toLowerCase();
    const held = useDrive.getState().held;
    if (held.has(k)) {
      const n = new Set(held);
      n.delete(k);
      useDrive.getState().set({ held: n });
    }
  };
  const blur = () => useDrive.getState().set({ held: new Set() });
  target.addEventListener("keydown", down, true);
  target.addEventListener("keyup", up, true);
  target.addEventListener("blur", blur);
  return () => {
    target.removeEventListener("keydown", down, true);
    target.removeEventListener("keyup", up, true);
    target.removeEventListener("blur", blur);
    blur();
  };
}

/**
 * The joints and readings the panel lists: the driven robot's while a
 * session runs, else the robot's as it is in the editor. A session that has
 * ended keeps its layout, which says nothing about the robot now.
 */
export function panelLayout(s: Pick<PlaygroundSession, "state" | "layout">, robot: RobotSpec): IoLayout {
  return (s.state === "running" ? s.layout : null) ?? ioLayout(robot);
}

// ---------------------------------------------------------------- canvas

export function DriveCanvas() {
  const robot = useRobotEditor((s) => s.history.present);
  const library = useApp((s) => s.courses);
  const courseId = useDrive((s) => s.courseId);
  const course = selectedCourse(courseId, library);
  const s = useSession();
  const backendKind = useApp((st) => st.backendKind);
  const [view, setView] = useState<Viewport>(() => makeViewport({ scale: 120 }));
  const fitted = useRef<string>("");
  // No server, so no physics: the scheduled parts (slide, turn) still play
  // their timing so the course reads as it will move; hinged and loose parts
  // stay as placed.
  const schedulePreview = backendKind === "local" && !!course && hasScheduled(course);
  const t0 = useRef(performance.now());
  const sched = useRef<Float32Array | null>(null);
  const cam = useRef(new FollowCamera(6, 2)).current;
  const lastT = useRef(performance.now());

  // Frame the start whenever the course or robot changes.
  useEffect(() => {
    if (!course) return;
    const key = `${course.id}|${robot.id}|${view.width > 1}`;
    if (fitted.current === key) return;
    fitted.current = key;
    const sc = robotScale(robot);
    const scale = Math.max(20, Math.min(600, view.height / (sc * 6), view.width / (sc * 8)));
    const ahead = (course.goal.x >= course.start.x ? 1 : -1) * Math.min(sc * 2, view.width / scale / 4);
    setView((v) => ({ ...v, scale, cx: course.start.x + ahead, cy: course.start.y + sc * 1.2 }));
    cam.reset();
  }, [course, robot, view.width, view.height]);

  const draw = (ctx: CanvasRenderingContext2D, v0: Viewport) => {
    let v = v0;
    const now = performance.now();
    const dt = (now - lastT.current) / 1000;
    lastT.current = now;
    const running = s.state === "running" && s.frame && s.robot;
    const r: RobotSpec = (running ? s.robot : robot) ?? robot;
    const pose = running ? s.frame!.transforms(0, 0) : null;
    const mirrored = running ? s.mirrored : !!course && course.goal.x < course.start.x;
    // Camera follows the core (in authored coordinates).
    if (running && useDrive.getState().follow) {
      const ci = r.parts.findIndex((p) => p.id === r.core);
      if (ci >= 0) {
        const c = applyPartTransform(pose, ci, shapeCenter(r.parts[ci].shape));
        // Time-based smoothing with a velocity lead (frame-rate independent,
        // no lag behind a fast robot).
        if (!cam.active) cam.place(v.cx, v.cy);
        const p = cam.update(mirrored ? -c.x : c.x, c.y, dt);
        v = { ...v, cx: p.x, cy: p.y };
      }
    }
    drawGrid(ctx, v);
    const shown = running && s.course ? s.course : course;
    if (shown) {
      let moverPose: ArrayLike<number> | null = null;
      if (running) moverPose = s.moverPose();
      else if (schedulePreview) {
        sched.current = scheduledPose(shown.movers ?? [], (now - t0.current) / 1000, sched.current ?? undefined);
        moverPose = sched.current;
      }
      drawCourse(ctx, shown, { view: v, moverPose, moversMirrored: running ? s.mirrored : false });
    }
    if (running) {
      drawRobot(ctx, r, pose, { view: v, mirrored, readings: s.sensorReadings(), showRays: true });
    } else if (course) {
      // Preview: the rest pose where the simulator would spawn it.
      const start = mirrored ? { x: -course.start.x, y: course.start.y } : course.start;
      drawRobot(ctx, r, restPoseAt(r, start), { view: v, mirrored, alpha: 0.55, showLimits: false });
    }
  };

  const subscribe = useMemo(() => (inv: () => void) => s.onFrame(inv), [s]);

  return (
    <WorldCanvas
      view={view}
      onView={(v) => {
        // Manual pan/zoom while following: keep the camera where it is drawn.
        if (cam.active && (v.cx !== view.cx || v.cy !== view.cy)) {
          const c = { x: cam.x, y: cam.y };
          cam.reset();
          if (v.scale === view.scale) {
            // A pan: stop following, continuing from where the camera is drawn.
            useDrive.getState().set({ follow: false });
            setView({ ...v, cx: c.x + (v.cx - view.cx), cy: c.y + (v.cy - view.cy) });
          } else {
            // A zoom: keep following at the new scale.
            setView({ ...v, cx: c.x, cy: c.y });
          }
          return;
        }
        setView(v);
      }}
      draw={draw}
      subscribe={subscribe}
      continuous={s.state === "running" || schedulePreview}
    >
      <div className="overlay-top" style={{ justifyContent: "flex-end" }}>
        {s.state === "running" && (
          <span className="floating" style={{ display: "flex", gap: 8, alignItems: "center", padding: "5px 10px" }}>
            <span className="live-dot" />
            <span className="mono">LIVE{s.mirrored ? " · mirrored" : ""}</span>
          </span>
        )}
      </div>
    </WorldCanvas>
  );
}

// ---------------------------------------------------------------- panel

export function TestDrivePanel() {
  const ready = useApp(selectServerReady);
  const backendKind = useApp((s) => s.backendKind);
  const library = useApp((s) => s.courses);
  const robot = useRobotEditor((s) => s.history.present);
  const ui = useDrive();
  const s = useSession();
  useFrameTick(12);

  const robotIssues = useMemo(() => validateRobot(robot, { hints: false }), [robot]);
  const course = selectedCourse(ui.courseId, library);
  const courseIssues = useMemo(() => (course ? validateCourse(course) : []), [course]);
  const layout = panelLayout(s, robot);
  const keys = useMemo(() => assignKeys(layout.outputs.length), [layout.outputs.length]);
  const running = s.state === "running";
  const canStart = ready && !!course && !hasErrors(robotIssues) && !hasErrors(courseIssues);

  // Keyboard driving.
  useEffect(() => followDriveKeys(window, keys), [keys]);

  // Action loop: keys override sliders (momentary) or nudge them (latch).
  useEffect(() => {
    if (!running) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const d = useDrive.getState();
      const slider = layout.outputs.map((_, i) => d.slider[i] ?? 0);
      let sliderChanged = false;
      keys.forEach((b, i) => {
        const dir = (d.held.has(b.plus) ? 1 : 0) - (d.held.has(b.minus) ? 1 : 0);
        let v = slider[i];
        if (d.latch) {
          if (dir !== 0) {
            slider[i] = Math.max(-1, Math.min(1, slider[i] + dir * dt * 1.5));
            sliderChanged = true;
          }
          v = slider[i];
        } else if (d.held.has(b.plus) || d.held.has(b.minus)) {
          v = dir;
        }
        s.setAction(i, v);
      });
      if (sliderChanged) d.set({ slider });
      s.flush();
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running, keys, layout.outputs, s]);

  // Stop the playground when leaving test drive.
  useEffect(() => () => {
    const p = playground();
    if (p.state === "running" || p.state === "starting") p.stop();
  }, []);

  const start = () => {
    if (!course) return;
    useDrive.getState().set({ slider: layout.outputs.map(() => 0), follow: true });
    s.start(robot, course);
  };

  const readings = s.readings();
  const jointName = (id: number | null) => {
    const j = robot.joints.find((x) => x.id === id);
    return j ? `joint ${id} · ${j.motor.type}` : `joint ${id}`;
  };

  return (
    <>
      <Section
        title={
          <>
            Test drive
            <InfoTip text="Drive the robot yourself in the server's physics, as it is in the editor (unsaved changes included). No time limits; if it leaves the course it starts again." />
          </>
        }
        right={running ? <span className="live-dot" /> : null}
      >
        {!ready && (
          <p className="note box" style={{ marginTop: 0 }}>
            {backendKind === "local" ? (
              <>
                Needs the Tobor server: <code>cargo run --release -p tobor-server</code>
                {course && hasScheduled(course) && (
                  <InfoTip text="Without the server there is no physics: sliding and turning parts play their timing here, and swinging and loose parts stay where they are placed." />
                )}
              </>
            ) : (
              "Connecting to the server…"
            )}
          </p>
        )}
        <div className="field" style={{ marginTop: 10 }}>
          <span className="label">course</span>
          <select className="text-input" value={course?.id ?? ""} onChange={(e) => ui.set({ courseId: e.target.value })}>
            {library.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </div>
        <div className="btn-row">
          <button className="btn primary" disabled={!canStart} onClick={start} title={running ? "Restart with the current robot" : "Start"}>
            {Icon.play} {running || s.state === "starting" ? "Restart" : "Start"}
          </button>
          <button className="btn" disabled={!running} onClick={() => s.reset()} title="Put the robot back at the start">
            {Icon.reset} Reset
          </button>
          <button className="btn ghost" disabled={!running && s.state !== "starting"} onClick={() => s.stop()}>
            {Icon.stop} Stop
          </button>
        </div>
        {s.state === "starting" && <p className="note">Starting…</p>}
        {s.state === "error" && (
          <div style={{ marginTop: 10 }}>
            <p className="note" style={{ color: "var(--danger)" }}>{s.error}</p>
            {s.issues.length > 0 && <IssuesList issues={s.issues} />}
          </div>
        )}
        {ready && hasErrors(robotIssues) && <p className="note" style={{ color: "var(--danger)" }}>Fix the robot's errors (Issues) before driving it.</p>}
        {ready && course && hasErrors(courseIssues) && <p className="note" style={{ color: "var(--danger)" }}>The chosen course is not valid: {courseIssues[0].message}</p>}
        {running && s.mirrored && (
          <p className="note">
            mirrored course
            <InfoTip text="This course runs right to left: the simulator mirrors it so the robot travels to the right, and draws the robot reflected." />
          </p>
        )}
      </Section>

      <Section
        title="Controls"
        right={<Switch checked={ui.latch} onChange={(v) => ui.set({ latch: v })} label={<span className="label">latch</span>} title="Off: keys drive ±1 while held. On: keys move the slider and it stays." />}
      >
        {layout.outputs.length === 0 && <p className="note" style={{ marginTop: 0 }}>This robot has no driven joints.</p>}
        <div className="keymap">
          {layout.outputs.map((o, i) => {
            const b = keys[i];
            const applied = readings?.actions[i];
            return (
              <div key={i}>
                <div className="drive-row">
                  <span className="keys">
                    <span className={`keycap${ui.held.has(b.minus) ? " down" : ""}`}>{b.minus || "–"}</span>
                    <span className={`keycap${ui.held.has(b.plus) ? " down" : ""}`}>{b.plus || "–"}</span>
                  </span>
                  <span className="lbl">
                    <span>{jointName(o.target)}</span>
                    <span style={{ color: "var(--muted)" }}>{o.name === "target_angle" ? "angle" : "speed"}</span>
                  </span>
                  <span className="v">{applied !== undefined ? applied.toFixed(2) : (ui.slider[i] ?? 0).toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.01}
                  value={ui.slider[i] ?? 0}
                  onChange={(e) => {
                    const sl = layout.outputs.map((_, k) => ui.slider[k] ?? 0);
                    sl[i] = Number(e.target.value);
                    ui.set({ slider: sl });
                  }}
                  onDoubleClick={() => {
                    const sl = layout.outputs.map((_, k) => ui.slider[k] ?? 0);
                    sl[i] = 0;
                    ui.set({ slider: sl });
                  }}
                />
              </div>
            );
          })}
        </div>
        <div className="row" style={{ marginTop: 12 }}>
          <Switch checked={ui.follow} onChange={(v) => ui.set({ follow: v })} label="Follow camera" />
          <button className="btn small ghost" onClick={() => ui.set({ slider: layout.outputs.map(() => 0) })}>
            Zero all
          </button>
        </div>
      </Section>

      <Section title="Live readings" collapsible defaultOpen right={<span className="fps">{running ? `${s.frameCount} frames` : "—"}</span>}>
        <BrainIoList layout={layout} observations={readings?.observations} actions={readings?.actions} />
      </Section>
    </>
  );
}
