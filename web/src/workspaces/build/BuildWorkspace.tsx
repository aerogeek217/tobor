import { useCallback, useEffect, useMemo, type ReactNode } from "react";
import { Inspector } from "../../components/Inspector";
import { useRobotEditor, type BuildTool } from "../../state/robotStore";
import { InfoTip } from "../../components/Tip";
import { selectServerReady, useApp } from "../../state/appStore";
import { WorldCanvas, isTyping } from "../../components/WorldCanvas";
import { Icon } from "../../components/icons";
import { Section, Segmented, Switch, NumberField } from "../../components/fields";
import { IssueBadges, IssuesList } from "../../components/IssuesList";
import { drawGrid } from "../../render/grid";
import { drawRobot } from "../../render/drawRobot";
import { fitBox } from "../../render/viewport";
import { robotBounds } from "../../model/robot";
import { validateRobot, targetKey, mergeIssues, type EditorIssue } from "../../model/validate";
import { ioLayout } from "../../model/layout";
import { addJoint, moveSelection, selKey } from "../../model/robotEdits";
import { LIMITS, type IssueTarget, type RobotSpec, type Vec2 } from "../../api/types";
import { useBuildController } from "./useBuildController";
import { BuildInspector, deleteSel, duplicateSel, mirrorSel } from "./BuildInspector";
import { BrainIoList, IoTotals } from "./BrainIoPanel";
import { DriveCanvas, TestDrivePanel } from "./TestDrive";
import { MODE_KEY } from "../../api/playground";

const TOOLS: Array<{ id: BuildTool; label: string; key: string; icon: ReactNode; hint: string }> = [
  { id: "select", label: "Select / move", key: "V", icon: Icon.select, hint: "Click to select, drag to move, drag handles to reshape. Shift adds; drag empty space to box-select. Alt-drag an end to detach it." },
  { id: "bone", label: "Bone", key: "B", icon: Icon.bone, hint: "Drag to draw a bone. Starting on an existing part hinges the new bone to it. [ ] change radius." },
  { id: "wheel", label: "Wheel", key: "W", icon: Icon.wheel, hint: "Click to place a wheel, or drag to size it. Placing it on a part adds a spinning axle. [ ] change radius." },
  { id: "joint", label: "Joint", key: "J", icon: Icon.joint, hint: "Click where two parts overlap to hinge them there." },
  { id: "sensor", label: "Sensor", key: "S", icon: Icon.sensor, hint: "Rangefinder: press on a part and drag out the ray. Contact: click a part. R / C switch kind." },
];

function useIssues() {
  const robot = useRobotEditor((s) => s.history.present);
  const server = useRobotEditor((s) => s.serverIssues);
  return useMemo<EditorIssue[]>(() => mergeIssues(validateRobot(robot), server), [robot, server]);
}

/** Survives workspace switches, so returning to a workspace keeps its view. */
const fitted = { loadCount: -1 };

function fitView() {
  const s = useRobotEditor.getState();
  const b = robotBounds(s.history.present);
  if (!Number.isFinite(b.minX)) {
    s.setView({ ...s.view, cx: 0, cy: 0.5, scale: 260 });
    return;
  }
  const pad = 0.3;
  s.setView(fitBox(s.view, { minX: b.minX - pad, minY: b.minY - pad, maxX: b.maxX + pad, maxY: b.maxY + pad }, 60, 700));
}

function pickTarget(t: IssueTarget) {
  if (t.type === "part" || t.type === "joint" || t.type === "sensor") useRobotEditor.getState().setSelection([selKey(t.type, t.id)]);
}

function DesignCanvas({ issues }: { issues: EditorIssue[] }) {
  const view = useRobotEditor((s) => s.view);
  const setView = useRobotEditor((s) => s.setView);
  const tool = useRobotEditor((s) => s.tool);
  const robot = useRobotEditor((s) => s.history.present);
  const picker = useRobotEditor((s) => s.jointPicker);
  const ctl = useBuildController();

  const flagged = useMemo(() => new Set(issues.filter((i) => i.severity === "error").map((i) => targetKey(i.target))), [issues]);

  const draw = useCallback(
    (ctx: CanvasRenderingContext2D, v: typeof view) => {
      const s = useRobotEditor.getState();
      drawGrid(ctx, v);
      drawRobot(ctx, s.history.present, null, {
        view: v,
        selected: new Set(s.selection),
        hovered: s.hover,
        flagged,
      });
      ctl.drawOverlay(ctx, v);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [flagged],
  );
  const subscribe = useCallback((inv: () => void) => useRobotEditor.subscribe(inv), []);

  return (
    <WorldCanvas view={view} onView={setView} draw={draw} handlers={ctl.handlers} subscribe={subscribe} cursor={tool === "select" ? ctl.cursor : "crosshair"}>
      {robot.parts.length === 0 && (
        <div className="empty-state">
          <div className="card">
            <h2>An empty drafting table</h2>
            <p>Draw a body with the bone tool, add wheels or legs, hinge them with joints, then give it eyes.</p>
            <div className="keys">
              <span><kbd>B</kbd> bone</span>
              <span><kbd>W</kbd> wheel</span>
              <span><kbd>J</kbd> joint</span>
              <span><kbd>S</kbd> sensor</span>
            </div>
          </div>
        </div>
      )}
      {picker && (
        <div className="floating picker" style={{ left: picker.screen.x + 12, top: picker.screen.y + 12 }}>
          <div className="label" style={{ padding: "2px 8px 6px" }}>Hinge which pair?</div>
          {picker.candidates.flatMap((a, i) =>
            picker.candidates.slice(i + 1).map((b) => (
              <button
                key={`${a}-${b}`}
                onClick={() => {
                  const s = useRobotEditor.getState();
                  s.set({ jointPicker: null });
                  s.apply((d) => addJointWithSelection(d, a, b, picker.anchor));
                }}
              >
                part {a} ↔ part {b}
              </button>
            )),
          )}
        </div>
      )}
      <StatusBar status={ctl.status} cursorWorld={ctl.cursorWorld} />
    </WorldCanvas>
  );
}

function addJointWithSelection(d: RobotSpec, a: number, b: number, anchor: Vec2): RobotSpec {
  const { robot, id } = addJoint(d, a, b, anchor);
  queueMicrotask(() => useRobotEditor.getState().setSelection([selKey("joint", id)]));
  return robot;
}

function StatusBar({ status }: { status: string | null; cursorWorld: { current: Vec2 | null } }) {
  const tool = useRobotEditor((s) => s.tool);
  const snap = useRobotEditor((s) => s.snap);
  const snapStep = useRobotEditor((s) => s.snapStep);
  const scale = useRobotEditor((s) => s.view.scale);
  const set = useRobotEditor((s) => s.set);
  const hint = TOOLS.find((t) => t.id === tool)!.hint;
  return (
    <div className="statusbar" style={{ position: "absolute", left: 0, right: 0, bottom: 0 }}>
      <span className="hint">{status ? <b style={{ color: "var(--warn)" }}>{status}</b> : hint}</span>
      <button className={`chip-toggle${snap ? " on" : ""}`} onClick={() => set({ snap: !snap })} title="Grid snapping (N)">
        snap {snap ? `${snapStep} m` : "off"}
      </button>
      <span>{Math.round(scale)} px/m</span>
    </div>
  );
}

function ToolOptions() {
  const tool = useRobotEditor((s) => s.tool);
  const s = useRobotEditor();
  if (tool === "bone" || tool === "wheel") {
    return (
      <div className="floating" style={{ display: "flex", gap: 10, alignItems: "flex-end", padding: "6px 10px" }}>
        <div style={{ width: 110 }}>
          <NumberField
            label={tool === "bone" ? "bone radius" : "wheel radius"}
            unit="m"
            value={tool === "bone" ? s.boneRadius : s.wheelRadius}
            min={LIMITS.MIN_RADIUS}
            max={LIMITS.MAX_RADIUS}
            step={0.01}
            onChange={(v) => s.set(tool === "bone" ? { boneRadius: v } : { wheelRadius: v })}
          />
        </div>
        <Switch checked={s.autoHinge} onChange={(v) => s.set({ autoHinge: v })} label={<span style={{ fontSize: 12 }}>auto-hinge</span>} />
      </div>
    );
  }
  if (tool === "sensor") {
    return (
      <Segmented
        value={s.sensorKind}
        onChange={(v) => s.set({ sensorKind: v })}
        options={[
          { value: "rangefinder", label: <>Rangefinder <kbd>R</kbd></> },
          { value: "contact", label: <>Contact <kbd>C</kbd></> },
        ]}
      />
    );
  }
  return null;
}

export function BuildWorkspace() {
  const tool = useRobotEditor((s) => s.tool);
  const setTool = useRobotEditor((s) => s.setTool);
  const mode = useRobotEditor((s) => s.mode);
  const set = useRobotEditor((s) => s.set);
  const loadCount = useRobotEditor((s) => s.loadCount);
  const robot = useRobotEditor((s) => s.history.present);
  const canUndo = useRobotEditor((s) => s.history.past.length > 0);
  const canRedo = useRobotEditor((s) => s.history.future.length > 0);
  const serverReady = useApp(selectServerReady);
  const issues = useIssues();
  const layout = useMemo(() => ioLayout(robot), [robot]);
  const selection = useRobotEditor((s) => s.selection);
  const ioHighlight = useMemo(() => new Set(selection), [selection]);

  // Fit the view to each newly loaded document, once the canvas has a size.
  const measured = useRobotEditor((s) => s.view.width > 0);

  useEffect(() => {
    if (!measured || fitted.loadCount === loadCount) return;
    fitted.loadCount = loadCount;
    fitView();
  }, [loadCount, measured]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping()) return;
      const s = useRobotEditor.getState();
      const k = e.key.toLowerCase();
      const mod = e.ctrlKey || e.metaKey;
      if (mod && k === "z") {
        e.preventDefault();
        if (e.shiftKey) s.redo();
        else s.undo();
        return;
      }
      if (mod && k === "y") {
        e.preventDefault();
        s.redo();
        return;
      }
      if (k === MODE_KEY && !mod && !e.altKey) {
        s.set({ mode: s.mode === "design" ? "drive" : "design" });
        return;
      }
      if (s.mode !== "design" || e.altKey) return;
      if (mod && k === "d") {
        e.preventDefault();
        duplicateSel();
        return;
      }
      if (mod && k === "a") {
        e.preventDefault();
        const r = s.history.present;
        s.setSelection([...r.parts.map((p) => `part:${p.id}`), ...r.joints.map((j) => `joint:${j.id}`), ...r.sensors.map((x) => `sensor:${x.id}`)]);
        return;
      }
      if (mod) return;
      const tools: Record<string, BuildTool> = { v: "select", b: "bone", w: "wheel", j: "joint", s: "sensor" };
      if (tools[k]) setTool(tools[k]);
      else if (k === "r") s.set({ tool: "sensor", sensorKind: "rangefinder" });
      else if (k === "c") s.set({ tool: "sensor", sensorKind: "contact" });
      else if (k === "n") s.set({ snap: !s.snap });
      else if (k === "f") fitView();
      else if (k === "m") mirrorSel();
      else if (k === "delete" || k === "backspace") {
        e.preventDefault();
        deleteSel();
      } else if (k === "escape") {
        s.cancelGesture();
        s.set({ jointPicker: null, selection: [], tool: "select" });
      } else if (k === "[" || k === "]") {
        const f = k === "]" ? 1.15 : 1 / 1.15;
        const clamp = (v: number) => Math.min(LIMITS.MAX_RADIUS, Math.max(LIMITS.MIN_RADIUS, Number((v * f).toFixed(3))));
        if (s.tool === "wheel") s.set({ wheelRadius: clamp(s.wheelRadius) });
        else s.set({ boneRadius: clamp(s.boneRadius) });
      } else if (k.startsWith("arrow") && s.selection.length) {
        e.preventDefault();
        const step = s.snapStep * (e.shiftKey ? 10 : 1);
        const d = { arrowleft: { x: -step, y: 0 }, arrowright: { x: step, y: 0 }, arrowup: { x: 0, y: step }, arrowdown: { x: 0, y: -step } }[k]!;
        s.apply((r) => moveSelection(r, s.selection, d));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setTool]);

  return (
    <div className="workspace">
      <div className="rail">
        {TOOLS.map((t) => (
          <button key={t.id} className={`tool${tool === t.id && mode === "design" ? " on" : ""}`} disabled={mode !== "design"} onClick={() => setTool(t.id)}>
            {t.icon}
            <span className="tip">
              {t.label} <kbd>{t.key}</kbd>
            </span>
          </button>
        ))}
        <div className="sep" />
        <button className="tool" disabled={!canUndo} onClick={() => useRobotEditor.getState().undo()}>
          {Icon.undo}
          <span className="tip">Undo <kbd>Ctrl Z</kbd></span>
        </button>
        <button className="tool" disabled={!canRedo} onClick={() => useRobotEditor.getState().redo()}>
          {Icon.redo}
          <span className="tip">Redo <kbd>Ctrl ⇧ Z</kbd></span>
        </button>
        <button className="tool" onClick={fitView} disabled={mode !== "design"}>
          {Icon.fit}
          <span className="tip">Fit view <kbd>F</kbd></span>
        </button>
      </div>

      <div className="stage">
        {mode === "design" ? <DesignCanvas issues={issues} /> : <DriveCanvas />}
        <div className="overlay-top">
          <Segmented
            value={mode}
            onChange={(m) => set({ mode: m })}
            options={[
              { value: "design", label: "Design" },
              { value: "drive", label: <>Test drive <kbd>T</kbd></>, title: serverReady ? "Drive the robot in the live simulator" : "Needs the Tobor server" },
            ]}
          />
          {mode === "design" && <ToolOptions />}
        </div>
      </div>

      <Inspector label="Robot settings">
        {mode === "design" ? (
          <>
            <BuildInspector />
            <Section title="Issues" collapsible right={<IssueBadges issues={issues} />}>
              <IssuesList issues={issues} onPick={pickTarget} />
            </Section>
            <Section
              title={
                <>
                  Brain I/O
                  <InfoTip text="What the brain will see and control, in order (default brain: 1.5 Hz clock). Click a row to select its joint or sensor." />
                </>
              }
              collapsible
              right={<IoTotals layout={layout} />}
            >
              <BrainIoList layout={layout} highlight={ioHighlight} />
            </Section>
          </>
        ) : (
          <TestDrivePanel />
        )}
      </Inspector>
    </div>
  );
}
