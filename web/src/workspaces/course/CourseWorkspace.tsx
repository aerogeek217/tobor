import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import type { CourseSpec, GenParams, RobotSpec, TerrainFeature } from "../../api/types";
import { ALL_TERRAIN_FEATURES } from "../../api/types";
import { useCourseEditor, type CourseTool } from "../../state/courseStore";
import { useRobotEditor } from "../../state/robotStore";
import { useApp } from "../../state/appStore";
import { loadUnsavedCourse } from "../../state/library";
import { WorldCanvas, isTyping } from "../../components/WorldCanvas";
import { Icon } from "../../components/icons";
import { NumberField, Section, Segmented, TextField } from "../../components/fields";
import { IssueBadges, IssuesList } from "../../components/IssuesList";
import { drawGrid } from "../../render/grid";
import { drawCourse } from "../../render/drawCourse";
import { drawRobot, restPoseAt } from "../../render/drawRobot";
import { fitBox } from "../../render/viewport";
import { courseBounds, STAMP_LABELS, type StampKind } from "../../model/course";
import { dist, isXMonotonic } from "../../model/geometry";
import { newCourseId, robotScale } from "../../model/robot";
import { validateCourse, mergeIssues, type EditorIssue } from "../../model/validate";
import { BackendError } from "../../api/backend";
import { parseRef, useCourseController } from "./useCourseController";
import * as C from "../../model/course";

const TOOLS: Array<{ id: CourseTool; label: string; key: string; icon: ReactNode; hint: string }> = [
  { id: "draw", label: "Draw ground", key: "D", icon: Icon.draw, hint: "Drag to draw freehand ground (simplified on release). Start at a line's end to extend it." },
  { id: "line", label: "Polyline", key: "L", icon: Icon.line, hint: "Click to add points; double-click or Enter to finish, Backspace removes the last point, Esc cancels." },
  { id: "edit", label: "Edit points", key: "E", icon: Icon.edit, hint: "Drag points to move; click a segment to insert a point; Alt-click or Delete removes points. Drag flags and the goal radius handle." },
  { id: "erase", label: "Eraser", key: "X", icon: Icon.erase, hint: "Drag over terrain to erase it, cutting lines apart. [ ] change the brush size." },
  { id: "stamp", label: "Stamp", key: "P", icon: Icon.stamp, hint: "Click on the ground to insert the chosen shape; the ground after it shifts to stay continuous. [ ] width, Shift+[ ] height." },
  { id: "start", label: "Start flag", key: "S", icon: Icon.start, hint: "Click or drag to place the start; it snaps to the ground below." },
  { id: "goal", label: "Goal flag", key: "G", icon: Icon.goal, hint: "Click or drag to place the goal; drag the ring handle to change the goal radius." },
];

function useCourseIssues(): EditorIssue[] {
  const c = useCourseEditor((s) => s.history.present);
  const server = useCourseEditor((s) => s.serverIssues);
  return useMemo(() => mergeIssues(validateCourse(c), server), [c, server]);
}

/** Survives workspace switches, so returning to a workspace keeps its view. */
const fitted = { loadCount: -1 };

function fitView() {
  const s = useCourseEditor.getState();
  const b = courseBounds(s.history.present);
  if (!Number.isFinite(b.minX)) return;
  const padY = Math.max(1, (b.maxY - b.minY) * 0.3);
  const v = fitBox(s.view, { minX: b.minX - 1, minY: b.minY - padY, maxX: b.maxX + 1, maxY: b.maxY + padY + 1.5 }, 40, 400);
  // Sit the terrain in the lower part of the view: the sky is where robots move.
  const spare = v.height / v.scale - (b.maxY - b.minY + 2 * padY + 1.5);
  s.setView(spare > 0 ? { ...v, cy: v.cy + spare * 0.25 } : v);
}

function useSilhouetteRobot(): RobotSpec | null {
  const id = useCourseEditor((s) => s.silhouetteId);
  const robots = useApp((s) => s.robots);
  const editing = useRobotEditor((s) => s.history.present);
  if (!id) return null;
  if (id === "__editing__") return editing.parts.length ? editing : null;
  return robots.find((r) => r.id === id) ?? null;
}

function CourseCanvas() {
  const view = useCourseEditor((s) => s.view);
  const setView = useCourseEditor((s) => s.setView);
  const tool = useCourseEditor((s) => s.tool);
  const robot = useSilhouetteRobot();
  const ctl = useCourseController();
  const snap = useCourseEditor((s) => s.snap);
  const snapStep = useCourseEditor((s) => s.snapStep);
  const set = useCourseEditor((s) => s.set);
  const empty = useCourseEditor((s) => s.history.present.terrain.length === 0);

  const draw = useCallback(
    (ctx: CanvasRenderingContext2D, v: typeof view) => {
      const s = useCourseEditor.getState();
      const c = s.history.present;
      drawGrid(ctx, v);
      drawCourse(ctx, c, {
        view: v,
        showPoints: s.tool === "edit",
        selectedPoints: new Set(s.selection),
        hoverPoint: s.hoverPoint,
        hoverLine: s.hoverLine,
        activeFlag: s.tool === "start" ? "start" : s.tool === "goal" ? "goal" : null,
      });
      if (robot) {
        // Silhouette at the spawn point, as the simulator places it. Leftward
        // courses run mirrored, so the robot faces −x here.
        const leftward = c.goal.x < c.start.x;
        const start = leftward ? { x: -c.start.x, y: c.start.y } : c.start;
        drawRobot(ctx, robot, restPoseAt(robot, start), { view: v, mirrored: leftward, alpha: 0.5, showLimits: false, showJoints: false });
      }
      ctl.drawOverlay(ctx, v);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [robot],
  );
  const subscribe = useCallback((inv: () => void) => useCourseEditor.subscribe(inv), []);

  // Tool-local keys (line tool).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping() || useCourseEditor.getState().tool !== "line" || !ctl.hasPending()) return;
      if (e.key === "Enter") ctl.finishLine();
      else if (e.key === "Escape") ctl.cancelLine();
      else if (e.key === "Backspace") ctl.popLine();
      else return;
      e.preventDefault();
      e.stopImmediatePropagation();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [ctl]);

  return (
    <WorldCanvas view={view} onView={setView} draw={draw} handlers={ctl.handlers} subscribe={subscribe} cursor={ctl.cursor}>
      {empty && (
        <div className="empty-state">
          <div className="card">
            <h2>No ground yet</h2>
            <p>Draw some terrain, drop in a stamp, or generate a course from the inspector.</p>
            <div className="keys">
              <span><kbd>D</kbd> draw</span>
              <span><kbd>P</kbd> stamp</span>
              <span><kbd>S</kbd>/<kbd>G</kbd> flags</span>
            </div>
          </div>
        </div>
      )}
      <div className="statusbar" style={{ position: "absolute", left: 0, right: 0, bottom: 0 }}>
        <span className="hint">{ctl.status ? <b>{ctl.status}</b> : TOOLS.find((t) => t.id === tool)!.hint}</span>
        <button className={`chip-toggle${snap ? " on" : ""}`} onClick={() => set({ snap: !snap })} title="Grid snapping (N)">
          snap {snap ? `${snapStep} m` : "off"}
        </button>
        <span>{view.scale.toFixed(0)} px/m</span>
      </div>
    </WorldCanvas>
  );
}

function ToolOptions() {
  const tool = useCourseEditor((s) => s.tool);
  const s = useCourseEditor();
  if (tool === "stamp") {
    const p = s.stampParams;
    const kinds = Object.keys(STAMP_LABELS) as StampKind[];
    return (
      <div className="floating" style={{ display: "flex", gap: 8, alignItems: "flex-end", padding: "6px 10px" }}>
        <label className="field" style={{ width: 130 }}>
          <span className="label">shape</span>
          <select className="text-input" value={s.stamp} onChange={(e) => s.set({ stamp: e.target.value as StampKind })}>
            {kinds.map((k) => (
              <option key={k} value={k}>
                {STAMP_LABELS[k]}
              </option>
            ))}
          </select>
        </label>
        <div style={{ width: 86 }}>
          <NumberField label="width" unit="m" value={p.width} min={0.1} max={50} step={0.1} precision={2} onChange={(v) => s.set({ stampParams: { ...p, width: v } })} />
        </div>
        <div style={{ width: 86 }}>
          <NumberField label={s.stamp === "pit" || s.stamp === "gap" ? "depth" : "height"} unit="m" value={p.height} min={0.01} max={20} step={0.05} precision={2} onChange={(v) => s.set({ stampParams: { ...p, height: v } })} />
        </div>
        {(s.stamp === "stairs_up" || s.stamp === "stairs_down" || s.stamp === "bumps") && (
          <div style={{ width: 70 }}>
            <NumberField label="count" value={p.count} min={1} max={40} step={1} precision={0} onChange={(v) => s.set({ stampParams: { ...p, count: Math.round(v) } })} />
          </div>
        )}
      </div>
    );
  }
  if (tool === "erase") {
    return (
      <div className="floating" style={{ padding: "6px 10px", width: 160 }}>
        <span className="label">brush · {s.eraserPx}px</span>
        <input type="range" min={4} max={80} value={s.eraserPx} onChange={(e) => s.set({ eraserPx: Number(e.target.value) })} />
      </div>
    );
  }
  return null;
}

function GeneratePanel() {
  const backendKind = useApp((s) => s.backendKind);
  const backend = useApp((s) => s.backend);
  const robots = useApp((s) => s.robots);
  const toast = useApp((s) => s.toast);
  const editingRobot = useRobotEditor((s) => s.history.present);
  const [seed, setSeed] = useState(1);
  const [difficulty, setDifficulty] = useState(0.4);
  const [robotId, setRobotId] = useState("__editing__");
  const [length, setLength] = useState(30);
  const [features, setFeatures] = useState<TerrainFeature[]>(ALL_TERRAIN_FEATURES.slice());
  const [busy, setBusy] = useState(false);
  const server = backendKind === "server";
  const scaleRobot = robotId === "__editing__" ? editingRobot : robots.find((r) => r.id === robotId);
  const scale = scaleRobot && scaleRobot.parts.length ? robotScale(scaleRobot) : 1;

  const generate = async () => {
    if (!backend) return;
    const params: GenParams = { seed, difficulty, scale, length, features: features.includes("flat") ? features : ["flat", ...features] };
    setBusy(true);
    try {
      const c = await backend.generateCourse(params);
      const course: CourseSpec = { ...c, id: newCourseId(), name: c.name || `Generated #${seed}`, role: c.role ?? "train" };
      if (loadUnsavedCourse(course)) toast(`Generated course (seed ${seed}, difficulty ${difficulty.toFixed(2)}). Edit it, then save.`, "ok");
    } catch (e) {
      toast(e instanceof BackendError ? e.message : String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Section title="Generate" collapsible defaultOpen={false} right={!server ? <span className="role-chip">server</span> : null}>
      {!server && (
        <p className="note box" style={{ marginTop: 0 }}>
          The procedural generator runs on the Tobor server, which is not running. Start it with <code>cargo run --release -p tobor-server</code>.
        </p>
      )}
      <fieldset disabled={!server || busy} style={{ border: 0, padding: 0, margin: 0, opacity: server ? 1 : 0.5 }}>
        <div className="grid2">
          <div className="row" style={{ alignItems: "flex-end", gap: 4 }}>
            <NumberField label="seed" value={seed} min={0} max={4294967295} step={1} precision={0} onChange={(v) => setSeed(Math.round(v))} />
            <button className="icon-btn" style={{ height: 28, width: 28 }} title="Random seed" onClick={() => setSeed(Math.floor(Math.random() * 1e6))}>
              {Icon.dice}
            </button>
          </div>
          <NumberField label="length" unit="m" value={length} min={2} max={2000} step={1} precision={1} onChange={setLength} />
        </div>
        <div className="field">
          <span className="label">
            difficulty <span className="mono">{difficulty.toFixed(2)}</span>
          </span>
          <input type="range" min={0} max={1} step={0.01} value={difficulty} onChange={(e) => setDifficulty(Number(e.target.value))} />
        </div>
        <div className="field">
          <span className="label">
            scale from <span className="mono">{scale.toFixed(2)} m</span>
          </span>
          <select className="text-input" value={robotId} onChange={(e) => setRobotId(e.target.value)}>
            <option value="__editing__">Robot being edited · {editingRobot.name}</option>
            {robots.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <span className="label">features</span>
          <div className="check-grid">
            {ALL_TERRAIN_FEATURES.map((f) => (
              <label key={f} className="check">
                <input
                  type="checkbox"
                  checked={f === "flat" || features.includes(f)}
                  disabled={f === "flat"}
                  onChange={(e) => setFeatures(e.target.checked ? [...features, f] : features.filter((x) => x !== f))}
                />
                {f}
              </label>
            ))}
          </div>
        </div>
        <div className="btn-row">
          <button className="btn primary block" onClick={() => void generate()}>
            {Icon.dice} {busy ? "Generating…" : "Generate into editor"}
          </button>
        </div>
      </fieldset>
    </Section>
  );
}

function CourseInspector() {
  const c = useCourseEditor((s) => s.history.present);
  const sel = useCourseEditor((s) => s.selection);
  const s = useCourseEditor();
  const robots = useApp((st) => st.robots);
  const editingRobot = useRobotEditor((st) => st.history.present);
  const edit = (fn: (c: CourseSpec) => CourseSpec) => s.apply(fn);
  const scrub = { onScrubStart: () => s.beginGesture(), onScrubEnd: () => s.endGesture() };
  const pts = c.terrain.reduce((n, pl) => n + pl.points.length, 0);
  const ground = c.terrain.filter((pl) => isXMonotonic(pl.points)).length;
  const selPoint = sel.length === 1 ? parseRef(sel[0]) : null;
  const point = selPoint ? c.terrain[selPoint.line]?.points[selPoint.index] : undefined;

  return (
    <>
      <div className="section">
        <div className="section-head">
          <h3>Course</h3>
          <span className="mono" style={{ color: "var(--muted)" }}>{c.id}</span>
        </div>
        <TextField label="name" value={c.name} onChange={(v) => edit((d) => ({ ...d, name: v }))} />
        <div className="field">
          <span className="label">role</span>
          <Segmented
            full
            value={c.role}
            onChange={(role) => edit((d) => ({ ...d, role }))}
            options={[
              { value: "train", label: "Train" },
              { value: "test", label: "Test · held out" },
            ]}
          />
        </div>
        <p className="note">
          {c.role === "train"
            ? "Train courses may be mixed into training alongside generated terrain."
            : "Test courses are never trained on. They only measure how well a brain handles terrain it has never seen: the headline “unseen” score."}
        </p>
        <div className="grid2" style={{ marginTop: 10 }}>
          <NumberField label="goal radius" unit="m" value={c.goal_radius} min={0.05} max={10} step={0.05} precision={2} {...scrub} onChange={(v) => edit((d) => ({ ...d, goal_radius: v }))} />
          <div className="field">
            <span className="label">start → goal</span>
            <span className="stat" style={{ height: 28, alignItems: "center" }}>
              <b>{dist(c.start, c.goal).toFixed(2)} m</b>
            </span>
          </div>
        </div>
        <div className="grid2">
          <NumberField label="start x" unit="m" value={c.start.x} step={0.1} {...scrub} onChange={(v) => edit((d) => ({ ...d, start: C.snapToGround(d, { x: v, y: d.start.y + 0.3 }) }))} />
          <NumberField label="goal x" unit="m" value={c.goal.x} step={0.1} {...scrub} onChange={(v) => edit((d) => ({ ...d, goal: C.snapToGround(d, { x: v, y: d.goal.y + 0.3 }) }))} />
        </div>
        {c.goal.x < c.start.x && <p className="note">Runs right-to-left: the simulator mirrors it so robots always travel toward +x.</p>}
        <div style={{ marginTop: 10 }}>
          <div className="stat">
            terrain lines <b>{c.terrain.length} ({ground} ground)</b>
          </div>
          <div className="stat">
            points <b>{pts}</b>
          </div>
        </div>
      </div>

      {sel.length > 0 && (
        <div className="section">
          <div className="section-head">
            <h3>
              {sel.length === 1 ? "Point" : `${sel.length} points`}
              {selPoint && <span className="id">line {selPoint.line} · #{selPoint.index}</span>}
            </h3>
            <button className="btn small ghost" onClick={() => deleteSelectedPoints()}>
              {Icon.trash} Delete
            </button>
          </div>
          {point && selPoint && (
            <div className="grid2">
              <NumberField label="x" unit="m" value={point.x} step={0.05} {...scrub} onChange={(v) => edit((d) => C.movePoints(d, [selPoint], { x: v - point.x, y: 0 }))} />
              <NumberField label="y" unit="m" value={point.y} step={0.05} {...scrub} onChange={(v) => edit((d) => C.movePoints(d, [selPoint], { x: 0, y: v - point.y }))} />
            </div>
          )}
        </div>
      )}

      <div className="section">
        <div className="section-head">
          <h3>Scale reference</h3>
        </div>
        <select className="text-input" value={s.silhouetteId} onChange={(e) => s.set({ silhouetteId: e.target.value })}>
          <option value="">No robot</option>
          <option value="__editing__">Robot being edited · {editingRobot.name}</option>
          {robots.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name}
            </option>
          ))}
        </select>
        <div className="grid2" style={{ marginTop: 10 }}>
          <NumberField label="snap step" unit="m" value={s.snapStep} min={0.01} max={10} step={0.05} precision={2} onChange={(v) => s.set({ snapStep: v })} />
        </div>
      </div>

      <GeneratePanel />
    </>
  );
}

function deleteSelectedPoints() {
  const s = useCourseEditor.getState();
  if (!s.selection.length) return;
  s.apply((d) => C.deletePoints(d, s.selection.map(parseRef)));
  s.set({ selection: [] });
}

export function CourseWorkspace() {
  const tool = useCourseEditor((s) => s.tool);
  const setTool = useCourseEditor((s) => s.setTool);
  const loadCount = useCourseEditor((s) => s.loadCount);
  const canUndo = useCourseEditor((s) => s.history.past.length > 0);
  const canRedo = useCourseEditor((s) => s.history.future.length > 0);
  const issues = useCourseIssues();

  // Fit the view to each newly loaded document, once the canvas has a size.
  const measured = useCourseEditor((s) => s.view.width > 0);

  useEffect(() => {
    if (!measured || fitted.loadCount === loadCount) return;
    fitted.loadCount = loadCount;
    fitView();
  }, [loadCount, measured]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping()) return;
      const s = useCourseEditor.getState();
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
      if (mod || e.altKey) return;
      const tools: Record<string, CourseTool> = { d: "draw", l: "line", e: "edit", x: "erase", p: "stamp", s: "start", g: "goal" };
      if (tools[k]) setTool(tools[k]);
      else if (k === "n") s.set({ snap: !s.snap });
      else if (k === "f") fitView();
      else if (k === "delete" || k === "backspace") {
        e.preventDefault();
        deleteSelectedPoints();
      } else if (k === "escape") {
        s.cancelGesture();
        s.set({ selection: [] });
      } else if (e.code === "BracketLeft" || e.code === "BracketRight") {
        const f = e.code === "BracketRight" ? 1.2 : 1 / 1.2;
        if (s.tool === "erase") s.set({ eraserPx: Math.round(Math.min(80, Math.max(4, s.eraserPx * f))) });
        else {
          const p = s.stampParams;
          const r = (v: number) => Number(Math.max(0.05, v * f).toFixed(2));
          s.set({ stampParams: e.shiftKey ? { ...p, height: r(p.height) } : { ...p, width: r(p.width) } });
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setTool]);

  return (
    <div className="workspace">
      <div className="rail">
        {TOOLS.map((t) => (
          <button key={t.id} className={`tool${tool === t.id ? " on" : ""}`} onClick={() => setTool(t.id)}>
            {t.icon}
            <span className="tip">
              {t.label} <kbd>{t.key}</kbd>
            </span>
          </button>
        ))}
        <div className="sep" />
        <button className="tool" disabled={!canUndo} onClick={() => useCourseEditor.getState().undo()}>
          {Icon.undo}
          <span className="tip">Undo <kbd>Ctrl Z</kbd></span>
        </button>
        <button className="tool" disabled={!canRedo} onClick={() => useCourseEditor.getState().redo()}>
          {Icon.redo}
          <span className="tip">Redo <kbd>Ctrl ⇧ Z</kbd></span>
        </button>
        <button className="tool" onClick={fitView}>
          {Icon.fit}
          <span className="tip">Fit view <kbd>F</kbd></span>
        </button>
      </div>
      <div className="stage">
        <CourseCanvas />
        <div className="overlay-top">
          <span />
          <ToolOptions />
        </div>
      </div>
      <aside className="inspector">
        <CourseInspector />
        <Section title="Issues" collapsible right={<IssueBadges issues={issues} />}>
          <IssuesList issues={issues} />
        </Section>
      </aside>
    </div>
  );
}
