// Side-panel editing of a course's moving parts: the list, and the selected
// part's shape, motion and settings. Every change is one undoable step (a
// scrub is one step too), like the rest of the course editor.
import { useEffect, useState } from "react";
import type { CourseSpec, Motion, MovingPart, Vec2 } from "../../api/types";
import type { BoxShape } from "../../model/moverShape";
import { LIMITS as L } from "../../api/types";
import { useCourseEditor, coursePreview, setPreviewing } from "../../state/courseStore";
import { NumberField, Segmented, Switch, deg, rad } from "../../components/fields";
import { InfoTip, Tip } from "../../components/Tip";
import { Icon } from "../../components/icons";
import { moverShapeArea } from "../../model/moverShape";
import * as M from "../../model/movers";

const fmt = (v: number, p = 2) => String(Number(v.toFixed(p)));

/** Delete the selected moving parts (one undo step). */
export function deleteSelectedMovers(): boolean {
  const s = useCourseEditor.getState();
  if (!s.moverSelection.length) return false;
  s.apply((d) => M.deleteMovers(d, s.moverSelection));
  s.set({ moverSelection: [] });
  return true;
}

/** Duplicate the selected moving parts and select the copies (one undo step). */
export function duplicateSelectedMovers(): boolean {
  const s = useCourseEditor.getState();
  if (!s.moverSelection.length) return false;
  const c = s.history.present;
  const room = L.MAX_MOVING_PARTS - M.moversOf(c).length;
  const ids = s.moverSelection.slice(0, Math.max(0, room));
  if (!ids.length) return false;
  const res = M.duplicateMovers(c, ids);
  s.apply(() => res.course);
  s.set({ moverSelection: res.ids, selection: [] });
  return true;
}

function VecFields({ label, value, onChange, scrub }: { label: string; value: Vec2; onChange(v: Vec2): void; scrub: { onScrubStart(): void; onScrubEnd(): void } }) {
  return (
    <div className="grid2">
      <NumberField label={`${label} x`} unit="m" value={value.x} step={0.05} precision={3} {...scrub} onChange={(x) => onChange({ x, y: value.y })} />
      <NumberField label={`${label} y`} unit="m" value={value.y} step={0.05} precision={3} {...scrub} onChange={(y) => onChange({ x: value.x, y })} />
    </div>
  );
}

/** The list of moving parts, then the selected one's settings. */
export function MoversSection({ issuesFor }: { issuesFor: ReadonlySet<number> }) {
  const c = useCourseEditor((s) => s.history.present);
  const sel = useCourseEditor((s) => s.moverSelection);
  const set = useCourseEditor((s) => s.set);
  const setTool = useCourseEditor((s) => s.setTool);
  const movers = M.moversOf(c);
  const one = sel.length === 1 ? movers.find((m) => m.id === sel[0]) : undefined;

  return (
    <div className="section">
      <div className="section-head">
        <h3>
          Moving parts
          <InfoTip text="Platforms that slide, bars that turn, seesaws, and loose bars, balls and boxes. A robot meets them like terrain: it stands on them, its sensors see them, and a fragile part touching one is a fall. Every attempt starts with each part where it is drawn." />
        </h3>
        <Tip text="Add a moving part (M): choose what it does, then click on the canvas">
          <button className="btn small ghost" onClick={() => setTool("mover")} disabled={movers.length >= L.MAX_MOVING_PARTS}>
            {Icon.plus} Add
          </button>
        </Tip>
      </div>
      {movers.length === 0 ? (
        <p className="note" style={{ marginTop: 0 }}>
          None.
        </p>
      ) : (
        <div className="mover-list">
          {movers.map((m) => (
            <button
              key={m.id}
              className={`mover-row${sel.includes(m.id) ? " on" : ""}${issuesFor.has(m.id) ? " bad" : ""}`}
              onClick={(e) => {
                const next = e.shiftKey ? (sel.includes(m.id) ? sel.filter((x) => x !== m.id) : [...sel, m.id]) : [m.id];
                set({ moverSelection: next, selection: [] });
              }}
            >
              <span className="mono id">{m.id}</span>
              <span className="what">{M.MOTION_LABEL[m.motion.type]}</span>
              <span className="shape">{M.SHAPE_LABEL[m.shape.type].toLowerCase()}</span>
            </button>
          ))}
        </div>
      )}
      {sel.length > 1 && <MultiActions n={sel.length} />}
      {one && <MoverEditor key={one.id} m={one} course={c} />}
    </div>
  );
}

function MultiActions({ n }: { n: number }) {
  return (
    <div className="row" style={{ marginTop: 10, justifyContent: "space-between" }}>
      <span className="stat">
        <b>{n} parts</b> selected
      </span>
      <span style={{ display: "flex", gap: 4 }}>
        <button className="btn small ghost" onClick={() => duplicateSelectedMovers()} title="Duplicate (Ctrl D)">
          {Icon.copy} Duplicate
        </button>
        <button className="btn small ghost" onClick={() => deleteSelectedMovers()} title="Delete (Delete)">
          {Icon.trash} Delete
        </button>
      </span>
    </div>
  );
}

function MoverEditor({ m, course }: { m: MovingPart; course: CourseSpec }) {
  const s = useCourseEditor();
  const up = (fn: (m: MovingPart) => MovingPart) => s.apply((d) => M.updateMover(d, m.id, fn));
  const upMotion = (fn: (mo: Motion) => Motion) => up((x) => ({ ...x, motion: fn(x.motion) }));
  const scrub = { onScrubStart: () => s.beginGesture(), onScrubEnd: () => s.endGesture() };
  const mo = m.motion;
  const sh = m.shape;
  const mass = (density: number) => density * moverShapeArea(sh);
  const full = M.moversOf(course).length >= L.MAX_MOVING_PARTS;

  return (
    <div className="mover-editor">
      <div className="section-head" style={{ marginTop: 12 }}>
        <h3>
          Moving part <span className="id">#{m.id}</span>
        </h3>
        <span style={{ display: "flex", gap: 2 }}>
          <Tip text="Duplicate (Ctrl D)">
            <button className="icon-btn" aria-label="Duplicate" disabled={full} onClick={() => duplicateSelectedMovers()}>
              {Icon.copy}
            </button>
          </Tip>
          <Tip text="Delete (Delete)">
            <button className="icon-btn danger" aria-label="Delete" onClick={() => deleteSelectedMovers()}>
              {Icon.trash}
            </button>
          </Tip>
        </span>
      </div>

      <label className="field">
        <span className="label">
          what it does <InfoTip text={M.MOTION_HELP[mo.type]} />
        </span>
        <select className="text-input" value={mo.type} onChange={(e) => up((x) => M.withMotionKind(x, e.target.value as M.MotionKind))}>
          {M.MOTION_KINDS.map((k) => (
            <option key={k} value={k}>
              {M.MOTION_LABEL[k]}
            </option>
          ))}
        </select>
      </label>

      <div className="field" style={{ marginTop: 8 }}>
        <span className="label">shape</span>
        <Segmented
          full
          value={sh.type}
          options={M.SHAPE_KINDS.map((k) => ({ value: k, label: M.SHAPE_LABEL[k], title: M.SHAPE_HELP[k] }))}
          onChange={(k) => up((x) => M.withShapeKind(x, k))}
        />
      </div>

      {sh.type === "capsule" ? (
        <>
          <VecFields label="end A" value={sh.a} scrub={scrub} onChange={(a) => up((x) => (x.shape.type === "capsule" ? { ...x, shape: { ...x.shape, a } } : x))} />
          <VecFields label="end B" value={sh.b} scrub={scrub} onChange={(b) => up((x) => (x.shape.type === "capsule" ? { ...x, shape: { ...x.shape, b } } : x))} />
          <div className="grid2">
            <NumberField
              label="thickness"
              unit="m"
              value={sh.radius * 2}
              min={L.MIN_RADIUS * 2}
              max={L.MAX_RADIUS * 2}
              step={0.01}
              precision={3}
              {...scrub}
              onChange={(v) => up((x) => ({ ...x, shape: { ...x.shape, radius: v / 2 } }))}
            />
            <div className="field">
              <span className="label">length</span>
              <span className="stat" style={{ height: 28, alignItems: "center" }}>
                <b>{fmt(Math.hypot(sh.b.x - sh.a.x, sh.b.y - sh.a.y))} m</b>
              </span>
            </div>
          </div>
        </>
      ) : sh.type === "box" ? (
        <BoxFields sh={sh} scrub={scrub} up={up} />
      ) : (
        <>
          <VecFields label="centre" value={sh.center} scrub={scrub} onChange={(center) => up((x) => (x.shape.type === "circle" ? { ...x, shape: { ...x.shape, center } } : x))} />
          <div className="grid2">
            <NumberField label="radius" unit="m" value={sh.radius} min={L.MIN_RADIUS} max={L.MAX_RADIUS} step={0.01} precision={3} {...scrub} onChange={(radius) => up((x) => ({ ...x, shape: { ...x.shape, radius } }))} />
          </div>
        </>
      )}

      {mo.type === "slide" && (
        <>
          <VecFields
            label="travels by"
            value={mo.travel}
            scrub={scrub}
            onChange={(travel) => upMotion((x) => (x.type === "slide" ? { ...x, travel } : x))}
          />
          <div className="grid2">
            <NumberField
              label={
                <>
                  there and back <InfoTip text="Seconds for one trip to where it travels to and back. It starts and turns round gently." />
                </>
              }
              unit="s"
              value={mo.period}
              min={L.MIN_SLIDE_PERIOD}
              max={L.MAX_SLIDE_PERIOD}
              step={0.1}
              precision={2}
              {...scrub}
              onChange={(period) => upMotion((x) => (x.type === "slide" ? { ...x, period } : x))}
            />
            <div className="field">
              <span className="label">
                top speed <InfoTip text={`How fast it goes in the middle of its run (at most ${L.MAX_SLIDE_SPEED} m/s).`} />
              </span>
              <span className="stat" style={{ height: 28, alignItems: "center" }}>
                <b>{fmt(M.slidePeakSpeed(mo))} m/s</b>
              </span>
            </div>
          </div>
        </>
      )}

      {mo.type === "turn" && (
        <>
          <VecFields label="pivot" value={mo.pivot} scrub={scrub} onChange={(pivot) => upMotion((x) => (x.type === "turn" ? { ...x, pivot } : x))} />
          <div className="field" style={{ marginTop: 8 }}>
            <span className="label">direction</span>
            <Segmented
              full
              value={mo.speed < 0 ? "cw" : "ccw"}
              options={[
                { value: "ccw", label: "↺ counter-clockwise" },
                { value: "cw", label: "↻ clockwise" },
              ]}
              onChange={(d) => upMotion((x) => (x.type === "turn" ? { ...x, speed: (d === "cw" ? -1 : 1) * Math.abs(x.speed) } : x))}
            />
          </div>
          <div className="grid2">
            <NumberField
              label="turning speed"
              unit="rad/s"
              value={Math.abs(mo.speed)}
              min={0}
              max={L.MAX_TURN_SPEED}
              step={0.05}
              precision={3}
              {...scrub}
              onChange={(v) => upMotion((x) => (x.type === "turn" ? { ...x, speed: (x.speed < 0 ? -1 : 1) * v } : x))}
            />
            <div className="field">
              <span className="label">one turn every</span>
              <span className="stat" style={{ height: 28, alignItems: "center" }}>
                <b>{mo.speed === 0 ? "never" : `${fmt((2 * Math.PI) / Math.abs(mo.speed), 1)} s`}</b>
              </span>
            </div>
          </div>
        </>
      )}

      {mo.type === "hinge" && (
        <>
          <VecFields label="pivot" value={mo.pivot} scrub={scrub} onChange={(pivot) => upMotion((x) => (x.type === "hinge" ? { ...x, pivot } : x))} />
          <WeightFields density={mo.density} mass={mass(mo.density)} scrub={scrub} onChange={(density) => upMotion((x) => (x.type === "hinge" ? { ...x, density } : x))} />
          <div className="row" style={{ marginTop: 10 }}>
            <Switch
              checked={mo.limits === null}
              onChange={(free) => upMotion((x) => (x.type === "hinge" ? { ...x, limits: free ? null : { min: -0.35, max: 0.35 } } : x))}
              label={
                <>
                  Swings all the way round
                  <InfoTip text="Off: it can only tip so far from where it is drawn, either way, like a seesaw on its stops." />
                </>
              }
            />
          </div>
          {mo.limits && (
            <div className="grid2">
              <NumberField
                label="tips clockwise"
                unit="°"
                value={-deg(mo.limits.min)}
                min={0}
                max={360}
                step={1}
                precision={1}
                {...scrub}
                onChange={(v) => upMotion((x) => (x.type === "hinge" && x.limits ? { ...x, limits: { ...x.limits, min: -rad(v) } } : x))}
              />
              <NumberField
                label="tips counter-clockwise"
                unit="°"
                value={deg(mo.limits.max)}
                min={0}
                max={360}
                step={1}
                precision={1}
                {...scrub}
                onChange={(v) => upMotion((x) => (x.type === "hinge" && x.limits ? { ...x, limits: { ...x.limits, max: rad(v) } } : x))}
              />
            </div>
          )}
          <div className="grid2">
            <NumberField
              label={
                <>
                  damping <InfoTip text="How strongly it resists swinging (N·m·s/rad). 0 swings freely; more settles it sooner." />
                </>
              }
              value={mo.damping}
              min={0}
              max={L.MAX_HINGE_DAMPING}
              step={0.5}
              precision={2}
              {...scrub}
              onChange={(damping) => upMotion((x) => (x.type === "hinge" ? { ...x, damping } : x))}
            />
          </div>
        </>
      )}

      {mo.type === "loose" && <WeightFields density={mo.density} mass={mass(mo.density)} scrub={scrub} onChange={(density) => upMotion((x) => (x.type === "loose" ? { ...x, density } : x))} />}

      <div className="grid2">
        <NumberField
          label={
            <>
              grip <InfoTip text={`Friction against whatever touches it, 0 to ${L.MAX_FRICTION}: 0 is ice, 1 is rubber on concrete. A robot part's grip on it is the two values multiplied.`} />
            </>
          }
          value={m.friction}
          min={0}
          max={L.MAX_FRICTION}
          step={0.05}
          precision={2}
          {...scrub}
          onChange={(friction) => up((x) => ({ ...x, friction }))}
        />
      </div>
    </div>
  );
}

type Scrub = { onScrubStart(): void; onScrubEnd(): void };

/** A box's centre, size, angle and corner rounding. */
function BoxFields({ sh, scrub, up }: { sh: BoxShape; scrub: Scrub; up(fn: (m: MovingPart) => MovingPart): void }) {
  const box = (fn: (b: BoxShape, m: MovingPart) => MovingPart) => up((x) => (x.shape.type === "box" ? fn(x.shape, x) : x));
  return (
    <>
      <VecFields label="centre" value={sh.center} scrub={scrub} onChange={(center) => box((b, x) => ({ ...x, shape: { ...b, center } }))} />
      <div className="grid2">
        <NumberField
          label="width"
          unit="m"
          value={sh.half.x * 2}
          min={L.MIN_RADIUS * 2}
          max={L.MAX_RADIUS * 2}
          step={0.05}
          precision={3}
          {...scrub}
          onChange={(v) => box((b, x) => M.withBoxHalf(x, { x: v / 2, y: b.half.y }))}
        />
        <NumberField
          label="height"
          unit="m"
          value={sh.half.y * 2}
          min={L.MIN_RADIUS * 2}
          max={L.MAX_RADIUS * 2}
          step={0.05}
          precision={3}
          {...scrub}
          onChange={(v) => box((b, x) => M.withBoxHalf(x, { x: b.half.x, y: v / 2 }))}
        />
      </div>
      <div className="grid2">
        <NumberField
          label={
            <>
              angle <InfoTip text="How far it is turned from level, counter-clockwise. Drag the round handle above it on the canvas to turn it." />
            </>
          }
          unit="°"
          value={deg(sh.angle)}
          min={-180}
          max={180}
          step={1}
          precision={1}
          {...scrub}
          onChange={(v) => box((b, x) => ({ ...x, shape: { ...b, angle: rad(v) } }))}
        />
        <NumberField
          label={
            <>
              rounded corners <InfoTip text="The radius of its rounded corners, within its size: at most half its smaller side, which makes the ends fully round." />
            </>
          }
          unit="m"
          value={sh.radius}
          min={L.MIN_RADIUS}
          max={Math.max(L.MIN_RADIUS, Math.min(sh.half.x, sh.half.y))}
          step={0.01}
          precision={3}
          {...scrub}
          onChange={(radius) => box((b, x) => ({ ...x, shape: { ...b, radius } }))}
        />
      </div>
    </>
  );
}

function WeightFields({ density, mass, onChange, scrub }: { density: number; mass: number; onChange(v: number): void; scrub: { onScrubStart(): void; onScrubEnd(): void } }) {
  return (
    <div className="grid2">
      <NumberField
        label={
          <>
            weight <InfoTip text="Mass per square metre of its shape (kg/m²); its total mass is shown beside it." />
          </>
        }
        unit="kg/m²"
        value={density}
        min={L.MIN_DENSITY}
        max={L.MAX_DENSITY}
        step={5}
        precision={1}
        {...scrub}
        onChange={onChange}
      />
      <div className="field">
        <span className="label">mass</span>
        <span className="stat" style={{ height: 28, alignItems: "center" }}>
          <b>{fmt(mass, 1)} kg</b>
        </span>
      </div>
    </div>
  );
}

/** Re-render about `hz` times a second while `on`. */
function useTicker(hz: number, on: boolean) {
  const [, setN] = useState(0);
  useEffect(() => {
    if (!on) return;
    const id = setInterval(() => setN((n) => n + 1), 1000 / hz);
    return () => clearInterval(id);
  }, [hz, on]);
}

/** Play / stop the scheduled motions on the canvas, with the time since the start of an attempt. */
export function PreviewControl() {
  const c = useCourseEditor((s) => s.history.present);
  const previewing = useCourseEditor((s) => s.previewing);
  useTicker(10, previewing);
  if (!M.hasScheduled(c)) return <span />;
  return (
    <Tip text="Plays the sliding and turning parts from the start of an attempt, so their timing can be judged. Swinging and loose parts only move in the simulation, so they stay where they are drawn.">
      <span className="floating preview-ctl">
        <button className={`btn small${previewing ? "" : " ghost"}`} onClick={() => setPreviewing(!previewing)}>
          {previewing ? Icon.stop : Icon.play} {previewing ? "Stop" : "Preview motion"}
        </button>
        {previewing && (
          <>
            <span className="mono">{coursePreview.t.toFixed(1)} s</span>
            <button className="icon-btn" aria-label="From the start" title="From the start" onClick={() => setPreviewing(true)}>
              {Icon.reset}
            </button>
          </>
        )}
      </span>
    </Tip>
  );
}
