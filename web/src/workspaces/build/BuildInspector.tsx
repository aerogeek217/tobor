import type { JointSpec, MotorSpec, PartSpec, RobotSpec, SensorSpec } from "../../api/types";
import { LIMITS } from "../../api/types";
import { useRobotEditor } from "../../state/robotStore";
import { InfoTip } from "../../components/Tip";
import { NumberField, Segmented, Switch, TextField, deg, rad } from "../../components/fields";
import { Icon } from "../../components/icons";
import { robotBounds, robotMass, robotScale, shapeArea } from "../../model/robot";
import * as E from "../../model/robotEdits";
import { useState } from "react";

const st = () => useRobotEditor.getState();
const edit = (fn: (r: RobotSpec) => RobotSpec) => st().apply(fn);
const scrub = { onScrubStart: () => st().beginGesture(), onScrubEnd: () => st().endGesture() };

function PartInspector({ r, p }: { r: RobotSpec; p: PartSpec }) {
  const s = p.shape;
  const isCore = r.core === p.id;
  const up = (fn: (p: PartSpec) => PartSpec) => edit((d) => E.updatePart(d, p.id, fn));
  return (
    <>
      <div className="section-head">
        <h3>
          {s.type === "capsule" ? "Bone" : "Wheel"} <span className="id">part {p.id}</span>
        </h3>
        {isCore ? (
          <span className="role-chip" style={{ color: "var(--accent)", borderColor: "rgba(255,138,61,.5)" }}>core</span>
        ) : (
          <button className="btn small" onClick={() => edit((d) => E.setCore(d, p.id))} title="Progress, tilt and the camera follow the core part">
            Set as core
          </button>
        )}
      </div>
      {s.type === "capsule" ? (
        <>
          <div className="grid2">
            <NumberField label="a · x" unit="m" value={s.a.x} step={0.01} {...scrub} onChange={(v) => up((q) => ({ ...q, shape: { ...s, a: { ...s.a, x: v } } }))} />
            <NumberField label="a · y" unit="m" value={s.a.y} step={0.01} {...scrub} onChange={(v) => up((q) => ({ ...q, shape: { ...s, a: { ...s.a, y: v } } }))} />
          </div>
          <div className="grid2">
            <NumberField label="b · x" unit="m" value={s.b.x} step={0.01} {...scrub} onChange={(v) => up((q) => ({ ...q, shape: { ...s, b: { ...s.b, x: v } } }))} />
            <NumberField label="b · y" unit="m" value={s.b.y} step={0.01} {...scrub} onChange={(v) => up((q) => ({ ...q, shape: { ...s, b: { ...s.b, y: v } } }))} />
          </div>
        </>
      ) : (
        <div className="grid2">
          <NumberField label="centre x" unit="m" value={s.center.x} step={0.01} {...scrub} onChange={(v) => up((q) => ({ ...q, shape: { ...s, center: { ...s.center, x: v } } }))} />
          <NumberField label="centre y" unit="m" value={s.center.y} step={0.01} {...scrub} onChange={(v) => up((q) => ({ ...q, shape: { ...s, center: { ...s.center, y: v } } }))} />
        </div>
      )}
      <div className="grid2">
        <NumberField label="radius" unit="m" value={s.radius} min={LIMITS.MIN_RADIUS} max={LIMITS.MAX_RADIUS} step={0.005} {...scrub} onChange={(v) => edit((d) => E.setRadius(d, p.id, v))} />
        <NumberField label="density" unit="kg/m²" value={p.density} min={LIMITS.MIN_DENSITY} max={LIMITS.MAX_DENSITY} step={1} precision={1} {...scrub} onChange={(v) => up((q) => ({ ...q, density: v }))} />
      </div>
      <div className="grid2">
        <NumberField label="friction" value={p.friction} min={0} max={LIMITS.MAX_FRICTION} step={0.05} precision={2} {...scrub} onChange={(v) => up((q) => ({ ...q, friction: v }))} />
        <div className="field">
          <span className="label">mass</span>
          <span className="stat" style={{ height: 28, alignItems: "center" }}>
            <b>{(p.density * shapeArea(s)).toFixed(2)} kg</b>
          </span>
        </div>
      </div>
      <div className="row" style={{ marginTop: 12 }}>
        <Switch checked={p.fragile} onChange={(v) => up((q) => ({ ...q, fragile: v }))} label="Fragile" />
        <span className="note" style={{ margin: 0 }}>touching ground = fall</span>
      </div>
    </>
  );
}

function MotorFields({ j }: { j: JointSpec }) {
  const m = j.motor;
  const set = (motor: MotorSpec) => edit((d) => E.updateJoint(d, j.id, (x) => ({ ...x, motor })));
  if (m.type === "passive") {
    return (
      <div className="grid2">
        <NumberField label="stiffness" unit="N·m/rad" value={m.stiffness} min={0} max={LIMITS.MAX_TORQUE} step={1} precision={2} {...scrub} onChange={(v) => set({ ...m, stiffness: v })} />
        <NumberField label="damping" unit="N·m·s" value={m.damping} min={0} max={LIMITS.MAX_TORQUE} step={0.1} precision={2} {...scrub} onChange={(v) => set({ ...m, damping: v })} />
      </div>
    );
  }
  return (
    <div className="grid2">
      <NumberField label="max torque" unit="N·m" value={m.max_torque} min={0.01} max={LIMITS.MAX_TORQUE} step={1} precision={2} {...scrub} onChange={(v) => set({ ...m, max_torque: v })} />
      <NumberField label="max speed" unit="rad/s" value={m.max_speed} min={0.01} max={LIMITS.MAX_MOTOR_SPEED} step={0.5} precision={2} {...scrub} onChange={(v) => set({ ...m, max_speed: v })} />
    </div>
  );
}

function JointInspector({ j }: { j: JointSpec }) {
  const up = (fn: (j: JointSpec) => JointSpec) => edit((d) => E.updateJoint(d, j.id, fn));
  const lim = j.limits;
  return (
    <>
      <div className="section-head">
        <h3>
          Joint <span className="id">{j.id}</span>
        </h3>
        <span className="mono" style={{ color: "var(--text-2)" }}>
          part {j.a} → part {j.b}
        </span>
      </div>
      <div className="field">
        <span className="label">motor</span>
        <Segmented
          full
          value={j.motor.type}
          onChange={(t) => edit((d) => E.setMotorType(d, j.id, t))}
          options={[
            { value: "passive", label: "Passive", title: "Unpowered spring/damper" },
            { value: "servo", label: "Servo", title: "Brain sets a target angle within the limits" },
            { value: "spin", label: "Spin", title: "Brain sets a target angular velocity (wheels)" },
          ]}
        />
      </div>
      <div className="field">
        <MotorFields j={j} />
      </div>
      <div className="row" style={{ marginTop: 14 }}>
        <Switch
          checked={!!lim}
          onChange={(v) => up((x) => ({ ...x, limits: v ? { min: -0.8, max: 0.8 } : null }))}
          label={
            <>
              Angle limits
              <InfoTip text={`Angle 0 is the pose as drawn; counter-clockwise rotation of part ${j.b} relative to part ${j.a} is positive.`} />
            </>
          }
          title={j.motor.type === "servo" ? "A servo needs limits" : undefined}
        />
        {j.motor.type === "servo" && !lim && <span className="note" style={{ margin: 0, color: "var(--danger)" }}>servo needs limits</span>}
      </div>
      {lim && (
        <div className="grid2" style={{ marginTop: 8 }}>
          <NumberField label="min" unit="°" value={deg(lim.min)} min={-360} max={0} step={1} precision={1} {...scrub} onChange={(v) => up((x) => ({ ...x, limits: E.clampLimits({ min: rad(v), max: lim.max }) }))} />
          <NumberField label="max" unit="°" value={deg(lim.max)} min={0} max={360} step={1} precision={1} {...scrub} onChange={(v) => up((x) => ({ ...x, limits: E.clampLimits({ min: lim.min, max: rad(v) }) }))} />
        </div>
      )}
      <div className="grid2">
        <NumberField label="anchor x" unit="m" value={j.anchor.x} step={0.01} {...scrub} onChange={(v) => up((x) => ({ ...x, anchor: { ...x.anchor, x: v } }))} />
        <NumberField label="anchor y" unit="m" value={j.anchor.y} step={0.01} {...scrub} onChange={(v) => up((x) => ({ ...x, anchor: { ...x.anchor, y: v } }))} />
      </div>
    </>
  );
}

function SensorInspector({ s }: { s: SensorSpec }) {
  const up = (fn: (s: SensorSpec) => SensorSpec) => edit((d) => E.updateSensor(d, s.id, fn));
  if (s.type === "contact") {
    return (
      <>
        <div className="section-head">
          <h3>
            Contact <span className="id">sensor {s.id}</span>
          </h3>
          <span className="mono" style={{ color: "var(--text-2)" }}>on part {s.part}</span>
        </div>
        <p className="note">
          reads 1 while touching the ground
          <InfoTip text={`The brain reads 1 while part ${s.part} touches the ground, otherwise 0.`} />
        </p>
      </>
    );
  }
  return (
    <>
      <div className="section-head">
        <h3>
          Rangefinder <span className="id">sensor {s.id}</span>
        </h3>
        <span className="mono" style={{ color: "var(--text-2)" }}>on part {s.part}</span>
      </div>
      <div className="grid2">
        <NumberField label="angle" unit="°" value={deg(s.angle)} min={-180} max={180} step={1} precision={1} {...scrub} onChange={(v) => up((x) => (x.type === "rangefinder" ? { ...x, angle: rad(v) } : x))} />
        <NumberField label="range" unit="m" value={s.range} min={0.05} max={LIMITS.MAX_RANGE} step={0.05} precision={2} {...scrub} onChange={(v) => up((x) => (x.type === "rangefinder" ? { ...x, range: v } : x))} />
      </div>
      <div className="grid2">
        <NumberField label="origin x" unit="m" value={s.origin.x} step={0.01} {...scrub} onChange={(v) => up((x) => (x.type === "rangefinder" ? { ...x, origin: { ...x.origin, x: v } } : x))} />
        <NumberField label="origin y" unit="m" value={s.origin.y} step={0.01} {...scrub} onChange={(v) => up((x) => (x.type === "rangefinder" ? { ...x, origin: { ...x.origin, y: v } } : x))} />
      </div>
      <p className="note">
        reads how close the ground is along the ray
        <InfoTip text="The brain reads 1 − distance / range to the first terrain hit along the ray, or 0 when nothing is in range." />
      </p>
    </>
  );
}

function RobotInspector({ r }: { r: RobotSpec }) {
  const [factor, setFactor] = useState(1.25);
  const b = robotBounds(r);
  const width = Number.isFinite(b.minX) ? b.maxX - b.minX : 0;
  return (
    <>
      <div className="section-head">
        <h3>Robot</h3>
        <span className="mono" style={{ color: "var(--muted)" }}>{r.id}</span>
      </div>
      <TextField label="name" value={r.name} onChange={(v) => edit((d) => ({ ...d, name: v }))} />
      <div style={{ marginTop: 10 }}>
        <div className="stat">
          total mass <b>{robotMass(r).toFixed(2)} kg</b>
        </div>
        <div className="stat">
          size (w × h) <b>{width.toFixed(2)} × {Number.isFinite(b.minY) ? (b.maxY - b.minY).toFixed(2) : "0.00"} m</b>
        </div>
        <div className="stat" title="RobotSpec::scale — rest height clamped to [0.1, 10]. Terrain obstacles scale with this.">
          scale <b>{robotScale(r).toFixed(2)} m</b>
        </div>
        <div className="stat">
          parts · joints · sensors <b>{r.parts.length}/{LIMITS.MAX_PARTS} · {r.joints.length}/{LIMITS.MAX_JOINTS} · {r.sensors.length}/{LIMITS.MAX_SENSORS}</b>
        </div>
      </div>
      <div className="row" style={{ marginTop: 10, alignItems: "flex-end" }}>
        <NumberField label="resize by" unit="×" value={factor} min={0.1} max={10} step={0.05} precision={2} onChange={setFactor} />
        <button
          className="btn"
          disabled={r.parts.length === 0}
          onClick={() => {
            const bb = robotBounds(r);
            edit((d) => E.scaleRobot(d, factor, { x: (bb.minX + bb.maxX) / 2, y: bb.minY }));
          }}
        >
          Apply
        </button>
      </div>
    </>
  );
}

function MultiInspector({ keys }: { keys: string[] }) {
  const n = { part: 0, joint: 0, sensor: 0 };
  for (const k of keys) n[E.parseKey(k).kind]++;
  return (
    <>
      <div className="section-head">
        <h3>{keys.length} selected</h3>
      </div>
      <p className="note" style={{ marginTop: 0 }}>
        {n.part} parts · {n.joint} joints · {n.sensor} sensors
      </p>
    </>
  );
}

export function SelectionActions() {
  const sel = useRobotEditor((s) => s.selection);
  const hasParts = sel.some((k) => k.startsWith("part:"));
  if (!sel.length) return null;
  return (
    <div className="btn-row">
      <button className="btn small" onClick={() => duplicateSel()} title="Ctrl+D">
        {Icon.copy} Duplicate
      </button>
      <button className="btn small" disabled={!hasParts} onClick={() => mirrorSel()} title="M — copy mirrored across the core's vertical axis">
        {Icon.mirror} Mirror copy
      </button>
      <button className="btn small ghost" onClick={() => deleteSel()} title="Delete">
        {Icon.trash} Delete
      </button>
    </div>
  );
}

export function deleteSel() {
  const s = st();
  if (!s.selection.length) return;
  s.apply((d) => E.deleteSelection(d, s.selection));
  s.setSelection([]);
}
export function duplicateSel() {
  const s = st();
  if (!s.selection.length) return;
  const off = Math.max(s.snapStep * 2, 0.1);
  const { robot, selection } = E.duplicateSelection(s.history.present, s.selection, { x: off, y: 0 });
  s.apply(() => robot);
  s.setSelection(selection);
}
export function mirrorSel() {
  const s = st();
  if (!s.selection.some((k) => k.startsWith("part:"))) return;
  const r = s.history.present;
  const axis = E.mirrorAxisFor(r, s.selection);
  const { robot, selection } = E.mirrorDuplicateSelection(r, s.selection, axis);
  s.apply(() => robot);
  s.setSelection(selection);
}

export function BuildInspector() {
  const r = useRobotEditor((s) => s.history.present);
  const sel = useRobotEditor((s) => s.selection);
  let body;
  if (sel.length === 0) body = <RobotInspector r={r} />;
  else if (sel.length > 1) body = <MultiInspector keys={sel} />;
  else {
    const { kind, id } = E.parseKey(sel[0]);
    const part = kind === "part" ? r.parts.find((p) => p.id === id) : undefined;
    const joint = kind === "joint" ? r.joints.find((j) => j.id === id) : undefined;
    const sensor = kind === "sensor" ? r.sensors.find((s) => s.id === id) : undefined;
    body = part ? <PartInspector r={r} p={part} /> : joint ? <JointInspector j={joint} /> : sensor ? <SensorInspector s={sensor} /> : <RobotInspector r={r} />;
  }
  return (
    <div className="section">
      {body}
      <SelectionActions />
    </div>
  );
}
