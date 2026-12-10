// "Tune the body": the part of the new-brain dialog that lets training change
// the robot's proportions as well as its brain. What may change, how far,
// mirror-image pairs, locked parts (click them in the picture) and the limits
// on the whole body against the design's real numbers. Explanations are
// tooltips; the panel shows labels, values and messages that need action.
import { useEffect, useMemo, useRef, useState } from "react";
import type { BodyPlan, BodyTuning, RobotSpec } from "../../api/types";
import { NumberField, Switch } from "../../components/fields";
import { InfoTip, Tip } from "../../components/Tip";
import { useApp } from "../../state/appStore";
import { estimateBodyPlan, MAX_BODY_BUDGET, MAX_BODY_RANGE, mirrorMaps } from "../../model/body";
import { formatAmount, partWord } from "../../model/bodyCompare";
import { BodyPicture } from "./BodyPicture";
import { BODY_SWITCHES, toggleLock, type LockKind } from "./configForm";

/**
 * What a tuning would change on a robot: asked of the server (debounced),
 * estimated locally when it cannot answer.
 */
export function useBodyPlan(robot: RobotSpec | undefined, tuning: BodyTuning, on: boolean): { plan: BodyPlan | null; estimated: boolean } {
  const backend = useApp((s) => s.backend);
  const [state, setState] = useState<{ plan: BodyPlan | null; estimated: boolean }>({ plan: null, estimated: false });
  const seq = useRef(0);
  const key = robot && on ? JSON.stringify([robot, tuning]) : "";
  useEffect(() => {
    if (!robot || !on) return;
    const my = ++seq.current;
    const t = setTimeout(() => {
      const fallback = () => my === seq.current && setState({ plan: estimateBodyPlan(robot, tuning), estimated: true });
      if (!backend) return fallback();
      backend
        .bodyPlan({ robot, tuning })
        .then((plan) => my === seq.current && setState({ plan, estimated: backend.kind === "local" }))
        .catch(fallback);
    }, 150);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, backend]);
  return state;
}

const pct = (x: number) => `${Math.round(x * 100)} %`;

export function BodyTuningPart({
  robot,
  tuning,
  onChange,
  plan,
  estimated,
}: {
  robot: RobotSpec;
  tuning: BodyTuning;
  onChange(t: BodyTuning): void;
  plan: BodyPlan | null;
  estimated: boolean;
}) {
  const [hoverPair, setHoverPair] = useState<[number, number] | null>(null);
  const pairs = useMemo(() => (tuning.mirror ? (plan?.pairs ?? []) : []), [tuning.mirror, plan]);
  const maps = useMemo(() => mirrorMaps(robot, pairs), [robot, pairs]);
  const name = (id: number) => {
    const p = robot.parts.find((x) => x.id === id);
    return p ? `${partWord(p)} ${id}` : `part ${id}`;
  };
  const locks = useMemo(
    () => ({ parts: new Set(tuning.locked_parts), joints: new Set(tuning.locked_joints), sensors: new Set(tuning.locked_sensors) }),
    [tuning.locked_parts, tuning.locked_joints, tuning.locked_sensors],
  );
  const highlight = useMemo(() => (hoverPair ? new Set(hoverPair.map((id) => `part:${id}`)) : undefined), [hoverPair]);
  const nLocked = tuning.locked_parts.length + tuning.locked_joints.length + tuning.locked_sensors.length;

  const pick = (key: string) => {
    const [kind, idText] = key.split(":") as [LockKind, string];
    const id = Number(idText);
    const map = kind === "part" ? maps.parts : kind === "joint" ? maps.joints : maps.sensors;
    onChange(toggleLock(tuning, kind, id, tuning.mirror ? map.get(id) : undefined));
  };
  const setBudget = (k: keyof BodyTuning["budget"], v: number) => onChange({ ...tuning, budget: { ...tuning.budget, [k]: v } });

  const d = plan?.design ?? null;
  const values = plan?.values ?? null;

  return (
    <div className="body-tune">
      <div className="field">
        <span className="label">
          how far a value may move <b className="mono">± {pct(tuning.range)}</b>
          <InfoTip text={`Every tuned value stays between 1 / ${(1 + tuning.range).toFixed(2)} and ${(1 + tuning.range).toFixed(2)} times the design's; a rangefinder turns by at most ${Math.round((tuning.range * 180) / Math.PI)}° either way.`} />
        </span>
        <input
          type="range"
          min={0.05}
          max={MAX_BODY_RANGE}
          step={0.05}
          value={tuning.range}
          onChange={(e) => onChange({ ...tuning, range: Number(e.target.value) })}
          aria-label="How far a value may move"
        />
      </div>

      <div className="field" style={{ marginTop: 10 }}>
        <span className="label">what may change</span>
        <div className="chip-list">
          {BODY_SWITCHES.map((s) => (
            <Tip key={s.key} text={s.help}>
              <label className={`chip-check${tuning[s.key] ? " on" : ""}`}>
                <input type="checkbox" checked={tuning[s.key]} onChange={(e) => onChange({ ...tuning, [s.key]: e.target.checked })} />
                {s.label}
              </label>
            </Tip>
          ))}
        </div>
        {tuning.lengths && plan && plan.loop_parts.length > 0 && (
          <p className="note" style={{ margin: "6px 0 0" }}>
            Keep their length (closed loop of joints): {plan.loop_parts.map(name).join(", ")}
          </p>
        )}
      </div>

      <div className="row" style={{ marginTop: 10, justifyContent: "flex-start", gap: 6 }}>
        <Switch checked={tuning.mirror} onChange={(v) => onChange({ ...tuning, mirror: v })} label="Keep mirror-image pairs identical" />
        <InfoTip text="Two parts are a pair when one is the other reflected left to right through the middle of the core part. A pair, with its joints and sensors, shares one set of values and stays symmetrical." />
      </div>
      {tuning.mirror && plan && (
        <div className="pair-list">
          {pairs.length === 0 && <span className="note">No mirror-image pairs in this robot.</span>}
          {pairs.map(([a, b]) => (
            <span key={`${a}-${b}`} className="pair-chip" onPointerEnter={() => setHoverPair([a, b])} onPointerLeave={() => setHoverPair(null)}>
              {name(a)} ↔ {name(b)}
            </span>
          ))}
        </div>
      )}

      <div className="field" style={{ marginTop: 10 }}>
        <span className="label">
          locked · {nLocked === 0 ? "none" : nLocked}
          <InfoTip text="Click a part, joint or rangefinder to lock it, and again to unlock it. Locked parts keep their designed length, thickness and weight; locked joints their motor and limits; locked rangefinders their direction and range." />
          {nLocked > 0 && (
            <button className="btn ghost small inline-btn" onClick={() => onChange({ ...tuning, locked_parts: [], locked_joints: [], locked_sensors: [] })}>
              Unlock all
            </button>
          )}
        </span>
        <BodyPicture robot={robot} locks={locks} highlight={highlight} onPick={pick} height={140} label="The robot: click a part, joint or rangefinder to lock it" />
      </div>

      <div className="field" style={{ marginTop: 10 }}>
        <span className="label">
          limits on the whole body
          <InfoTip text="After the values are tuned, a body that is too big is shrunk as a whole, a body that is too heavy or too light has its weight evened out, and motors that are too strong together are weakened, in that order. Each limit is a multiple of the design." />
        </span>
        <div className="budget-grid">
          <BudgetRow
            label="size"
            value={tuning.budget.size}
            onChange={(v) => setBudget("size", v)}
            readout={d ? `${formatAmount(d.width)} × ${formatAmount(d.height)} m, at most ${formatAmount(d.width * tuning.budget.size)} × ${formatAmount(d.height * tuning.budget.size)} m` : "…"}
            tip="Width and height of the robot standing as designed"
          />
          <BudgetRow
            label="mass"
            value={tuning.budget.mass}
            onChange={(v) => setBudget("mass", v)}
            readout={d ? `${formatAmount(d.mass)} kg, between ${formatAmount(d.mass / tuning.budget.mass)} and ${formatAmount(d.mass * tuning.budget.mass)} kg` : "…"}
            tip="The whole robot's mass may go up or down by this factor"
          />
          <BudgetRow
            label="motor power"
            value={tuning.budget.power}
            onChange={(v) => setBudget("power", v)}
            readout={d ? (d.power > 0 ? `${formatAmount(d.power)} W, at most ${formatAmount(d.power * tuning.budget.power)} W` : "no motors") : "…"}
            tip="All motors together: strength × speed. At 1× the motors can be rearranged but not made stronger overall."
          />
        </div>
      </div>

      {values !== null &&
        (values === 0 ? (
          <p className="note body-count none">Nothing can change: everything is locked or switched off. Unlock something or switch something on, or turn body tuning off.</p>
        ) : (
          <p className="note body-count">
            Training will tune <b>{values}</b> value{values === 1 ? "" : "s"} of the body along with the brain.
            {estimated && <InfoTip text="An estimate: the server could not be asked." />}
          </p>
        ))}
    </div>
  );
}

export function BudgetRow({ label, value, onChange, readout, tip }: { label: string; value: number; onChange(v: number): void; readout: string; tip: string }) {
  return (
    <>
      <span className="budget-label">
        {label}
        <InfoTip text={tip} />
      </span>
      <NumberField value={value} onChange={onChange} min={1} max={MAX_BODY_BUDGET} step={0.05} precision={2} unit="×" />
      <span className="budget-readout mono">{readout}</span>
    </>
  );
}
