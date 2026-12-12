// "Body search": the part of the body search dialog (NewRunForm.tsx) with the body
// search's own settings. How many bodies at once, generations per round, how
// long a new body is protected, tries per course when bodies are compared,
// what may change, mirror pairs, parts never to touch (click them in the
// picture), the limits on the whole body, extra parts, and an optional number
// of rounds. Explanations are tooltips.
import { useMemo, useState } from "react";
import type { BodySearchConfig, RobotSpec, StructureChanges } from "../../api/types";
import { LIMITS } from "../../api/types";
import { NumberField, Switch } from "../../components/fields";
import { InfoTip, Tip } from "../../components/Tip";
import { bodyStats, MAX_BODY_BUDGET, mirrorMaps, mirrorPairs } from "../../model/body";
import { formatAmount, partWord } from "../../model/bodyCompare";
import { BodyPicture } from "./BodyPicture";
import { CHANGE_SWITCHES, FALLBACK_SEARCH_DEFAULTS, isProportionsOnly, MAX_SEARCH_GRACE, MAX_SEARCH_VARIANTS, MAX_STAGE_GENERATIONS, proportionsOnly } from "./searchModel";
import { MAX_EVAL_TRIES } from "./tries";

/** The rounds field as text: empty = until stopped. */
export function parseRounds(text: string): number | null {
  const t = text.trim();
  return t === "" ? null : Number(t);
}

export function SearchSettings({
  robot,
  search,
  onChange,
  rounds,
  onRounds,
  defaultChanges = FALLBACK_SEARCH_DEFAULTS.changes,
}: {
  robot: RobotSpec;
  search: BodySearchConfig;
  onChange(s: BodySearchConfig): void;
  rounds: string;
  /** Left out (a change of the settings of a search that exists): no "Stop after" field. */
  onRounds?: (text: string) => void;
  /** What "Proportions only" goes back to when nothing else was ticked before it. */
  defaultChanges?: StructureChanges;
}) {
  const [hoverPair, setHoverPair] = useState<[number, number] | null>(null);
  // The ticks before "Proportions only", so pressing it again puts them back.
  const [before, setBefore] = useState<StructureChanges | null>(null);
  const onlyResize = isProportionsOnly(search.changes);
  const toggleProportions = () => {
    if (onlyResize) {
      onChange({ ...search, changes: { ...(before && !isProportionsOnly(before) ? before : defaultChanges) } });
      setBefore(null);
    } else {
      setBefore({ ...search.changes });
      onChange({ ...search, changes: proportionsOnly() });
    }
  };
  const pairs = useMemo(() => (search.mirror ? mirrorPairs(robot) : []), [robot, search.mirror]);
  const maps = useMemo(() => mirrorMaps(robot, pairs), [robot, pairs]);
  const design = useMemo(() => bodyStats(robot), [robot]);
  const locks = useMemo(() => ({ parts: new Set(search.locked_parts), joints: new Set<number>(), sensors: new Set<number>() }), [search.locked_parts]);
  const highlight = useMemo(() => (hoverPair ? new Set(hoverPair.map((id) => `part:${id}`)) : undefined), [hoverPair]);
  const name = (id: number) => {
    const p = robot.parts.find((x) => x.id === id);
    return p ? `${partWord(p)} ${id}` : `part ${id}`;
  };
  const set = <K extends keyof BodySearchConfig>(k: K, v: BodySearchConfig[K]) => onChange({ ...search, [k]: v });
  const pick = (key: string) => {
    const [kind, idText] = key.split(":");
    // Only parts can be kept untouched in a search.
    if (kind !== "part") return;
    const id = Number(idText);
    const ids = search.mirror && maps.parts.get(id) !== undefined ? [id, maps.parts.get(id)!] : [id];
    const s = new Set(search.locked_parts);
    const lock = !s.has(id);
    for (const x of ids) {
      if (lock) s.add(x);
      else s.delete(x);
    }
    set("locked_parts", [...s].sort((a, b) => a - b));
  };
  const setBudget = (k: keyof BodySearchConfig["budget"], v: number) => onChange({ ...search, budget: { ...search.budget, [k]: v } });
  const num = (label: string, help: string, key: "variants" | "stage_generations" | "grace" | "tries" | "max_new_parts", min: number, max: number, unit?: string) => (
    <div className="adv-field">
      <NumberField
        label={
          <>
            {label}
            <InfoTip text={help} />
          </>
        }
        value={search[key]}
        onChange={(v) => set(key, Math.round(v))}
        min={min}
        max={max}
        step={1}
        precision={0}
        unit={unit}
      />
    </div>
  );
  const roundsValue = parseRounds(rounds);
  const roundsBad = roundsValue !== null && !(Number.isInteger(roundsValue) && roundsValue >= 1);

  return (
    <div className="body-tune">
      <div className="adv-grid">
        {num("Bodies at once", "How many bodies the search keeps alive, the starting design included. Each has its own brain, so more bodies take longer per round.", "variants", 2, MAX_SEARCH_VARIANTS)}
        {num("Brain generations per round", "How many generations every living body's brain trains in a round before the bodies are compared.", "stage_generations", 1, MAX_STAGE_GENERATIONS, "gens")}
        {num("Protection for a new body", "For this many comparisons a new body cannot be retired, so its brain has time to get used to the changed body.", "grace", 0, MAX_SEARCH_GRACE, "rounds")}
        {num("Tries per course when compared", "When the bodies are compared, every test course is tried this many times: once exactly as it is and the other times with slightly different motor strength, grip and sensor noise. More tries make the comparison fairer.", "tries", 1, MAX_EVAL_TRIES)}
      </div>

      <div className="field" style={{ marginTop: 10 }}>
        <span className="label">
          what may change
          <Tip text={onlyResize ? "Put back the kinds of change ticked before" : "Only resize parts: longer or shorter, thicker or thinner. Nothing is added, removed, split or copied."}>
            <button type="button" className={`chip-toggle inline-btn${onlyResize ? " on" : ""}`} aria-pressed={onlyResize} onClick={toggleProportions}>
              Proportions only
            </button>
          </Tip>
        </span>
        <div className="chip-list">
          {CHANGE_SWITCHES.map((s) => (
            <Tip key={s.key} text={s.help}>
              <label className={`chip-check${search.changes[s.key] ? " on" : ""}`}>
                <input type="checkbox" checked={search.changes[s.key]} onChange={(e) => onChange({ ...search, changes: { ...search.changes, [s.key]: e.target.checked } })} />
                {s.label}
              </label>
            </Tip>
          ))}
        </div>
      </div>

      <div className="row" style={{ marginTop: 10, justifyContent: "flex-start", gap: 6 }}>
        <Switch checked={search.mirror} onChange={(v) => set("mirror", v)} label="Keep mirror-image pairs identical" />
        <InfoTip text="Two parts are a pair when one is the other reflected left to right through the middle of the core part. A change to one half of a pair is made to the other half too, so the body stays symmetrical." />
      </div>
      {search.mirror && (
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
          never touched · {search.locked_parts.length === 0 ? "none" : search.locked_parts.length}
          <InfoTip text="Click a part to keep it exactly as it is, and again to free it. A kept part is never changed, removed, split or copied, and nothing is added to it." />
          {search.locked_parts.length > 0 && (
            <button className="btn ghost small inline-btn" onClick={() => set("locked_parts", [])}>
              Free all
            </button>
          )}
        </span>
        <BodyPicture robot={robot} locks={locks} highlight={highlight} onPick={pick} height={140} label="The robot: click a part to keep it untouched" />
      </div>

      <div className="field" style={{ marginTop: 10 }}>
        <span className="label">
          limits on every body
          <InfoTip text="Each limit is a multiple of the starting design's. A change that would break one is not made." />
        </span>
        <div className="budget-grid">
          <BudgetRow
            label="size"
            value={search.budget.size}
            onChange={(v) => setBudget("size", v)}
            readout={`${formatAmount(design.width)} × ${formatAmount(design.height)} m, at most ${formatAmount(design.width * search.budget.size)} × ${formatAmount(design.height * search.budget.size)} m`}
            tip="Width and height of the robot standing as designed"
          />
          <BudgetRow
            label="mass"
            value={search.budget.mass}
            onChange={(v) => setBudget("mass", v)}
            readout={`${formatAmount(design.mass)} kg, between ${formatAmount(design.mass / search.budget.mass)} and ${formatAmount(design.mass * search.budget.mass)} kg`}
            tip="The whole robot's mass may go up or down by this factor"
          />
          <BudgetRow
            label="motor power"
            value={search.budget.power}
            onChange={(v) => setBudget("power", v)}
            readout={design.power > 0 ? `${formatAmount(design.power)} W, at most ${formatAmount(design.power * search.budget.power)} W` : "no motors"}
            tip="All motors together: strength × speed. At 1× a new motor takes its power from the others."
          />
        </div>
      </div>

      <div className="adv-grid" style={{ marginTop: 10 }}>
        {num("Extra parts", `How many more parts than the starting design a body may have (${robot.parts.length} now; never more than ${LIMITS.MAX_PARTS}). 0 = never more parts than the design.`, "max_new_parts", 0, LIMITS.MAX_PARTS)}
        {onRounds && (
        <div className="adv-field">
          <label className="field">
            <span className="label">
              Stop after
              <InfoTip text="Stop by itself after this many rounds. Leave it empty to keep going until you stop it; a stopped search can be resumed." />
            </span>
            <span className="num">
              <input className={`mono${roundsBad ? " invalid" : ""}`} value={rounds} onChange={(e) => onRounds(e.target.value)} placeholder="no limit" inputMode="numeric" aria-label="Stop after this many rounds" />
            </span>
          </label>
        </div>
        )}
      </div>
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
