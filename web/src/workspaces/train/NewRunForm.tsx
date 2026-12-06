// "New run": pick a library robot, the few choices that matter up front, and
// everything else under Advanced with plain-language help.
import { useEffect, useMemo, useState } from "react";
import type { TerrainFeature, TrainConfig } from "../../api/types";
import { ALL_TERRAIN_FEATURES } from "../../api/types";
import { NumberField, Section, Switch } from "../../components/fields";
import { Icon } from "../../components/icons";
import { IssuesList } from "../../components/IssuesList";
import { selectServerReady, useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { ioLayout } from "../../model/layout";
import { validateRobot, hasErrors } from "../../model/validate";
import {
  ADVANCED_FIELDS,
  FALLBACK_TRAIN_DEFAULTS,
  FEATURE_HELP,
  GROUP_LABELS,
  brainSummary,
  fromForm,
  parseHidden,
  toForm,
  validateForm,
  type ConfigForm,
  type NumericFieldDef,
} from "./configForm";
import { activeRun, trainStore, useTrain, type TrainSync } from "./trainStore";

const POPULATIONS = [64, 128, 256, 512, 1024];

export function NewRunForm({ sync }: { sync: TrainSync }) {
  const robots = useApp((s) => s.robots);
  const ready = useApp(selectServerReady);
  const defaults = useTrain((s) => s.defaults);
  const fromServer = useTrain((s) => s.defaultsFromServer);
  const pending = useTrain((s) => s.startPending);
  const startError = useTrain((s) => s.startError);
  const runs = useTrain((s) => s.runs);
  const other = activeRun(runs);
  const base: TrainConfig = defaults ?? FALLBACK_TRAIN_DEFAULTS;
  const preselect = useTrain((s) => s.preselectRobotId);
  // Default: the robot open in Build if it is in the library, else the first.
  const [robotId, setRobotId] = useState<string>(() => {
    const open = useRobotEditor.getState().history.present.id;
    return trainStore.getState().preselectRobotId ?? (robots.some((r) => r.id === open) ? open : (robots[0]?.id ?? ""));
  });
  useEffect(() => {
    if (!preselect) return;
    setRobotId(preselect);
    trainStore.getState().set({ preselectRobotId: null });
  }, [preselect]);
  const [form, setForm] = useState<ConfigForm>(() => toForm(base));
  const [advanced, setAdvanced] = useState(false);
  const [touched, setTouched] = useState(false);

  useEffect(() => {
    void sync.loadDefaults(FALLBACK_TRAIN_DEFAULTS);
  }, [sync]);
  // Adopt server defaults when they arrive, unless the user already edited.
  useEffect(() => {
    if (defaults && !touched) setForm(toForm(defaults));
  }, [defaults, touched]);
  useEffect(() => {
    if (!robots.some((r) => r.id === robotId) && robots[0]) setRobotId(robots[0].id);
  }, [robots, robotId]);

  const edit = (p: Partial<ConfigForm>) => {
    setTouched(true);
    setForm((f) => ({ ...f, ...p }));
  };
  const editNum = (k: NumericFieldDef["key"], v: number) => {
    setTouched(true);
    setForm((f) => ({ ...f, numbers: { ...f.numbers, [k]: v } }));
  };

  const robot = robots.find((r) => r.id === robotId);
  const hidden = parseHidden(form.hidden);
  const robotIssues = useMemo(() => (robot ? validateRobot(robot, { hints: false }) : []), [robot]);
  const shape = useMemo(() => {
    if (!robot || hidden === null) return null;
    const spec = { hidden, clock_hz: form.numbers.clock_hz };
    return brainSummary(spec, ioLayout(robot, spec));
  }, [robot, hidden, form.numbers.clock_hz]);
  const problems = validateForm(form);
  const canStart = ready && !!robot && problems.length === 0 && !hasErrors(robotIssues) && !pending && !other;

  const toggleFeature = (f: TerrainFeature, on: boolean) => {
    const set = new Set(form.features);
    if (on) set.add(f);
    else set.delete(f);
    set.add("flat");
    edit({ features: ALL_TERRAIN_FEATURES.filter((x) => set.has(x)) });
  };

  const start = () => {
    if (!robot || !canStart) return;
    sync.start(robot.id, fromForm(form, base));
  };

  return (
    <>
      <Section title="New run" right={<button className="btn small ghost" onClick={() => trainStore.getState().set({ panel: "run" })}>Cancel</button>}>
        {!ready && (
          <p className="note box" style={{ marginTop: 0 }}>
            Training runs on the Tobor server, which is not connected. You can look through the settings; start the server with <code>cargo run --release -p tobor-server</code> to train.
          </p>
        )}
        <div className="field">
          <span className="label">robot</span>
          <select className="text-input" value={robotId} onChange={(e) => setRobotId(e.target.value)}>
            {robots.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
          </select>
        </div>
        {robot && hasErrors(robotIssues) && <p className="note" style={{ color: "var(--danger)" }}>This robot has errors; fix them in Build first.</p>}
        <p className="note">The run takes a copy of the saved library robot; later edits do not affect it.</p>

        {shape && robot && (
          <div className="brain-shape" title="What the brain will be: inputs → hidden layers → outputs">
            <div className="layers">
              {shape.sizes.map((n, i) => (
                <span key={i} className={i === 0 ? "in" : i === shape.sizes.length - 1 ? "out" : "hid"}>
                  <b>{n}</b>
                  <small>{i === 0 ? "in" : i === shape.sizes.length - 1 ? "out" : "hidden"}</small>
                </span>
              ))}
            </div>
            <span className="params mono">{shape.params.toLocaleString()} parameters</span>
          </div>
        )}
      </Section>

      <Section title="What to train on">
        <div className="field">
          <span className="label">population</span>
          <div className="seg full">
            {POPULATIONS.map((p) => (
              <button key={p} type="button" className={form.population === p ? "on" : ""} onClick={() => edit({ population: p })}>
                {p}
              </button>
            ))}
          </div>
          <span className="help">Trial brains per generation. Larger learns steadier, each generation takes longer.</span>
        </div>

        <div className="field" style={{ marginTop: 12 }}>
          <span className="label">terrain features</span>
          <div className="feature-list">
            {ALL_TERRAIN_FEATURES.map((f) => (
              <label key={f} className={`feature${f === "flat" ? " locked" : ""}`} title={FEATURE_HELP[f].help}>
                <input type="checkbox" checked={form.features.includes(f) || f === "flat"} disabled={f === "flat"} onChange={(e) => toggleFeature(f, e.target.checked)} />
                <span>
                  <b>{FEATURE_HELP[f].label}</b>
                  <small>{FEATURE_HELP[f].help}</small>
                </span>
              </label>
            ))}
          </div>
        </div>

        <div className="row" style={{ marginTop: 12 }}>
          <Switch checked={form.auto_curriculum} onChange={(v) => edit({ auto_curriculum: v })} label="Automatic difficulty" />
        </div>
        <span className="help">
          {form.auto_curriculum ? "Courses get harder as the champion masters them, starting at the level below." : "Every generated course stays at the level below."}
        </span>
        <div className="field" style={{ marginTop: 8 }}>
          <span className="label">
            {form.auto_curriculum ? "start difficulty" : "difficulty"} <b className="mono">{form.start_difficulty.toFixed(2)}</b>
          </span>
          <input type="range" min={0} max={1} step={0.05} value={form.start_difficulty} onChange={(e) => edit({ start_difficulty: Number(e.target.value) })} />
        </div>

        <div className="row" style={{ marginTop: 12 }}>
          <Switch checked={form.use_library_courses} onChange={(v) => edit({ use_library_courses: v })} label="Include library train courses" />
        </div>
        <span className="help">Mix your courses marked “train” into every generation. Courses marked “test” are never trained on.</span>
      </Section>

      <div className={`section collapsible${advanced ? " open" : ""}`}>
        <div className="section-head" onClick={() => setAdvanced(!advanced)}>
          <h3>
            <span style={{ display: "inline-flex", transform: advanced ? "rotate(90deg)" : "none", transition: "transform .15s", width: 12, color: "var(--muted)" }}>›</span>
            Advanced
          </h3>
          {!fromServer && <span className="fps" title="The server is not connected; these are this page's copy of the defaults">local defaults</span>}
        </div>
        {advanced && (
          <>
            <div className="field">
              <span className="label">hidden layers</span>
              <input className={`text-input mono${hidden === null ? " invalid" : ""}`} value={form.hidden} onChange={(e) => edit({ hidden: e.target.value })} placeholder="e.g. 32, 32" />
              <span className="help">Neurons per hidden layer, input side first. Empty = a direct input-to-output brain.</span>
            </div>
            {(Object.keys(GROUP_LABELS) as Array<NumericFieldDef["group"]>).map((g) => (
              <div key={g} className="adv-group">
                <div className="label adv-head">{GROUP_LABELS[g]}</div>
                {ADVANCED_FIELDS.filter((d) => d.group === g).map((d) => (
                  <div key={d.key} className="adv-field">
                    <NumberField
                      label={d.label}
                      value={form.numbers[d.key]}
                      onChange={(v) => editNum(d.key, d.integer ? Math.round(v) : v)}
                      min={d.min}
                      max={d.max}
                      step={d.step}
                      precision={d.precision}
                      unit={d.unit}
                    />
                    <span className="help">{d.help}</span>
                  </div>
                ))}
              </div>
            ))}
            <button className="btn small ghost" onClick={() => (setForm(toForm(base)), setTouched(false))}>
              {Icon.reset} Reset to defaults
            </button>
          </>
        )}
      </div>

      <div className="section start-section">
        {problems.map((p) => (
          <p key={p.field} className="note" style={{ color: "var(--danger)", marginTop: 0 }}>
            {p.message}
          </p>
        ))}
        {other && <p className="note" style={{ marginTop: 0 }}>{other.robot_name} is {other.status === "paused" ? "paused" : "training"}. One run trains at a time: stop it first.</p>}
        {startError && (
          <div className="start-error">
            <p className="note" style={{ color: "var(--danger)", marginTop: 0 }}>
              {startError.message}
            </p>
            {startError.issues.length > 0 && <IssuesList issues={startError.issues} />}
          </div>
        )}
        <button className="btn primary block" disabled={!canStart} onClick={start}>
          {Icon.play} {pending ? "Starting…" : "Start training"}
        </button>
      </div>
    </>
  );
}
