// "Train a new brain": a dialog over the Train tab for the current robot. The
// brains list stays visible behind it, so it is clear nothing is replaced.
// Labels and controls only; explanations are tooltips.
import { useEffect, useMemo, useState } from "react";
import type { BodyTuning, LearnerKind, ReinforcementConfig, TerrainFeature, TrainConfig } from "../../api/types";
import { ALL_TERRAIN_FEATURES, MOVING_TERRAIN_FEATURES } from "../../api/types";
import { NumberField, Switch } from "../../components/fields";
import { Icon } from "../../components/icons";
import { IssuesList } from "../../components/IssuesList";
import { InfoTip, Tip } from "../../components/Tip";
import { selectServerReady, useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { isDirty } from "../../state/docStore";
import { saveRobot } from "../../state/library";
import { ioLayout } from "../../model/layout";
import { validateRobot, hasErrors } from "../../model/validate";
import {
  advancedFieldsFor,
  COURSES_PER_GEN_FIELD,
  EVAL_TRIES_FIELD,
  FALLBACK_TRAIN_DEFAULTS,
  FEATURE_HELP,
  GROUP_LABELS,
  REINFORCEMENT_FIELDS,
  VALUE_HIDDEN_HELP,
  brainSummary,
  fromForm,
  parseHidden,
  toForm,
  validateForm,
  type ConfigForm,
  type NumericFieldDef,
  type ReinforcementFieldDef,
} from "./configForm";
import { copyReinforcement, FALLBACK_REINFORCEMENT_DEFAULTS } from "../../model/learner";
import { LEARNER_CHOICES, learnerWords } from "./learnerWords";
import { activeRun, trainStore, useTrain, type TrainSync } from "./trainStore";
import { FALLBACK_BODY_DEFAULTS } from "../../model/body";
import { BodyTuningPart, useBodyPlan } from "./BodyTuningPart";
import type { BodySearchConfig } from "../../api/types";
import { searchStore, useSearch } from "./searchStore";
import { activeSearch, copySearch, FALLBACK_SEARCH_DEFAULTS, validateSearch } from "./searchModel";
import { getSearchSync } from "./sync";
import { parseRounds, SearchSettings } from "./SearchForm";

const POPULATIONS = [64, 128, 256, 512, 1024];

type BodyMode = "keep" | "tune" | "search";

/** The three things a new session can do with the body, in plain words. */
export const BODY_CHOICES: Array<{ mode: BodyMode; label: string; line: string; tip: string }> = [
  {
    mode: "keep",
    label: "Keep the body as it is",
    line: "Train a brain for the robot exactly as you built it.",
    tip: "The usual choice: one brain, trained for this body.",
  },
  {
    mode: "tune",
    label: "Tune its proportions",
    line: "Training may also adjust bone lengths, thickness, weight, motors and sensors.",
    tip: "Let training change the robot's proportions as well as its brain, within the limits set here. Parts, joints and sensors are never added or removed. The robot in the library is not changed; a tuned body can be saved as a new robot afterwards.",
  },
  {
    mode: "search",
    label: "Search for a better body",
    line: "Try changed bodies side by side, each with its own brain, and keep the best.",
    tip: "A body search keeps a few bodies alive, each with its own brain, your design among them. Every round each body trains a little, all are compared on the same test, the worst are retired and changed copies of the better ones take their places: a new bone, a part removed or split, a copied limb, a sensor added or removed, a part resized. Works with either way of learning. Your design is never changed or retired, so you can always compare against it.",
  },
];

export function NewBrainDialog({ sync }: { sync: TrainSync }) {
  const robots = useApp((s) => s.robots);
  const courses = useApp((s) => s.courses);
  const ready = useApp(selectServerReady);
  const defaults = useTrain((s) => s.defaults);
  const fromServer = useTrain((s) => s.defaultsFromServer);
  const pending = useTrain((s) => s.startPending);
  const startError = useTrain((s) => s.startError);
  const runs = useTrain((s) => s.runs);
  const other = activeRun(runs);
  const otherSearch = activeSearch(useSearch((s) => s.searches)) ?? null;
  const searchDefaults = useSearch((s) => s.defaults);
  const searchPending = useSearch((s) => s.pending);
  const searchStartError = useSearch((s) => s.startError);
  const [searching, setSearching] = useState(false);
  const [searchCfg, setSearchCfg] = useState<BodySearchConfig>(() => copySearch(searchDefaults ?? FALLBACK_SEARCH_DEFAULTS));
  const [searchTouched, setSearchTouched] = useState(false);
  const [roundsText, setRoundsText] = useState("");
  useEffect(() => {
    void getSearchSync().loadDefaults();
    searchStore.getState().set({ startError: null });
  }, []);
  useEffect(() => {
    if (searchDefaults && !searchTouched) setSearchCfg(copySearch(searchDefaults));
  }, [searchDefaults, searchTouched]);
  const base: TrainConfig = defaults ?? FALLBACK_TRAIN_DEFAULTS;
  const robotId = useRobotEditor((s) => s.history.present.id);
  const editorDirty = useRobotEditor(isDirty);
  // Training uses the saved robot (the server trains a copy of it).
  const robot = robots.find((r) => r.id === robotId);
  const [form, setForm] = useState<ConfigForm>(() => toForm(base, useApp.getState().courses));
  const [advanced, setAdvanced] = useState(false);
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);
  const backend = useApp((s) => s.backend);
  const [bodyDefaults, setBodyDefaults] = useState<BodyTuning | null>(null);
  const [bodyTouched, setBodyTouched] = useState(false);
  const [rlDefaults, setRlDefaults] = useState<ReinforcementConfig | null>(null);
  const [rlTouched, setRlTouched] = useState(false);

  const close = () => trainStore.getState().set({ panel: "run", startError: null });

  useEffect(() => {
    void sync.loadDefaults(FALLBACK_TRAIN_DEFAULTS);
  }, [sync]);
  // Starting values for "Tune the body" (the local backend has its own copy).
  useEffect(() => {
    if (!backend) return;
    let live = true;
    backend
      .bodyDefaults()
      .then((d) => live && setBodyDefaults(d))
      .catch(() => live && setBodyDefaults(FALLBACK_BODY_DEFAULTS));
    return () => {
      live = false;
    };
  }, [backend]);
  // Starting values for "step by step" (the local backend, or a server
  // without the route, falls back to the copy in model/learner.ts).
  useEffect(() => {
    if (!backend) return;
    let live = true;
    backend
      .reinforcementDefaults()
      .then((d) => live && setRlDefaults(d))
      .catch(() => live && setRlDefaults(copyReinforcement(FALLBACK_REINFORCEMENT_DEFAULTS)));
    return () => {
      live = false;
    };
  }, [backend]);
  useEffect(() => {
    if (rlDefaults && !rlTouched) {
      const t = toForm(base, [], undefined, rlDefaults);
      setForm((f) => ({ ...f, reinforcement: t.reinforcement, valueHidden: t.valueHidden }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rlDefaults, rlTouched]);
  useEffect(() => {
    if (bodyDefaults && !bodyTouched) setForm((f) => ({ ...f, body: toForm(base, [], bodyDefaults).body }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bodyDefaults, bodyTouched]);
  // Adopt server defaults when they arrive, unless the user already edited.
  useEffect(() => {
    if (defaults && !touched)
      setForm((f) => ({ ...toForm(defaults, courses), tuneBody: f.tuneBody, body: f.body, learner: f.learner, reinforcement: f.reinforcement, valueHidden: f.valueHidden }));
  }, [defaults, touched, courses]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && !busy && close();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [busy]);

  const edit = (p: Partial<ConfigForm>) => {
    setTouched(true);
    setForm((f) => ({ ...f, ...p }));
  };
  const editNum = (k: NumericFieldDef["key"], v: number) => {
    setTouched(true);
    setForm((f) => ({ ...f, numbers: { ...f.numbers, [k]: v } }));
  };
  const editRl = (k: ReinforcementFieldDef["key"], v: number) => {
    setTouched(true);
    setRlTouched(true);
    setForm((f) => ({ ...f, reinforcement: { ...f.reinforcement, [k]: v } }));
  };
  // Choosing step by step leaves the body tuning settings as they are, but
  // they are not used (and the switch is locked off) until evolution is chosen again.
  const chooseLearner = (learner: LearnerKind) => edit({ learner });
  const evolution = form.learner === "evolution";
  const words = learnerWords(form.learner);
  const rlField = (d: ReinforcementFieldDef) => (
    <div key={d.key} className="adv-field">
      <NumberField
        label={
          <>
            {d.label}
            <InfoTip text={d.help} />
          </>
        }
        value={form.reinforcement[d.key]}
        onChange={(v) => editRl(d.key, d.integer ? Math.round(v) : v)}
        min={d.min}
        max={d.max}
        step={d.step}
        precision={d.precision}
        unit={d.unit}
      />
    </div>
  );

  const hidden = parseHidden(form.hidden);
  const robotIssues = useMemo(() => (robot ? validateRobot(robot, { hints: false }) : []), [robot]);
  const shape = useMemo(() => {
    if (!robot || hidden === null) return null;
    const spec = { hidden, clock_hz: form.numbers.clock_hz };
    return brainSummary(spec, ioLayout(robot, spec));
  }, [robot, hidden, form.numbers.clock_hz]);
  const editBody = (body: BodyTuning) => {
    setBodyTouched(true);
    edit({ body });
  };
  const tuningBody = form.tuneBody && evolution && !searching;
  const { plan: bodyPlan, estimated: planEstimated } = useBodyPlan(robot, form.body, tuningBody);
  const problems = validateForm(form);
  if (tuningBody && bodyPlan && bodyPlan.values === 0) problems.push({ field: "body.values", message: "Body tuning is on but nothing can change." });
  if (searching) problems.push(...validateSearch(searchCfg, parseRounds(roundsText)));
  const bodyMode: BodyMode = searching ? "search" : tuningBody ? "tune" : "keep";
  const chooseBody = (m: BodyMode) => {
    setSearching(m === "search");
    edit({ tuneBody: m === "tune" });
  };
  const canStart = ready && !!robot && problems.length === 0 && !hasErrors(robotIssues) && !pending && !searchPending && !busy;

  const toggleFeature = (f: TerrainFeature, on: boolean) => {
    const set = new Set(form.features);
    if (on) set.add(f);
    else set.delete(f);
    set.add("flat");
    edit({ features: ALL_TERRAIN_FEATURES.filter((x) => set.has(x)) });
  };
  const togglePractice = (id: string, on: boolean) => {
    const set = new Set(form.practiceCourses);
    if (on) set.add(id);
    else set.delete(id);
    edit({ practiceCourses: courses.filter((c) => set.has(c.id)).map((c) => c.id) });
  };
  const heldOut = courses.filter((c) => !form.practiceCourses.includes(c.id));

  // Only one thing trains at a time: stop the other brain or search first, then start.
  const start = async () => {
    if (!robot || !canStart) return;
    setBusy(true);
    setStopError(null);
    let err: string | null = otherSearch ? await getSearchSync().stopAndWait(otherSearch.id) : null;
    if (!err) {
      if (searching) {
        if (other) err = await sync.stopAndWait(other.id);
        if (!err && !getSearchSync().start(robot.id, fromForm({ ...form, tuneBody: false }, base), searchCfg, parseRounds(roundsText))) err = searchStartError?.message ?? "Not connected to the server.";
      } else {
        err = await sync.startReplacing(other?.id ?? null, robot.id, fromForm(form, base));
      }
    }
    setBusy(false);
    if (err) setStopError(err);
    // On success the new brain's RunUpdate (or the new search's SearchUpdate) closes the dialog and selects it.
  };
  const blocker = otherSearch ? `${otherSearch.robot_name}'s body search is ${otherSearch.status === "paused" ? "paused" : "running"}` : other ? `${other.robot_name}'s brain is ${other.status === "paused" ? "paused" : "training"}` : null;

  return (
    <div className="modal-backdrop" onClick={() => !busy && close()}>
      <div className="modal new-brain" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={`Train a new brain for ${robot?.name ?? "this robot"}`}>
        <div className="modal-head">
          <h2>
            Train a new brain for {robot?.name ?? "this robot"}
            <InfoTip text={words.generation + " Brains are saved while they train; this does not replace any other brain."} />
          </h2>
          <button className="icon-btn" onClick={close} disabled={busy} aria-label="Close">
            ×
          </button>
        </div>
        <div className="modal-body">
          {!ready && <p className="note box">Training needs the Tobor server, which is not connected.</p>}
          {robot && hasErrors(robotIssues) && <p className="note" style={{ color: "var(--danger)" }}>This robot has errors; fix them in Robots first.</p>}
          {editorDirty && (
            <p className="note warn-line">
              Unsaved edits to the body are not included.{" "}
              <button className="btn small" onClick={() => void saveRobot()}>
                {Icon.save} Save
              </button>
            </p>
          )}
          {shape && (
            <Tip text="What the brain will be: inputs → hidden layers → outputs">
              <div className="brain-shape" tabIndex={0}>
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
            </Tip>
          )}

          <h3 className="modal-sub">How it learns</h3>
          <div className="learn-choice" role="radiogroup" aria-label="How it learns">
            {LEARNER_CHOICES.map((c) => (
              <label key={c.kind} className={`learn-opt${form.learner === c.kind ? " on" : ""}`}>
                <input type="radio" name="learner" value={c.kind} aria-label={c.label} checked={form.learner === c.kind} onChange={() => chooseLearner(c.kind)} />
                <span className="learn-name">
                  {c.label}
                  <InfoTip text={c.tip} />
                </span>
                <span className="learn-line">{c.line}</span>
              </label>
            ))}
          </div>
          {evolution ? (
            <div className="field" style={{ marginTop: 10 }}>
              <span className="label">
                variations per generation
                <InfoTip text="How many variations of the brain try the courses each generation. More learns steadier; each generation takes longer." />
              </span>
              <div className="seg full">
                {POPULATIONS.map((p) => (
                  <button key={p} type="button" className={form.population === p ? "on" : ""} onClick={() => edit({ population: p })}>
                    {p}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="adv-grid learn-main" style={{ marginTop: 10 }}>
              {REINFORCEMENT_FIELDS.filter((d) => d.main).map(rlField)}
            </div>
          )}

          <h3 className="modal-sub">What it practises on</h3>
          <div className="row">
            <Switch checked={form.generatedTerrain} onChange={(v) => edit({ generatedTerrain: v })} label="Generated terrain" />
            <InfoTip
              text={
                form.generatedTerrain
                  ? "Fresh courses invented every generation, so it learns to cope with terrain in general."
                  : "Off: it will learn the ticked courses specifically and may not cope with anything else."
              }
            />
          </div>
          {form.generatedTerrain && (
            <div className="practice-gen">
              <div className="adv-field" style={{ marginTop: 10 }}>
                <NumberField
                  label={
                    <>
                      {COURSES_PER_GEN_FIELD.label}
                      <InfoTip text={words.coursesPerGenTip} />
                    </>
                  }
                  value={form.numbers.courses_per_gen}
                  onChange={(v) => editNum("courses_per_gen", Math.round(v))}
                  min={COURSES_PER_GEN_FIELD.min}
                  max={COURSES_PER_GEN_FIELD.max}
                  step={1}
                  precision={0}
                />
              </div>
              <div className="field" style={{ marginTop: 10 }}>
                <span className="label">kinds of terrain</span>
                <div className="chip-list">
                  {ALL_TERRAIN_FEATURES.map((f) => (
                    <Tip key={f} text={FEATURE_HELP[f].help}>
                      <label className={`chip-check${form.features.includes(f) || f === "flat" ? " on" : ""}${f === "flat" ? " locked" : ""}${MOVING_TERRAIN_FEATURES.includes(f) ? " moving" : ""}`}>
                        <input type="checkbox" checked={form.features.includes(f) || f === "flat"} disabled={f === "flat"} onChange={(e) => toggleFeature(f, e.target.checked)} />
                        {FEATURE_HELP[f].label}
                      </label>
                    </Tip>
                  ))}
                </div>
              </div>
              <div className="row" style={{ marginTop: 10 }}>
                <Switch checked={form.auto_curriculum} onChange={(v) => edit({ auto_curriculum: v })} label="Get harder as it improves" />
              </div>
              <div className="field" style={{ marginTop: 6 }}>
                <span className="label">
                  {form.auto_curriculum ? "start at difficulty" : "difficulty"} <b className="mono">{form.start_difficulty.toFixed(2)}</b>
                </span>
                <input type="range" min={0} max={1} step={0.05} value={form.start_difficulty} onChange={(e) => edit({ start_difficulty: Number(e.target.value) })} />
              </div>
            </div>
          )}

          <div className="field" style={{ marginTop: 14 }}>
            <span className="label">
              saved courses · {heldOut.length} held out
              <InfoTip text="Ticked courses are practised on. Unticked ones are held out: it never practises on them, and they are used to test it." />
            </span>
            <div className="feature-list">
              {courses.map((c) => (
                <label key={c.id} className="feature">
                  <input type="checkbox" checked={form.practiceCourses.includes(c.id)} onChange={(e) => togglePractice(c.id, e.target.checked)} />
                  <span>
                    <b>{c.name}</b>
                  </span>
                </label>
              ))}
              {courses.length === 0 && <p className="note">No saved courses.</p>}
            </div>
          </div>
          <div className="adv-field" style={{ marginTop: 10 }}>
            <NumberField
              label={
                <>
                  {EVAL_TRIES_FIELD.label}
                  <InfoTip text={EVAL_TRIES_FIELD.help} />
                </>
              }
              value={form.numbers.eval_tries}
              onChange={(v) => editNum("eval_tries", Math.round(v))}
              min={EVAL_TRIES_FIELD.min}
              max={EVAL_TRIES_FIELD.max}
              step={1}
              precision={0}
            />
          </div>

          <h3 className="modal-sub">The body</h3>
          <div className="learn-choice body-choice" role="radiogroup" aria-label="The body">
            {BODY_CHOICES.map((c) => {
              const locked = c.mode === "tune" && !evolution;
              return (
                <label key={c.mode} className={`learn-opt${bodyMode === c.mode ? " on" : ""}${locked ? " disabled" : ""}`}>
                  <input type="radio" name="body-mode" value={c.mode} aria-label={c.label} checked={bodyMode === c.mode} disabled={locked} onChange={() => chooseBody(c.mode)} />
                  <span className="learn-name">
                    {c.label}
                    <InfoTip text={locked ? c.tip + " " + "It works only when it learns by evolution, where every variation can have a slightly different body. Choose “By evolution” above to tune the body." : c.tip} />
                    {locked && <span className="needs-tag">needs evolution</span>}
                  </span>
                  <span className="learn-line">{c.line}</span>
                </label>
              );
            })}
          </div>
          {tuningBody && robot && <BodyTuningPart robot={robot} tuning={form.body} onChange={editBody} plan={bodyPlan} estimated={planEstimated} />}
          {searching && robot && (
            <SearchSettings
              robot={robot}
              search={searchCfg}
              onChange={(s) => {
                setSearchTouched(true);
                setSearchCfg(s);
              }}
              rounds={roundsText}
              onRounds={setRoundsText}
            />
          )}

          <div className={`collapsible adv-wrap${advanced ? " open" : ""}`}>
            <button className="btn ghost small" onClick={() => setAdvanced(!advanced)}>
              {advanced ? "▾" : "▸"} Advanced{!fromServer ? " · local defaults" : ""}
            </button>
            {advanced && (
              <>
                <div className="field">
                  <span className="label">
                    hidden layers
                    <InfoTip text="Neurons per hidden layer, input side first. Empty = a direct input-to-output brain." />
                  </span>
                  <input className={`text-input mono${hidden === null ? " invalid" : ""}`} value={form.hidden} onChange={(e) => edit({ hidden: e.target.value })} placeholder="e.g. 32, 32" />
                </div>
                {!evolution && (
                  <div className="field">
                    <span className="label">
                      expectation network
                      <InfoTip text={VALUE_HIDDEN_HELP} />
                    </span>
                    <input
                      className={`text-input mono${problems.some((p) => p.field === "rl.value_hidden") ? " invalid" : ""}`}
                      value={form.valueHidden}
                      onChange={(e) => (setRlTouched(true), edit({ valueHidden: e.target.value }))}
                      placeholder="e.g. 64, 64"
                    />
                  </div>
                )}
                {(Object.keys(GROUP_LABELS) as Array<NumericFieldDef["group"]>).map((g) => (
                  <div key={g} className="adv-group">
                    <div className="label adv-head">{GROUP_LABELS[g].split(" (")[0]}</div>
                    <div className="adv-grid">
                      {advancedFieldsFor(form.learner).filter((d) => d.group === g).map((d) => (
                        <div key={d.key} className="adv-field">
                          <NumberField
                            label={
                              <>
                                {d.label}
                                <InfoTip text={d.help} />
                              </>
                            }
                            value={form.numbers[d.key]}
                            onChange={(v) => editNum(d.key, d.integer ? Math.round(v) : v)}
                            min={d.min}
                            max={d.max}
                            step={d.step}
                            precision={d.precision}
                            unit={d.unit}
                          />
                        </div>
                      ))}
                      {g === "optimiser" && !evolution && REINFORCEMENT_FIELDS.filter((d) => !d.main).map(rlField)}
                    </div>
                  </div>
                ))}
                <button className="btn small ghost" onClick={() => (
                    setForm({ ...toForm(base, courses, bodyDefaults ?? FALLBACK_BODY_DEFAULTS, rlDefaults ?? FALLBACK_REINFORCEMENT_DEFAULTS), learner: form.learner }), setTouched(false), setBodyTouched(false), setRlTouched(false)
                  )}>
                  {Icon.reset} Reset to defaults
                </button>
              </>
            )}
          </div>
        </div>

        <div className="modal-foot">
          <div className="modal-msgs">
            {problems.map((p) => (
              <p key={p.field} className="note" style={{ color: "var(--danger)", margin: 0 }}>
                {p.message}
              </p>
            ))}
            {blocker && !busy && (
              <p className="note" style={{ margin: 0 }}>
                {blocker}; only one thing trains at a time.
              </p>
            )}
            {(stopError || startError || searchStartError) && (
              <div className="start-error">
                <p className="note" style={{ color: "var(--danger)", margin: 0 }}>
                  {stopError ?? startError?.message ?? searchStartError?.message}
                </p>
                {startError && startError.issues.length > 0 && <IssuesList issues={startError.issues} />}
                {!startError && searchStartError && searchStartError.issues.length > 0 && <IssuesList issues={searchStartError.issues} />}
              </div>
            )}
          </div>
          <button className="btn ghost" onClick={close} disabled={busy}>
            Cancel
          </button>
          <button className="btn primary" disabled={!canStart} onClick={() => void start()}>
            {Icon.play}{" "}
            {busy ? (blocker ? "Stopping the other one…" : "Starting…") : pending || searchPending ? "Starting…" : blocker ? "Stop it and start this one" : searching ? "Start the search" : "Start training"}
          </button>
        </div>
      </div>
    </div>
  );
}
