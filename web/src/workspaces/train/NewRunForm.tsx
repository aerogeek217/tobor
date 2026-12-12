// The settings dialog over the screen for the current robot, in two kinds:
// "train" (the brain's settings: how it learns, what it practises on, the
// advanced settings) for a robot without a brain while Body search is off,
// and "search" for a robot without a body search while it is on: for a robot
// with a brain only the search's own settings (SearchForm.tsx), since the
// search starts from that brain with its settings; for one without (titled
// "Train" all the same), the brain's settings first, then the search's.
// Labels and controls only; explanations are tooltips.
import { useEffect, useMemo, useState } from "react";
import type { ReinforcementConfig, RunSummary, TerrainFeature, TrainConfig } from "../../api/types";
import { ALL_TERRAIN_FEATURES, MOVING_TERRAIN_FEATURES } from "../../api/types";
import { NumberField, Switch } from "../../components/fields";
import { Icon } from "../../components/icons";
import { IssuesList } from "../../components/IssuesList";
import { InfoTip, Tip } from "../../components/Tip";
import { selectServerReady, useApp } from "../../state/appStore";
import { CourseThumb } from "../../components/thumbs";
import { ioLayout } from "../../model/layout";
import { validateRobot, hasErrors } from "../../model/validate";
import {
  ADVANCED_FIELDS,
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
import { learnerWords } from "./learnerWords";
import { activeRun, trainStore, useTrain, type TrainSync } from "./trainStore";
import type { BodySearchConfig } from "../../api/types";
import { searchStore, useSearch } from "./searchStore";
import { activeSearch, copySearch, FALLBACK_SEARCH_DEFAULTS, validateSearch } from "./searchModel";
import { getSearchSync } from "./sync";
import { parseRounds, SearchSettings } from "./SearchForm";
import { startsFromText } from "./oneBrain";

/** A new brain always learns step by step. */
const WORDS = learnerWords("reinforcement");

/** What a body search is, for the search dialog's title. */
export const SEARCH_TIP =
  "A body search keeps a few bodies alive, each with its own brain, the robot itself among them as the starting design. Every round each body trains a little, all are compared on the same test, the worst are retired and changed copies of the better ones take their places: a new bone, a part removed or split, a copied limb, a sensor added or removed, a part resized. To change only its proportions, choose “Proportions only” under what may change. The starting design is never changed or retired, so it can always be compared against; its brain is the robot's brain, and while the search lasts it trains only as part of it.";

/** Training a robot without a brain while Body search is on: the first line of "The bodies". */
export const NO_BRAIN_SEARCH_LINE = "Body search is on: changed bodies are tried alongside. The switch in the top bar turns it off.";

/** What the training settings are, for the training dialog's title. */
export const TRAIN_TIP = "The settings are kept with the brain: training more goes on with them. To train with other settings, reset the brain.";

export function SettingsDialog({ sync, robotId, mode, brain = null, onCancel }: { sync: TrainSync; robotId: string; mode: "train" | "search"; brain?: RunSummary | null; onCancel?: () => void }) {
  const searching = mode === "search";
  // A search on a robot with a brain starts from it, with its settings: only the search's own are asked.
  const fromBrain = searching && brain !== null;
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
  // Training uses the saved robot (the server trains a copy of it).
  const robot = robots.find((r) => r.id === robotId);
  const [form, setForm] = useState<ConfigForm>(() => toForm(base, useApp.getState().courses));
  const [advanced, setAdvanced] = useState(false);
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);
  const backend = useApp((s) => s.backend);
  const [rlDefaults, setRlDefaults] = useState<ReinforcementConfig | null>(null);
  const [rlTouched, setRlTouched] = useState(false);

  // Closed without starting (Cancel, ×, Escape, a click beside it); a start closes it through the sync instead.
  const close = () => {
    trainStore.getState().set({ panel: "run", startError: null });
    onCancel?.();
  };
  // Defaults: the server's run settings, with the step-by-step settings from
  // their own route (the run defaults may say evolution, which a new brain never uses).
  const resetForm = (): ConfigForm => {
    const rl = rlDefaults ?? FALLBACK_REINFORCEMENT_DEFAULTS;
    return { ...toForm(base, courses), reinforcement: copyReinforcement(rl), valueHidden: rl.value_hidden.join(", ") };
  };

  useEffect(() => {
    void sync.loadDefaults(FALLBACK_TRAIN_DEFAULTS);
  }, [sync]);
  // Starting values for the step-by-step settings (the local backend, or a server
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
    if (rlDefaults && !rlTouched) setForm((f) => ({ ...f, reinforcement: copyReinforcement(rlDefaults), valueHidden: rlDefaults.value_hidden.join(", ") }));
  }, [rlDefaults, rlTouched]);
  // Adopt server defaults when they arrive, unless the user already edited.
  useEffect(() => {
    if (defaults && !touched)
      setForm((f) => ({ ...toForm(defaults, courses), reinforcement: f.reinforcement, valueHidden: f.valueHidden }));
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
  const problems = fromBrain ? [] : validateForm(form);
  if (searching) problems.push(...validateSearch(searchCfg, parseRounds(roundsText)));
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
        if (!err && !getSearchSync().start(robot.id, fromBrain ? null : fromForm(form, base), searchCfg, parseRounds(roundsText))) err = searchStartError?.message ?? "Not connected to the server.";
      } else {
        err = await sync.startReplacing(other?.id ?? null, robot.id, fromForm(form, base));
      }
    }
    setBusy(false);
    if (err) setStopError(err);
    // On success the new brain's RunUpdate (or the new search's SearchUpdate) closes the dialog and selects it.
  };
  // A robot without a brain is trained, whichever the mode: the search makes the brain.
  const title = fromBrain ? "Body search for" : "Train";
  // This robot's own brain, training: the search starts from it, so it is not "another one" to stop.
  const own = fromBrain && !otherSearch && other !== undefined && other.id === brain?.id;
  const blocker = own ? null : otherSearch ? `${otherSearch.robot_name}'s body search is ${otherSearch.status === "paused" ? "paused" : "running"}` : other ? `${other.robot_name}'s brain is ${other.status === "paused" ? "paused" : "training"}` : null;

  return (
    <div className="modal-backdrop" onClick={() => !busy && close()}>
      <div className="modal new-brain" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={`${title} ${robot?.name ?? "this robot"}`}>
        <div className="modal-head">
          <h2>
            {title} {robot?.name ?? "this robot"}
            <InfoTip text={searching ? SEARCH_TIP : TRAIN_TIP} />
          </h2>
          <button className="icon-btn" onClick={close} disabled={busy} aria-label="Close">
            ×
          </button>
        </div>
        <div className="modal-body">
          {!ready && <p className="note box">Training needs the Tobor server, which is not connected.</p>}
          {robot && hasErrors(robotIssues) && <p className="note" style={{ color: "var(--danger)" }}>This robot has errors; fix them in the robot editor first.</p>}
          {fromBrain && brain && (
            <Tip text="The starting design carries on from the brain's newest saved state, with the settings it was trained with; the first changed bodies are bred from it and inherit it. To train with other settings, reset the brain first.">
              <p className="note" tabIndex={0} style={{ margin: 0 }}>
                {own ? "Starts from its brain: training stops where it is, and the search carries on from there" : startsFromText(brain)}
              </p>
            </Tip>
          )}
          {!fromBrain && shape && (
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

          {!fromBrain && (
            <>
              <h3 className="modal-sub">
                Learning
                <InfoTip text={WORDS.generation} />
              </h3>
              <div className="adv-grid learn-main">{REINFORCEMENT_FIELDS.filter((d) => d.main).map(rlField)}</div>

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
                          <InfoTip text={WORDS.coursesPerGenTip} />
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
                <div className="course-ticks">
                  {courses.map((c) => {
                    const on = form.practiceCourses.includes(c.id);
                    return (
                      <label key={c.id} className={`tick-tile${on ? " on" : ""}`}>
                        <input type="checkbox" checked={on} onChange={(e) => togglePractice(c.id, e.target.checked)} />
                        <CourseThumb course={c} width={120} height={34} />
                        <span className="tick-name">
                          <span className="tick-box" aria-hidden="true">
                            {on && Icon.check}
                          </span>
                          {c.name}
                        </span>
                      </label>
                    );
                  })}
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
            </>
          )}

          {searching && robot && <h3 className="modal-sub">The bodies</h3>}
          {searching && robot && !fromBrain && (
            <p className="note" style={{ margin: "0 0 6px" }}>
              {NO_BRAIN_SEARCH_LINE}
            </p>
          )}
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
              defaultChanges={searchDefaults?.changes}
            />
          )}

          {!fromBrain && (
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
                  {(Object.keys(GROUP_LABELS) as Array<NumericFieldDef["group"]>).map((g) => (
                    <div key={g} className="adv-group">
                      <div className="label adv-head">{GROUP_LABELS[g].split(" (")[0]}</div>
                      <div className="adv-grid">
                        {ADVANCED_FIELDS.filter((d) => d.group === g).map((d) => (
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
                        {g === "optimiser" && REINFORCEMENT_FIELDS.filter((d) => !d.main).map(rlField)}
                      </div>
                    </div>
                  ))}
                  <button className="btn small ghost" onClick={() => (
                      setForm(resetForm()), setTouched(false), setRlTouched(false)
                    )}>
                    {Icon.reset} Reset to defaults
                  </button>
                </>
              )}
            </div>
          )}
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
            {busy ? (blocker ? "Stopping the other one…" : "Starting…") : pending || searchPending ? "Starting…" : blocker ? "Stop it and start this one" : fromBrain ? "Start the search" : "Start training"}
          </button>
        </div>
      </div>
    </div>
  );
}
