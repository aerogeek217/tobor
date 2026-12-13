// Train: the robot's training controls (one source for the top row's training
// section, TrainingGroup.tsx: its body search when it has one, else its brain,
// with Settings and Reset brain), and the Run panel's figures; results are in
// TrainResults.tsx; the training settings dialog in NewRunForm.tsx.
import { useEffect, useState } from "react";
import type { RunDetail, RunSummary } from "../../api/types";
import { InfoTip, Tip } from "../../components/Tip";
import { useApp, selectServerReady } from "../../state/appStore";
import { editRobotCopy } from "../../state/editor";
import { formatDuration, formatFactor, formatRate, latestGen, realTimeFactor } from "./runModel";
import { activeRun, trainStore, useTrain, type TrainSync } from "./trainStore";
import { useEvolve } from "../../state/view";
import { learnerTag, learnerWords } from "./learnerWords";
import { useSearch } from "./searchStore";
import { getSearchSync, getTrainSync, refreshTraining } from "./sync";
import { beginWait, endWait, setTrainingError, useTrainingWait } from "./trainingWait";
import type { WaitKind } from "./trainingGroupModel";
import { ask } from "../../state/ask";
import { brainOf, resetOffered, resetQuestion, searchOf, trainingOf, trainMode, trainMoreStep } from "./oneBrain";
import { BENCHMARK_COURSES } from "./robotStatus";

/** How a brain learned, as a small tag: "evolution" for one trained the earlier way; nothing for step by step. */
export function LearnerTag({ kind }: { kind: RunSummary["learner"] | undefined }) {
  const t = learnerTag(kind);
  if (!t) return null;
  return (
    <Tip text={t.tip}>
      <span className="learner-tag" tabIndex={0}>
        {t.text}
      </span>
    </Tip>
  );
}


// ---------------------------------------------------------------- header

/** Elapsed training time that ticks between generation messages while running. */
export function useLiveElapsed(run: RunDetail): number {
  const base = run.summary.elapsed_secs;
  const [anchor, setAnchor] = useState({ base, at: performance.now() });
  const [, setN] = useState(0);
  useEffect(() => setAnchor({ base, at: performance.now() }), [base]);
  const running = run.summary.status === "running";
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setN((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [running]);
  if (!running) return base;
  // Never run ahead of the next generation by more than a few seconds.
  return anchor.base + Math.min(5, (performance.now() - anchor.at) / 1000);
}

const NOT_SENT = "Not connected to the server.";

/**
 * The robot's training and its controls, one source for the top row's
 * training section: the body search when the robot has one (its brain trains
 * only as part of it), else its brain. State, train more (for a search:
 * resume, until stopped unless `rounds` is given; for a robot without a
 * brain: "Train", which asks the settings), pause (the server saves the
 * training and unloads it: its stop), unpause (for one held paused in the
 * server's memory) and settings. One thing trains at a time: "train more"
 * pauses another brain or search first, and says so. It follows the Body search switch
 * (`trainMoreStep`): on, a brain without a search asks the search's settings
 * instead; a search is told the switch before it resumes. A click that sends
 * something makes the robot wait for the answer at once (trainingWait.ts);
 * the wait and the error are the robot's, the same for every user of this.
 */
export function useTrainingControls(robotId: string) {
  const ready = useApp(selectServerReady);
  const runs = useTrain((x) => x.runs);
  const searches = useSearch((x) => x.searches);
  const t = trainingOf(robotId, runs, searches, activeRun(runs));
  const evolve = useEvolve((x) => x.on);
  const waiting = useTrainingWait((x) => x.waits[robotId]?.kind ?? null);
  const err = useTrainingWait((x) => x.errors[robotId] ?? null);
  const { brain, search, otherRun, otherSearch, blocker } = t;
  const step = trainMoreStep(t, evolve);
  const fresh = !brain && !search;
  const trainMore = async (rounds: number | null = null) => {
    // No brain yet: the settings are asked (with Body search on, the search's), and the dialog starts it.
    if (fresh) {
      trainStore.getState().set({ panel: trainMode(evolve), startError: null });
      return;
    }
    // Body search on, a brain without a search: its settings are asked first (the dialog stops what trains and starts it).
    if (step === "settings") {
      trainStore.getState().set({ panel: "search", startError: null });
      return;
    }
    // One wait, "Starting…", from the click until this robot trains, another robot's stop included.
    beginWait(robotId, "start");
    let e = otherSearch ? await getSearchSync().stopAndWait(otherSearch.id) : null;
    if (!e && search) {
      if (otherRun) e = await getTrainSync().stopAndWait(otherRun.id);
      // The search follows the switch from here on.
      if (!e && step === "evolve-and-resume" && !getSearchSync().evolve(search.id, evolve)) e = NOT_SENT;
      if (!e && !getSearchSync().resume(search.id, rounds)) e = NOT_SENT;
    } else if (!e && brain) {
      e = await getTrainSync().resumeReplacing(otherRun?.id ?? null, brain.id);
    }
    if (e) endWait(robotId, e);
  };
  /** A pause or carry-on: the robot waits from the click; one that could not be sent says so. */
  const send = (kind: WaitKind, sendIt: () => boolean) => {
    beginWait(robotId, kind);
    const ok = sendIt();
    if (!ok) endWait(robotId, NOT_SENT);
    return ok;
  };
  return {
    ...t,
    ready,
    /** What a click waits for (the training to start or to pause); null when nothing. */
    waiting,
    err,
    clearErr: () => setTrainingError(robotId, null),
    trainMore,
    canTrainMore: ready && waiting === null && (t.resumable || fresh),
    /** Settings: the change of the training's settings, or for a robot with neither brain nor search the dialog Train opens. */
    openSettings: () => trainStore.getState().set({ panel: fresh ? trainMode(evolve) : "change", startError: null }),
    /** Train asks the body search's settings first, before anything trains. */
    asksSettings: fresh || step === "settings",
    trainMoreTip: fresh
      ? `${evolve ? "Opens the settings, then trains this body and changed copies of it, each with its own brain" : "Opens the settings, then trains a brain for this body"}${blocker ? `, pausing ${blocker} first` : ""}`
      : step === "settings"
        ? `Opens the body search's settings, then starts from this brain${blocker ? `, pausing ${blocker} first` : ""}`
        : blocker
          ? `Pauses ${blocker} first: one robot trains at a time`
          : search
            ? `Carry on with the evolution exactly where it was${search.evolving !== evolve ? (evolve ? ", trying changed bodies again" : ", keeping the bodies as they are") : ""}`
            : "Carry on training this brain where it left off",
    pauseTip: search ? "Pause evolution: everything is saved, the middle of a round included. Train carries on exactly where it was" : "Pause training: the brain is saved. Train carries on where it left off",
    /** Pause: the server saves the training and unloads it (its stop), so nothing is left held in memory. */
    pause: () => send("pause", () => (search ? getSearchSync().stop(search.id) : brain ? getTrainSync().stop(brain.id) : false)),
    /** Carries on a training the server holds paused in memory (an older page paused it). */
    unpause: () => send("start", () => (search ? getSearchSync().unpause(search.id) : brain ? getTrainSync().unpause(brain.id) : false)),
  };
}

export type TrainingControls = ReturnType<typeof useTrainingControls>;

/**
 * Reset brain (the top row's training section): offered while nothing trains
 * (with a body search: while it is stopped); asks first, naming the robot,
 * its generations and the search that goes with it, then deletes the brain
 * so the robot can be trained from nothing.
 */
export function useResetBrain(robotId: string) {
  const ready = useApp(selectServerReady);
  const toast = useApp((x) => x.toast);
  const runs = useTrain((x) => x.runs);
  const searches = useSearch((x) => x.searches);
  const brain = brainOf(robotId, runs);
  const search = searchOf(robotId, searches);
  const [busy, setBusy] = useState(false);
  const reset = async () => {
    if (!brain || (await ask(resetQuestion(brain.robot_name, brain, search !== null))) !== "reset") return;
    setBusy(true);
    const e = await getTrainSync().deleteRun(brain.id);
    setBusy(false);
    if (e) toast(e, "error");
    else void refreshTraining();
  };
  return { offered: resetOffered({ brain, search }), withSearch: search !== null, canReset: ready && !busy, busy, reset };
}

const STANDARD_TIP = "The standard test: the same 32 courses, sized to the robot and tried 5 times each, for every brain of every robot.";

/** The brain's standard-test score, or "measure" for a stopped brain that has none (not while its body search trains). */
function StandardTest({ run, sync, searching }: { run: RunDetail; sync: TrainSync; searching: boolean }) {
  const s = run.summary;
  const toast = useApp((x) => x.toast);
  const ready = useApp(selectServerReady);
  const [busy, setBusy] = useState(false);
  const b = s.benchmark;
  const measured = b !== null && b !== undefined && Number.isFinite(b);
  if (!measured && (s.status !== "stopped" || s.last_checkpoint === null || searching)) return null;
  return (
    <span className="rh-stat">
      <span className="label">
        standard test
        <InfoTip text={measured ? STANDARD_TIP : `Score this brain on the standard test. ${STANDARD_TIP}`} />
      </span>
      {measured ? (
        <b>
          {(Math.max(0, Math.min(1, b)) * BENCHMARK_COURSES).toFixed(1)} of {BENCHMARK_COURSES}
        </b>
      ) : (
        <button
          type="button"
          className="chip-toggle"
          disabled={busy || !ready}
          onClick={async () => {
            setBusy(true);
            const err = await sync.measureBenchmark(s.id);
            setBusy(false);
            if (err) toast(err, "error");
          }}
        >
          {busy ? "measuring…" : "measure"}
        </button>
      )}
    </span>
  );
}

/**
 * The Run panel's content: the figures of the brain on screen, how it learns
 * and "Edit a copy of this body". The state and every training control
 * (Train, Pause, Stop, Settings, Reset brain) are the top row's.
 */
export function RunHeader({ run, sync }: { run: RunDetail; sync: TrainSync }) {
  const s = run.summary;
  const runs = useTrain((x) => x.runs);
  const searches = useSearch((x) => x.searches);
  const t = trainingOf(s.robot_id, runs, searches, activeRun(runs));
  const inSearch = t.search !== null;
  const g = latestGen(run);
  const rt = realTimeFactor(run.gens);
  const elapsed = useLiveElapsed(run);
  const brain = `${run.layout.inputs.length} → ${run.config.brain.hidden.join(" → ") || "∅"} → ${run.layout.outputs.length}`;
  const words = learnerWords(s.learner);
  const perGen = run.config.learner?.type === "reinforcement" ? `${run.config.learner.settings.attempts} attempts per generation.` : `${run.config.population} variations per generation.`;
  return (
    <div className="run-header">
      <div className="rh-controls">
        {!inSearch && <LearnerTag kind={s.learner} />}
        <Tip text="Opens this body in the robot editor as a new, unsaved robot">
          <button className="btn small ghost" onClick={() => editRobotCopy(run.robot, `${run.robot.name} (from training)`)}>
            Edit a copy of this body
          </button>
        </Tip>
      </div>
      <div className="rh-stats">
        <Stat label="brain" value={String(s.generation)} tip={`The brain after this many generations of training. ${words.generation}`} />
        <Stat label="training time" value={formatDuration(elapsed)} />
        {run.config.courses_per_gen > 0 && <Stat label="difficulty" value={s.difficulty.toFixed(2)} tip="Generated training terrain now, 0–1" />}
        {rt !== null ? (
          <Stat label="sim time / s" value={practicePerSecond(rt)} tip={words.practiceTip(formatFactor(rt), g ? formatRate(g.steps_per_sec) : "—")} />
        ) : (
          <Stat label="physics steps / s" value={g ? formatRate(g.steps_per_sec) : "—"} />
        )}
        <Stat label="brain size" value={brain} tip={`Inputs → hidden layers → outputs. ${perGen}`} />
        <StandardTest run={run} sync={sync} searching={inSearch && t.status !== "stopped"} />
      </div>
    </div>
  );
}

/** "3.6 h" of simulated practice per wall-clock second, from the × real time factor. */
export function practicePerSecond(factor: number): string {
  if (factor >= 3600) return `${(factor / 3600).toFixed(factor >= 36000 ? 0 : 1)} h`;
  if (factor >= 60) return `${Math.round(factor / 60)} min`;
  return `${factor.toFixed(1)} s`;
}

export function Stat({ label, value, tip }: { label: string; value: string; tip?: string }) {
  return (
    <span className="rh-stat">
      <span className="label">
        {label}
        {tip && <InfoTip text={tip} />}
      </span>
      <b>{value}</b>
    </span>
  );
}

export function PauseGlyph() {
  return (
    <svg viewBox="0 0 20 20" fill="currentColor">
      <rect x="5" y="4" width="3.5" height="12" rx="1" />
      <rect x="11.5" y="4" width="3.5" height="12" rx="1" />
    </svg>
  );
}
