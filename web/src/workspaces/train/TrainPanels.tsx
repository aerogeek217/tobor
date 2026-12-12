// Train: the robot's training controls (one source for the top row's training
// group, TrainingGroup.tsx: its body search when it has one, else its brain),
// "Settings", "Reset brain", and the Run panel's figures; results are in
// TrainResults.tsx; the training settings dialog in NewRunForm.tsx.
import { useEffect, useState } from "react";
import type { RunDetail, RunSummary } from "../../api/types";
import { Icon } from "../../components/icons";
import { InfoTip, Tip } from "../../components/Tip";
import { useApp, selectServerReady } from "../../state/appStore";
import { editRobotCopy } from "../../state/editor";
import { formatDuration, formatFactor, formatRate, latestGen, realTimeFactor } from "./runModel";
import { activeRun, trainStore, useTrain, type TrainSync } from "./trainStore";
import { useEvolve } from "../../state/view";
import { learnerTag, learnerWords } from "./learnerWords";
import { useSearch } from "./searchStore";
import { getSearchSync, getTrainSync, refreshTraining } from "./sync";
import { ask } from "../../state/ask";
import { brainOf, resetOffered, resetQuestion, searchOf, trainingOf, trainMode, trainMoreStep } from "./oneBrain";
import { BENCHMARK_COURSES } from "./robotStatus";

/**
 * "Settings": opens the dialog that started the robot's training, to change
 * its settings from here on (its search's when it has one). In every state.
 */
export function SettingsButton({ className = "btn small ghost" }: { className?: string }) {
  const ready = useApp(selectServerReady);
  return (
    <Tip text={ready ? "Change how it trains from here on. Nothing trained is lost." : "Training needs the Tobor server"}>
      <button type="button" className={className} disabled={!ready} onClick={() => trainStore.getState().set({ panel: "change", startError: null })}>
        Settings
      </button>
    </Tip>
  );
}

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
function useLiveElapsed(run: RunDetail): number {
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

/**
 * The robot's training and its controls, one source for the top row's
 * training group: the body search when the robot has one (its brain trains
 * only as part of it), else its brain. State, train more (for a search:
 * resume, until stopped unless `rounds` is given; for a robot without a
 * brain: "Train", which asks the settings), pause, unpause and stop. One
 * thing trains at a time: "train more" stops another brain or search first,
 * and says so. It follows the Body search switch (`trainMoreStep`): on, a
 * brain without a search asks the search's settings instead; a search is
 * told the switch before it resumes.
 */
export function useTrainingControls(robotId: string) {
  const ready = useApp(selectServerReady);
  const runs = useTrain((x) => x.runs);
  const searches = useSearch((x) => x.searches);
  const t = trainingOf(robotId, runs, searches, activeRun(runs));
  const evolve = useEvolve((x) => x.on);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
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
    setBusy(true);
    setErr(null);
    let e = otherSearch ? await getSearchSync().stopAndWait(otherSearch.id) : null;
    if (!e && search) {
      if (otherRun) e = await getTrainSync().stopAndWait(otherRun.id);
      // The search follows the switch from here on.
      if (!e && step === "evolve-and-resume" && !getSearchSync().evolve(search.id, evolve)) e = "Not connected to the server.";
      if (!e && !getSearchSync().resume(search.id, rounds)) e = "Not connected to the server.";
    } else if (!e && brain) {
      e = await getTrainSync().resumeReplacing(otherRun?.id ?? null, brain.id);
    }
    setBusy(false);
    if (e) setErr(e);
  };
  /** A pause, resume or stop that could not be sent says so. */
  const send = (ok: boolean) => {
    setErr(ok ? null : "Not connected to the server.");
    return ok;
  };
  return {
    ...t,
    ready,
    busy,
    err,
    clearErr: () => setErr(null),
    trainMore,
    canTrainMore: ready && !busy && (t.resumable || fresh),
    /** Train more asks the body search's settings first, before anything trains. */
    asksSettings: fresh || step === "settings",
    trainMoreTip: fresh
      ? `${evolve ? "Body search is on: choose the body search's settings, then it trains this body and changed copies of it, each with its own brain" : "Choose how it trains, then it trains a brain for this body from nothing"}${blocker ? `, stopping ${blocker} first` : ""}`
      : step === "settings"
        ? `Body search is on: asks the body search's settings, then it starts from this brain${blocker ? `, stopping ${blocker} first` : ""}`
        : blocker
          ? `Only one thing trains at a time: this stops ${blocker} first`
          : search
            ? `Carry on with the evolution exactly where it stopped${search.evolving !== evolve ? (evolve ? ", trying changed bodies again" : ", keeping the bodies as they are") : ""}`
            : "Continue training this brain from where it stopped",
    pauseTip: search ? "Pause evolution: the brains stop training and no body changes. Resume carries on exactly where it was" : "Pause training; Resume continues where it left off",
    stopTip: search ? "Stop evolution. Everything is kept, the middle of a round included, and it can be trained more later." : "Stop training. The brain is kept and can be trained more later.",
    pause: () => send(search ? getSearchSync().pause(search.id) : brain ? getTrainSync().pause(brain.id) : false),
    unpause: () => send(search ? getSearchSync().unpause(search.id) : brain ? getTrainSync().unpause(brain.id) : false),
    stop: () => send(search ? getSearchSync().stop(search.id) : brain ? getTrainSync().stop(brain.id) : false),
  };
}

export type TrainingControls = ReturnType<typeof useTrainingControls>;

/**
 * Reset brain: offered while nothing trains (with a body search: while it is
 * stopped); asks first, naming the robot, its generations and the search
 * that goes with it, then deletes the brain so the robot can be trained from
 * nothing.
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

/** "Reset brain" as a button, while it is offered. */
export function ResetBrainButton({ robotId, className = "btn small danger-btn" }: { robotId: string; className?: string }) {
  const r = useResetBrain(robotId);
  if (!r.offered) return null;
  return (
    <Tip text={r.withSearch ? "Delete this brain and the body search built on it, so the robot can be trained from nothing, with other settings if wanted" : "Delete this brain, so the robot can be trained from nothing, with other settings if wanted"}>
      <button type="button" className={className} disabled={!r.canReset} onClick={() => void r.reset()}>
        {Icon.reset} {r.busy ? "Resetting…" : "Reset brain"}
      </button>
    </Tip>
  );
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
 * The Run panel's content: the figures of the brain on screen and, for a
 * robot without a body search, "Settings" and "Reset brain" (with one, the
 * Body search panel has both, beside Discard). The state and the buttons
 * that start, pause and stop training are the top row's.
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
        {!inSearch && <SettingsButton />}
        {!inSearch && <ResetBrainButton robotId={s.robot_id} />}
        <Tip text="Open the body this brain was trained on in the robot editor as a new, unsaved robot (the saved robot is not touched)">
          <button className="btn small ghost" onClick={() => editRobotCopy(run.robot, `${run.robot.name} (from training)`)}>
            Edit a copy of this body
          </button>
        </Tip>
      </div>
      <div className="rh-stats">
        <Stat label="brain" value={String(s.generation)} tip={`The brain after this many generations of training. ${words.generation}`} />
        <Stat label="training time" value={formatDuration(elapsed)} />
        {run.config.courses_per_gen > 0 && <Stat label="difficulty" value={s.difficulty.toFixed(2)} tip="How hard the generated terrain it practises on is now, 0–1" />}
        {rt !== null ? (
          <Stat label="practice per second" value={practicePerSecond(rt)} tip={words.practiceTip(formatFactor(rt), g ? formatRate(g.steps_per_sec) : "—")} />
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
