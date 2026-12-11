// Train: the header of the brain being shown, with its controls. The brains
// themselves are in the brain picker (pickers/BrainPicker.tsx); results are in
// TrainResults.tsx; the new-brain dialog in NewRunForm.tsx.
import { useEffect, useState } from "react";
import type { RunDetail, RunSummary } from "../../api/types";
import { Icon } from "../../components/icons";
import { InfoTip, Tip } from "../../components/Tip";
import { useApp, selectServerReady } from "../../state/appStore";
import { editRobotCopy } from "../../state/editor";
import { formatDuration, formatFactor, formatRate, latestGen, realTimeFactor } from "./runModel";
import { activeRun, useTrain, type TrainSync } from "./trainStore";
import { raceIt } from "./links";
import { learnerTag, learnerWords } from "./learnerWords";
import { useSearch } from "./searchStore";
import { activeSearch } from "./searchModel";
import { getSearchSync } from "./sync";

/** Training state of a brain, in the words used everywhere. */
export const STATUS_LABEL: Record<RunSummary["status"], string> = { running: "Training now", paused: "Paused", stopped: "Not training" };

export function StatusChip({ status }: { status: RunSummary["status"] }) {
  return (
    <span className={`status-chip ${status}`}>
      <i />
      {STATUS_LABEL[status]}
    </span>
  );
}
/** How a brain learned, as a small tag; nothing for evolution. */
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
 * Train more, pause, resume and stop for one brain, shared by Play's buttons
 * and Lab's run strip. One thing trains at a time: "train more" stops another
 * brain or a body search first, and says so.
 */
export function useRunControls(run: RunDetail, sync: TrainSync) {
  const s = run.summary;
  const ready = useApp(selectServerReady);
  const runs = useTrain((x) => x.runs);
  const other = activeRun(runs);
  const blocking = other && other.id !== s.id ? other : null;
  const otherSearch = activeSearch(useSearch((x) => x.searches)) ?? null;
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const trainMore = async () => {
    setBusy(true);
    setErr(null);
    const stopped = otherSearch ? await getSearchSync().stopAndWait(otherSearch.id) : null;
    const e = stopped ?? (await sync.resumeReplacing(blocking?.id ?? null, s.id));
    setBusy(false);
    if (e) setErr(e);
  };
  const blockerName = otherSearch ? `${otherSearch.robot_name}'s body search` : blocking ? `${blocking.robot_name}'s brain` : null;
  return {
    status: s.status,
    ready,
    busy,
    err,
    trainMore,
    canTrainMore: ready && !busy && s.last_checkpoint !== null,
    trainMoreLabel: busy ? "Stopping…" : otherSearch ? "Stop the body search and train this one" : blocking ? `Stop ${blocking.robot_name} and train this one` : "Train it more",
    trainMoreTip: blockerName ? `Only one thing trains at a time: this stops ${blockerName} first` : "Continue training this brain from where it stopped",
    pause: () => sync.pause(s.id),
    resume: () => sync.unpause(s.id),
    stop: () => sync.stop(s.id),
  };
}

export function RunHeader({ run, sync }: { run: RunDetail; sync: TrainSync }) {
  const s = run.summary;
  const c = useRunControls(run, sync);
  const { ready, busy, err, trainMore } = c;
  const g = latestGen(run);
  const rt = realTimeFactor(run.gens);
  const elapsed = useLiveElapsed(run);
  const brain = `${run.layout.inputs.length} → ${run.config.brain.hidden.join(" → ") || "∅"} → ${run.layout.outputs.length}`;
  const words = learnerWords(s.learner);
  const perGen = run.config.learner?.type === "reinforcement" ? `${run.config.learner.settings.attempts} attempts per generation.` : `${run.config.population} variations per generation.`;
  return (
    <div className="run-header">
      <div className="rh-title">
        <StatusChip status={s.status} />
        <LearnerTag kind={s.learner} />
      </div>
      <div className="rh-controls">
        {s.status === "running" && (
          <Tip text="Pause training; Resume continues where it left off">
            <button className="btn small" disabled={!ready} onClick={() => sync.pause(s.id)}>
              <PauseGlyph /> Pause
            </button>
          </Tip>
        )}
        {s.status === "paused" && (
          <button className="btn small primary" disabled={!ready} onClick={() => sync.unpause(s.id)}>
            {Icon.play} Resume
          </button>
        )}
        {s.status !== "stopped" && (
          <Tip text="Stop training. The brain is kept and can be trained more later.">
            <button className="btn small ghost" disabled={!ready} onClick={() => sync.stop(s.id)}>
              {Icon.stop} Stop training
            </button>
          </Tip>
        )}
        {s.status === "stopped" && (
          <Tip text={c.trainMoreTip}>
            <button className="btn small primary" disabled={!c.canTrainMore || busy} onClick={() => void trainMore()}>
              {Icon.play} {c.trainMoreLabel}
            </button>
          </Tip>
        )}
        <Tip text="Race this robot with this brain">
          <button className="btn small" onClick={() => raceIt(s.robot_id, s.id)}>
            Race it ›
          </button>
        </Tip>
        <Tip text="Open the body this brain was trained on in the robot editor as a new, unsaved robot (the saved robot is not touched)">
          <button className="btn small ghost" onClick={() => editRobotCopy(run.robot, `${run.robot.name} (from training)`)}>
            Edit a copy of this body
          </button>
        </Tip>
      </div>
      {err && <p className="note" style={{ color: "var(--danger)", margin: 0, width: "100%" }}>{err}</p>}
      <div className="rh-stats">
        <Stat label="generation" value={String(s.generation)} tip={words.generation} />
        <Stat label="training time" value={formatDuration(elapsed)} />
        {run.config.courses_per_gen > 0 && <Stat label="difficulty" value={s.difficulty.toFixed(2)} tip="How hard the generated terrain it practises on is now, 0–1" />}
        {rt !== null ? (
          <Stat label="practice per second" value={practicePerSecond(rt)} tip={words.practiceTip(formatFactor(rt), g ? formatRate(g.steps_per_sec) : "—")} />
        ) : (
          <Stat label="physics steps / s" value={g ? formatRate(g.steps_per_sec) : "—"} />
        )}
        <Stat label="brain size" value={brain} tip={`Inputs → hidden layers → outputs. ${perGen}`} />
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
