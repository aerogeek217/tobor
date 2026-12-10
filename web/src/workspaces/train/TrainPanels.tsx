// Train panels: the current robot's brains (with an "all robots" view) and the
// header of the brain being shown, with its controls. Results are in
// TrainResults.tsx; the new-brain dialog in NewRunForm.tsx.
import { useEffect, useState } from "react";
import type { RunDetail, RunSummary } from "../../api/types";
import { Icon } from "../../components/icons";
import { Section } from "../../components/fields";
import { InfoTip, Tip } from "../../components/Tip";
import { useApp, selectServerReady } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { openRobot, openRobotCopy } from "../../state/library";
import { formatDuration, formatFactor, formatRate, latestGen, realTimeFactor } from "./runModel";
import { activeRun, trainStore, useTrain, type TrainSync } from "./trainStore";
import { benchmarkText, brainRow, sessionsFor } from "./robotStatus";
import { runOnCourse } from "./links";
import { learnerTag, learnerWords } from "./learnerWords";
import { useSearch } from "./searchStore";
import { activeSearch, ordinaryRuns, searchesFor } from "./searchModel";
import { getSearchSync } from "./sync";
import { SearchItem } from "./SearchPanels";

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

/** Make a library robot current, then show one of its brains. */
async function showBrain(sync: TrainSync, r: RunSummary): Promise<void> {
  const inLibrary = useApp.getState().robots.some((x) => x.id === r.robot_id);
  if (inLibrary && useRobotEditor.getState().history.present.id !== r.robot_id) {
    if (!(await openRobot(r.robot_id, { stay: true }))) return;
  }
  getSearchSync().select(null);
  sync.select(r.id);
}

// ---------------------------------------------------------------- brains list

function BrainItem({ r, selected, sync, showRobot }: { r: RunSummary; selected: boolean; sync: TrainSync; showRobot: boolean }) {
  const [confirm, setConfirm] = useState(false);
  const toast = useApp((s) => s.toast);
  const b = brainRow(r);
  return (
    <div className={`run-item${selected ? " open" : ""}`} onClick={() => void showBrain(sync, r)}>
      <div className="run-line">
        {b.state ? <span className={`run-led ${r.status}`} /> : null}
        <span className="name">{showRobot ? `${r.robot_name} · ${b.when}` : b.when}</span>
        {!confirm && r.status === "stopped" && (
          <span className="acts" onClick={(e) => e.stopPropagation()}>
            <Tip text="Delete this brain">
              <button className="icon-btn danger" aria-label="Delete this brain" onClick={() => setConfirm(true)}>
                {Icon.trash}
              </button>
            </Tip>
          </span>
        )}
        {b.state && <span className={`state-chip ${r.status}`}>{b.state}</span>}
      </div>
      <div className="run-stats">
        <span>{b.generations}</span>
        {b.newTerrain && <span className="unseen">{b.newTerrain}</span>}
        <BenchmarkFigure r={r} sync={sync} />
        <LearnerTag kind={r.learner} />
        {b.tunedBody && (
          <Tip text="Training tuned this robot's proportions as well as its brain: the brain belongs to its tuned body.">
            <span className="tuned-tag">tuned body</span>
          </Tip>
        )}
        {b.earlierBody && (
          <Tip text="Trained on an earlier version of this robot's body: it was edited since.">
            <span className="earlier-tag">earlier body</span>
          </Tip>
        )}
      </div>
      {confirm && (
        <div className="confirm" onClick={(e) => e.stopPropagation()}>
          <span>Delete this brain?</span>
          <button
            className="btn small danger-btn"
            onClick={async () => {
              const e = await sync.deleteRun(r.id);
              if (e) toast(e, "error");
              setConfirm(false);
            }}
          >
            Delete
          </button>
          <button className="btn small ghost" onClick={() => setConfirm(false)}>
            Cancel
          </button>
        </div>
      )}
    </div>
  );
}

const BENCHMARK_TIP = "The standard test: the same 32 courses, sized to the robot and tried 5 times each, for every brain of every robot. It is the figure to compare brains and robots by.";

/** The standard test as "17.0 of 32", or for a stopped brain without one a small "measure" button. */
function BenchmarkFigure({ r, sync }: { r: RunSummary; sync: TrainSync }) {
  const [busy, setBusy] = useState(false);
  const toast = useApp((s) => s.toast);
  const text = benchmarkText(r.benchmark);
  if (text) {
    return (
      <Tip text={BENCHMARK_TIP}>
        <span className="unseen" tabIndex={0}>
          {text}
        </span>
      </Tip>
    );
  }
  if (r.status !== "stopped" || r.last_checkpoint === null) return null;
  return (
    <Tip text={`Score this brain on the standard test. ${BENCHMARK_TIP}`}>
      <button
        className="chip-toggle"
        disabled={busy}
        onClick={async (e) => {
          e.stopPropagation();
          setBusy(true);
          const err = await sync.measureBenchmark(r.id);
          setBusy(false);
          if (err) toast(err, "error");
        }}
      >
        {busy ? "measuring…" : "measure"}
      </button>
    </Tip>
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

export function BrainsSection({ sync }: { sync: TrainSync }) {
  const runs = useTrain((s) => s.runs);
  const selectedId = useTrain((s) => s.selectedId);
  const error = useTrain((s) => s.runsError);
  const searches = useSearch((s) => s.searches);
  const selectedSearch = useSearch((s) => s.selected);
  const ready = useApp(selectServerReady);
  const library = useApp((s) => s.robots);
  const robot = useRobotEditor((s) => s.history.present);
  const [all, setAll] = useState(false);
  const saved = library.some((r) => r.id === robot.id);
  // A body search's runs are listed by their search, never as brains.
  const shown = all ? ordinaryRuns(runs).slice().sort((a, b) => b.created_at - a.created_at) : sessionsFor(robot.id, runs);
  const shownSearches = all ? searches : searchesFor(robot.id, searches);
  // Searches and brains in one list, newest first.
  const items: Array<{ at: number; node: React.ReactNode }> = [
    ...shown.map((r) => ({ at: r.created_at, node: <BrainItem key={r.id} r={r} selected={selectedSearch === null && r.id === selectedId} sync={sync} showRobot={all} /> })),
    ...shownSearches.map((s) => ({ at: s.created_at, node: <SearchItem key={`search:${s.id}`} s={s} selected={s.id === selectedSearch} showRobot={all} /> })),
  ].sort((a, b) => b.at - a.at);
  return (
    <Section
      title={
        <>
          {all ? "All brains" : `${robot.name || "Untitled"}'s brains`} <span className="count-badge">{items.length}</span>
          <InfoTip text="Training makes a brain. Brains are saved automatically while they train, and starting a new one never replaces another. A body search is listed here too: it trains a brain for each of several bodies." />
        </>
      }
      right={
        <Tip text={all ? "Show only the current robot's brains" : "Show every robot's brains, including robots no longer in the library"}>
          <button className={`chip-toggle${all ? " on" : ""}`} onClick={() => setAll(!all)}>
            all robots
          </button>
        </Tip>
      }
    >
      {error && <p className="note" style={{ color: "var(--danger)", marginTop: 0 }}>{error}</p>}
      <div className="run-list">{items.map((i) => i.node)}</div>
      <button className="btn primary block" style={{ marginTop: 8 }} disabled={!ready || !saved} onClick={() => trainStore.getState().set({ panel: "new", startError: null })}>
        {Icon.plus} Train a new brain
      </button>
    </Section>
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

/** The current robot as a compact picker (same act as clicking it in the library). */
export function RobotPicker() {
  const library = useApp((s) => s.robots);
  const robot = useRobotEditor((s) => s.history.present);
  return (
    <select className="text-input compact-pick" value={robot.id} onChange={(e) => void openRobot(e.target.value, { stay: true })}>
      {!library.some((r) => r.id === robot.id) && <option value={robot.id}>{robot.name || "Untitled"} (unsaved)</option>}
      {library.map((r) => (
        <option key={r.id} value={r.id}>
          {r.name}
        </option>
      ))}
    </select>
  );
}

export function RunHeader({ run, sync }: { run: RunDetail; sync: TrainSync }) {
  const s = run.summary;
  const ready = useApp(selectServerReady);
  const runs = useTrain((x) => x.runs);
  const other = activeRun(runs);
  const blocking = other && other.id !== s.id ? other : null;
  const otherSearch = activeSearch(useSearch((x) => x.searches)) ?? null;
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const g = latestGen(run);
  const rt = realTimeFactor(run.gens);
  const elapsed = useLiveElapsed(run);
  const brain = `${run.layout.inputs.length} → ${run.config.brain.hidden.join(" → ") || "∅"} → ${run.layout.outputs.length}`;
  const words = learnerWords(s.learner);
  const perGen = run.config.learner?.type === "reinforcement" ? `${run.config.learner.settings.attempts} attempts per generation.` : `${run.config.population} variations per generation.`;
  const trainMore = async () => {
    setBusy(true);
    setErr(null);
    // One thing trains at a time: a body search is stopped first, like another brain.
    const stopped = otherSearch ? await getSearchSync().stopAndWait(otherSearch.id) : null;
    const e = stopped ?? (await sync.resumeReplacing(blocking?.id ?? null, s.id));
    setBusy(false);
    if (e) setErr(e);
  };
  const blockerName = otherSearch ? `${otherSearch.robot_name}'s body search` : blocking ? `${blocking.robot_name}'s brain` : null;
  return (
    <div className="run-header">
      <div className="rh-title">
        <RobotPicker />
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
          <Tip text={blockerName ? `Only one thing trains at a time: this stops ${blockerName} first` : "Continue training this brain from where it stopped"}>
            <button className="btn small primary" disabled={!ready || busy || s.last_checkpoint === null} onClick={() => void trainMore()}>
              {Icon.play} {busy ? "Stopping…" : otherSearch ? "Stop the body search and train this one" : blocking ? `Stop ${blocking.robot_name} and train this one` : "Train it more"}
            </button>
          </Tip>
        )}
        <Tip text="Send this brain down any course (step 4 · Run)">
          <button className="btn small" onClick={() => void runOnCourse(run.robot.id, s.id)}>
            Run it on a course ›
          </button>
        </Tip>
        <Tip text="Open the body this brain was trained on as a new, unsaved robot in Robots (the saved robot is not touched)">
          <button className="btn small ghost" onClick={() => openRobotCopy(run.robot, `${run.robot.name} (from training)`)}>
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
