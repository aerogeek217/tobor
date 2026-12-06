// Train workspace panels: the runs list, the run header with controls, the
// held-out test-course table and the arena's course chooser.
import { memo, useEffect, useState } from "react";
import type { EvalStats, GenStats, RunDetail, RunSummary, TerrainFeature } from "../../api/types";
import { Icon } from "../../components/icons";
import { Section } from "../../components/fields";
import { useApp, selectServerReady } from "../../state/appStore";
import { useCourseEditor } from "../../state/courseStore";
import { openRobotCopy } from "../../state/library";
import { difficultyBins, evalAt, formatDuration, formatFactor, formatRate, headlineValidation, latestGen, pct, realTimeFactor } from "./runModel";
import { activeRun, trainStore, useTrain, type TrainSync } from "./trainStore";
import { randomSeed, updateArena, useArena, type CourseChoice } from "./arenaStore";
import { END_LABEL, endClass } from "./Arena";

const STATUS_LABEL: Record<RunSummary["status"], string> = { running: "training", paused: "paused", stopped: "stopped" };

export function StatusChip({ status }: { status: RunSummary["status"] }) {
  return (
    <span className={`status-chip ${status}`}>
      <i />
      {STATUS_LABEL[status]}
    </span>
  );
}

// ---------------------------------------------------------------- runs list

function RunItem({ r, selected, sync, canResume }: { r: RunSummary; selected: boolean; sync: TrainSync; canResume: boolean }) {
  const [confirm, setConfirm] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const toast = useApp((s) => s.toast);
  return (
    <div
      className={`run-item${selected ? " open" : ""}`}
      onClick={() => {
        sync.select(r.id);
        trainStore.getState().set({ panel: "run" });
      }}
    >
      <div className="run-line">
        <span className={`run-led ${r.status}`} />
        <span className="name">{r.robot_name}</span>
        {!confirm && (
          <span className="acts" onClick={(e) => e.stopPropagation()}>
            {r.status === "stopped" && (
              <button className="icon-btn" disabled={!canResume} title={canResume ? "Resume training from the last checkpoint" : "Another run is training"} onClick={() => sync.resume(r.id)}>
                {Icon.play}
              </button>
            )}
            {r.status === "stopped" && (
              <button className="icon-btn danger" title="Delete run" onClick={() => setConfirm(true)}>
                {Icon.trash}
              </button>
            )}
          </span>
        )}
        <span className="meta">{STATUS_LABEL[r.status]}</span>
      </div>
      <div className="run-stats mono">
        <span title="Generations completed">g {r.generation}</span>
        <span title="Training time">{formatDuration(r.elapsed_secs)}</span>
        <span title="Curriculum difficulty">d {r.difficulty.toFixed(2)}</span>
        <span className="unseen" title="Latest completion on never-seen validation courses at the difficulty the run has reached (older runs: all difficulties)">
          unseen <b>{pct(r.validation_completion)}</b>
        </span>
        {r.test_completion !== null && (
          <span title="Latest completion on your own held-out test courses (marked “test” in Course)">test {pct(r.test_completion)}</span>
        )}
      </div>
      {confirm && (
        <div className="confirm" onClick={(e) => e.stopPropagation()}>
          <span>Delete this run and its checkpoints?</span>
          <button
            className="btn small danger-btn"
            onClick={async () => {
              const e = await sync.deleteRun(r.id);
              if (e) {
                setErr(e);
                toast(e, "error");
              } else setConfirm(false);
            }}
          >
            Delete
          </button>
          <button className="btn small ghost" onClick={() => setConfirm(false)}>
            Cancel
          </button>
        </div>
      )}
      {err && confirm && <p className="note" style={{ color: "var(--danger)" }}>{err}</p>}
    </div>
  );
}

export function RunsSection({ sync }: { sync: TrainSync }) {
  const runs = useTrain((s) => s.runs);
  const selectedId = useTrain((s) => s.selectedId);
  const loaded = useTrain((s) => s.runsLoaded);
  const error = useTrain((s) => s.runsError);
  const panel = useTrain((s) => s.panel);
  const active = activeRun(runs);
  return (
    <Section
      title={
        <>
          Runs <span className="count-badge">{runs.length}</span>
        </>
      }
      right={
        <button className={`btn small ${panel === "new" ? "" : "primary"}`} onClick={() => trainStore.getState().set({ panel: panel === "new" ? "run" : "new", startError: null })}>
          {panel === "new" ? "Close" : <>{Icon.plus} New run</>}
        </button>
      }
    >
      {error && <p className="note" style={{ color: "var(--danger)", marginTop: 0 }}>{error}</p>}
      {loaded && runs.length === 0 && !error && <p className="note" style={{ marginTop: 0 }}>No training runs yet.</p>}
      <div className="run-list">
        {runs.map((r) => (
          <RunItem key={r.id} r={r} selected={r.id === selectedId} sync={sync} canResume={!active} />
        ))}
      </div>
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

export function RunHeader({ run, sync }: { run: RunDetail; sync: TrainSync }) {
  const s = run.summary;
  const ready = useApp(selectServerReady);
  const runs = useTrain((x) => x.runs);
  const other = activeRun(runs);
  const g = latestGen(run);
  const rt = realTimeFactor(run.gens);
  const elapsed = useLiveElapsed(run);
  const brain = `${run.layout.inputs.length} → ${run.config.brain.hidden.join(" → ") || "∅"} → ${run.layout.outputs.length}`;
  return (
    <div className="run-header">
      <div className="rh-title">
        <span className="label">run</span>
        <b>{s.robot_name}</b>
        <StatusChip status={s.status} />
      </div>
      <div className="rh-controls">
        {s.status === "running" && (
          <button className="btn small" disabled={!ready} onClick={() => sync.pause(s.id)} title="Pause training (keeps everything in memory)">
            <PauseGlyph /> Pause
          </button>
        )}
        {s.status === "paused" && (
          <button className="btn small primary" disabled={!ready} onClick={() => sync.unpause(s.id)}>
            {Icon.play} Resume
          </button>
        )}
        {s.status !== "stopped" && (
          <button className="btn small ghost" disabled={!ready} onClick={() => sync.stop(s.id)} title="Stop training. The run keeps its checkpoints and can be resumed.">
            {Icon.stop} Stop
          </button>
        )}
        {s.status === "stopped" && (
          <button
            className="btn small primary"
            disabled={!ready || (!!other && other.id !== s.id) || s.last_checkpoint === null}
            onClick={() => sync.resume(s.id)}
            title={other && other.id !== s.id ? `${other.robot_name} is training; stop it first` : "Continue training from the last checkpoint"}
          >
            {Icon.play} Resume training
          </button>
        )}
      </div>
      <button
        className="btn small ghost"
        onClick={() => openRobotCopy(run.robot, `${run.robot.name} (from run)`)}
        title="Open the robot exactly as this run trains it, as a new unsaved copy in Build (the library robot is not touched)"
      >
        Open robot in Build
      </button>
      <div className="rh-stats">
        <Stat label="generation" value={String(s.generation)} />
        <Stat label="elapsed" value={formatDuration(elapsed)} />
        <Stat label="difficulty" value={s.difficulty.toFixed(2)} />
        <Stat label="throughput" value={g ? `${formatRate(g.steps_per_sec)}/s` : "—"} title="Physics steps per second, latest generation" />
        {rt !== null && <Stat label="speed" value={`${formatFactor(rt)} real time`} title="Simulated seconds per wall-clock second over the last few generations (all attempts together)" />}
        <Stat label="brain" value={brain} title={`Inputs → hidden layers → outputs. Population ${run.config.population}.`} />
      </div>
    </div>
  );
}

function Stat({ label, value, title }: { label: string; value: string; title?: string }) {
  return (
    <span className="rh-stat" title={title}>
      <span className="label">{label}</span>
      <b>{value}</b>
    </span>
  );
}

function PauseGlyph() {
  return (
    <svg viewBox="0 0 20 20" fill="currentColor">
      <rect x="5" y="4" width="3.5" height="12" rx="1" />
      <rect x="11.5" y="4" width="3.5" height="12" rx="1" />
    </svg>
  );
}

// ---------------------------------------------------------------- test courses

export const TestCoursesSection = memo(function TestCoursesSection({ ev, evalEvery, checkpoints }: { ev: EvalStats | null; evalEvery: number; checkpoints: number[] }) {
  const courses = ev?.test_courses ?? [];
  const current = useArena((s) => s.course);
  return (
    <Section
      title="Your test courses"
      collapsible
      right={ev ? <span className="fps">gen {ev.generation}</span> : null}
    >
      {!ev && <p className="note" style={{ marginTop: 0 }}>Measured at the first held-out evaluation (every {evalEvery} generations).</p>}
      {ev && courses.length === 0 && (
        <p className="note" style={{ marginTop: 0 }}>
          No library course is marked <span className="role-chip test">test</span>. Mark some in <b>Course</b> to measure generalisation on terrain you drew yourself.
        </p>
      )}
      {courses.length > 0 && (
        <div className="test-table">
          {courses.map((c, i) => {
            const watching = current?.kind === "library" && current.id === c.course_id;
            return (
              <div key={c.course_id ?? i} className={`test-row${watching ? " on" : ""}`}>
                <span className="name" title={c.name}>
                  {c.name}
                </span>
                <span className={`end-chip ${endClass(c.result.end)}`}>{c.result.reached ? "reached" : END_LABEL[c.result.end].toLowerCase()}</span>
                <span className="bar" title={`${(c.result.progress * 100).toFixed(0)}% of the way`}>
                  <i style={{ width: `${Math.max(2, c.result.progress * 100)}%` }} className={c.result.reached ? "ok" : ""} />
                </span>
                <span className="mono t">{c.result.secs.toFixed(1)} s</span>
                <button
                  className="icon-btn"
                  disabled={!c.course_id}
                  title={`Watch the champion of generation ${ev!.generation} on this course`}
                  onClick={() => {
                    if (!c.course_id) return;
                    // Show the brain this row was measured with, when it was checkpointed.
                    const g = checkpoints.includes(ev!.generation) ? ev!.generation : null;
                    updateArena({ course: { kind: "library", id: c.course_id }, generation: g, follow: g === null && useArena.getState().follow });
                  }}
                >
                  <EyeIcon />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </Section>
  );
});

function EyeIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.5}>
      <path d="M2 10s3-5.5 8-5.5S18 10 18 10s-3 5.5-8 5.5S2 10 2 10z" />
      <circle cx="10" cy="10" r="2.3" />
    </svg>
  );
}

// ---------------------------------------------------------------- arena course

const choiceValue = (c: CourseChoice | null): string => (!c ? "" : c.kind === "library" ? `lib:${c.id}` : c.kind);

export const ArenaCourseSection = memo(function ArenaCourseSection({ difficulty, features: allFeatures }: { difficulty: number; features: TerrainFeature[] }) {
  const library = useApp((s) => s.courses);
  const choice = useArena((s) => s.course);
  const editing = useCourseEditor((s) => s.history.present);
  const train = library.filter((c) => c.role === "train");
  const test = library.filter((c) => c.role === "test");
  const gen = choice?.kind === "generated" ? choice : null;
  const features = allFeatures.filter((f) => f !== "flat");

  const onSelect = (v: string) => {
    if (v.startsWith("lib:")) updateArena({ course: { kind: "library", id: v.slice(4) } });
    else if (v === "generated") updateArena({ course: { kind: "generated", difficulty: Number(difficulty.toFixed(2)), seed: randomSeed() } });
    else if (v === "editing") updateArena({ course: { kind: "editing" } });
  };

  return (
    <Section title="Arena course">
      <div className="field">
        <select className="text-input" value={choiceValue(choice)} onChange={(e) => onSelect(e.target.value)}>
          {train.length > 0 && (
            <optgroup label="Training courses (seen)">
              {train.map((c) => (
                <option key={c.id} value={`lib:${c.id}`}>
                  {c.name}
                </option>
              ))}
            </optgroup>
          )}
          {test.length > 0 && (
            <optgroup label="Held-out test courses (never seen)">
              {test.map((c) => (
                <option key={c.id} value={`lib:${c.id}`}>
                  {c.name}
                </option>
              ))}
            </optgroup>
          )}
          <optgroup label="Other">
            <option value="generated">Generated course (never seen)…</option>
            <option value="editing">Course being edited · {editing.name || "Untitled"}</option>
          </optgroup>
        </select>
      </div>
      {gen && (
        <div className="gen-controls">
          <div className="field">
            <span className="label">
              difficulty <b className="mono">{gen.difficulty.toFixed(2)}</b>
            </span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={gen.difficulty}
              onChange={(e) => updateArena({ course: { ...gen, difficulty: Number(e.target.value) } }, true)}
            />
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <span className="label">
              seed <b className="mono">{gen.seed}</b>
            </span>
            <button className="btn small" onClick={() => updateArena({ course: { ...gen, seed: randomSeed() } })} title="A different course with the same settings">
              {Icon.dice} Re-roll
            </button>
          </div>
          <p className="note">
            Uses this run's terrain ({features.length ? features.join(", ") : "flat only"}), robot size and course length. A random seed is almost certainly terrain it has never seen.
          </p>
        </div>
      )}
      {choice?.kind === "editing" && <p className="note">Sends the course open in the Course editor, unsaved changes included.</p>}
    </Section>
  );
});

// ---------------------------------------------------------------- unseen courses

/**
 * The generalisation readout: the headline unseen score (validation courses at
 * the difficulty the run had reached), the four-bin difficulty breakdown that
 * shows where the robot's frontier is, and the all-difficulty score. Follows
 * the chart hover, else the arena's chosen generation, else the latest eval.
 */
export const UnseenSection = memo(function UnseenSection({ evals, gens, maxDifficulty }: { evals: EvalStats[]; gens: GenStats[]; maxDifficulty: number }) {
  const hoverGen = useTrain((s) => s.hoverGen);
  const arenaGen = useArena((s) => s.generation);
  const ev = evalAt(evals, hoverGen ?? arenaGen);
  if (!ev) {
    return (
      <Section title="Unseen courses">
        <p className="note" style={{ marginTop: 0 }}>The untrained brain is tested before training starts; results appear here in a moment.</p>
      </Section>
    );
  }
  const { score, trainedRange } = headlineValidation(ev);
  const bins = difficultyBins(ev, maxDifficulty);
  // Curriculum level when this evaluation ran.
  let level: number | null = null;
  for (const g of gens) if (g.generation <= ev.generation) level = g.difficulty;
  const done = Math.round(score.completion * score.n);
  const all = ev.validation;
  return (
    <Section title="Unseen courses" right={<span className="fps">gen {ev.generation}</span>}>
      <div className="unseen-head" title="Courses generated with seeds the brain never trained on">
        <span className="big">{pct(score.completion)}</span>
        <span className="sub">
          {done}/{score.n} finished
          {trainedRange ? ` · at trained difficulty${level !== null ? ` (≤ ${level.toFixed(2)})` : ""}` : " · all difficulties"}
        </span>
      </div>
      {bins ? (
        <>
          <div className="bins" title="Unseen courses by difficulty, easiest left. Dashed: harder than the run had trained on at the time.">
            {bins.map((b, i) => (
              <div key={i} className="bin">
                <span className={`bin-bar${level !== null && b.lo >= level + 1e-6 ? " beyond" : ""}`}>
                  <i style={{ height: `${Math.round(b.completion * 100)}%` }} />
                </span>
                <span>
                  <b>
                    {b.done}/{b.total}
                  </b>
                </span>
                <span>
                  {b.lo.toFixed(2)}–{b.hi.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
          {trainedRange && (
            <p className="note">
              All difficulties: {Math.round(all.completion * all.n)}/{all.n} ({pct(all.completion)}).
            </p>
          )}
        </>
      ) : (
        <p className="note">This run was recorded before the per-difficulty breakdown existed.</p>
      )}
    </Section>
  );
});
