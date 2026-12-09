// Step 4 · Run: send a trained robot down any course. Robot and Course are
// the app's current robot and course (picking them here is the same act as
// picking them in the library); Brain is chosen when the robot has several;
// "Random terrain" is a Run-only override of the course. "Try every saved
// course" runs them all and lists the results.
//
// Reuses Train's arena, replay and playback code through its own arena
// instance (runArena), so the two tabs never take each other's replays.
import { Inspector } from "../../components/Inspector";
import { useEffect, useMemo, useState } from "react";
import type { RunSummary } from "../../api/types";
import { selectServerReady, useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { useCourseEditor } from "../../state/courseStore";
import { openCourse, saveRobot } from "../../state/library";
import { Section } from "../../components/fields";
import { Icon } from "../../components/icons";
import { InfoTip, Tip } from "../../components/Tip";
import { ArenaContext, randomSeed } from "../train/arenaStore";
import { ArenaCanvas, GenTimeline, PlaybackBar, endClass, outcomeLine } from "../train/Arena";
import { useTrain } from "../train/trainStore";
import { brainRowText, robotTraining, sessionsFor, trainingText } from "../train/robotStatus";
import { trainThisRobot } from "../train/links";
import { RobotPicker } from "../train/TrainPanels";
import { currentCourseChoice, useCurrentCourse } from "../train/currentCourse";
import { cancelBatch, chosenSession, loadSession, runArena, showCourse, tryEverySavedCourse, useRunTab } from "./runStore";

// ---------------------------------------------------------------- side panel

function RobotRow() {
  // The robot's training status is in the stage header (or its empty state).
  return (
    <Section title="1 · Robot">
      <RobotPicker />
    </Section>
  );
}

function BrainRow({ sessions, current }: { sessions: RunSummary[]; current: RunSummary | null }) {
  if (sessions.length < 2) return null;
  return (
    <Section
      title={
        <>
          2 · Brain
          <InfoTip text="Each time you train this robot it makes a new brain; all of them are kept. The newest one for its current body is used unless you pick another." />
        </>
      }
    >
      <select className="text-input" value={current?.id ?? ""} onChange={(e) => useRunTab.getState().set({ sessionId: e.target.value, batch: null })}>
        {sessions.map((r) => (
          <option key={r.id} value={r.id}>
            {brainRowText(r)}
          </option>
        ))}
      </select>
    </Section>
  );
}

function CourseRow() {
  const courses = useApp((s) => s.courses);
  const choice = runArena.useArena((s) => s.course);
  const current = useCurrentCourse();
  const gen = choice?.kind === "generated" ? choice : null;
  const currentId = useCourseEditor((s) => s.history.present.id);
  const pickSaved = async (id: string) => {
    // Same as clicking it in the library (asks before discarding unsaved edits).
    if (!(await openCourse(id, { stay: true }))) return;
    showCourse(currentCourseChoice());
  };
  return (
    <Section title="3 · Course">
      <div className="row" style={{ justifyContent: "flex-start", gap: 6 }}>
        <select className="text-input" value={gen ? "" : currentId} onChange={(e) => void pickSaved(e.target.value)}>
          {gen && <option value="">Random terrain</option>}
          {!courses.some((c) => c.id === currentId) && <option value={currentId}>{current.name || "Untitled"} (unsaved)</option>}
          {courses.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
        {!gen && current.unsaved && (
          <Tip text="Run uses the course as it is in the Courses editor, including edits you have not saved">
            <span className="role-chip unsaved-chip">unsaved edits</span>
          </Tip>
        )}
      </div>
      <div className="row" style={{ marginTop: 8 }}>
        <Tip text="Terrain made up on the spot, of the kinds this brain practised on, instead of the current course">
          <label className="switch">
            <input
              type="checkbox"
              checked={!!gen}
              onChange={(e) => showCourse(e.target.checked ? { kind: "generated", difficulty: 0.3, seed: randomSeed() } : currentCourseChoice())}
            />
            <span className="track" />
            Random terrain
          </label>
        </Tip>
      </div>
      {gen && (
        <div className="gen-controls">
          <div className="field">
            <span className="label">
              difficulty <b className="mono">{gen.difficulty.toFixed(2)}</b>
            </span>
            <input type="range" min={0} max={1} step={0.01} value={gen.difficulty} onChange={(e) => runArena.updateArena({ course: { ...gen, difficulty: Number(e.target.value) } }, true)} />
          </div>
          <button className="btn small" style={{ marginTop: 8 }} onClick={() => showCourse({ ...gen, seed: randomSeed() })}>
            {Icon.dice} Another one
          </button>
        </div>
      )}
    </Section>
  );
}

function TryAll() {
  const batch = useRunTab((s) => s.batch);
  const choice = runArena.useArena((s) => s.course);
  const done = batch ? batch.rows.filter((r) => r.result || r.error).length : 0;
  const reached = batch ? batch.rows.filter((r) => r.result?.reached).length : 0;
  return (
    <Section
      title={
        <>
          Try every saved course
          <InfoTip text="One try on each saved course, exactly as it is: the same try a replay shows. Training's scores can try each test course several times, with slightly different motor strength, grip and sensor noise, so they can differ from this." />
        </>
      }
      right={
        batch ? (
          <span className="fps">
            {batch.generation !== null ? `generation ${batch.generation} · ` : ""}
            {batch.running ? `${done}/${batch.rows.length}…` : `reached ${reached} of ${batch.rows.length}`}
          </span>
        ) : null
      }
    >
      <div className="btn-row" style={{ marginTop: 0 }}>
        <button className="btn" disabled={batch?.running} onClick={() => void tryEverySavedCourse()}>
          {Icon.play} {batch ? "Try them all again" : "Try them all"}
        </button>
        {batch && (
          <button className="btn ghost small" onClick={cancelBatch}>
            Clear
          </button>
        )}
      </div>
      {batch && (
        <div className="test-table" style={{ marginTop: 10 }}>
          {batch.rows.map((r) => (
            <Tip key={r.courseId} text="Watch this course with the same brain">
              <button
                className={`test-row as-button${choice?.kind === "library" && choice.id === r.courseId ? " on" : ""}`}
                onClick={async () => {
                  if (!(await openCourse(r.courseId, { stay: true }))) return;
                  runArena.updateArena({ course: { kind: "library", id: r.courseId }, generation: batch.generation, follow: false });
                }}
              >
                <span className="name">{r.name}</span>
                {r.result ? (
                  <span className={`end-chip ${endClass(r.result.end)}`}>{outcomeLine(r.result)}</span>
                ) : r.error ? (
                  <span className="end-chip bad" title={r.error}>
                    failed
                  </span>
                ) : (
                  <span className="spinner" />
                )}
              </button>
            </Tip>
          ))}
        </div>
      )}
    </Section>
  );
}

/**
 * The result of the attempt being watched, in plain words, from the moment the
 * replay arrives (not only when playback reaches the end).
 */
function RunOutcome() {
  const replay = runArena.useArena((s) => s.replay);
  const loading = runArena.useArena((s) => s.loading);
  const r = replay?.header.robots[0]?.result;
  if (loading) return <span className="run-outcome">Simulating…</span>;
  if (!replay || !r) return null;
  return <span className={`run-outcome ${endClass(r.end)}`}>{outcomeLine(r)}</span>;
}

// ---------------------------------------------------------------- workspace

function StageMessage({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="placeholder train-msg">
      <div className="card">
        <h2>{title}</h2>
        {children}
      </div>
    </div>
  );
}

export function RunWorkspace() {
  const ready = useApp(selectServerReady);
  const kind = useApp((s) => s.backendKind);
  const library = useApp((s) => s.robots);
  const runs = useTrain((s) => s.runs);
  const runsLoaded = useTrain((s) => s.runsLoaded);
  const robot = useRobotEditor((s) => s.history.present);
  const robotSaved = library.some((r) => r.id === robot.id);
  const sessionId = useRunTab((s) => s.sessionId);
  const detail = useRunTab((s) => s.detail);
  const loading = useRunTab((s) => s.loading);
  const error = useRunTab((s) => s.error);
  const current = useCurrentCourse();

  const sessions = useMemo(() => sessionsFor(robot.id, runs), [robot.id, runs]);
  const session = robotSaved ? chosenSession(robot.id, sessionId, runs) : null;
  const sessionKey = session?.id ?? null;
  useEffect(() => {
    void loadSession(session);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionKey, ready]);

  // The arena follows the current course (unless Random terrain is on).
  useEffect(() => {
    if (!useRunTab.getState().detail) return;
    if (runArena.useArena.getState().course?.kind === "generated") return;
    showCourse(currentCourseChoice());
  }, [current.key]);

  // Live: a newer brain, or the final one once training stops, plays when
  // the replay on screen ends (or at once if it already has).
  const liveStatus = session?.status ?? null;
  const liveGen = session?.generation ?? null;
  const liveCheckpoint = session?.last_checkpoint ?? null;
  useEffect(() => {
    runArena.onRunChanged();
  }, [liveStatus, liveGen, liveCheckpoint]);

  const status = robotTraining(robot.id, runs);
  const shown = detail && session && detail.summary.id === session.id ? detail : null;

  let stage: React.ReactNode;
  if (kind === "local") {
    stage = (
      <StageMessage title="Running a trained robot needs the Tobor server.">
        <p className="note box">
          <code>cargo run --release -p tobor-server</code>
        </p>
      </StageMessage>
    );
  } else if (!robotSaved) {
    stage = (
      <StageMessage title={`Save ${robot.name || "this robot"} to run it.`}>
        <button className="btn primary" onClick={() => void saveRobot()}>
          {Icon.save} Save
        </button>
      </StageMessage>
    );
  } else if (runsLoaded && !session) {
    stage = (
      <StageMessage title={`${robot.name} has no brain yet.`}>
        <button className="btn primary" disabled={!ready} onClick={() => void trainThisRobot()}>
          Train this robot ›
        </button>
      </StageMessage>
    );
  } else if (error && !shown) {
    stage = (
      <StageMessage title="Could not load this robot's brain.">
        <p className="note box">{error}</p>
      </StageMessage>
    );
  } else if (!shown || loading) {
    stage = <StageMessage title="Loading the brain…" />;
  } else {
    const live = session!;
    stage = (
      <ArenaContext.Provider value={runArena}>
        <div className="run-header">
          <div className="rh-title">
            <b>{robot.name}</b>
            <span className={`run-status status-${status.kind}`}>{trainingText(status)}</span>
          </div>
          <RunOutcome />
          <div className="rh-controls" style={{ marginLeft: "auto" }}>
            <Tip text="Start a new brain for this robot (step 3 · Train)">
              <button className="btn small" disabled={!ready} onClick={() => void trainThisRobot()}>
                {status.kind === "stale" ? "Train this robot ›" : "Train more ›"}
              </button>
            </Tip>
          </div>
        </div>
        <div className="arena">
          <ArenaCanvas robot={shown.robot} runId={shown.summary.id} status={live.status} />
        </div>
        <PlaybackBar />
        <EarlierBrain checkpoints={shown.checkpoints} generation={live.generation} status={live.status} />
      </ArenaContext.Provider>
    );
  }

  return (
    <div className="workspace train-ws">
      <div className="stage train-stage">{stage}</div>
      <Inspector label="Robot, brain, course">
        <RobotRow />
        {robotSaved && <BrainRow sessions={sessions} current={session} />}
        {shown && <CourseRow />}
        {shown && <TryAll />}
      </Inspector>
    </div>
  );
}

/** Advanced: watch an earlier generation of this brain. */
function EarlierBrain({ checkpoints, generation, status }: { checkpoints: number[]; generation: number; status: RunSummary["status"] }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`earlier${open ? " open" : ""}`}>
      <button className="btn ghost small" onClick={() => setOpen(!open)}>
        {open ? "▾" : "▸"} Use an earlier generation of this brain
      </button>
      {open && <GenTimeline checkpoints={checkpoints} generation={generation} status={status} />}
    </div>
  );
}
