// The Race tab: its own robot, brain and course. Pick a course from the
// tiles (or random terrain), then Go: the tiles give way to the arena and the
// side card shows the outcome. "Try them all" runs the brain on every saved
// course and puts the results on the tiles.
//
// Reuses Train's arena, replay and playback code through its own arena
// instance (runArena), so the two tabs never take each other's replays.
import { useEffect, useMemo } from "react";
import type { EpisodeResult, CourseSpec, RunSummary } from "../../api/types";
import { useView } from "../../state/view";
import { Panel } from "../../components/Panel";
import { BrainActivityPanel } from "../train/TrainViews";
import { gaitQuality } from "../train/runModel";
import { selectServerReady, useApp } from "../../state/appStore";
import { RANDOM_TERRAIN, resolveCourseId, resolveRobotId, setRaceBrain, setRaceCourse, setRaceRobot, useSelections } from "../../state/selections";
import { addStarterCourse, editCourse, editRobot, newBlankCourse } from "../../state/editor";
import { missingStarterCourses } from "../../api/presets";
import { Icon } from "../../components/icons";
import { Tip } from "../../components/Tip";
import { DiceGlyph, EditButton, Picker, PICK_ATTR, PlusGlyph } from "../../components/Picker";
import { CourseThumb } from "../../components/thumbs";
import { ArenaContext } from "../train/arenaStore";
import { ArenaCanvas, GaitReadout, GenTimeline, PlaybackBar, SimplePlaybackBar, endClass, outcomeLine, useAtEnd } from "../train/Arena";
import { useTrain } from "../train/trainStore";
import { getTrainSync } from "../train/sync";
import { trainIt } from "../train/links";
import { RobotPicker } from "../pickers/RobotPicker";
import { BrainPicker } from "../pickers/BrainPicker";
import { backToCourses, cancelBatch, chosenSession, go, loadSession, runArena, setRandom, tryEverySavedCourse, useRunTab } from "./runStore";
import { shortTileLine, tileResult, type TileResult } from "./raceModel";

// ---------------------------------------------------------------- tiles

/** The full words of a result, for tooltips and screen readers. */
function resultWords(r: TileResult & { kind: "result" }): string {
  const src = r.source === "try" ? `One try${r.generation !== null ? `, generation ${r.generation}` : ""}` : `Latest evaluation, generation ${r.generation}: ${r.finished} of ${r.tries} tries reached the goal; the outcome is the first try`;
  return `${outcomeLine(r.result)}. ${src}.`;
}

/** On a tile: the short form that always fits. In the side card (`full`): the words. */
function ResultLine({ r, full = false }: { r: TileResult | null; full?: boolean }) {
  if (!r) return null;
  if (r.kind === "pending") return <span className="tile-result" aria-label="Trying"><span className="spinner" /></span>;
  if (r.kind === "failed") return <span className="tile-result bad" title={r.error}>failed</span>;
  const words = resultWords(r);
  return (
    <span className={`tile-result ${endClass(r.result.end)}`} title={words} aria-label={words} role="img">
      <i />
      {full ? (
        <>
          {r.tries > 1 && <b className="mono">{r.finished}/{r.tries}</b>}
          <span className="tile-result-text">{outcomeLine(r.result)}</span>
        </>
      ) : (
        <span className="tile-result-text mono">{shortTileLine(r)}</span>
      )}
    </span>
  );
}

function CourseTile({ c, on, result, onPick }: { c: CourseSpec; on: boolean; result: TileResult | null; onPick(): void }) {
  return (
    <button type="button" className={`tile${on ? " on" : ""}`} aria-pressed={on} onClick={onPick}>
      <CourseThumb course={c} />
      <span className="tile-name">{c.name}</span>
      <ResultLine r={result} />
    </button>
  );
}

function CourseGrid({ courseId, brainId }: { courseId: string; brainId: string | null }) {
  const courses = useApp((s) => s.courses);
  const batch = useRunTab((s) => s.batch);
  const detail = useRunTab((s) => s.detail);
  return (
    <div className="tile-grid" role="group" aria-label="Courses">
      {courses.map((c) => (
        <CourseTile key={c.id} c={c} on={c.id === courseId} result={tileResult(c.id, brainId, batch, detail)} onPick={() => setRaceCourse(c.id)} />
      ))}
      <button type="button" className={`tile dashed${courseId === RANDOM_TERRAIN ? " on" : ""}`} aria-pressed={courseId === RANDOM_TERRAIN} onClick={() => setRaceCourse(RANDOM_TERRAIN)}>
        <DiceGlyph />
        <span>Random terrain</span>
      </button>
    </div>
  );
}

// ---------------------------------------------------------------- the side card

function RandomControls() {
  const random = useRunTab((s) => s.random);
  return (
    <div className="random-controls">
      <div className="field">
        <span className="label">
          difficulty <b className="mono">{random.difficulty.toFixed(2)}</b>
        </span>
        <input type="range" min={0} max={1} step={0.01} value={random.difficulty} aria-label="Difficulty" onChange={(e) => setRandom({ difficulty: Number(e.target.value) }, true)} />
      </div>
      <Tip text="Another piece of terrain made up on the spot, of the kinds this brain practised on">
        <button type="button" className="pill small" onClick={() => setRandom({ seed: Math.floor(Math.random() * 1_000_000) })}>
          {Icon.dice} Another one
        </button>
      </Tip>
    </div>
  );
}

/** The attempt's outcome: in Lab from the moment the replay arrives, in Play once it has played to its end. */
function Outcome() {
  const view = useView((s) => s.view);
  const replay = runArena.useArena((s) => s.replay);
  const loading = runArena.useArena((s) => s.loading);
  const error = runArena.useArena((s) => s.error);
  const r = replay?.header.robots[0]?.result;
  if (loading) return <p className="race-outcome">Simulating…</p>;
  if (error) return <p className="race-outcome bad">{error}</p>;
  if (!replay || !r) return null;
  if (view === "play")
    return (
      <ArenaContext.Provider value={runArena}>
        <OutcomeAtEnd r={r} />
      </ArenaContext.Provider>
    );
  const gait = gaitQuality(r);
  return (
    <div className="race-outcome-block">
      <p className={`race-outcome ${endClass(r.end)}`}>{outcomeLine(r)}</p>
      {gait && <GaitReadout gait={gait} />}
    </div>
  );
}

function OutcomeAtEnd({ r }: { r: EpisodeResult }) {
  const atEnd = useAtEnd();
  if (!atEnd) return <p className="race-outcome pending">…</p>;
  return <p className={`race-outcome ${endClass(r.end)}`}>{outcomeLine(r)}</p>;
}

function SideCard({ courseId, robotName, robotId, session, canGo }: { courseId: string; robotName: string | null; robotId: string | null; session: RunSummary | null; canGo: boolean }) {
  const courses = useApp((s) => s.courses);
  const kind = useApp((s) => s.backendKind);
  const runsLoaded = useTrain((s) => s.runsLoaded);
  const watching = useRunTab((s) => s.watching);
  const batch = useRunTab((s) => s.batch);
  const detail = useRunTab((s) => s.detail);
  const course = courses.find((c) => c.id === courseId) ?? null;
  const random = courseId === RANDOM_TERRAIN;
  const title = random ? "Random terrain" : (course?.name ?? "—");
  const noBrain = robotId !== null && runsLoaded && !session && kind === "server";

  return (
    <aside className="side-card" aria-label="Course">
      {watching && (
        <button type="button" className="pill small back-pill" onClick={backToCourses}>
          <span aria-hidden="true">‹</span> Courses
        </button>
      )}
      <h2 className="side-title">{title}</h2>
      {!watching && course && <CourseThumb course={course} width={240} height={110} filled />}
      {watching && <Outcome />}
      {!watching && course && <ResultLine r={tileResult(course.id, session?.id ?? null, batch, detail)} full />}
      {random && <RandomControls />}
      {kind === "local" && <p className="note">Racing needs the Tobor server.</p>}
      <div className="spacer" />
      {noBrain ? (
        <>
          <p className="side-msg">{robotName} has no brain yet.</p>
          <button type="button" className="big-btn" onClick={() => trainIt(robotId!)}>
            Train it
          </button>
        </>
      ) : (
        <>
          {course && (
            <button type="button" className="pill wide" onClick={() => void editCourse(course.id)}>
              Edit course
            </button>
          )}
          <button type="button" className="big-btn" disabled={!canGo} onClick={go}>
            {watching ? "Again" : "Go"}
          </button>
          {robotId && session && (
            <button type="button" className="btn ghost small side-link" onClick={() => trainIt(robotId)}>
              Train it ›
            </button>
          )}
        </>
      )}
    </aside>
  );
}

// ---------------------------------------------------------------- the arena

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

function RaceArena({ session }: { session: RunSummary | null }) {
  const detail = useRunTab((s) => s.detail);
  const loading = useRunTab((s) => s.loading);
  const error = useRunTab((s) => s.error);
  const view = useView((s) => s.view);
  const shown = detail && session && detail.summary.id === session.id ? detail : null;
  if (!session) return <StageMessage title="No brain to race." />;
  if (error && !shown) return <StageMessage title="Could not load this brain."><p className="note box">{error}</p></StageMessage>;
  if (!shown || loading) return <StageMessage title="Loading the brain…" />;
  if (view === "play") {
    return (
      <ArenaContext.Provider value={runArena}>
        <PlainPlayback />
        <div className="arena">
          <ArenaCanvas robot={shown.robot} runId={shown.summary.id} status={session.status} simple badge={false} />
        </div>
        <SimplePlaybackBar />
      </ArenaContext.Provider>
    );
  }
  return (
    <ArenaContext.Provider value={runArena}>
      <div className="race-lab">
        <Panel id="race.arena" title="Arena" meta={`gen ${session.generation}`} grow className="arena-panel">
          <div className="arena">
            <ArenaCanvas robot={shown.robot} runId={shown.summary.id} status={session.status} />
          </div>
          <PlaybackBar />
        </Panel>
        <Panel id="race.earlier" title="Earlier generation" defaultOpen={false} tip="Race with the brain as it was at an earlier saved generation.">
          <GenTimeline checkpoints={shown.checkpoints} generation={session.generation} status={session.status} />
        </Panel>
        <BrainActivityPanel id="race.brain" />
      </div>
    </ArenaContext.Provider>
  );
}

/** Play has no speed or loop controls: put them back to plain watching. */
function PlainPlayback() {
  useEffect(() => {
    runArena.clock.speed = 1;
    runArena.clock.loop = false;
  }, []);
  return null;
}

// ---------------------------------------------------------------- picker row extras

function TryAllButton({ canTry }: { canTry: boolean }) {
  const batch = useRunTab((s) => s.batch);
  const done = batch ? batch.rows.filter((r) => r.result || r.error).length : 0;
  const reached = batch ? batch.rows.filter((r) => r.result?.reached).length : 0;
  return (
    <span className="try-all">
      <Tip text="One try on each saved course, exactly as it is: the same try a replay shows. The results go on the tiles.">
        <button type="button" className="pill quiet" disabled={!canTry || batch?.running} onClick={() => void tryEverySavedCourse()}>
          {batch ? (batch.running ? `Trying ${done}/${batch.rows.length}…` : `Reached ${reached}/${batch.rows.length} · again`) : "Try them all"}
        </button>
      </Tip>
      {batch && !batch.running && (
        <button type="button" className="icon-btn" aria-label="Clear the results" title="Clear the results" onClick={cancelBatch}>
          ×
        </button>
      )}
    </span>
  );
}

function NewCourseButton() {
  const courses = useApp((s) => s.courses);
  const kind = useApp((s) => s.backendKind);
  const starters = useMemo(() => (kind === "probing" ? [] : missingStarterCourses(courses)), [kind, courses]);
  const label = (
    <>
      <PlusGlyph /> New course
    </>
  );
  if (starters.length === 0) {
    return (
      <button type="button" className="pill" onClick={newBlankCourse}>
        {label}
      </button>
    );
  }
  return (
    <Picker label="New course" button={label} align="right" popClassName="menu-pop">
      {() => (
        <>
          <button type="button" {...PICK_ATTR} className="pk-new-item" onClick={newBlankCourse}>
            <PlusGlyph /> Blank course
          </button>
          {starters.map((c) => (
            <button key={c.id} type="button" {...PICK_ATTR} className="pk-new-item" title="A starter course that is not in your library" onClick={() => void addStarterCourse(c)}>
              <CourseThumb course={c} width={60} height={22} /> {c.name}
            </button>
          ))}
        </>
      )}
    </Picker>
  );
}

// ---------------------------------------------------------------- the tab

export function RaceWorkspace() {
  const sync = useMemo(() => getTrainSync(), []);
  const ready = useApp(selectServerReady);
  const kind = useApp((s) => s.backendKind);
  const robots = useApp((s) => s.robots);
  const courses = useApp((s) => s.courses);
  const runs = useTrain((s) => s.runs);
  const pick = useSelections((s) => s.race);
  const watching = useRunTab((s) => s.watching);
  const detail = useRunTab((s) => s.detail);
  const view = useView((s) => s.view);
  const robotId = resolveRobotId(pick.robotId, robots);
  const robot = robots.find((r) => r.id === robotId) ?? null;
  const courseId = resolveCourseId(pick.courseId, courses);
  const session = robot ? chosenSession(robot.id, pick.brainId, runs) : null;
  const sessionKey = session?.id ?? null;

  useEffect(() => {
    if (kind === "server") void sync.refreshRuns();
  }, [kind, sync]);

  useEffect(() => {
    // A robot with no brain has nothing to watch: back to the tiles.
    if (!session && useRunTab.getState().watching) backToCourses();
    void loadSession(session);
    // Results of "Try them all" belong to one brain.
    const b = useRunTab.getState().batch;
    if (b && b.sessionId !== sessionKey) cancelBatch();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionKey, ready]);

  // Live: a newer brain, or the final one once training stops, plays when
  // the replay on screen ends (or at once if it already has).
  const liveStatus = session?.status ?? null;
  const liveGen = session?.generation ?? null;
  const liveCheckpoint = session?.last_checkpoint ?? null;
  useEffect(() => {
    if (useRunTab.getState().watching) runArena.onRunChanged();
  }, [liveStatus, liveGen, liveCheckpoint]);

  const loaded = !!detail && detail.summary.id === sessionKey;
  const canGo = ready && loaded;

  return (
    <div className="tab-screen">
      <div className="pick-bar">
        <RobotPicker robot={robot} onPick={(id) => setRaceRobot(id)} />
        {robot && <EditButton name={robot.name} onClick={() => void editRobot(robot.id)} />}
        <BrainPicker robotId={robotId} brain={session} sync={sync} onPickBrain={(r) => setRaceBrain(r.id)} />
        <div className="spacer" />
        <TryAllButton canTry={ready && loaded && courses.length > 0} />
        <NewCourseButton />
      </div>
      <div className="race-body">
        <div className={`race-main${watching ? ` watching view-${view}` : ""}`}>{watching ? <RaceArena session={session} /> : <CourseGrid courseId={courseId} brainId={sessionKey} />}</div>
        <SideCard courseId={courseId} robotName={robot?.name ?? null} robotId={robotId} session={session} canGo={canGo} />
      </div>
    </div>
  );
}
