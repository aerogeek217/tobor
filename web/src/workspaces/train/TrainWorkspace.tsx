// Step 3 · Train: the current robot's brains (training and saved), watch the robot
// learn: live charts, an arena that replays the best brain (or variations of
// it) at any saved generation on any course, a generation timeline, a live
// brain view, and the results in plain words.
//
// Data flow: trainStore.ts (runs list + selected RunDetail, kept live by Gen /
// Eval / RunUpdate and re-synced on reconnect), arenaStore.ts (what the arena
// shows, replay requests and the playback clock), both over the shared `ws`.
import { Inspector } from "../../components/Inspector";
import { useEffect, useMemo } from "react";
import { selectServerReady, useApp } from "../../state/appStore";
import { Section } from "../../components/fields";
import { Icon } from "../../components/icons";
import { isTyping } from "../../components/WorldCanvas";
import { trainStore, useTrain } from "./trainStore";
import { getSearchSync, getTrainSync } from "./sync";
import { useSearch } from "./searchStore";
import { SearchBodySection, SearchStage } from "./SearchPanels";
import { searchesFor } from "./searchModel";
import { nearestCheckpoint } from "./runModel";
import { clock, pickGeneration, replayClient, resetArenaForRun, trainArena, updateArena, useArena } from "./arenaStore";
import { ArenaCanvas, GenTimeline, PlaybackBar } from "./Arena";
import { TrainCharts } from "./Charts";
import { BrainView } from "./BrainView";
import { BrainsSection, RunHeader } from "./TrainPanels";
import { ArenaCourseSection, HeldOutSection, NewTerrainSection, PracticeSection } from "./TrainResults";
import { NewBrainDialog } from "./NewRunForm";
import { BodySection } from "./BodySummary";
import { InfoTip } from "../../components/Tip";
import { useRobotEditor } from "../../state/robotStore";
import { saveRobot } from "../../state/library";
import { pickBrainFor } from "./robotStatus";
import { currentCourseChoice, useCurrentCourse } from "./currentCourse";

function useSync() {
  return useMemo(() => getTrainSync(), []);
}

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

function BrainSection() {
  const replay = useArena((s) => s.replay);
  const who = useArena((s) => s.who);
  const brain = replay?.header.brain ?? null;
  const sizes = brain ? [brain.layout.inputs.length, ...brain.spec.hidden, brain.layout.outputs.length] : null;
  return (
    <Section
      title={
        <>
          Brain activity
          <InfoTip text="Each dot is a neuron, coloured by its value this frame (blue negative, orange positive); lines are the strongest connections. Hover a dot to see its connections and the joint or sensor it belongs to." />
        </>
      }
      collapsible
      right={sizes ? <span className="fps">{sizes.join(" · ")}</span> : null}
    >
      {who === "swarm" ? <p className="note" style={{ marginTop: 0 }}>Shown for the best brain only.</p> : <BrainView brain={brain} />}
    </Section>
  );
}

export function TrainWorkspace() {
  const sync = useSync();
  const kind = useApp((s) => s.backendKind);
  const ready = useApp(selectServerReady);
  const wsStatus = useApp((s) => s.wsStatus);
  const library = useApp((s) => s.robots);
  const runs = useTrain((s) => s.runs);
  const runsLoaded = useTrain((s) => s.runsLoaded);
  const selectedId = useTrain((s) => s.selectedId);
  const runData = useTrain((s) => s.run);
  const runLoading = useTrain((s) => s.runLoading);
  const runError = useTrain((s) => s.runError);
  const panel = useTrain((s) => s.panel);
  const robot = useRobotEditor((s) => s.history.present);
  const robotSaved = library.some((r) => r.id === robot.id);
  const current = useCurrentCourse();
  const run = runData?.detail ?? null;
  const runId = run?.summary.id ?? null;
  const status = run?.summary.status ?? null;
  const selectedSearch = useSearch((s) => s.selected);
  const searchDetail = useSearch((s) => s.detail);
  const searchError = useSearch((s) => s.detailError);
  const chosenBody = useSearch((s) => s.body);
  const searchInfo = useSearch((s) => s.searches.find((x) => x.id === s.selected) ?? null);
  const searches = useSearch((s) => s.searches);

  useEffect(() => {
    if (kind === "server") {
      void sync.refreshRuns();
      void getSearchSync().refresh();
    }
  }, [kind, sync]);

  // A search belongs to its design: changing the current robot leaves it.
  useEffect(() => {
    if (searchInfo && searchInfo.robot_id !== robot.id) getSearchSync().select(null);
  }, [robot.id, searchInfo]);

  // Train shows the current robot's brains: entering Train or changing the
  // current robot selects its training brain, else its newest for the current
  // body, else its newest. A brain of a robot that is no longer in the library
  // (picked from "all robots") is left alone.
  const selectedRun = runs.find((r) => r.id === selectedId);
  const selectedRobot = selectedRun?.robot_id ?? null;
  // A body of a search is shown only inside its search view.
  const strayBody = !!selectedRun?.search && selectedSearch === null;
  useEffect(() => {
    if (!runsLoaded) return;
    if (selectedSearch !== null) return;
    if (selectedRobot === robot.id && !strayBody) return;
    if (selectedRobot !== null && !library.some((r) => r.id === selectedRobot)) return;
    const pick = robotSaved ? pickBrainFor(robot.id, runs) : null;
    if ((pick?.id ?? null) !== selectedId) sync.select(pick?.id ?? null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [robot.id, robotSaved, runsLoaded, selectedId, runs.length, selectedSearch, strayBody]);

  // A newly opened brain: show its newest replay on the current course.
  useEffect(() => {
    const r = trainStore.getState().run?.detail;
    if (r) resetArenaForRun(r, currentCourseChoice());
    replayClient();
  }, [runId]);

  // The arena watches the current course (unless generated terrain is chosen).
  useEffect(() => {
    if (!trainStore.getState().run) return;
    if (useArena.getState().course?.kind === "generated") return;
    updateArena({ course: currentCourseChoice() });
  }, [current.key]);

  // Training again: go live (the next brain plays when the replay on screen ends).
  useEffect(() => {
    if (status === "running" && useArena.getState().generation === null) useArena.getState().set({ follow: true });
  }, [status]);

  // A newer brain while live, training stopped while live (the final brain),
  // or the brain rolled back (server restarted after a crash): the arena
  // moves on when the replay on screen ends, or at once if it already has.
  const runGen = run?.summary.generation ?? null;
  const lastCheckpoint = run?.summary.last_checkpoint ?? null;
  useEffect(() => {
    trainArena.onRunChanged();
  }, [status, lastCheckpoint, runGen]);

  // K toggles playback.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping() || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key.toLowerCase() === "k") clock.toggle();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const onPick = (g: number) => {
    if (!run) return;
    const c = nearestCheckpoint(run.checkpoints, g);
    if (c !== null) pickGeneration(c);
  };
  const openNew = () => trainStore.getState().set({ panel: "new", startError: null });

  let stage: React.ReactNode;
  if (kind === "local") {
    stage = (
      <StageMessage title="Training needs the Tobor server.">
        <p className="note box">
          <code>cargo run --release -p tobor-server</code>
        </p>
      </StageMessage>
    );
  } else if (kind === "probing" || (!ready && !runsLoaded)) {
    stage = <StageMessage title="Connecting to the server…" />;
  } else if (!robotSaved) {
    stage = (
      <StageMessage title={`Save ${robot.name || "this robot"} to train it.`}>
        <button className="btn primary" onClick={() => void saveRobot()}>
          {Icon.save} Save
        </button>
      </StageMessage>
    );
  } else if (selectedSearch !== null) {
    stage = searchDetail ? (
      <>
        <SearchStage detail={searchDetail} />
        {kind === "server" && wsStatus !== "open" && (
          <div className="conn-banner">
            <span className="spinner" /> Reconnecting to the server…
          </div>
        )}
      </>
    ) : searchError ? (
      <StageMessage title="Could not load this body search.">
        <p className="note box">{searchError}</p>
        <button className="btn" onClick={() => void getSearchSync().loadDetail(selectedSearch)}>
          {Icon.reset} Try again
        </button>
      </StageMessage>
    ) : (
      <StageMessage title="Loading the body search…" />
    );
  } else if (runsLoaded && !selectedId) {
    const own = searchesFor(robot.id, searches);
    stage = (
      <StageMessage title={own.length ? `${robot.name} has a body search but no brain of its own yet.` : `${robot.name} has no brain yet.`}>
        <div className="btn-row">
          {own.length > 0 && (
            <button className="btn" onClick={() => getSearchSync().select(own[0].id)}>
              Open the body search
            </button>
          )}
          <button className="btn primary" disabled={!ready} onClick={openNew}>
            {Icon.plus} Train a new brain
          </button>
        </div>
      </StageMessage>
    );
  } else if (runError && !run) {
    stage = (
      <StageMessage title="Could not load this brain.">
        <p className="note box">{runError}</p>
        <button className="btn" onClick={() => selectedId && void sync.loadRun(selectedId)}>
          {Icon.reset} Try again
        </button>
      </StageMessage>
    );
  } else if (!run || runLoading) {
    stage = <StageMessage title="Loading the brain…" />;
  } else {
    stage = (
      <>
        <RunHeader run={run} sync={sync} />
        {kind === "server" && wsStatus !== "open" && (
          <div className="conn-banner">
            <span className="spinner" /> Reconnecting to the server…
          </div>
        )}
        <div className="arena">
          <ArenaCanvas robot={run.robot} runId={run.summary.id} status={run.summary.status} />
        </div>
        <PlaybackBar />
        <GenTimeline checkpoints={run.checkpoints} generation={run.summary.generation} status={run.summary.status} />
        <TrainCharts run={run} version={runData!.version} onPick={onPick} />
      </>
    );
  }

  return (
    <div className="workspace train-ws">
      <div className="stage train-stage">{stage}</div>
      <Inspector label="Brains and results">
        <BrainsSection sync={sync} />
        {selectedSearch !== null && searchDetail && chosenBody !== null && <SearchBodySection detail={searchDetail} id={chosenBody} />}
        {selectedSearch !== null && run && run.summary.search && (
          <>
            <ArenaCourseSection run={run} />
            <BrainSection />
          </>
        )}
        {selectedSearch === null && run && (
          <>
            <BodySection run={run} />
            <PracticeSection run={run} />
            <NewTerrainSection run={run} />
            <HeldOutSection run={run} />
            <ArenaCourseSection run={run} />
            <BrainSection />
          </>
        )}
      </Inspector>
      {panel === "new" && robotSaved && <NewBrainDialog sync={sync} />}
    </div>
  );
}
