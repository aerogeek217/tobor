// The one screen: the pick bar (robot, brain, course), then the brain in one
// of two views (TrainViews.tsx): Play, to watch and decide what next, or Lab,
// with every panel. A body search is always shown in Lab.
//
// Data flow: trainStore.ts (runs list + selected RunDetail, kept live by Gen /
// Eval / RunUpdate and re-synced on reconnect), arenaStore.ts (what the arena
// shows, attempt requests and the playback clock), both over the shared `ws`;
// courseChoice.ts keeps the arena on the chosen course. The robot, brain and
// course chosen are remembered in state/selections.ts.
import { useEffect, useMemo, useRef } from "react";
import type { RunSummary, SearchDetail, SearchInfo } from "../../api/types";
import { selectServerReady, useApp } from "../../state/appStore";
import { resolveRobotId, setBrain, setRobot, useSelections } from "../../state/selections";
import { setView, useView } from "../../state/view";
import { editRobot, newBlankRobot } from "../../state/editor";
import { EditButton, PlusGlyph } from "../../components/Picker";
import { RobotPicker } from "../pickers/RobotPicker";
import { BrainPicker } from "../pickers/BrainPicker";
import { Icon } from "../../components/icons";
import { isTyping } from "../../components/WorldCanvas";
import { trainStore, useTrain } from "./trainStore";
import { getSearchSync, getTrainSync } from "./sync";
import { searchStore, useSearch } from "./searchStore";
import { FamilyTreePanel, SearchArenaPanel, SearchBodySection, SearchChartPanel, SearchPanel } from "./SearchPanels";
import { searchesFor } from "./searchModel";
import { nearestCheckpoint } from "./runModel";
import { clock, pickGeneration, replayClient, trainArena, useArena } from "./arenaStore";
import { NewBrainDialog } from "./NewRunForm";
import { pickBrainFor } from "./robotStatus";
import { BrainActivityPanel, NoBrainCard, TrainLab, TrainPlay } from "./TrainViews";
import { cancelBatch, openRunInArena, useTryAll } from "./courseChoice";
import { CoursePicker, RandomTerrainControls } from "../pickers/CoursePicker";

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

export function TrainWorkspace() {
  const sync = useSync();
  const view = useView((s) => s.view);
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
  const pickedRobot = useSelections((s) => s.robotId);
  const pickedBrain = useSelections((s) => s.brainId);
  const robotId = resolveRobotId(pickedRobot, library);
  const robot = library.find((r) => r.id === robotId) ?? null;
  const run = runData?.detail ?? null;
  const runId = run?.summary.id ?? null;
  const status = run?.summary.status ?? null;
  const selectedSearch = useSearch((s) => s.selected);
  const searchDetail = useSearch((s) => s.detail);
  const searchError = useSearch((s) => s.detailError);
  const searchInfo = useSearch((s) => s.searches.find((x) => x.id === s.selected) ?? null);
  const searchLive = useSearch((s) => s.live);
  // A body of the search on screen: Live is the search's, not the body's own.
  const inSearch = selectedSearch !== null && !!run?.summary.search;
  const searches = useSearch((s) => s.searches);

  useEffect(() => {
    if (kind === "server") {
      void sync.refreshRuns();
      void getSearchSync().refresh();
    }
  }, [kind, sync]);

  // Body searches live in Lab: switching to Play goes back to the robot's own brain.
  useEffect(() => {
    if (view === "play" && searchStore.getState().selected !== null) getSearchSync().select(null);
  }, [view]);
  // ...and a search opened by any route (a new one just started, too) shows Lab.
  useEffect(() => {
    if (selectedSearch !== null && useView.getState().view !== "lab") setView("lab");
  }, [selectedSearch]);

  // A search belongs to its design: choosing another robot leaves it.
  const lastRobot = useRef(robotId);
  useEffect(() => {
    if (lastRobot.current === robotId) return;
    lastRobot.current = robotId;
    if (searchInfo && searchInfo.robot_id !== robotId) getSearchSync().select(null);
  }, [robotId, searchInfo]);

  // Train shows its robot's brain: the one chosen by hand when it still
  // exists, else the robot's training brain, else its newest for the current
  // body, else its newest. A brain chosen from "all robots" whose robot is no
  // longer in the library is shown as chosen.
  const selectedRun = runs.find((r) => r.id === selectedId);
  // A body of a search is shown only inside its search view.
  const strayBody = !!selectedRun?.search && selectedSearch === null;
  useEffect(() => {
    if (!runsLoaded || selectedSearch !== null) return;
    const chosen = pickedBrain ? runs.find((r) => r.id === pickedBrain && !r.search) : undefined;
    const keep = chosen && (chosen.robot_id === robotId || !library.some((r) => r.id === chosen.robot_id));
    const want = keep ? chosen : robotId ? pickBrainFor(robotId, runs) : null;
    if ((want?.id ?? null) !== selectedId || strayBody) sync.select(want?.id ?? null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [robotId, pickedBrain, runsLoaded, selectedId, runs.length, selectedSearch, strayBody]);

  // A newly opened brain: show its newest attempt on the chosen course.
  // "Try them all" results belong to the brain they were made with.
  useEffect(() => {
    const r = trainStore.getState().run?.detail;
    if (r) openRunInArena(r);
    // A body of a search: live when the search is followed, held when the body was chosen by hand.
    if (r?.summary.search && searchStore.getState().selected !== null) useArena.getState().set({ follow: searchStore.getState().live });
    replayClient();
    const b = useTryAll.getState().batch;
    if (b && b.sessionId !== runId) cancelBatch();
  }, [runId]);

  // Training again: go live (the next brain plays when the replay on screen ends).
  useEffect(() => {
    if (inSearch) return;
    if (status === "running" && useArena.getState().generation === null) useArena.getState().set({ follow: true });
  }, [status, inSearch]);
  // In a search the arena's Live is the search's: on, it follows the body in training.
  useEffect(() => {
    if (inSearch) useArena.getState().set({ follow: searchLive });
  }, [inSearch, searchLive]);

  // A newer brain while live, training stopped while live (the final brain),
  // the brain rolled back (server restarted after a crash), or a search that
  // moved on to its next body while live: the arena moves on when the replay
  // on screen ends, or at once if it already has.
  const runGen = run?.summary.generation ?? null;
  const lastCheckpoint = run?.summary.last_checkpoint ?? null;
  const searchTraining = searchInfo?.training ?? null;
  const searchStatus = searchInfo?.status ?? null;
  useEffect(() => {
    trainArena.onRunChanged();
  }, [status, lastCheckpoint, runGen, runId, searchTraining, searchStatus, searchDetail, searchLive]);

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

  const reconnecting = kind === "server" && wsStatus !== "open" && (run !== null || selectedSearch !== null);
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
  } else if (!robot) {
    stage = (
      <StageMessage title="No robots yet.">
        <button className="btn primary" onClick={newBlankRobot}>
          {Icon.plus} New robot
        </button>
      </StageMessage>
    );
  } else if (selectedSearch !== null) {
    stage = searchDetail ? (
      <SearchLab detail={searchDetail} />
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
      <NoBrainCard
        robot={robot}
        canNew={ready}
        onNew={openNew}
        extra={
          own.length > 0 && (
            <button
              type="button"
              className="pill"
              onClick={() => {
                setView("lab");
                getSearchSync().select(own[0].id);
              }}
            >
              Open its body search
            </button>
          )
        }
      />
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
    stage = view === "play" ? <TrainPlay run={run} sync={sync} /> : <TrainLab run={run} version={runData!.version} sync={sync} onPick={onPick} />;
  }

  const pickBrain = (r: RunSummary) => {
    getSearchSync().select(null);
    if (r.robot_id !== robotId && library.some((x) => x.id === r.robot_id)) setRobot(r.robot_id);
    setBrain(r.id);
    sync.select(r.id);
  };
  const pickSearch = (s: SearchInfo) => {
    if (s.robot_id !== robotId && library.some((x) => x.id === s.robot_id)) {
      lastRobot.current = s.robot_id; // not "another robot": the search's own
      setRobot(s.robot_id);
    }
    // A body search is shown in Lab.
    setView("lab");
    getSearchSync().select(s.id);
  };

  return (
    <div className="tab-screen">
      <div className="pick-bar">
        <span className="pick-group">
          <RobotPicker robot={robot} onPick={(id) => setRobot(id)} />
          {robot && <EditButton name={robot.name} onClick={() => void editRobot(robot.id)} />}
          <BrainPicker robotId={robotId} brain={selectedRun && !selectedRun.search ? selectedRun : null} searchId={selectedSearch} sync={sync} onPickBrain={pickBrain} onPickSearch={pickSearch} />
        </span>
        <span className="pick-group course-group">
          <CoursePicker tryAll={selectedSearch === null} />
        </span>
        <div className="spacer" />
        <button type="button" className="pill new-brain" disabled={!ready || !robot} onClick={openNew} title={ready ? undefined : "Training needs the Tobor server"}>
          <PlusGlyph /> New brain
        </button>
      </div>
      {reconnecting && (
        <div className="conn-banner">
          <span className="spinner" /> Reconnecting to the server…
        </div>
      )}
      <div className={`train-body view-${view}`}>{stage}</div>
      {panel === "new" && robot && <NewBrainDialog sync={sync} robotId={robot.id} />}
    </div>
  );
}

/** A body search, in Lab: the search and its living bodies, the arena, the family tree; then the chosen body, the scores, its arena course and brain. */
function SearchLab({ detail }: { detail: SearchDetail }) {
  const runData = useTrain((s) => s.run);
  const run = runData?.detail ?? null;
  const chosenBody = useSearch((s) => s.body);
  return (
    <div className="lab-body">
      <div className="lab-col main">
        <SearchPanel detail={detail} />
        <SearchArenaPanel detail={detail} />
        <FamilyTreePanel detail={detail} />
      </div>
      <div className="lab-col side">
        {chosenBody !== null && <SearchBodySection detail={detail} id={chosenBody} />}
        <SearchChartPanel detail={detail} />
        {run && run.summary.search && (
          <>
            <RandomTerrainControls className="side-random" />
            <BrainActivityPanel />
          </>
        )}
      </div>
    </div>
  );
}
