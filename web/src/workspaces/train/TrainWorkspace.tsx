// The one screen: the pick bar (the robot, its pencil, and when it has a body
// search a switch between its brain and its search), then the robot's brain in
// one of two views (TrainViews.tsx): Play, to watch and decide what next, or
// Lab, with every panel; or its body search, always shown in Lab. A robot has
// at most one brain and one body search (oneBrain.ts), so neither is chosen:
// they are the robot's. The course is chosen in the arena's own header.
//
// Data flow: trainStore.ts (runs list + selected RunDetail, kept live by Gen /
// Eval / RunUpdate and re-synced on reconnect), searchStore.ts (searches and
// the one on screen), arenaStore.ts (what the arena shows, attempt requests
// and the playback clock), all over the shared `ws`; courseChoice.ts keeps the
// arena on the chosen course. The robot, its side and the course are
// remembered in state/selections.ts.
import { useEffect, useMemo } from "react";
import type { SearchDetail } from "../../api/types";
import { selectServerReady, useApp } from "../../state/appStore";
import { resolveRobotId, setRobot, setSide, shownSide, useSelections, type Side } from "../../state/selections";
import { setView, useView } from "../../state/view";
import { editRobot, newBlankRobot } from "../../state/editor";
import { EditButton, PlusGlyph } from "../../components/Picker";
import { Tip } from "../../components/Tip";
import { RobotPicker } from "../pickers/RobotPicker";
import { Icon } from "../../components/icons";
import { isTyping } from "../../components/WorldCanvas";
import { trainStore, useTrain } from "./trainStore";
import { getSearchSync, getTrainSync } from "./sync";
import { searchStore, useSearch } from "./searchStore";
import { FamilyTreePanel, SearchArenaPanel, SearchBodySection, SearchChartPanel, SearchPanel } from "./SearchPanels";
import { nearestCheckpoint } from "./runModel";
import { clock, pickGeneration, replayClient, trainArena, useArena } from "./arenaStore";
import { SettingsDialog } from "./NewRunForm";
import { brainOf, searchOf } from "./oneBrain";
import { BrainActivityPanel, NoBrainCard, TrainLab, TrainPlay } from "./TrainViews";
import { cancelBatch, openRunInArena, useTryAll } from "./courseChoice";
import { RandomTerrainControls } from "../pickers/CoursePicker";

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

const SIDES: Array<{ id: Side; label: string; tip: string }> = [
  { id: "brain", label: "Brain", tip: "The robot's brain" },
  { id: "search", label: "Body search", tip: "The robot's body search: changed bodies side by side, each with its own brain. Always shown in Lab." },
];

/** Brain | Body search, for a robot that has a search. */
function SideSwitch({ side, onSide }: { side: Side; onSide(s: Side): void }) {
  return (
    <div className="view-switch side-switch" role="group" aria-label="Show">
      {SIDES.map((o) => (
        <Tip key={o.id} text={o.tip}>
          <button type="button" aria-pressed={side === o.id} className={side === o.id ? "on" : undefined} onClick={() => onSide(o.id)}>
            {o.label}
          </button>
        </Tip>
      ))}
    </div>
  );
}

/** Open the training settings ("train") or the body search settings ("search"). */
export const openSettings = (panel: "train" | "search") => trainStore.getState().set({ panel, startError: null });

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
  const sides = useSelections((s) => s.sides);
  const robotId = resolveRobotId(pickedRobot, library);
  const robot = library.find((r) => r.id === robotId) ?? null;
  const run = runData?.detail ?? null;
  const runId = run?.summary.id ?? null;
  const status = run?.summary.status ?? null;
  const searches = useSearch((s) => s.searches);
  const selectedSearch = useSearch((s) => s.selected);
  const searchDetail = useSearch((s) => s.detail);
  const searchError = useSearch((s) => s.detailError);
  const searchInfo = useSearch((s) => s.searches.find((x) => x.id === s.selected) ?? null);
  const searchLive = useSearch((s) => s.live);

  // The robot's one brain and one search; which of them is on screen. A
  // search is shown in Lab: in Play the robot's brain is.
  const brain = robotId ? brainOf(robotId, runs) : null;
  const search = robotId ? searchOf(robotId, searches) : null;
  const side = robotId ? shownSide(sides[robotId], brain !== null, search !== null) : "brain";
  const shown: Side = view === "play" ? "brain" : side;
  const wantSearch = shown === "search" && search ? search.id : null;
  const brainId = brain?.id ?? null;
  // A body of the search on screen: Live is the search's, not the body's own.
  const inSearch = selectedSearch !== null && !!run?.summary.search;

  useEffect(() => {
    if (kind === "server") {
      void sync.refreshRuns();
      void getSearchSync().refresh();
    }
  }, [kind, sync]);

  // The search on screen is the robot's, when its side is shown.
  useEffect(() => {
    if (searchStore.getState().selected !== wantSearch) getSearchSync().select(wantSearch);
  }, [wantSearch]);
  // Otherwise the robot's brain (a body of a search is shown only in its search).
  useEffect(() => {
    if (!runsLoaded || wantSearch !== null) return;
    if (selectedId !== brainId) sync.select(brainId);
  }, [runsLoaded, wantSearch, brainId, selectedId, sync]);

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

  // A settings dialog for something the robot already has closes (another tab started it).
  useEffect(() => {
    if ((panel === "train" && brain) || (panel === "search" && search)) trainStore.getState().set({ panel: "run" });
  }, [panel, brain, search]);

  const onPick = (g: number) => {
    if (!run) return;
    const c = nearestCheckpoint(run.checkpoints, g);
    if (c !== null) pickGeneration(c);
  };
  const pickSide = (s: Side) => {
    if (!robotId) return;
    setSide(robotId, s);
    // A body search is shown in Lab.
    if (s === "search") setView("lab");
  };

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
  } else if (kind === "probing" || !runsLoaded) {
    stage = <StageMessage title="Connecting to the server…" />;
  } else if (!robot) {
    stage = (
      <StageMessage title="No robots yet.">
        <button className="btn primary" onClick={newBlankRobot}>
          {Icon.plus} New robot
        </button>
      </StageMessage>
    );
  } else if (wantSearch !== null) {
    stage =
      searchDetail && searchDetail.info.id === wantSearch ? (
        <SearchLab detail={searchDetail} />
      ) : searchError ? (
        <StageMessage title="Could not load this body search.">
          <p className="note box">{searchError}</p>
          <button className="btn" onClick={() => void getSearchSync().loadDetail(wantSearch)}>
            {Icon.reset} Try again
          </button>
        </StageMessage>
      ) : (
        <StageMessage title="Loading the body search…" />
      );
  } else if (!brain) {
    stage = <NoBrainCard robot={robot} canStart={ready} onTrain={() => openSettings("train")} onSearch={search ? undefined : () => openSettings("search")} />;
  } else if (runError && !run) {
    stage = (
      <StageMessage title="Could not load this brain.">
        <p className="note box">{runError}</p>
        <button className="btn" onClick={() => void sync.loadRun(brain.id)}>
          {Icon.reset} Try again
        </button>
      </StageMessage>
    );
  } else if (!run || runId !== brain.id || runLoading) {
    stage = <StageMessage title="Loading the brain…" />;
  } else {
    stage = view === "play" ? <TrainPlay run={run} sync={sync} /> : <TrainLab run={run} version={runData!.version} sync={sync} onPick={onPick} />;
  }

  return (
    <div className="tab-screen">
      <div className="pick-bar">
        <span className="pick-group">
          <RobotPicker robot={robot} onPick={(id) => setRobot(id)} />
          {robot && <EditButton name={robot.name} onClick={() => void editRobot(robot.id)} />}
          {robot && search && <SideSwitch side={shown} onSide={pickSide} />}
        </span>
        <div className="spacer" />
        {robot && !search && (
          <Tip text={ready ? "Search for a better body: changed bodies side by side, each with its own brain" : "Training needs the Tobor server"}>
            <button type="button" className="pill" disabled={!ready} onClick={() => openSettings("search")}>
              <PlusGlyph /> Body search
            </button>
          </Tip>
        )}
      </div>
      {reconnecting && (
        <div className="conn-banner">
          <span className="spinner" /> Reconnecting to the server…
        </div>
      )}
      <div className={`train-body view-${view}`}>{stage}</div>
      {panel === "train" && robot && !brain && <SettingsDialog sync={sync} robotId={robot.id} mode="train" />}
      {panel === "search" && robot && !search && <SettingsDialog sync={sync} robotId={robot.id} mode="search" />}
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
