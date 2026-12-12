// The one screen: in the top bar the robot, its pencil and the app-wide Body
// search switch (on: training also tries changed bodies; off: it changes no
// body), then the robot in one of two views (TrainViews.tsx):
// Play, to watch its own brain and decide what next, or Lab, with every panel.
// A robot has one training (oneBrain.ts): its brain, and its body search when
// it has one, whose starting design is the robot and whose body 0's run is
// the robot's brain. So nothing is chosen but the robot; in Lab a robot with a
// search shows the search, every panel following the body chosen in its strip.
// The course is chosen in the arena's own header.
//
// Data flow: trainStore.ts (runs list + selected RunDetail, kept live by Gen /
// Eval / RunUpdate and re-synced on reconnect), searchStore.ts (searches and
// the one on screen), arenaStore.ts (what the arena shows, attempt requests
// and the playback clock), all over the shared `ws`; courseChoice.ts keeps the
// arena on the chosen course. The robot and the course are remembered in
// state/selections.ts.
import { useEffect, useMemo, useState } from "react";
import { selectServerReady, useApp } from "../../state/appStore";
import { resolveRobotId, setRobot, useSelections } from "../../state/selections";
import { useEvolve, useView } from "../../state/view";
import { editRobot, newBlankRobot } from "../../state/editor";
import { EditButton } from "../../components/Picker";
import { Tip } from "../../components/Tip";
import { RobotPicker } from "../pickers/RobotPicker";
import { Icon } from "../../components/icons";
import { isTyping } from "../../components/WorldCanvas";
import { trainStore, useTrain } from "./trainStore";
import { getSearchSync, getTrainSync } from "./sync";
import { searchStore, useSearch } from "./searchStore";
import { nearestCheckpoint } from "./runModel";
import { clock, pickGeneration, replayClient, trainArena, useArena } from "./arenaStore";
import { SettingsDialog } from "./NewRunForm";
import { brainOf, evolveTargets, evolveTip, searchOf, switchOpensSettings, trainMode } from "./oneBrain";
import { NoBrainCard, SearchLab, TrainLab, TrainPlay } from "./TrainViews";
import { cancelBatch, openRunInArena, useTryAll } from "./courseChoice";
import { InTopBar } from "../../components/TopBarSlot";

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
  const evolve = useEvolve((s) => s.on);

  // The robot's one brain (body 0's run when it has a search) and its one
  // search. Lab shows the search when there is one; Play the robot's brain.
  const brain = robotId ? brainOf(robotId, runs) : null;
  const search = robotId ? searchOf(robotId, searches) : null;
  const wantSearch = view === "lab" && search ? search.id : null;
  const brainId = brain?.id ?? null;
  // A body of the search on screen: Live is the search's, not the body's own.
  const inSearch = selectedSearch !== null;

  useEffect(() => {
    if (kind === "server") {
      void sync.refreshRuns();
      void getSearchSync().refresh();
    }
  }, [kind, sync]);

  // The search on screen is the robot's, in Lab.
  useEffect(() => {
    if (searchStore.getState().selected !== wantSearch) getSearchSync().select(wantSearch);
  }, [wantSearch]);
  // Otherwise the robot's brain (another body of a search is shown only in Lab, chosen in the search).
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
    if (r && searchStore.getState().selected !== null) useArena.getState().set({ follow: searchStore.getState().live });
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

  // The Body search switch. A click saves it and tells the robot's search
  // (in any state) and the one training anywhere. Turned on while the robot's
  // brain without a search trains, the search's settings are asked at once;
  // cancelling them puts the switch back to off.
  const [askedBySwitch, setAskedBySwitch] = useState(false);
  useEffect(() => {
    if (panel !== "search") setAskedBySwitch(false);
  }, [panel]);
  const switchEvolve = (on: boolean) => {
    useEvolve.getState().setOn(on);
    const all = searchStore.getState().searches;
    for (const id of evolveTargets(robotId ? searchOf(robotId, all) : null, all)) getSearchSync().evolve(id, on);
    if (robot && switchOpensSettings(on, { brain, search })) {
      openSettings("search");
      setAskedBySwitch(true);
    }
  };

  const onPick = (g: number) => {
    if (!run) return;
    const c = nearestCheckpoint(run.checkpoints, g);
    if (c !== null) pickGeneration(c);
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
        <SearchLab detail={searchDetail} sync={sync} onPick={onPick} />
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
    stage = <NoBrainCard robot={robot} canStart={ready} onTrain={() => openSettings(trainMode(evolve))} />;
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
    stage = view === "play" ? <TrainPlay run={run} /> : <TrainLab run={run} version={runData!.version} sync={sync} onPick={onPick} />;
  }

  return (
    <div className="tab-screen">
      {/* The robot, its pencil and the Body search switch sit in the top bar, beside the name. */}
      <InTopBar>
        <span className="pick-group">
          <RobotPicker robot={robot} onPick={(id) => setRobot(id)} />
          {robot && <EditButton name={robot.name} onClick={() => void editRobot(robot.id)} />}
        </span>
        {robot && (
          <Tip text={ready ? evolveTip(evolve) : "Training needs the Tobor server"}>
            <button type="button" className={`pill evolve-toggle${evolve ? " on" : ""}`} aria-pressed={evolve} disabled={!ready} onClick={() => switchEvolve(!evolve)}>
              Body search
              <span className="switch-knob" aria-hidden="true" />
            </button>
          </Tip>
        )}
      </InTopBar>
      {reconnecting && (
        <div className="conn-banner">
          <span className="spinner" /> Reconnecting to the server…
        </div>
      )}
      <div className={`train-body view-${view}`}>{stage}</div>
      {panel === "train" && robot && !brain && <SettingsDialog sync={sync} robotId={robot.id} mode="train" />}
      {panel === "search" && robot && !search && <SettingsDialog sync={sync} robotId={robot.id} mode="search" brain={brain} onCancel={askedBySwitch ? () => useEvolve.getState().setOn(false) : undefined} />}
    </div>
  );
}
