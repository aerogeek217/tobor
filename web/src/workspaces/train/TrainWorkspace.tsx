// The one screen: in the top bar the robot, its pencil and its training (the
// training section, TrainingGroup.tsx: Train, or Pause while it trains, Stop,
// the app-wide Body search switch (on: training also tries changed bodies;
// off: it changes no body), Settings, Reset brain, Family tree, then the
// state), then the robot in one of two views (TrainViews.tsx): Play, to watch
// it, or Lab, with every panel.
// A robot has one training (oneBrain.ts): its brain, and its body search when
// it has one, whose starting design is the robot and whose body 0's run is
// the robot's brain. So nothing is chosen but the robot and, for a robot with
// a search, the body on screen: one choice for both views (Lab's family tree,
// Play's body chip), as is the search's Live. The course is chosen in the
// arena's own header. Settings opens the dialog that started the training, to
// change its settings (its search's when it has one); Family tree opens Lab's
// Evolution panel.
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
import { brainOf, evolveTargets, evolveTip, noSearchWhy, searchOf, switchOpensSettings } from "./oneBrain";
import { TrainingGroup } from "./TrainingGroup";
import { NoBrainCard, SearchLab, SearchPlay, TrainLab, TrainPlay } from "./TrainViews";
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

/** Open the training settings ("train"), the body search settings ("search"), or the settings of the robot's training to change them ("change"). */
export const openSettings = (panel: "train" | "search" | "change") => trainStore.getState().set({ panel, startError: null });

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
  // search. Both views show the search when there is one (the body chosen in
  // it), else the robot's brain.
  const brain = robotId ? brainOf(robotId, runs) : null;
  const search = robotId ? searchOf(robotId, searches) : null;
  const wantSearch = search ? search.id : null;
  const brainId = brain?.id ?? null;
  // A body of the search on screen: Live is the search's, not the body's own.
  const inSearch = selectedSearch !== null;

  useEffect(() => {
    if (kind === "server") {
      void sync.refreshRuns();
      void getSearchSync().refresh();
    }
  }, [kind, sync]);

  // The search on screen is the robot's, in both views.
  useEffect(() => {
    if (searchStore.getState().selected !== wantSearch) getSearchSync().select(wantSearch);
  }, [wantSearch]);
  // Otherwise the robot's brain.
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
  // "Newest" on the timeline of the body in training (Play's brain chip) follows the search again.
  const arenaFollow = useArena((a) => a.follow);
  useEffect(() => {
    if (!inSearch || !arenaFollow || searchLive) return;
    const st = searchStore.getState();
    const info = st.searches.find((x) => x.id === st.selected);
    if (info && info.status !== "stopped" && info.training !== null && info.training === st.body) getSearchSync().setLive(true);
  }, [inSearch, arenaFollow, searchLive]);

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

  // A settings dialog for something the robot already has closes (another tab started it);
  // so does the change of settings of a training that went (reset or discarded elsewhere).
  useEffect(() => {
    if ((panel === "train" && brain) || (panel === "search" && search) || (panel === "change" && !brain && !search)) trainStore.getState().set({ panel: "run" });
  }, [panel, brain, search]);

  // The Body search switch. A click saves it and tells the robot's search
  // (in any state) and the one training anywhere. Turned on while the robot's
  // brain without a search trains, the search's settings are asked at once;
  // cancelling them puts the switch back to off.
  const [askedBySwitch, setAskedBySwitch] = useState(false);
  // A brain no body search can start from: the switch is shown off and held on this robot (it stays as it is for the others).
  const noSearch = noSearchWhy({ brain, search });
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
        view === "play" ? (
          <SearchPlay detail={searchDetail} />
        ) : (
          <SearchLab detail={searchDetail} sync={sync} onPick={onPick} />
        )
      ) : searchError ? (
        <StageMessage title="Could not load this robot's evolution.">
          <p className="note box">{searchError}</p>
          <button className="btn" onClick={() => void getSearchSync().loadDetail(wantSearch)}>
            {Icon.reset} Try again
          </button>
        </StageMessage>
      ) : (
        <StageMessage title="Loading the evolution…" />
      );
  } else if (!brain) {
    stage = <NoBrainCard robot={robot} />;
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
      {/* The robot, its pencil and its training section (the Body search switch in it) sit in the top bar, beside the name. */}
      <InTopBar>
        <span className="pick-group">
          <RobotPicker robot={robot} onPick={(id) => setRobot(id)} />
          {robot && <EditButton name={robot.name} onClick={() => void editRobot(robot.id)} />}
        </span>
        {robot && (
          <TrainingGroup
            robotId={robot.id}
            bodySearch={
              <Tip text={!ready ? "Training needs the Tobor server" : (noSearch ?? evolveTip(evolve))}>
                <button type="button" className={`pill small evolve-toggle${evolve && !noSearch ? " on" : ""}`} aria-pressed={evolve && !noSearch} disabled={!ready || noSearch !== null} onClick={() => switchEvolve(!evolve)}>
                  Body search
                  <span className="switch-knob" aria-hidden="true" />
                </button>
              </Tip>
            }
          />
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
      {/* Changing the settings: the search's when the robot has one, else its brain's (keyed, so another training opens a fresh form). */}
      {panel === "change" && robot && search && searchDetail && searchDetail.info.id === search.id && (
        <SettingsDialog key={search.id} sync={sync} robotId={robot.id} mode="change" change={{ kind: "search", detail: searchDetail }} />
      )}
      {panel === "change" && robot && !search && brain && run && runId === brain.id && <SettingsDialog key={brain.id} sync={sync} robotId={robot.id} mode="change" change={{ kind: "brain", run }} />}
    </div>
  );
}
