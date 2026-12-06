// The Train workspace: start and manage training runs and watch the robot
// learn: live generalisation / fitness / curriculum charts, an arena that
// replays the champion or a swarm at any checkpoint on any course, a
// generation timeline, and a live brain view.
//
// Data flow: trainStore.ts (runs list + selected RunDetail, kept live by Gen /
// Eval / RunUpdate and re-synced on reconnect), arenaStore.ts (what the arena
// shows, replay requests and the playback clock), both over the shared `ws`.
import { useEffect, useMemo } from "react";
import { markErrorHandled, selectServerReady, useApp, ws } from "../../state/appStore";
import { Section } from "../../components/fields";
import { Icon } from "../../components/icons";
import { isTyping } from "../../components/WorldCanvas";
import { connectTrainSync, trainStore, trainSync, useTrain } from "./trainStore";
import { upsertSummary, nearestCheckpoint } from "./runModel";
import { clock, pickGeneration, replayClient, resetArenaForRun, useArena } from "./arenaStore";
import { ArenaCanvas, GenTimeline, PlaybackBar } from "./Arena";
import { TrainCharts } from "./Charts";
import { BrainView } from "./BrainView";
import { NewRunForm } from "./NewRunForm";
import { ArenaCourseSection, RunHeader, RunsSection, TestCoursesSection, UnseenSection } from "./TrainPanels";

function useSync() {
  return useMemo(() => trainSync(() => connectTrainSync(trainStore, ws, () => useApp.getState().backend, markErrorHandled, 250)), []);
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
    <Section title="Brain" collapsible right={sizes ? <span className="fps">{sizes.join(" · ")}</span> : null}>
      {who === "swarm" ? (
        <p className="note" style={{ marginTop: 0 }}>
          Swarm replays carry positions only. Switch the arena to <b>Champion</b> to watch its neurons.
        </p>
      ) : (
        <>
          <BrainView brain={brain} />
          {brain && (
            <p className="note">
              Node colour is the neuron's value this frame (<span style={{ color: "var(--cool)" }}>−</span> to <span style={{ color: "var(--accent)" }}>+</span>); lines are the strongest weights. Hover a node to see all of its connections and the joint or sensor it belongs to.
            </p>
          )}
        </>
      )}
    </Section>
  );
}

export function TrainWorkspace() {
  const sync = useSync();
  const kind = useApp((s) => s.backendKind);
  const ready = useApp(selectServerReady);
  const wsStatus = useApp((s) => s.wsStatus);
  const runs = useTrain((s) => s.runs);
  const runsLoaded = useTrain((s) => s.runsLoaded);
  const selectedId = useTrain((s) => s.selectedId);
  const runData = useTrain((s) => s.run);
  const runLoading = useTrain((s) => s.runLoading);
  const runError = useTrain((s) => s.runError);
  const panel = useTrain((s) => s.panel);
  const run = runData?.detail ?? null;
  const runId = run?.summary.id ?? null;
  const status = run?.summary.status ?? null;

  // Load the list once the backend is known; pick up a run already active.
  useEffect(() => {
    if (kind !== "server") return;
    const hello = ws.hello;
    if (hello?.active_run) {
      trainStore.getState().set({ runs: upsertSummary(trainStore.getState().runs, hello.active_run) });
      if (!trainStore.getState().selectedId) sync.select(hello.active_run.id);
    }
    void sync.refreshRuns();
  }, [kind, sync]);

  // Open the New run panel straight away when there is nothing to show.
  useEffect(() => {
    if (runsLoaded && runs.length === 0 && kind === "server") trainStore.getState().set({ panel: "new" });
  }, [runsLoaded, runs.length, kind]);

  // A newly opened run: reset the arena and fetch its newest replay.
  useEffect(() => {
    const r = trainStore.getState().run?.detail;
    if (r) resetArenaForRun(r);
    replayClient();
  }, [runId]);

  // The run was rolled back (server restarted after a crash): the replay on
  // screen is from a brain that no longer exists, so show the newest one.
  const runGen = run?.summary.generation ?? null;
  useEffect(() => {
    const shown = useArena.getState().replay?.header.generation;
    if (runGen !== null && shown !== undefined && shown > runGen) pickGeneration(null);
  }, [runGen]);

  // Resumed: follow training again.
  useEffect(() => {
    if (status === "running" && useArena.getState().generation === null) useArena.getState().set({ follow: true });
  }, [status]);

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

  let stage: React.ReactNode;
  if (kind === "local") {
    stage = (
      <StageMessage title="Training needs the Tobor server.">
        <p>Evolution runs in the native backend on every core; this page only watches. Start it from the repository root:</p>
        <p className="note box">
          <code>cargo run --release -p tobor-server</code>
        </p>
        <p>
          then press <b>retry</b> in the top bar. You can still look around: open <b>New run</b> on the right to see the settings and what the brain will look like for each robot.
        </p>
      </StageMessage>
    );
  } else if (kind === "probing" || (!ready && !runsLoaded)) {
    stage = <StageMessage title="Connecting to the server…" />;
  } else if (runsLoaded && runs.length === 0) {
    stage = (
      <StageMessage title="Teach a robot to cross terrain it has never seen.">
        <p>
          A training run evolves a neural-network brain for one of your robots. Every generation hundreds of slightly different brains try freshly generated courses; the best directions win. Every few generations the champion is tested on courses it has never trained on — that is the number that matters.
        </p>
        <p>Pick a robot and press start on the right. Then come back here to watch it learn.</p>
        <button className="btn primary" onClick={() => trainStore.getState().set({ panel: "new" })}>
          {Icon.plus} New run
        </button>
      </StageMessage>
    );
  } else if (!selectedId) {
    stage = <StageMessage title="Pick a run on the right." />;
  } else if (runError && !run) {
    stage = (
      <StageMessage title="Could not load this run.">
        <p className="note box">{runError}</p>
        <button className="btn" onClick={() => void sync.loadRun(selectedId)}>
          {Icon.reset} Try again
        </button>
      </StageMessage>
    );
  } else if (!run || runLoading) {
    stage = <StageMessage title="Loading run…" />;
  } else {
    stage = (
      <>
        <RunHeader run={run} sync={sync} />
        {kind === "server" && wsStatus !== "open" && (
          <div className="conn-banner">
            <span className="spinner" /> Connection to the server lost — reconnecting. The charts catch up when it is back.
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
      <aside className="inspector">
        <RunsSection sync={sync} />
        {panel === "new" ? (
          <NewRunForm sync={sync} />
        ) : (
          run && (
            <>
              <UnseenSection evals={run.evals} gens={run.gens} maxDifficulty={run.config.terrain.max_difficulty} />
              <ArenaCourseSection difficulty={run.summary.difficulty} features={run.config.terrain.features} />
              <BrainSection />
              <TestCoursesSection ev={run.evals.at(-1) ?? null} evalEvery={run.config.eval_every} checkpoints={run.checkpoints} />
            </>
          )
        )}
      </aside>
    </div>
  );
}
