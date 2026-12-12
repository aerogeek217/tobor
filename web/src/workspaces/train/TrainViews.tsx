// The robot in its two views. Play: the robot's own brain in one large arena
// with the course picker on it and a simple playback bar, the "New courses"
// card and the buttons for what to do next (its training's: the body search's
// when it has one). Lab: every panel, collapsible, in two columns (one below
// 1000 px), the course picker in the arena's header; for a robot with a body
// search one view, the search's panels on top and every brain panel showing
// the body chosen in the search's strip.
import { useEffect, useRef, type ReactNode } from "react";
import type { RobotSpec, RunDetail, SearchDetail } from "../../api/types";
import { Panel } from "../../components/Panel";
import { RobotIcon } from "../../components/thumbs";
import { Picker } from "../../components/Picker";
import { Tip } from "../../components/Tip";
import { SplitHandle } from "../../components/SplitHandle";
import { panelOpen, usePanels, useSizes } from "../../state/view";
import { useArenaHandle, clock, trainArena, useArena } from "./arenaStore";
import { ArenaCanvas, GenTimeline, PlaybackBar, SimplePlaybackBar } from "./Arena";
import { TrainCharts } from "./Charts";
import { BrainView } from "./BrainView";
import { PauseGlyph, ResetBrainButton, RunHeader, STATUS_LABEL, useTrainingControls, type TrainingControls } from "./TrainPanels";
import { ByDifficultyPanel, EvalTablePanel, HeldOutSection, NewCoursesPanel, PracticeSection } from "./TrainResults";
import { BodySection } from "./BodySummary";
import { newCourseSplit } from "./evalModel";
import { CoursePicker, RandomTerrainControls } from "../pickers/CoursePicker";
import { useTrain, type TrainSync } from "./trainStore";
import type { RunData } from "./runModel";
import { Icon } from "../../components/icons";
import { SearchArenaPanel, SearchBodySection, SearchChartPanel, SearchPanel, treeAreaHeight } from "./SearchPanels";
import { useSearch } from "./searchStore";
import { bodyName, roundText } from "./searchModel";
import { treeHeightRange } from "./treeView";

// ---------------------------------------------------------------- shared

/** "Brain activity": the network of the brain on screen, live with the replay. */
export function BrainActivityPanel({ id = "train.brain" }: { id?: string }) {
  const { useArena, updateArena } = useArenaHandle();
  const replay = useArena((s) => s.replay);
  const who = useArena((s) => s.who);
  const brain = replay?.header.brain ?? null;
  const sizes = brain ? [brain.layout.inputs.length, ...brain.spec.hidden, brain.layout.outputs.length] : null;
  return (
    <Panel
      id={id}
      title="Brain activity"
      meta={sizes ? sizes.join(" · ") : null}
      defaultOpen={false}
      tip="Each dot is a neuron, coloured by its value this frame (blue negative, orange positive); lines are the strongest connections. Hover a dot to see its connections and the joint or sensor it belongs to. Shown for the best brain only."
    >
      {who === "swarm" ? (
        <p className="panel-empty">
          Shown for the best brain alone.{" "}
          <button type="button" className="btn small ghost" onClick={() => updateArena({ who: "champion" })}>
            Hide the others
          </button>
        </p>
      ) : (
        <BrainView brain={brain} />
      )}
    </Panel>
  );
}

/** A robot without a brain: standing at rest, and one big Train (with Body search on, the search makes the brain). */
export function NoBrainCard({ robot, onTrain, canStart }: { robot: RobotSpec; onTrain(): void; canStart: boolean }) {
  const off = canStart ? undefined : "Training needs the Tobor server";
  return (
    <div className="play-card no-brain">
      <RobotIcon robot={robot} width={260} height={200} />
      <h2>{robot.name}</h2>
      <button type="button" className="big-btn" disabled={!canStart} onClick={onTrain} title={off}>
        {Icon.play} Train
      </button>
    </div>
  );
}

// ---------------------------------------------------------------- Play

/** Play has no speed, loop or view controls: put them back to plain watching. */
function usePlainPlayback() {
  useEffect(() => {
    const a = trainArena.useArena.getState();
    if (a.who === "swarm") trainArena.updateArena({ who: "champion" });
    clock.speed = 1;
    clock.loop = false;
  }, []);
}

function NewCoursesCard({ run }: { run: RunDetail }) {
  const split = newCourseSplit(run.evals);
  const tip = split
    ? `Latest evaluation, ${split.source === "standard" ? `the standard test: ${split.n} new courses that score every brain alike` : `${split.n} new generated courses of every difficulty`}${split.tries > 1 ? `, each tried ${split.tries} times` : ""}. Every time: reached the goal at every try; sometimes: at some; never: at none.`
    : "Measured every few generations, on courses it never practises on.";
  return (
    <div className="play-card new-courses">
      <h2>New courses</h2>
      <Tip text={tip}>
        {split ? (
          <div className="split-bar" role="img" tabIndex={0} aria-label={`${split.always} every time, ${split.sometimes} sometimes, ${split.never} never, of ${split.n}`}>
            {split.always > 0 && <i className="always" style={{ flexGrow: split.always }} />}
            {split.sometimes > 0 && <i className="sometimes" style={{ flexGrow: split.sometimes }} />}
            {split.never > 0 && <i className="never" style={{ flexGrow: split.never }} />}
          </div>
        ) : (
          <div className="split-bar empty" role="img" tabIndex={0} aria-label="Not measured yet" />
        )}
      </Tip>
      {split && (
        <div className="split-rows">
          <div>
            <span className="dot always" />
            <span>Every time</span>
            <b>{split.always}</b>
          </div>
          <div>
            <span className="dot sometimes" />
            <span>Sometimes</span>
            <b>{split.sometimes}</b>
          </div>
          <div>
            <span className="dot never" />
            <span>Never</span>
            <b>{split.never}</b>
          </div>
        </div>
      )}
    </div>
  );
}

function PlayButtons({ c, brainId }: { c: TrainingControls; brainId: string }) {
  return (
    <div className="play-buttons">
      {c.status === "stopped" && (
        <div className="play-pair">
          <Tip text={c.trainMoreTip}>
            <button type="button" className="big-btn" disabled={!c.canTrainMore} onClick={() => void c.trainMore()}>
              {c.busy ? "Stopping…" : "Train more"}
            </button>
          </Tip>
          {c.brain && <ResetBrainButton robotId={c.brain.robot_id} shownRunId={brainId} className="pill big-pill" />}
        </div>
      )}
      {c.status === "running" && (
        <div className="play-pair">
          <Tip text={c.pauseTip}>
            <button type="button" className="big-btn" disabled={!c.ready} onClick={c.pause}>
              <PauseGlyph /> Pause
            </button>
          </Tip>
          <Tip text={c.stopTip}>
            <button type="button" className="pill big-pill" disabled={!c.ready} onClick={c.stop}>
              {Icon.stop} Stop
            </button>
          </Tip>
        </div>
      )}
      {c.status === "paused" && (
        <div className="play-pair">
          <button type="button" className="big-btn" disabled={!c.ready} onClick={c.unpause}>
            {Icon.play} Resume
          </button>
          <Tip text={c.stopTip}>
            <button type="button" className="pill big-pill" disabled={!c.ready} onClick={c.stop}>
              {Icon.stop} Stop
            </button>
          </Tip>
        </div>
      )}
      {c.err && <p className="play-err">{c.err}</p>}
    </div>
  );
}

/**
 * Play's generation chip: the generation on screen, and whether the arena
 * follows the newest brain or holds an earlier one. Opens the generation
 * timeline; training carries on behind a held generation.
 */
function GenChip({ run }: { run: RunDetail }) {
  const s = run.summary;
  const held = useArena((a) => a.generation);
  const follow = useArena((a) => a.follow);
  const shown = useArena((a) => a.replay?.header.generation ?? null);
  const holding = held !== null || (s.status === "running" && !follow);
  const gen = shown ?? held ?? s.last_checkpoint ?? s.generation;
  const label = holding ? `Holding generation ${gen}; training is at ${s.generation}` : `Following the newest generation, ${gen}`;
  return (
    <Picker
      label={label}
      className={`gen-pk${holding ? " holding" : ""}`}
      popClassName="gen-pop"
      button={
        <>
          {holding ? <PauseGlyph /> : <i className="follow-dot" />}
          <span className="mono">gen {gen}</span>
          <span className="gen-state">{holding ? "held" : "newest"}</span>
        </>
      }
    >
      {() => (
        <>
          <p className="gen-pop-note">
            {holding ? `Holding generation ${gen}.` : "Following the newest saved brain."} {s.status === "running" ? `Training is at generation ${s.generation}.` : ""}
          </p>
          <GenTimeline checkpoints={run.checkpoints} generation={s.generation} status={s.status} />
        </>
      )}
    </Picker>
  );
}

/** Play: the robot's own brain (body 0's run when it has a body search); the state and the buttons are its training's. */
export function TrainPlay({ run }: { run: RunDetail }) {
  usePlainPlayback();
  const s = run.summary;
  const c = useTrainingControls(s.robot_id);
  return (
    <div className="play-body">
      <div className="play-card play-arena">
        <div className="play-chips">
          <span className={`play-chip state ${c.status}`}>
            <i />
            {STATUS_LABEL[c.status]}
            {c.status !== "stopped" && <span className="mono"> · {c.search ? roundText(c.search) : `gen ${s.generation}`}</span>}
          </span>
          <GenChip run={run} />
          <span className="play-course">
            <CoursePicker />
          </span>
        </div>
        <div className="arena">
          <ArenaCanvas robot={run.robot} runId={s.id} status={s.status} simple />
        </div>
        <SimplePlaybackBar />
      </div>
      <div className="play-side">
        <RandomTerrainControls className="play-card" />
        <NewCoursesCard run={run} />
        <PlayButtons c={c} brainId={s.id} />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- Lab

/** The Run panel: for a robot with a body search the meta names the body on screen, whose figures it shows. */
function RunPanel({ run, sync, body }: { run: RunDetail; sync: TrainSync; body: number | null }) {
  const s = run.summary;
  return (
    <Panel id="train.run" title="Run" meta={body !== null ? `${bodyName(body)} · gen ${s.generation}` : `${STATUS_LABEL[s.status].toLowerCase()} · gen ${s.generation}`}>
      <RunHeader run={run} sync={sync} />
    </Panel>
  );
}

/** The panels every brain has, in Lab's main column. */
function BrainMain({ run, sync, body }: { run: RunDetail; sync: TrainSync; body: number | null }) {
  return (
    <>
      <RunPanel run={run} sync={sync} body={body} />
      <EvalTablePanel run={run} />
      <PracticeSection run={run} />
      <HeldOutSection run={run} />
    </>
  );
}

/** The panels every brain has, in Lab's side column. */
function BrainSide({ run, version, onPick }: { run: RunDetail; version: number; onPick(g: number): void }) {
  return (
    <>
      <NewCoursesPanel run={run} version={version} onPick={onPick} />
      <ByDifficultyPanel run={run} />
      <Panel id="train.signals" title="Training signals" defaultOpen={false} tip="Practice and new-terrain success, the score, and the difficulty of its practice terrain, by generation. Click a chart to watch the best brain from that point.">
        <TrainCharts run={run} version={version} onPick={onPick} />
      </Panel>
      <BrainActivityPanel />
      <BodySection run={run} />
    </>
  );
}

export function TrainLab({ run, version, sync, onPick, banner }: { run: RunDetail; version: number; sync: TrainSync; onPick(g: number): void; banner?: ReactNode }) {
  const s = run.summary;
  return (
    <div className="lab-body">
      <div className="lab-col main">
        <Panel id="train.arena" title="Arena" right={<CoursePicker align="right" />} grow className="arena-panel">
          {banner}
          <div className="arena">
            <ArenaCanvas robot={run.robot} runId={s.id} status={s.status} />
          </div>
          <PlaybackBar />
          <GenTimeline checkpoints={run.checkpoints} generation={s.generation} status={s.status} />
          <RandomTerrainControls className="arena-random" />
        </Panel>
        <BrainMain run={run} sync={sync} body={null} />
      </div>
      <div className="lab-col side">
        <BrainSide run={run} version={version} onPick={onPick} />
      </div>
    </div>
  );
}

/** Remembered height of the family tree's place (the divider between it and the arena). */
const TREE_SIZE = "search.tree";
/** What a window holds besides the tree and the arena in the search view, px (views.css uses the same number). */
const ARENA_CHROME = 276;
/** The least the arena is drawn at, px (views.css), and what it keeps before the tree's usual height gives way. */
const ARENA_MIN = 224;
const ARENA_ROOM = 260;

/**
 * Lab for a robot with a body search, one view: the Body search panel (its
 * state, round, controls, the steps of a round and the bodies as a family
 * tree), then the arena; then every brain panel, showing the body chosen in
 * the tree (its run is the one the train store holds), and beside them the
 * chosen body with "Save as" and "Best body vs start". The bar between the
 * Body search panel and the arena is dragged to give either more room.
 */
export function SearchLab({ detail, sync, onPick }: { detail: SearchDetail; sync: TrainSync; onPick(g: number): void }) {
  const runData = useTrain((s) => s.run);
  const chosen = useSearch((s) => s.body);
  const isBody = (d: RunData | null): d is RunData => !!d && detail.bodies.some((b) => b.run_id === d.detail.summary.id);
  // While the next body loads, the one before stays on screen (as in the arena).
  const last = useRef<RunData | null>(null);
  if (isBody(runData)) last.current = runData;
  const shown = isBody(runData) ? runData : isBody(last.current) ? last.current : null;
  const run = shown?.detail ?? null;
  const body = run ? (detail.bodies.find((b) => b.run_id === run.summary.id)?.variant ?? 0) : null;
  // The height of the tree's place: what the user dragged the divider to, never more than
  // leaves the arena its least; else the usual one, less on a low window so the arena keeps room.
  const col = useRef<HTMLDivElement>(null);
  const setH = useSizes((z) => z.sizes[TREE_SIZE]);
  const searchOpen = usePanels((p) => panelOpen(p.open, "search.view", true));
  const usualH = treeAreaHeight(detail.summary.config.variants);
  const treeH =
    setH !== undefined
      ? `min(${setH}px, max(96px, calc(100vh - ${ARENA_CHROME + ARENA_MIN}px)))`
      : `clamp(160px, calc(100vh - ${ARENA_CHROME + ARENA_ROOM}px), ${usualH}px)`;
  return (
    <div className="lab-body">
      {/* The arena takes what the tree leaves of the window (views.css). */}
      <div className="lab-col main" ref={col} style={{ ["--tree-h" as string]: treeH }}>
        <SearchPanel detail={detail} />
        {searchOpen && (
          <SplitHandle
            label="Divider between the family tree and the arena"
            tip="Drag to give the family tree or the arena more room. Double-click for the usual size."
            measure={() => col.current?.querySelector<HTMLElement>(".tree-view")?.offsetHeight ?? usualH}
            range={(now) => treeHeightRange(window.innerHeight, ARENA_CHROME, ARENA_MIN, now)}
            onDrag={(px) => col.current?.style.setProperty("--tree-h", `${px}px`)}
            onCommit={(px) => useSizes.getState().setSize(TREE_SIZE, px)}
          />
        )}
        <SearchArenaPanel detail={detail} />
        {run && <BrainMain run={run} sync={sync} body={body} />}
      </div>
      <div className="lab-col side">
        {chosen !== null && <SearchBodySection detail={detail} id={chosen} />}
        <SearchChartPanel detail={detail} />
        {run && shown && (
          <>
            <RandomTerrainControls className="side-random" />
            <BrainSide run={run} version={shown.version} onPick={onPick} />
          </>
        )}
      </div>
    </div>
  );
}
