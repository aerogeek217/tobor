// The robot's brain in its two views. Play: one large arena with the course
// picker on it and a simple playback bar, the "New courses" card and the
// buttons for what to do next. Lab: every panel, collapsible, in two columns
// (one below 1000 px), the course picker in the arena's header.
import { useEffect, type ReactNode } from "react";
import type { RobotSpec, RunDetail } from "../../api/types";
import { Panel } from "../../components/Panel";
import { RobotIcon } from "../../components/thumbs";
import { Picker } from "../../components/Picker";
import { Tip } from "../../components/Tip";
import { useArenaHandle, clock, trainArena, useArena } from "./arenaStore";
import { ArenaCanvas, GenTimeline, PlaybackBar, SimplePlaybackBar } from "./Arena";
import { TrainCharts } from "./Charts";
import { BrainView } from "./BrainView";
import { PauseGlyph, ResetBrainButton, RunHeader, STATUS_LABEL, useRunControls } from "./TrainPanels";
import { ByDifficultyPanel, EvalTablePanel, HeldOutSection, NewCoursesPanel, PracticeSection } from "./TrainResults";
import { BodySection } from "./BodySummary";
import { newCourseSplit } from "./evalModel";
import { CoursePicker, RandomTerrainControls } from "../pickers/CoursePicker";
import type { TrainSync } from "./trainStore";
import { Icon } from "../../components/icons";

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

/** A robot without a brain: standing at rest, one big Train, and a body search beside it (when it has none). */
export function NoBrainCard({ robot, onTrain, onSearch, canStart }: { robot: RobotSpec; onTrain(): void; onSearch?: () => void; canStart: boolean }) {
  const off = canStart ? undefined : "Training needs the Tobor server";
  return (
    <div className="play-card no-brain">
      <RobotIcon robot={robot} width={260} height={200} />
      <h2>{robot.name}</h2>
      <button type="button" className="big-btn" disabled={!canStart} onClick={onTrain} title={off}>
        {Icon.play} Train
      </button>
      {onSearch && (
        <Tip text={off ?? "Search for a better body: changed bodies side by side, each with its own brain"}>
          <button type="button" className="pill" disabled={!canStart} onClick={onSearch}>
            Body search
          </button>
        </Tip>
      )}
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

function PlayButtons({ run, sync }: { run: RunDetail; sync: TrainSync }) {
  const c = useRunControls(run, sync);
  return (
    <div className="play-buttons">
      {c.status === "stopped" && (
        <div className="play-pair">
          <Tip text={c.trainMoreTip}>
            <button type="button" className="big-btn" disabled={!c.canTrainMore} onClick={() => void c.trainMore()}>
              {c.busy ? "Stopping…" : "Train more"}
            </button>
          </Tip>
          <ResetBrainButton run={run} sync={sync} className="pill big-pill" />
        </div>
      )}
      {c.status === "running" && (
        <div className="play-pair">
          <button type="button" className="big-btn" disabled={!c.ready} onClick={c.pause}>
            <PauseGlyph /> Pause
          </button>
          <Tip text="Stop training. The brain is kept and can be trained more later.">
            <button type="button" className="pill big-pill" disabled={!c.ready} onClick={c.stop}>
              {Icon.stop} Stop
            </button>
          </Tip>
        </div>
      )}
      {c.status === "paused" && (
        <div className="play-pair">
          <button type="button" className="big-btn" disabled={!c.ready} onClick={c.resume}>
            {Icon.play} Resume
          </button>
          <Tip text="Stop training. The brain is kept and can be trained more later.">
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

export function TrainPlay({ run, sync }: { run: RunDetail; sync: TrainSync }) {
  usePlainPlayback();
  const s = run.summary;
  return (
    <div className="play-body">
      <div className="play-card play-arena">
        <div className="play-chips">
          <span className={`play-chip state ${s.status}`}>
            <i />
            {STATUS_LABEL[s.status]}
            {s.status !== "stopped" && <span className="mono"> · gen {s.generation}</span>}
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
        <PlayButtons run={run} sync={sync} />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- Lab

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
        <Panel id="train.run" title="Run" meta={`${STATUS_LABEL[s.status].toLowerCase()} · gen ${s.generation}`}>
          <RunHeader run={run} sync={sync} />
        </Panel>
        <EvalTablePanel run={run} />
        <PracticeSection run={run} />
        <HeldOutSection run={run} />
      </div>
      <div className="lab-col side">
        <NewCoursesPanel run={run} version={version} onPick={onPick} />
        <ByDifficultyPanel run={run} />
        <Panel id="train.signals" title="Training signals" defaultOpen={false} tip="Practice and new-terrain success, the score, and the difficulty of its practice terrain, by generation. Click a chart to watch the best brain from that point.">
          <TrainCharts run={run} version={version} onPick={onPick} />
        </Panel>
        <BrainActivityPanel />
        <BodySection run={run} />
      </div>
    </div>
  );
}
