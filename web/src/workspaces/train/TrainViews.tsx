// The robot in its two views. Play only plays: the robot's own brain in one
// arena the width of the window, with chips for what is watched (the body,
// for a robot with a body search: the same choice as Lab's family tree; the
// brain; the course) and a simple playback bar; in its top-right corner the
// random terrain's controls while that is the course, and "Details", a small
// palette about the robot on screen (body, brain, test courses, the
// attempt). Training is started, paused and stopped in the top row
// (TrainingGroup.tsx). Lab: every panel, collapsible,
// in two columns (one below 1000 px), the course picker in the arena's
// header, Settings and Reset brain in the Run panel; for a robot with a body
// search one view, the search's panels on top and every brain panel showing
// the body chosen in the search's strip.
import { useEffect, useMemo, useRef, type ReactNode } from "react";
import type { RobotSpec, RunDetail, SearchDetail } from "../../api/types";
import { Panel } from "../../components/Panel";
import { RobotIcon } from "../../components/thumbs";
import { Picker, PICK_ATTR } from "../../components/Picker";
import { Tip } from "../../components/Tip";
import { SplitHandle } from "../../components/SplitHandle";
import { panelOpen, useDetails, usePanels, useSizes } from "../../state/view";
import { useArenaHandle, clock, trainArena, useArena } from "./arenaStore";
import { ArenaCanvas, GenTimeline, PlaybackBar, SimplePlaybackBar, useAtEnd } from "./Arena";
import { TrainCharts } from "./Charts";
import { BrainView } from "./BrainView";
import { PauseGlyph, RunHeader, useLiveElapsed } from "./TrainPanels";
import { ByDifficultyPanel, EvalTablePanel, HeldOutSection, NewCoursesPanel, PracticeSection } from "./TrainResults";
import { BodySection } from "./BodySummary";
import type { NewCourseSplit } from "./evalModel";
import { playDetails, robotFacts, searchBodyFacts, type DetailRow } from "./playDetails";
import { shownBody } from "./bodies";
import { CoursePicker, RandomTerrainControls } from "../pickers/CoursePicker";
import { useTrain, type TrainSync } from "./trainStore";
import type { RunData } from "./runModel";
import { SearchArenaPanel, SearchBodySection, SearchChartPanel, SearchPanel, treeAreaHeight, useSteadyTraining } from "./SearchPanels";
import { useSearch } from "./searchStore";
import { getSearchSync } from "./sync";
import { bodyChipName, bodyChipState, bodyName, coursesText, inCourses, inSearch, ordinal, pickerBodies, searchSetSize } from "./searchModel";
import { BodyPicture } from "./BodyPicture";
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
      tip="Each dot is a neuron, coloured by its value this frame (blue negative, orange positive); lines are the strongest connections. Hover a dot for its connections and its joint or sensor. Best brain only."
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

/** A robot without a brain: its body standing at rest. "Train" is in the top row. */
export function NoBrainCard({ robot }: { robot: RobotSpec }) {
  return (
    <div className="play-card no-brain">
      <RobotIcon robot={robot} width={260} height={200} />
      <h2>No brain yet</h2>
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

/** The Test courses group: every time / sometimes / never at the latest evaluation, as a bar and three counts. */
function TestCoursesSplit({ split }: { split: NewCourseSplit | null }) {
  if (!split) return <p className="pd-none">not measured yet</p>;
  const tip = `Latest evaluation, ${split.source === "standard" ? `the standard test: ${split.n} test courses that score every brain alike` : `${split.n} generated test courses of every difficulty`}${split.tries > 1 ? `, each tried ${split.tries} times` : ""}. Every time: reached the goal at every try; sometimes: at some; never: at none.`;
  return (
    <>
      <Tip text={tip}>
        <div className="split-bar" role="img" tabIndex={0} aria-label={`${split.always} every time, ${split.sometimes} sometimes, ${split.never} never, of ${split.n}`}>
          {split.always > 0 && <i className="always" style={{ flexGrow: split.always }} />}
          {split.sometimes > 0 && <i className="sometimes" style={{ flexGrow: split.sometimes }} />}
          {split.never > 0 && <i className="never" style={{ flexGrow: split.never }} />}
        </div>
      </Tip>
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
    </>
  );
}

function DetailRows({ rows }: { rows: DetailRow[] }) {
  return (
    <dl className="pd-rows">
      {rows.map((r) => {
        const row = (
          <div key={r.label} className="pd-row" tabIndex={r.tip ? 0 : undefined}>
            <dt className="label">{r.label}</dt>
            <dd>{r.value}</dd>
          </div>
        );
        return r.tip ? (
          <Tip key={r.label} text={r.tip}>
            {row}
          </Tip>
        ) : (
          row
        );
      })}
    </dl>
  );
}

/**
 * "Details": the robot on screen in a small palette over the arena's corner:
 * its body, its brain, the test courses and, once the attempt on screen has
 * ended, that attempt (`playDetails`).
 */
function DetailsPalette({ run, detail }: { run: RunDetail; detail?: SearchDetail }) {
  const replay = useArena((a) => a.replay);
  const atEnd = useAtEnd();
  const elapsed = useLiveElapsed(run);
  const header = replay?.header ?? null;
  const tuned = shownBody(run, header)?.body ?? run.robot;
  const variant = detail ? detail.summary.variants.find((v) => v.id === detail.bodies.find((b) => b.run_id === run.summary.id)?.variant) : undefined;
  const body = useMemo(
    () => (detail && variant ? searchBodyFacts(detail.info.robot_name, variant, detail.summary.variants, searchSetSize(detail.summary)) : robotFacts(run.robot.name, tuned)),
    [detail, variant, run.robot.name, tuned],
  );
  const ended = atEnd && header ? (header.robots[0]?.result ?? null) : null;
  const s = run.summary;
  const groups = playDetails({ body, brain: { generation: s.generation, elapsedSecs: elapsed, benchmark: s.benchmark, evals: run.evals }, ended });
  return (
    <div className="play-details" role="region" aria-label="Details">
      {groups.map((g) => (
        <section key={g.key} className="pd-group">
          <h3>{g.title}</h3>
          {"rows" in g ? <DetailRows rows={g.rows} /> : <TestCoursesSplit split={g.split} />}
        </section>
      ))}
    </div>
  );
}

/**
 * Play's brain chip: the brain on screen ("brain N" is the brain after N
 * generations of training), and whether the arena follows the newest brain
 * or holds an earlier one. Opens the timeline of saved brains; training
 * carries on behind a held one.
 */
function GenChip({ run }: { run: RunDetail }) {
  const s = run.summary;
  const held = useArena((a) => a.generation);
  const follow = useArena((a) => a.follow);
  const shown = useArena((a) => a.replay?.header.generation ?? null);
  const holding = held !== null || (s.status === "running" && !follow);
  const gen = shown ?? held ?? s.last_checkpoint ?? s.generation;
  const label = holding ? `Holding brain ${gen}; training is at brain ${s.generation}` : `Following the newest brain, ${gen}`;
  return (
    <Picker
      label={label}
      className={`gen-pk${holding ? " holding" : ""}`}
      popClassName="gen-pop"
      button={
        <>
          {holding ? <PauseGlyph /> : <i className="follow-dot" />}
          <span className="mono">brain {gen}</span>
          <span className="gen-state">{holding ? "held" : "newest"}</span>
        </>
      }
    >
      {() => (
        <>
          <p className="gen-pop-note">
            {holding ? `Holding brain ${gen}.` : "Following the newest saved brain."} {s.status === "running" ? `Training is at brain ${s.generation}.` : ""}
          </p>
          <GenTimeline checkpoints={run.checkpoints} generation={s.generation} status={s.status} />
        </>
      )}
    </Picker>
  );
}

/**
 * Play's body chip, for a robot with a body search: the body on screen, the
 * same choice as Lab's family tree (and the same Live: following training
 * moves it on with the search). While the search trains it says, as the
 * brain chip does, whether the arena follows (a green dot, "training" on the
 * body in training) or holds a body or a brain chosen by hand ("held"). Opens the
 * living bodies in rank order with their picture, name, place and score, the
 * best and the one training marked, and "Follow training" when a body is
 * held.
 */
function BodyChip({ detail }: { detail: SearchDetail }) {
  const chosen = useSearch((x) => x.body);
  const live = useSearch((x) => x.live);
  const info = useSearch((x) => x.searches.find((s) => s.id === detail.info.id)) ?? detail.info;
  const training = useSteadyTraining(info);
  const robotName = info.robot_name;
  const shown = chosen ?? 0;
  const n = searchSetSize(detail.summary);
  const pictures = new Map(detail.bodies.map((b) => [b.variant, b.robot]));
  const rows = pickerBodies(detail.summary, info.status === "stopped" ? null : training);
  const retired = inSearch(detail.summary.variants).some((v) => v.retired !== null);
  // A brain picked by hand holds the arena too: it does not move on with the search.
  const heldBrain = useArena((a) => a.generation !== null);
  const state = bodyChipState({ status: info.status, live: live && !heldBrain, shown, training });
  const follow = state?.held ?? false;
  const name = bodyChipName(shown, robotName);
  const at = info.training !== null && info.training !== shown ? `; training is at ${bodyChipName(info.training, robotName)}` : "";
  const pic = (id: number, h: number) => {
    const robot = pictures.get(id);
    return robot ? <BodyPicture robot={robot} height={h} pad={3} sharp={1.5} look="friendly" /> : <span className="body-pic" />;
  };
  return (
    <Picker
      label={!state ? `Body on screen: ${name}` : state.held ? `Holding ${name}${at}` : `Following the body in training: ${name}`}
      className={`body-pk${state?.held ? " holding" : ""}`}
      popClassName="body-pop"
      button={
        <>
          {pic(shown, 24)}
          <span className="pk-name">{name}</span>
          {state && (
            <span className="body-state">
              {state.held ? <PauseGlyph /> : <i className="follow-dot" />}
              {state.word}
            </span>
          )}
        </>
      }
    >
      {(close) => (
        <>
          {follow && (
            <Tip text="Follow the body that is training">
              <button
                type="button"
                {...PICK_ATTR}
                className="pk-follow"
                onClick={() => {
                  // A brain held on the body in training is let go with it.
                  if (heldBrain) trainArena.updateArena({ generation: null, follow: true });
                  if (info.training !== null) getSearchSync().showBody(info.training, true);
                  else getSearchSync().setLive(true);
                  close();
                }}
              >
                <i className="follow-dot" />
                Follow training
                {info.training !== null && <span className="mono">{bodyChipName(info.training, robotName)}</span>}
              </button>
            </Tip>
          )}
          <div className="pk-rows">
            {rows.map((r) => {
              const on = r.id === shown;
              const score = r.completion !== null && n !== null ? coursesText(inCourses(r.completion, n)) : null;
              return (
                <div key={r.id} className={`pk-row${on ? " on" : ""}`}>
                  <button
                    type="button"
                    {...PICK_ATTR}
                    className="pk-main"
                    aria-current={on}
                    onClick={() => {
                      getSearchSync().showBody(r.id);
                      close();
                    }}
                  >
                    {pic(r.id, 30)}
                    <span className="pk-row-name">
                      {r.training && <span className={`run-led ${info.status}`} title={info.status === "paused" ? "Paused in training" : "Training now"} />}
                      {bodyChipName(r.id, robotName)}
                      {r.best && <span className="bc-badge">best</span>}
                    </span>
                    <span className="st-fig quiet">{r.rank !== null ? ordinal(r.rank) : ""}</span>
                    <span className="st-fig">
                      {score !== null ? (
                        <>
                          {score}
                          <small>/{n}</small>
                        </>
                      ) : r.id !== 0 ? (
                        <small>new</small>
                      ) : null}
                    </span>
                  </button>
                </div>
              );
            })}
          </div>
          {retired && <p className="pk-empty body-pop-note">Retired bodies are in Lab's family tree.</p>}
        </>
      )}
    </Picker>
  );
}

/** "Details": opens and closes the palette (remembered). */
function DetailsChip() {
  const open = useDetails((d) => d.open);
  return (
    <Tip text={open ? "Hide the details" : "Body, brain, test courses and this attempt"}>
      <button type="button" className={`play-chip details-chip${open ? " on" : ""}`} aria-pressed={open} onClick={() => useDetails.getState().setOpen(!open)}>
        Details
      </button>
    </Tip>
  );
}

/**
 * Play: the robot's own brain, or for a robot with a body search the body
 * chosen in the search (`detail`). The chips choose what is watched; the
 * corner holds the random terrain's controls (while that is the course) and
 * the Details palette.
 */
export function TrainPlay({ run, detail }: { run: RunDetail; detail?: SearchDetail }) {
  usePlainPlayback();
  const s = run.summary;
  const details = useDetails((d) => d.open);
  return (
    <div className="play-body">
      <div className="play-card play-arena">
        <div className="play-top">
          <div className="play-chips">
            {detail && <BodyChip detail={detail} />}
            <GenChip run={run} />
            <span className="play-course">
              <CoursePicker />
            </span>
          </div>
          <div className="play-corner">
            <DetailsChip />
            <RandomTerrainControls className="play-float" />
            {details && <DetailsPalette run={run} detail={detail} />}
          </div>
        </div>
        <div className="arena">
          <ArenaCanvas robot={run.robot} runId={s.id} status={s.status} simple />
        </div>
        <SimplePlaybackBar />
      </div>
    </div>
  );
}

/** The run of a body of `detail` that the train store holds; while the next body loads, the one before stays on screen. */
function useShownBody(detail: SearchDetail): RunData | null {
  const runData = useTrain((s) => s.run);
  const isBody = (d: RunData | null): d is RunData => !!d && detail.bodies.some((b) => b.run_id === d.detail.summary.id);
  const last = useRef<RunData | null>(null);
  if (isBody(runData)) last.current = runData;
  return isBody(runData) ? runData : isBody(last.current) ? last.current : null;
}

/** Play for a robot with a body search: the body chosen in the search, the same as in Lab. */
export function SearchPlay({ detail }: { detail: SearchDetail }) {
  const shown = useShownBody(detail);
  if (!shown) {
    return (
      <div className="placeholder train-msg">
        <div className="card">
          <h2>Loading the body…</h2>
        </div>
      </div>
    );
  }
  return <TrainPlay run={shown.detail} detail={detail} />;
}

// ---------------------------------------------------------------- Lab

/** The Run panel: for a robot with a body search the meta names the body on screen, whose figures it shows. */
function RunPanel({ run, sync, body }: { run: RunDetail; sync: TrainSync; body: number | null }) {
  const s = run.summary;
  return (
    <Panel id="train.run" title="Run" meta={body !== null ? `${bodyName(body)} · brain ${s.generation}` : `brain ${s.generation}`}>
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
      <Panel id="train.signals" title="Training signals" defaultOpen={false} tip="Goal reached, score and difficulty by generation. Click a chart to watch the best brain from that point.">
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
const ARENA_CHROME = 242;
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
  const chosen = useSearch((s) => s.body);
  // While the next body loads, the one before stays on screen (as in the arena).
  const shown = useShownBody(detail);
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
