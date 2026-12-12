// The arena: replays the best brain (or many variations of it) on a chosen
// course with interpolated playback, a smooth follow camera, rangefinder rays
// from the activation block, an outcome badge, playback controls and the
// generation timeline. Every component drives the arena given by
// ArenaContext (Train's by default; the Run tab provides its own).
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { EndReason, RobotSpec, RunStatus } from "../../api/types";
import { WorldCanvas } from "../../components/WorldCanvas";
import { Icon } from "../../components/icons";
import { clearView, drawGrid } from "../../render/grid";
import { drawCourse } from "../../render/drawCourse";
import { applyPartTransform, drawRobot, restPoseAt } from "../../render/drawRobot";
import { makeViewport, type Viewport } from "../../render/viewport";
import { friendly, theme } from "../../render/theme";
import { FollowCamera } from "../../render/followCamera";
import { robotBounds, robotScale, shapeCenter } from "../../model/robot";
import { useApp } from "../../state/appStore";
import { interpolateExtra, interpolateMovers, interpolatePose, scheduleMovers, SPEEDS } from "./playback";
import { sensorReadingsFromActivations } from "./brainLayout";
import { drawSwarm } from "./drawSwarm";
import { SWARM_COUNTS, useArenaHandle } from "./arenaStore";
import { learnerWords } from "./learnerWords";
import { brainWord, newerBrainNote, newestGeneration, showNewestWords } from "./arenaWords";
import { InfoTip, Tip } from "../../components/Tip";
import { linearScale } from "./chartMath";
import { gaitQuality, nearestCheckpoint } from "./runModel";
import { replayBodies } from "./bodies";

/** Plain outcome of an attempt. */
export const END_LABEL: Record<EndReason, string> = {
  reached: "Reached the goal",
  fell: "Fell over",
  stalled: "Got stuck",
  time_up: "Ran out of time",
  out_of_bounds: "Left the course",
};

/** One-line result: "Reached the goal in 12.3 s" / "Fell over · got 64% of the way". */
export function outcomeLine(r: { end: EndReason; reached: boolean; secs: number; progress: number }): string {
  if (r.reached) return `Reached the goal in ${r.secs.toFixed(1)} s`;
  return `${END_LABEL[r.end]} · got ${Math.round(r.progress * 100)}% of the way`;
}

export function endClass(e: EndReason): string {
  return e === "reached" ? "ok" : e === "fell" || e === "out_of_bounds" ? "bad" : "meh";
}

/** Re-render at about `hz` while mounted (for readouts driven by the clock). */
function useTicker(hz: number, on = true) {
  const [, setN] = useState(0);
  useEffect(() => {
    if (!on) return;
    const id = setInterval(() => setN((n) => n + 1), 1000 / hz);
    return () => clearInterval(id);
  }, [hz, on]);
}

// ---------------------------------------------------------------- canvas

/**
 * The Live switch when it is not the session's own: a body search offers it
 * for as long as the search runs, and Live there follows the search from
 * body to body. Keep the object stable (the canvas is memoised).
 */
export interface LiveControl {
  /** Whether the switch is offered. */
  offered: boolean;
  /** Live was switched (the arena's own flag is already set). */
  onSwitch(on: boolean): void;
  tipOn: string;
  tipOff: string;
}

/**
 * Memoised with narrow props so per-generation updates do not re-render it.
 * `simple` (Play): no view switch, arena tag, Live switch or gait notes;
 * the end card keeps its title, one line and Play again.
 */
export const ArenaCanvas = memo(function ArenaCanvas({
  robot,
  runId,
  status,
  simple = false,
  live,
  label,
}: {
  robot: RobotSpec;
  runId: string;
  status: RunStatus;
  simple?: boolean;
  live?: LiveControl;
  /** Whose attempt it is, in place of "best brain" and the course name (a body of a search: "Body 5"). */
  label?: string;
}) {
  const { useArena, clock, liveFrame, onPlaybackEnd, autoChangePending } = useArenaHandle();
  const replay = useArena((s) => s.replay);
  const followCam = useArena((s) => s.followCam);
  const highlight = useArena((s) => s.highlight);
  const libCourses = useApp((s) => s.courses);
  const choice = useArena((s) => s.course);
  const [view, setView] = useState<Viewport>(() => makeViewport({ scale: 80 }));
  const cam = useRef(new FollowCamera(5, 1.5)).current;
  const lastT = useRef(performance.now());
  const pose0 = useRef<Float32Array | null>(null);
  const acts = useRef<Float32Array | null>(null);
  const movers0 = useRef<Float32Array | null>(null);
  const fittedFor = useRef<string>("");
  const sc = robotScale(robot);
  const valid = replay && replay.header.n_parts === robot.parts.length;
  // Each replayed robot's own body (a run that tunes its body), else the run's robot.
  const bodies = useMemo(() => (replay ? replayBodies(replay.header, robot) : []), [replay, robot]);
  const selected = useMemo(() => (highlight ? new Set([highlight]) : undefined), [highlight]);

  // Frame a new replay (or course) around the start.
  useEffect(() => {
    if (view.width < 2) return;
    const key = replay ? `${replay.header.course.id}|${replay.header.run_id}` : `none|${runId}`;
    if (fittedFor.current === key) return;
    fittedFor.current = key;
    // Play frames the robot closer (the friendly look is about the robot);
    // Lab keeps more of the course in view.
    const b = robotBounds(robot);
    const bw = Number.isFinite(b.minX) ? Math.max(b.maxX - b.minX, sc) : sc * 2;
    const bh = Number.isFinite(b.minY) ? Math.max(b.maxY - b.minY, sc) : sc * 2;
    const scale = simple
      ? Math.max(20, Math.min(600, (view.height * 0.38) / bh, (view.width * 0.24) / bw))
      : Math.max(20, Math.min(600, view.height / (sc * 7), view.width / (sc * 12)));
    const course = replay?.header.course;
    const start = course ? course.start : { x: 0, y: 0 };
    const dir = course && course.goal.x < course.start.x ? -1 : 1;
    setView((v) => ({ ...v, scale, cx: start.x + dir * sc * 2, cy: start.y + sc * 1.4 }));
    cam.reset();
  }, [replay, runId, view.width, view.height, sc, simple]);

  // Snap the camera when a replay starts from the beginning.
  useEffect(() => {
    cam.reset();
  }, [replay, cam]);

  const previewCourse = !replay && choice?.kind === "library" ? libCourses.find((c) => c.id === choice.id) : undefined;

  const draw = (ctx: CanvasRenderingContext2D, v0: Viewport) => {
    const now = performance.now();
    const dt = Math.min(0.25, (now - lastT.current) / 1000);
    lastT.current = now;
    // Live while training, or a newer or final brain waiting to be shown:
    // never loop the old brain; hold its last frame until the next one
    // arrives (onPlaybackEnd fetches it). A replay always plays to its end.
    const holdEnd = (useArena.getState().follow && status !== "stopped") || autoChangePending();
    const ev = clock.tick(dt, clock.loop && !holdEnd);
    if (ev) onPlaybackEnd();

    let v = v0;
    // Play: the friendly look alone. Lab: the friendly look on the grid, with
    // sensor rays, the goal radius and the variations overlay.
    const lab = !simple;
    const background = () => (lab ? drawGrid(ctx, v) : clearView(ctx, v, friendly.bg));
    if (!replay || !valid) {
      background();
      if (previewCourse) {
        drawCourse(ctx, previewCourse, { view: v, alpha: 0.6, look: "friendly", showGoalRadius: lab });
        const mirrored = previewCourse.goal.x < previewCourse.start.x;
        const start = mirrored ? { x: -previewCourse.start.x, y: previewCourse.start.y } : previewCourse.start;
        drawRobot(ctx, robot, restPoseAt(robot, start), { view: v, mirrored, alpha: 0.45, look: "friendly" });
      }
      liveFrame.acts = null;
      return;
    }
    const h = replay.header;
    const traj = replay.traj;
    const t = clock.t;
    const mirrored = h.mirrored;
    const champFrames = h.robots[0]?.frames ?? traj.header.nFrames;
    const pose = interpolatePose(traj, 0, t, champFrames, pose0.current ?? undefined);
    pose0.current = pose;
    const champ = bodies[0] ?? robot;

    // Follow camera on the champion's core part (authored coordinates).
    if (useArena.getState().followCam) {
      // Aim at the middle of the whole robot (not just the core), so tall
      // legged robots keep their feet and the ground in view when zoomed in.
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      champ.parts.forEach((p, i) => {
        const c = applyPartTransform(pose, i, shapeCenter(p.shape));
        minX = Math.min(minX, c.x);
        maxX = Math.max(maxX, c.x);
        minY = Math.min(minY, c.y);
        maxY = Math.max(maxY, c.y);
      });
      if (champ.parts.length) {
        const c = { x: (minX + maxX) / 2, y: (minY + maxY) / 2 };
        const target = { x: mirrored ? -c.x : c.x, y: c.y + sc * 0.25 };
        // Time-based, with a velocity lead; scrubbing far snaps.
        const p = cam.update(target.x, target.y, dt);
        v = { ...v, cx: p.x, cy: p.y };
      }
    }

    background();
    // Moving parts from the stream: robot 0's world (the best brain's, also
    // with variations on screen). If the stream does not carry them (an
    // older server), they are drawn as placed.
    const nMovers = h.course.movers?.length ?? 0;
    let moverPose: Float32Array | null = null;
    if (nMovers > 0 && traj.header.nMovers === nMovers) {
      moverPose = interpolateMovers(traj, 0, t, champFrames, movers0.current ?? undefined);
      // Once the best brain's own attempt is over its frames only repeat,
      // while variations may still be going: keep the clock-driven parts
      // on the clock.
      if (t > (champFrames - 1) / traj.header.fps) scheduleMovers(moverPose, h.course.movers ?? [], mirrored, t);
      movers0.current = moverPose;
    }
    drawCourse(ctx, h.course, { view: v, moverPose, moversMirrored: mirrored, look: "friendly", showGoalRadius: lab });
    // The variations overlay is Lab's; Play shows the best brain alone.
    if (lab && traj.header.nRobots > 1) {
      const endColor = h.robots.map((r) => (r.result.reached ? theme.ok : r.result.end === "fell" || r.result.end === "out_of_bounds" ? theme.danger : null));
      const alpha = Math.max(0.06, Math.min(0.24, 3.5 / traj.header.nRobots));
      drawSwarm(ctx, bodies, traj, t, h.robots.map((r) => r.frames), { view: v, mirrored, color: friendly.ghost, endColor, alpha });
    }
    let readings: Map<number, number> | undefined;
    if (traj.header.extra > 0 && h.brain) {
      acts.current = interpolateExtra(traj, 0, t, champFrames, acts.current ?? undefined);
      readings = sensorReadingsFromActivations(h.brain.layout.inputs, acts.current);
      liveFrame.acts = acts.current;
      liveFrame.version++;
    } else {
      liveFrame.acts = null;
    }
    drawRobot(ctx, champ, pose, { view: v, mirrored, readings, look: "friendly", showSensors: lab, showRays: readings !== undefined, selected });
  };

  return (
    <WorldCanvas
      view={view}
      onView={(nv) => {
        if (cam.active && (nv.cx !== view.cx || nv.cy !== view.cy)) {
          const c = { x: cam.x, y: cam.y };
          if (nv.scale === view.scale && useArena.getState().followCam) {
            // A pan: stop following, continuing from where the camera is drawn.
            cam.reset();
            useArena.getState().set({ followCam: false });
            setView({ ...nv, cx: c.x + (nv.cx - view.cx), cy: c.y + (nv.cy - view.cy) });
            return;
          }
          if (useArena.getState().followCam) {
            setView({ ...nv, cx: c.x, cy: c.y });
            return;
          }
        }
        setView(nv);
      }}
      draw={draw}
      continuous
    >
      {simple ? <SimpleOverlays followCam={followCam} /> : <ArenaOverlays training={live ? live.offered : status !== "stopped"} followCam={followCam} live={live} label={label} />}
    </WorldCanvas>
  );
});

// ---------------------------------------------------------------- overlays

/** True once the replay on screen has played to its end (re-checked a few times a second). */
export function useAtEnd(): boolean {
  const { useArena, clock } = useArenaHandle();
  const replay = useArena((s) => s.replay);
  useArena((s) => s.clockVersion);
  useTicker(8, !!replay);
  return !!replay && clock.atEnd;
}

function OutcomeBadge({ simple = false, label }: { simple?: boolean; label?: string }) {
  const { useArena, clock, seekClock, useRunMeta } = useArenaHandle();
  const words = learnerWords(useRunMeta().learner);
  const replay = useArena((s) => s.replay);
  const atEnd = useAtEnd();
  if (!replay || !atEnd) return null;
  const r = replay.header.robots[0];
  if (!r) return null;
  const res = r.result;
  const n = replay.header.robots.length;
  const reached = replay.header.robots.filter((x) => x.result.reached).length;
  const gait = simple ? null : gaitQuality(res);
  return (
    <div className={`outcome ${endClass(res.end)}`}>
      <span className="big">{simple ? END_LABEL[res.end] : res.reached ? `Reached the goal in ${res.secs.toFixed(1)} s` : END_LABEL[res.end]}</span>
      <span className="mono">
        {simple
          ? res.reached
            ? `in ${res.secs.toFixed(1)} s`
            : `${(res.progress * 100).toFixed(0)}% of the way in ${res.secs.toFixed(1)} s`
          : res.reached
            ? (label ?? "best brain")
            : `got ${(res.progress * 100).toFixed(0)}% of the way in ${res.secs.toFixed(1)} s`}
        {!simple && n > 1 && ` · ${words.reachedOf(reached, n)}`}
      </span>
      {gait && <GaitReadout gait={gait} />}
      <button
        className="btn small replay-again"
        onClick={() => {
          seekClock(0);
          clock.playing = true;
        }}
      >
        {Icon.reset} Play again
      </button>
    </div>
  );
}

/**
 * How it moved, in words: body posture, feet, motor commands. Words carry the
 * meaning (a bare "grip 47%" read as a failing grade); the percentage is in
 * the tooltip.
 */
export function gaitWords(gait: { upright: number; grip: number; smooth: number }): Array<{ label: string; word: string; value: number; title: string }> {
  const pick = (v: number, good: string, ok: string, poor: string) => (v >= 0.75 ? good : v >= 0.45 ? ok : poor);
  return [
    { label: "body", word: pick(gait.upright, "upright", "leans a little", "leans or bobs a lot"), value: gait.upright, title: "How well the body stayed upright and at its designed height" },
    { label: "feet", word: pick(gait.grip, "planted", "slide a little", "slide a lot"), value: gait.grip, title: "How little the feet or wheels skated or spun while touching the ground" },
    { label: "motors", word: pick(gait.smooth, "smooth", "a bit jerky", "jerky"), value: gait.smooth, title: "How steady the brain's motor commands were" },
  ];
}

export function GaitReadout({ gait }: { gait: { upright: number; grip: number; smooth: number } }) {
  return (
    <span className="gait">
      {gaitWords(gait).map((g) => (
        <Tip key={g.label} text={`${g.title}: ${Math.round(g.value * 100)}%`}>
          <span className="gait-item" tabIndex={0}>
            <span className="gait-bar">
              <i style={{ width: `${Math.round(g.value * 100)}%` }} />
            </span>
            {g.label} <b>{g.word}</b>
          </span>
        </Tip>
      ))}
    </span>
  );
}

/** Play's overlays: what is loading or failed, the end card, Follow robot. */
function SimpleOverlays({ followCam }: { followCam: boolean }) {
  const { useArena, updateArena } = useArenaHandle();
  const loading = useArena((s) => s.loading);
  const error = useArena((s) => s.error);
  const replay = useArena((s) => s.replay);
  return (
    <>
      <div className="overlay-top simple">
        <div className="ot-left" />
        <div className="ot-right">{loading && <LoadingTag />}</div>
      </div>
      {error && !loading && (
        <div className="arena-error floating">
          <b>Could not load this attempt.</b> {error}
          <button className="btn small" onClick={() => updateArena({})}>
            {Icon.reset} Retry
          </button>
        </div>
      )}
      <OutcomeBadge simple />
      {!followCam && replay && (
        <button className="btn small recenter" onClick={() => useArena.getState().set({ followCam: true })}>
          Follow robot
        </button>
      )}
    </>
  );
}

const LIVE_TIP_ON = "Live: show the newest brain. Each attempt plays to its end, then the newest brain plays next. Click to stay on the generation shown.";
const LIVE_TIP_OFF = "Live: show the newest brain. Each attempt plays to its end, then the newest brain plays next.";

function ArenaOverlays({ training, followCam, live, label }: { training: boolean; followCam: boolean; live?: LiveControl; label?: string }) {
  const { useArena, updateArena, pickGeneration, useRunMeta, onRunChanged } = useArenaHandle();
  const meta = useRunMeta();
  const words = learnerWords(meta.learner);
  const newest = newestGeneration(meta.status, meta.generation, meta.lastCheckpoint);
  const who = useArena((s) => s.who);
  const swarmCount = useArena((s) => s.swarmCount);
  const follow = useArena((s) => s.follow);
  const loading = useArena((s) => s.loading);
  const error = useArena((s) => s.error);
  const replay = useArena((s) => s.replay);
  const h = replay?.header;
  const { rowRef, iconsOnly } = useFitHeader();
  return (
    <>
      {/* One line at every width: the arena tag up to the generation always
          shows; the course name truncates; when it would be cut to almost
          nothing, the view switch shrinks to icons first. */}
      <div className="overlay-top" ref={rowRef}>
        <div className="ot-left">
          <div className={`seg view-seg${iconsOnly ? " icons" : ""}`}>
            <Tip text="Best brain: the best brain so far, alone">
              <button className={who === "champion" ? "on" : ""} aria-label="Best brain" onClick={() => updateArena({ who: "champion" })}>
                <BestGlyph />
                <span className="seg-label">Best brain</span>
              </button>
            </Tip>
            <Tip text={words.swarmTip}>
              <button className={who === "swarm" ? "on" : ""} aria-label={words.swarmLabel} onClick={() => updateArena({ who: "swarm" })}>
                <SwarmGlyph />
                <span className="seg-label">{words.swarmLabel}</span>
              </button>
            </Tip>
            {who === "swarm" &&
              SWARM_COUNTS.map((n) => (
                <button key={n} className={`count${swarmCount === n ? " on" : ""}`} onClick={() => updateArena({ swarmCount: n })}>
                  {n}
                </button>
              ))}
          </div>
          {h && (
            <Tip
              text={
                <>
                  One recorded attempt by a saved brain, played back, on <b>{h.course.name}</b>. Nothing here is training; training runs in the background on the server.
                </>
              }
            >
              <span className="floating arena-tag replay-tag" tabIndex={0}>
                <span className="fixed">{label ? (who === "swarm" ? `${label} · ${words.swarmWord}` : label) : who === "swarm" ? words.swarmWord : brainWord(h.generation, newest, meta.status)}</span>
                <span className="sep" />
                <span className="mono fixed">generation {h.generation}</span>
                {!label && (
                  <>
                    <span className="sep" />
                    <span className="mono name">{h.course.name}</span>
                  </>
                )}
                {h.mirrored && <span className="role-chip fixed">mirrored</span>}
              </span>
            </Tip>
          )}
        </div>
        <div className="ot-right">
          {loading && <LoadingTag />}
          {!loading && h && <NewerNote shown={h.generation} newest={newest} follow={follow} status={meta.status} />}
          {!loading && !follow && training && <ShowNewest />}
          {training && (
            <Tip text={follow ? (live?.tipOn ?? LIVE_TIP_ON) : (live?.tipOff ?? LIVE_TIP_OFF)}>
              <button
                className={`floating live-switch${follow ? " on" : ""}`}
                role="switch"
                aria-checked={follow}
                onClick={() => {
                  const on = !follow;
                  if (on) pickGeneration(null);
                  useArena.getState().set({ follow: on });
                  live?.onSwitch(on);
                  // What Live was waiting for may be due already (the attempt on screen has ended).
                  if (on) onRunChanged();
                }}
              >
                <span className="live-track">
                  <i />
                </span>
                Live
              </button>
            </Tip>
          )}
        </div>
      </div>
      {error && !loading && (
        <div className="arena-error floating">
          <b>Could not load this attempt.</b> {error}
          <button className="btn small" onClick={() => updateArena({})}>
            {Icon.reset} Retry
          </button>
        </div>
      )}
      <OutcomeBadge label={label} />
      {!followCam && replay && (
        <button className="btn small recenter" onClick={() => useArena.getState().set({ followCam: true })}>
          Follow robot
        </button>
      )}
    </>
  );
}

/** Course-name width below which the view switch gives up its labels. */
const NAME_MIN_PX = 72;

/**
 * Keeps the arena header on one line: measures the course name in the arena
 * tag and, when it would be cut below NAME_MIN_PX, shows the view switch as
 * icons. Switches back once the labels fit again with that much name showing.
 */
function useFitHeader() {
  const rowRef = useRef<HTMLDivElement | null>(null);
  const [iconsOnly, setIconsOnly] = useState(false);
  const saved = useRef(0); // width the labels need beyond the icons
  const check = useCallback(() => {
    const row = rowRef.current;
    if (!row) return;
    const name = row.querySelector<HTMLElement>(".replay-tag .name");
    const seg = row.querySelector<HTMLElement>(".view-seg");
    if (!name || !seg) return;
    const natural = name.scrollWidth;
    const shown = name.clientWidth;
    const want = Math.min(natural, NAME_MIN_PX);
    const segW = seg.getBoundingClientRect().width;
    setIconsOnly((icons) => {
      if (!icons) {
        if (shown + 1 >= want) return false;
        saved.current = segW;
        return true;
      }
      // Labels back only if, after they take their width again, the name
      // still shows at least `want`. Free space = row minus everything in it.
      const tag = row.querySelector<HTMLElement>(".replay-tag");
      const right = row.querySelector<HTMLElement>(".ot-right");
      const used = segW + (tag?.getBoundingClientRect().width ?? 0) + (right?.getBoundingClientRect().width ?? 0) + 2 * 10;
      const free = Math.max(0, row.clientWidth - used);
      const extra = Math.max(0, saved.current - segW);
      return shown + free - extra < want;
    });
  }, []);
  // Re-check on every render and whenever the row, the right-hand controls
  // (e.g. "Show newest" appearing) or the course name change size.
  useLayoutEffect(() => {
    check();
    const row = rowRef.current;
    if (!row || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(check);
    for (const el of [row, row.querySelector(".ot-right"), row.querySelector(".replay-tag")]) if (el) ro.observe(el);
    return () => ro.disconnect();
  });
  return { rowRef, iconsOnly };
}

/** Spinner with elapsed time: swarm replays can take several seconds while the run trains. */
function LoadingTag() {
  const { useArena, useRunMeta } = useArenaHandle();
  const who = useArena((s) => s.who);
  const count = useArena((s) => s.swarmCount);
  const meta = useRunMeta();
  const training = meta.status === "running";
  const words = learnerWords(meta.learner);
  const [t0] = useState(() => performance.now());
  useTicker(2);
  const secs = (performance.now() - t0) / 1000;
  return (
    <Tip text={`Simulating ${who === "swarm" ? words.many(count) : "the attempt"}${training ? " (sharing the CPU with training)" : ""}`}>
      <span className="floating arena-tag loading-tag" tabIndex={0}>
        <span className="spinner" /> simulating…{secs >= 1.5 ? ` ${Math.floor(secs)} s` : ""}
      </span>
    </Tip>
  );
}

/**
 * With Live on: a newer brain than the one on screen exists, and it plays
 * next, when this replay ends (see the rule in arenaStore). Clicking it is
 * the way out of a long replay: it plays that brain now.
 */
function NewerNote(p: { shown: number; newest: number | null; follow: boolean; status: RunStatus | null }) {
  const { pickGeneration } = useArenaHandle();
  const note = newerBrainNote(p);
  if (!note) return null;
  return (
    <Tip text={note.tip}>
      <button className="floating arena-tag newer newer-note" onClick={() => pickGeneration(null)}>
        {note.text}
      </button>
    </Tip>
  );
}

/**
 * With Live off: a newer brain than the one shown exists. With Live on the
 * arena moves on by itself when the replay ends (NewerNote says so).
 */
function ShowNewest() {
  const { useArena, useRunMeta, pickGeneration } = useArenaHandle();
  const replay = useArena((s) => s.replay);
  const { generation: runGen } = useRunMeta();
  if (!replay || runGen === null || runGen <= replay.header.generation) return null;
  const w = showNewestWords(replay.header.generation, runGen);
  return (
    <Tip text={w.tip}>
      <button className="floating arena-tag newer" onClick={() => pickGeneration(null)}>
        {w.text}
      </button>
    </Tip>
  );
}

function BestGlyph() {
  return (
    <svg className="seg-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden>
      <circle cx="8" cy="8" r="4.5" />
      <circle cx="8" cy="8" r="1.5" fill="currentColor" stroke="none" />
    </svg>
  );
}

function SwarmGlyph() {
  return (
    <svg className="seg-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.3" aria-hidden>
      <circle cx="5" cy="6" r="2.6" opacity="0.55" />
      <circle cx="11" cy="6" r="2.6" opacity="0.55" />
      <circle cx="8" cy="11" r="2.6" />
    </svg>
  );
}

// ---------------------------------------------------------------- playback bar

export const PlaybackBar = memo(function PlaybackBar() {
  const { useArena, clock, seekClock } = useArenaHandle();
  const replay = useArena((s) => s.replay);
  const followCam = useArena((s) => s.followCam);
  useArena((s) => s.clockVersion);
  useTicker(15, !!replay);
  const [, force] = useState(0);
  const rerender = () => force((n) => n + 1);
  const dur = clock.duration;
  return (
    <div className="playbar">
      <Tip text="Play / pause (K)">
        <button className="icon-btn" disabled={!replay} onClick={() => (clock.toggle(), rerender())}>
          {clock.playing && !clock.atEnd ? <PauseIcon /> : Icon.play}
        </button>
      </Tip>
      <input
        type="range"
        className="scrub"
        min={0}
        max={Math.max(0.001, dur)}
        step={1 / (replay?.header.fps || 60)}
        value={clock.t}
        disabled={!replay}
        onChange={(e) => seekClock(Number(e.target.value))}
      />
      <span className="mono time">
        {clock.t.toFixed(1)}
        <span style={{ color: "var(--muted)" }}> / {dur.toFixed(1)} s</span>
      </span>
      <div className="seg small">
        {SPEEDS.map((s) => (
          <button key={s} className={clock.speed === s ? "on" : ""} onClick={() => ((clock.speed = s), rerender())}>
            {s}×
          </button>
        ))}
      </div>
      <Tip text="Play the attempt over and over instead of once">
        <button className={`chip-toggle${clock.loop ? " on" : ""}`} onClick={() => ((clock.loop = !clock.loop), rerender())}>
          loop
        </button>
      </Tip>
      <Tip text="Camera follows the robot. Drag or scroll the arena to pan and zoom freely.">
        <button className={`chip-toggle${followCam ? " on" : ""}`} onClick={() => useArena.getState().set({ followCam: !followCam })}>
          camera
        </button>
      </Tip>
    </div>
  );
});

/** Play's playback bar: one round play / pause button, the progress line, the time. */
export const SimplePlaybackBar = memo(function SimplePlaybackBar() {
  const { useArena, clock, seekClock } = useArenaHandle();
  const replay = useArena((s) => s.replay);
  useArena((s) => s.clockVersion);
  useTicker(15, !!replay);
  const [, force] = useState(0);
  const dur = clock.duration;
  const playing = clock.playing && !clock.atEnd;
  const share = dur > 0 ? Math.min(1, clock.t / dur) : 0;
  return (
    <div className="simple-playbar">
      <button type="button" className="round-btn play-btn" disabled={!replay} aria-label={playing ? "Pause (K)" : "Play (K)"} title={playing ? "Pause (K)" : "Play (K)"} onClick={() => (clock.toggle(), force((n) => n + 1))}>
        {playing ? <PauseIcon /> : Icon.play}
      </button>
      <span className="progress-line" style={{ ["--p" as string]: `${share * 100}%` }}>
        <input
          type="range"
          aria-label="Position in the attempt"
          min={0}
          max={Math.max(0.001, dur)}
          step="any"
          value={clock.t}
          disabled={!replay}
          onChange={(e) => {
            // The input's value string drops the last digits: the far right is the end.
            const v = Number(e.target.value);
            seekClock(v >= dur - 1e-3 ? dur : v);
          }}
        />
      </span>
      <span className="simple-time">{clock.t.toFixed(1)} s</span>
    </div>
  );
});

function PauseIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="currentColor">
      <rect x="5" y="4" width="3.5" height="12" rx="1" />
      <rect x="11.5" y="4" width="3.5" height="12" rx="1" />
    </svg>
  );
}

// ---------------------------------------------------------------- generation timeline

export const GenTimeline = memo(function GenTimeline({ checkpoints, generation: runGeneration, status }: { checkpoints: number[]; generation: number; status: RunStatus }) {
  const { useArena, pickGeneration } = useArenaHandle();
  const generation = useArena((s) => s.generation);
  const replay = useArena((s) => s.replay);
  const follow = useArena((s) => s.follow);
  const track = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<number | null>(null);
  const [hover, setHover] = useState<{ g: number; x: number } | null>(null);
  const lastGen = Math.max(runGeneration, checkpoints.at(-1) ?? 0, 1);
  const shownGen = drag ?? generation ?? replay?.header.generation ?? null;

  const [w, setW] = useState(400);
  useEffect(() => {
    const el = track.current!;
    const ro = new ResizeObserver(() => setW(el.getBoundingClientRect().width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const xs = linearScale([0, lastGen], [0, w]);

  // Ticks, thinned to at most one per 3 px.
  const ticks = useMemo(() => {
    const out: number[] = [];
    let lastX = -Infinity;
    for (const c of checkpoints) {
      const x = xs(c);
      if (x - lastX >= 3) {
        out.push(c);
        lastX = x;
      }
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [checkpoints, w, lastGen]);

  const genAt = (clientX: number) => {
    const r = track.current!.getBoundingClientRect();
    return nearestCheckpoint(checkpoints, xs.invert(Math.max(0, Math.min(r.width, clientX - r.left))));
  };

  return (
    <div className="timeline">
      <span className="label">
        brain from
        <InfoTip text="The brain is saved every few generations: drag to watch it at any point of its training" />
      </span>
      <div
        className={`tl-track${checkpoints.length ? "" : " empty"}`}
        ref={track}
        onPointerDown={(e) => {
          if (!checkpoints.length) return;
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
          const g = genAt(e.clientX);
          if (g === null) return;
          setDrag(g);
          pickGeneration(g, true);
        }}
        onPointerMove={(e) => {
          const g = genAt(e.clientX);
          if (g !== null) setHover({ g, x: xs(g) });
          if (drag === null || g === null || g === drag) return;
          setDrag(g);
          pickGeneration(g, true);
        }}
        onPointerUp={() => setDrag(null)}
        onPointerLeave={() => setHover(null)}
      >
        <div className="tl-line" />
        {ticks.map((c) => (
          <i key={c} className="tl-tick" style={{ left: xs(c) }} />
        ))}
        {status !== "stopped" && <i className="tl-now" style={{ left: xs(runGeneration) }} />}
        {shownGen !== null && <span className="tl-handle" style={{ left: xs(shownGen) }} />}
        {hover && drag === null && (
          <span className="tl-hover mono" style={{ left: hover.x }}>
            {hover.g}
          </span>
        )}
        {!checkpoints.length && <span className="tl-empty">No saved brain yet: the first is saved before training starts.</span>}
      </div>
      <span className="mono tl-readout">{shownGen === null ? "newest" : `generation ${shownGen}`}</span>
      <Tip text="Follow the newest saved brain again">
        <button
          className={`btn small${generation === null && follow ? " ghost" : ""}`}
          onClick={() => {
            pickGeneration(null);
            useArena.getState().set({ follow: true });
          }}
          disabled={generation === null && (follow || status === "stopped")}
        >
          Newest
        </button>
      </Tip>
    </div>
  );
});
