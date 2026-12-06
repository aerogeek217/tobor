// The arena: replays the champion (or a swarm) on a chosen course with
// interpolated playback, a smooth follow camera, rangefinder rays from the
// activation block, an outcome badge, playback controls and the generation
// timeline.
import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { EndReason, RobotSpec, RunStatus } from "../../api/types";
import { WorldCanvas } from "../../components/WorldCanvas";
import { Icon } from "../../components/icons";
import { drawGrid } from "../../render/grid";
import { drawCourse } from "../../render/drawCourse";
import { applyPartTransform, drawRobot, restPoseAt } from "../../render/drawRobot";
import { makeViewport, type Viewport } from "../../render/viewport";
import { theme } from "../../render/theme";
import { FollowCamera } from "../../render/followCamera";
import { robotScale, shapeCenter } from "../../model/robot";
import { useApp } from "../../state/appStore";
import { interpolateExtra, interpolatePose, SPEEDS } from "./playback";
import { sensorReadingsFromActivations } from "./brainLayout";
import { drawSwarm } from "./drawSwarm";
import { clock, maybeSkipFailedReplay, onPlaybackEnd, pickGeneration, requestReplay, seekClock, updateArena, useArena, SWARM_COUNTS } from "./arenaStore";
import { useTrain } from "./trainStore";
import { linearScale } from "./chartMath";
import { gaitQuality, nearestCheckpoint } from "./runModel";

/** The champion's interpolated activations for the current frame (read by the brain view). */
export const liveFrame: { acts: Float32Array | null; version: number } = { acts: null, version: 0 };

export const END_LABEL: Record<EndReason, string> = {
  reached: "Reached the goal",
  fell: "Fell",
  stalled: "Stalled",
  time_up: "Time up",
  out_of_bounds: "Out of bounds",
};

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

/** Memoised with narrow props so per-generation updates do not re-render it. */
export const ArenaCanvas = memo(function ArenaCanvas({ robot, runId, status }: { robot: RobotSpec; runId: string; status: RunStatus }) {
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
  const fittedFor = useRef<string>("");
  const sc = robotScale(robot);
  const valid = replay && replay.header.n_parts === robot.parts.length;
  const selected = useMemo(() => (highlight ? new Set([highlight]) : undefined), [highlight]);

  // Frame a new replay (or course) around the start.
  useEffect(() => {
    if (view.width < 2) return;
    const key = replay ? `${replay.header.course.id}|${replay.header.run_id}` : `none|${runId}`;
    if (fittedFor.current === key) return;
    fittedFor.current = key;
    const scale = Math.max(20, Math.min(600, view.height / (sc * 7), view.width / (sc * 12)));
    const course = replay?.header.course;
    const start = course ? course.start : { x: 0, y: 0 };
    const dir = course && course.goal.x < course.start.x ? -1 : 1;
    setView((v) => ({ ...v, scale, cx: start.x + dir * sc * 2, cy: start.y + sc * 1.4 }));
    cam.reset();
  }, [replay, runId, view.width, view.height, sc]);

  // Snap the camera when a replay starts from the beginning.
  useEffect(() => {
    cam.reset();
  }, [replay, cam]);

  const previewCourse = !replay && choice?.kind === "library" ? libCourses.find((c) => c.id === choice.id) : undefined;

  const draw = (ctx: CanvasRenderingContext2D, v0: Viewport) => {
    const now = performance.now();
    const dt = Math.min(0.25, (now - lastT.current) / 1000);
    lastT.current = now;
    // Following a training run: never loop the old brain; hold the last frame
    // until the newest one arrives (onPlaybackEnd fetches it).
    const following = useArena.getState().follow && status === "running";
    const ev = clock.tick(dt, clock.loop && !following);
    if (ev) onPlaybackEnd();
    else if (following) maybeSkipFailedReplay();

    let v = v0;
    if (!replay || !valid) {
      drawGrid(ctx, v);
      if (previewCourse) {
        drawCourse(ctx, previewCourse, { view: v, alpha: 0.6 });
        const mirrored = previewCourse.goal.x < previewCourse.start.x;
        const start = mirrored ? { x: -previewCourse.start.x, y: previewCourse.start.y } : previewCourse.start;
        drawRobot(ctx, robot, restPoseAt(robot, start), { view: v, mirrored, alpha: 0.35, showLimits: false, showSensors: false });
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

    // Follow camera on the champion's core part (authored coordinates).
    if (useArena.getState().followCam) {
      // Aim at the middle of the whole robot (not just the core), so tall
      // legged robots keep their feet and the ground in view when zoomed in.
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      robot.parts.forEach((p, i) => {
        const c = applyPartTransform(pose, i, shapeCenter(p.shape));
        minX = Math.min(minX, c.x);
        maxX = Math.max(maxX, c.x);
        minY = Math.min(minY, c.y);
        maxY = Math.max(maxY, c.y);
      });
      if (robot.parts.length) {
        const c = { x: (minX + maxX) / 2, y: (minY + maxY) / 2 };
        const target = { x: mirrored ? -c.x : c.x, y: c.y + sc * 0.25 };
        // Time-based, with a velocity lead; scrubbing far snaps.
        const p = cam.update(target.x, target.y, dt);
        v = { ...v, cx: p.x, cy: p.y };
      }
    }

    drawGrid(ctx, v);
    drawCourse(ctx, h.course, { view: v });
    if (traj.header.nRobots > 1) {
      const endColor = h.robots.map((r) => (r.result.reached ? theme.ok : r.result.end === "fell" || r.result.end === "out_of_bounds" ? theme.danger : null));
      const alpha = Math.max(0.05, Math.min(0.2, 3 / traj.header.nRobots));
      drawSwarm(ctx, robot, traj, t, h.robots.map((r) => r.frames), { view: v, mirrored, color: theme.inkSoft, endColor, alpha });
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
    drawRobot(ctx, robot, pose, { view: v, mirrored, readings, showRays: readings !== undefined, showLimits: false, selected });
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
      <ArenaOverlays training={status === "running"} followCam={followCam} />
    </WorldCanvas>
  );
});

// ---------------------------------------------------------------- overlays

function OutcomeBadge() {
  const replay = useArena((s) => s.replay);
  useTicker(8, !!replay);
  if (!replay || !clock.atEnd) return null;
  const r = replay.header.robots[0];
  if (!r) return null;
  const res = r.result;
  const n = replay.header.robots.length;
  const reached = replay.header.robots.filter((x) => x.result.reached).length;
  const gait = gaitQuality(res);
  return (
    <div className={`outcome ${endClass(res.end)}`}>
      <span className="big">{END_LABEL[res.end]}</span>
      <span className="mono">
        {res.secs.toFixed(1)} s · {(res.progress * 100).toFixed(0)}% of the way
        {n > 1 && ` · ${reached}/${n} of the swarm reached`}
      </span>
      {gait && <GaitReadout gait={gait} />}
    </div>
  );
}

/** Gait quality of an episode as three small "higher is better" meters. */
export function GaitReadout({ gait }: { gait: { upright: number; grip: number; smooth: number } }) {
  const items: Array<[string, number, string]> = [
    ["upright", gait.upright, "Upright: how well the body stayed upright and at its designed height (no pitching, rocking or crouching)."],
    ["grip", gait.grip, "Grip: how little the feet or wheels skated or spun while touching the ground."],
    ["smooth", gait.smooth, "Smooth: how steady the brain's motor commands were (no jitter)."],
  ];
  return (
    <span className="gait">
      {items.map(([label, v, title]) => (
        <span key={label} className="gait-item" title={title}>
          <span className="gait-bar">
            <i style={{ width: `${Math.round(v * 100)}%` }} />
          </span>
          {label} <b>{Math.round(v * 100)}%</b>
        </span>
      ))}
    </span>
  );
}

function ArenaOverlays({ training, followCam }: { training: boolean; followCam: boolean }) {
  const who = useArena((s) => s.who);
  const swarmCount = useArena((s) => s.swarmCount);
  const follow = useArena((s) => s.follow);
  const loading = useArena((s) => s.loading);
  const error = useArena((s) => s.error);
  const replay = useArena((s) => s.replay);
  const h = replay?.header;
  return (
    <>
      <div className="overlay-top">
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <div className="seg">
            <button className={who === "champion" ? "on" : ""} onClick={() => updateArena({ who: "champion" })} title="The champion alone, with its brain activity">
              Champion
            </button>
            <button className={who === "swarm" ? "on" : ""} onClick={() => updateArena({ who: "swarm" })} title="A sample of the population as ghosts, champion highlighted">
              Swarm
            </button>
            {who === "swarm" &&
              SWARM_COUNTS.map((n) => (
                <button key={n} className={`count${swarmCount === n ? " on" : ""}`} onClick={() => updateArena({ swarmCount: n })}>
                  {n}
                </button>
              ))}
          </div>
          {h && (
            <span className="floating arena-tag">
              <span className="label">gen</span> <b className="mono">{h.generation}</b>
              <span className="sep" />
              <span className="mono name" title={h.course.name}>{h.course.name}</span>
              {h.mirrored && <span className="role-chip" title="The course runs right to left: the simulator mirrors it, and the robot is drawn reflected.">mirrored</span>}
            </span>
          )}
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {loading && <LoadingTag />}
          {!loading && <NewerBrain />}
          <button
            className={`floating follow-btn${follow ? " on" : ""}`}
            disabled={!training && !follow}
            onClick={() => {
              const on = !follow;
              if (on) pickGeneration(null);
              useArena.getState().set({ follow: on });
            }}
            title={training ? "Keep replaying the newest champion as it trains" : "Available while the run is training"}
          >
            {follow && training ? <span className="live-dot" /> : <span className="led-off" />}
            Follow training
          </button>
        </div>
      </div>
      {error && !loading && (
        <div className="arena-error floating">
          <b>Could not load the replay.</b> {error}
          <button className="btn small" onClick={() => updateArena({})}>
            {Icon.reset} Retry
          </button>
        </div>
      )}
      <OutcomeBadge />
      {!followCam && replay && (
        <button className="btn small recenter" onClick={() => useArena.getState().set({ followCam: true })}>
          Follow robot
        </button>
      )}
    </>
  );
}

/** Spinner with elapsed time: swarm replays can take several seconds while the run trains. */
function LoadingTag() {
  const who = useArena((s) => s.who);
  const count = useArena((s) => s.swarmCount);
  const training = useTrain((s) => s.run?.detail.summary.status === "running");
  const [t0] = useState(() => performance.now());
  useTicker(2);
  const secs = (performance.now() - t0) / 1000;
  return (
    <span className="floating arena-tag" title={training ? "Replays are simulated on demand and share the CPU with training." : undefined}>
      <span className="spinner" /> simulating {who === "swarm" ? `${count} robots` : "replay"}…{secs >= 1.5 ? ` ${Math.floor(secs)} s` : ""}
      {secs >= 3 && training ? " (sharing the CPU with training)" : ""}
    </span>
  );
}

/** While following training: says a newer champion exists and lets the user jump to it now. */
function NewerBrain() {
  const follow = useArena((s) => s.follow);
  const replay = useArena((s) => s.replay);
  const runGen = useTrain((s) => s.run?.detail.summary.generation ?? null);
  const status = useTrain((s) => s.run?.detail.summary.status ?? null);
  if (!follow || status !== "running" || !replay || runGen === null || runGen <= replay.header.generation) return null;
  // Close to the end it switches by itself; do not offer what is about to happen.
  if (clock.duration - clock.t < 2) return null;
  return (
    <button className="floating arena-tag newer" onClick={() => requestReplay()} title="Following training shows the newest champion after the current replay ends. Click to switch now.">
      gen {runGen} ready · show now
    </button>
  );
}

// ---------------------------------------------------------------- playback bar

export const PlaybackBar = memo(function PlaybackBar() {
  const replay = useArena((s) => s.replay);
  const followCam = useArena((s) => s.followCam);
  useArena((s) => s.clockVersion);
  useTicker(15, !!replay);
  const [, force] = useState(0);
  const rerender = () => force((n) => n + 1);
  const dur = clock.duration;
  return (
    <div className="playbar">
      <button className="icon-btn" disabled={!replay} onClick={() => (clock.toggle(), rerender())} title="Play / pause (K)">
        {clock.playing && !clock.atEnd ? <PauseIcon /> : Icon.play}
      </button>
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
      <button className={`chip-toggle${clock.loop ? " on" : ""}`} onClick={() => ((clock.loop = !clock.loop), rerender())} title="Loop the replay">
        loop
      </button>
      <button className={`chip-toggle${followCam ? " on" : ""}`} onClick={() => useArena.getState().set({ followCam: !followCam })} title="Camera follows the champion. Drag or scroll the arena to pan and zoom freely.">
        camera
      </button>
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
      <span className="label" title="Checkpointed generations: drag to watch the brain at any point of its training">
        generations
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
        {status !== "stopped" && <i className="tl-now" style={{ left: xs(runGeneration) }} title="Training now" />}
        {shownGen !== null && <span className="tl-handle" style={{ left: xs(shownGen) }} />}
        {hover && drag === null && (
          <span className="tl-hover mono" style={{ left: hover.x }}>
            {hover.g}
          </span>
        )}
        {!checkpoints.length && <span className="tl-empty">No checkpoints yet: the first one is saved at generation 0.</span>}
      </div>
      <span className="mono tl-readout">{shownGen === null ? "newest" : `gen ${shownGen}`}</span>
      <button
        className={`btn small${generation === null ? " ghost" : ""}`}
        onClick={() => pickGeneration(null)}
        disabled={generation === null && !follow ? false : generation === null}
        title="Show the newest brain"
      >
        Newest
      </button>
    </div>
  );
});
