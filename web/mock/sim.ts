// Synthetic training data for the mock server: course generation, a
// plausible learning curve, episode outcomes, and replays built by forward
// kinematics so the robot visibly walks/rolls further at later generations.
// None of this is physics; it only has to look believable and be well-formed.
import type {
  BrainSnapshot,
  CourseSpec,
  EndReason,
  EpisodeResult,
  GenParams,
  IoLayout,
  JointSpec,
  PartShape,
  ReplayRobotInfo,
  RobotSpec,
  TerrainFeature,
  TrainConfig,
  Vec2,
} from "../src/api/types";
import { ANGULAR_SPEED_REF, GOAL_DIST_SCALES, GRAVITY } from "../src/api/types";
import { robotBounds, robotScale } from "../src/model/robot";

// ------------------------------------------------------------------ rng

export function rng(seed: number): () => number {
  let a = seed >>> 0 || 1;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hash(...xs: Array<number | string>): number {
  let h = 2166136261;
  for (const x of xs) {
    const s = String(x);
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    h ^= 0x2c;
  }
  return h >>> 0;
}

const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

// ------------------------------------------------------------------ courses

export function generateCourse(p: GenParams): CourseSpec {
  const r = rng(hash("course", p.seed, p.difficulty.toFixed(3)));
  const s = p.scale;
  const d = clamp(p.difficulty, 0, 1);
  const feats = p.features.filter((f) => f !== "flat");
  const lines: Vec2[][] = [];
  let cur: Vec2[] = [{ x: -5 * s, y: 0 }, { x: 3 * s, y: 0 }];
  let x = 3 * s;
  let y = 0;
  const end = p.length + 6 * s;
  while (x < end) {
    const kind: TerrainFeature = feats.length && r() < 0.35 + 0.5 * d ? feats[Math.floor(r() * feats.length)] : "flat";
    const w = (1.5 + r() * 2.5) * s;
    // Obstacle size grows with the square of difficulty (about a robot height at 1.0), like the real generator.
    const h = (0.05 + d * d * 0.85) * s * (0.6 + r() * 0.8);
    switch (kind) {
      case "slope": {
        y += (r() < 0.5 ? -1 : 1) * h * 1.5;
        x += w * 1.5;
        cur.push({ x, y });
        break;
      }
      case "rough": {
        const n = 6 + Math.floor(r() * 6);
        for (let i = 0; i < n; i++) {
          x += w / n;
          cur.push({ x, y: y + (r() - 0.5) * h * 0.5 });
        }
        break;
      }
      case "step": {
        y += (r() < 0.5 ? -1 : 1) * h;
        cur.push({ x, y });
        x += w;
        cur.push({ x, y });
        break;
      }
      case "stairs": {
        const n = 2 + Math.floor(r() * 3);
        const dir = r() < 0.6 ? 1 : -1;
        for (let i = 0; i < n; i++) {
          y += (dir * h) / 1.5;
          cur.push({ x, y });
          x += (0.6 + r() * 0.4) * s;
          cur.push({ x, y });
        }
        break;
      }
      case "gap": {
        const gw = (0.2 + d * 0.8) * s;
        lines.push(cur);
        x += gw;
        cur = [{ x, y }];
        break;
      }
      case "hurdle": {
        x += w / 2;
        cur.push({ x, y }, { x: x + 0.05 * s, y: y + h * 0.7 }, { x: x + 0.25 * s, y: y + h * 0.7 }, { x: x + 0.3 * s, y });
        x += 0.3 * s + w / 2;
        cur.push({ x, y });
        break;
      }
      default: {
        x += w;
        cur.push({ x, y });
      }
    }
  }
  lines.push(cur);
  const goalX = p.length;
  const goalY = groundAt(lines, goalX) ?? y;
  return {
    id: `generated-${p.seed}`,
    name: `Generated · seed ${p.seed} · difficulty ${p.difficulty.toFixed(2)}`,
    terrain: lines.filter((l) => l.length >= 2).map((points) => ({ points: points.map((q) => ({ x: round(q.x), y: round(q.y) })) })),
    start: { x: 0, y: 0 },
    goal: { x: goalX, y: round(goalY) },
    goal_radius: 0.5 * s,
    role: "train",
  };
}

const round = (v: number) => Math.round(v * 1000) / 1000;

/** Highest terrain surface at x over x-monotonic lines; null if there is none. */
export function groundAt(lines: Vec2[][], x: number): number | null {
  let best: number | null = null;
  for (const pts of lines) {
    for (let i = 0; i + 1 < pts.length; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const lo = Math.min(a.x, b.x);
      const hi = Math.max(a.x, b.x);
      if (x < lo || x > hi) continue;
      const y = hi - lo < 1e-9 ? Math.max(a.y, b.y) : a.y + ((b.y - a.y) * (x - a.x)) / (b.x - a.x);
      if (best === null || y > best) best = y;
    }
  }
  return best;
}

export function mirrorCourse(c: CourseSpec): CourseSpec {
  const m = (p: Vec2) => ({ x: -p.x, y: p.y });
  return { ...c, terrain: c.terrain.map((l) => ({ points: l.points.map(m) })), start: m(c.start), goal: m(c.goal) };
}

/** A rough difficulty estimate for a hand-made course, 0..1. */
export function courseDifficulty(c: CourseSpec, scale: number): number {
  let rough = 0;
  let n = 0;
  for (const l of c.terrain) {
    for (let i = 0; i + 1 < l.points.length; i++) {
      const a = l.points[i];
      const b = l.points[i + 1];
      rough += Math.abs(b.y - a.y) / Math.max(0.2, Math.abs(b.x - a.x));
      n++;
    }
  }
  const gaps = Math.max(0, c.terrain.length - 1) * 0.15;
  return clamp((n ? rough / n : 0) * 1.6 / Math.max(0.3, scale) + gaps, 0, 1);
}

// ------------------------------------------------------------------ learning curve

/** How good the champion is at a generation, 0..1 (robot-dependent pace). */
export function skillAt(robot: RobotSpec, cfg: TrainConfig, generation: number): number {
  const driven = robot.joints.filter((j) => j.motor.type !== "passive").length;
  const wheeled = robot.joints.some((j) => j.motor.type === "spin");
  const tau = (wheeled ? 40 : 70 + 25 * driven) * Math.sqrt(512 / Math.max(32, cfg.population));
  return clamp(1 - Math.exp(-generation / tau), 0, 0.995);
}

/** Probability-like completion of a course of difficulty d at skill s. */
export function completionChance(s: number, d: number, gapPenalty = 0): number {
  return sigmoid((s - 0.85 * d - 0.28 - gapPenalty) * 9);
}

export interface Outcome {
  result: EpisodeResult;
  fitness: number;
  /** Seconds of movement before the robot stopped making progress. */
  moveSecs: number;
  speed: number;
}

/** Episode time limit (train.rs): time to cover the course at `min_avg_speed` × the reference speed, capped. */
export function episodeLimit(cfg: TrainConfig, scale: number, dist: number): number {
  if (!(cfg.min_avg_speed > 0)) return cfg.max_episode_secs;
  const speed = cfg.min_avg_speed * 2 * Math.sqrt(GRAVITY * scale);
  return Math.max(5, Math.min(cfg.max_episode_secs, dist / speed));
}

/** Deterministic episode outcome: same inputs, same result (so evals match replays). */
export function episodeOutcome(robot: RobotSpec, cfg: TrainConfig, skill: number, course: CourseSpec, difficulty: number, memberSeed: number, unseen: boolean): Outcome {
  const r = rng(hash("ep", course.id, course.goal.x, skill.toFixed(4), memberSeed));
  const scale = robotScale(robot);
  const dist = Math.abs(course.goal.x - course.start.x) || 1;
  const chance = completionChance(skill, difficulty, unseen ? 0.06 : 0);
  const roll = r();
  const reached = roll < chance && skill > 0.12;
  const fragile = robot.parts.some((p) => p.fragile);
  let progress = reached ? 1 : clamp(0.05 + skill * 0.9 * (0.4 + 0.6 * chance) + gauss(r) * 0.08 - difficulty * 0.15, 0.01, 0.97);
  if (skill < 0.05) progress = clamp(0.01 + r() * 0.06, 0, 1);
  const speed = scale * (0.35 + 1.25 * skill) * (0.85 + 0.3 * r());
  const moveSecs = (progress * dist) / speed;
  let end: EndReason = "reached";
  let secs = moveSecs;
  if (!reached) {
    const q = r();
    if (fragile && q < 0.55) {
      end = "fell";
      secs = moveSecs + 0.8;
    } else if (q < 0.9 || course.terrain.length < 2) {
      // Out of bounds (falling into a gap) only where there is a gap.
      end = "stalled";
      secs = moveSecs + 3;
    } else {
      end = "out_of_bounds";
      secs = moveSecs + 1;
    }
  }
  const limit = episodeLimit(cfg, scale, dist);
  if (secs >= limit) {
    secs = limit;
    if (!reached) end = "time_up";
  }
  const effort = clamp(0.25 + 0.3 * (1 - skill) + r() * 0.1, 0, 1);
  const f = cfg.fitness;
  // Gait quality (0 = ideal): clumsy early, cleaner as skill grows.
  const posture = clamp(0.55 * (1 - skill) + 0.05 + gauss(r) * 0.04, 0, 1);
  const slip = clamp(0.35 * (1 - skill) + 0.03 + gauss(r) * 0.03, 0, 1);
  const action_change = clamp(0.3 * (1 - skill) + 0.04 + gauss(r) * 0.02, 0, 1);
  const earned = progress + (reached ? f.finish_bonus + f.speed_bonus * (1 - secs / limit) : 0);
  const fitness =
    earned / (1 + f.posture_penalty * posture + f.slip_penalty * slip + f.smoothness_penalty * action_change) - f.effort_penalty * effort - (end === "fell" ? f.fall_penalty : 0);
  const finalX = course.start.x + Math.sign(course.goal.x - course.start.x || 1) * progress * dist;
  return { result: { end, reached, progress, secs, effort, final_x: finalX, final_y: course.goal.y, posture, slip, action_change }, fitness, moveSecs: Math.min(moveSecs, secs), speed };
}

// ------------------------------------------------------------------ brain

export function brainParams(cfg: TrainConfig, layout: IoLayout, runSeed: number, skill: number): number[] {
  const sizes = [layout.inputs.length, ...cfg.brain.hidden, layout.outputs.length];
  const r = rng(hash("brain", runSeed));
  const out: number[] = [];
  const sharp = 0.5 + 1.6 * skill;
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nIn = sizes[l];
    const nOut = sizes[l + 1];
    const k = 1 / Math.sqrt(nIn);
    for (let i = 0; i < nIn * nOut; i++) {
      // A few strong pathways emerge as skill grows.
      const g = gauss(r);
      out.push(g * k * (Math.abs(g) > 1.6 ? sharp * 1.5 : sharp * 0.6));
    }
    for (let i = 0; i < nOut; i++) out.push(gauss(r) * 0.1);
  }
  return out;
}

function forward(params: number[], sizes: number[], input: Float32Array, out: Float32Array): void {
  // Writes every layer's activations, inputs first, into out.
  out.set(input, 0);
  let o = 0;
  let inOff = 0;
  let outOff = sizes[0];
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nIn = sizes[l];
    const nOut = sizes[l + 1];
    for (let j = 0; j < nOut; j++) {
      let acc = params[o + nIn * nOut + j];
      for (let i = 0; i < nIn; i++) acc += params[o + j * nIn + i] * out[inOff + i];
      out[outOff + j] = Math.tanh(acc);
    }
    o += nIn * nOut + nOut;
    inOff = outOff;
    outOff += nOut;
  }
}

// ------------------------------------------------------------------ kinematics

interface Tf {
  x: number;
  y: number;
  a: number;
}

const rot = (p: Vec2, a: number): Vec2 => ({ x: p.x * Math.cos(a) - p.y * Math.sin(a), y: p.x * Math.sin(a) + p.y * Math.cos(a) });

function shapeExtremes(s: PartShape): Array<{ p: Vec2; r: number }> {
  return s.type === "capsule" ? [{ p: s.a, r: s.radius }, { p: s.b, r: s.radius }] : [{ p: s.center, r: s.radius }];
}

/** Traversal order from the core: [joint, parent part id, child part id]. */
function jointTree(robot: RobotSpec): Array<{ j: JointSpec; parent: number; child: number; sign: number }> {
  const seen = new Set<number>([robot.core]);
  const order: Array<{ j: JointSpec; parent: number; child: number; sign: number }> = [];
  let grew = true;
  while (grew) {
    grew = false;
    for (const j of robot.joints) {
      if (seen.has(j.a) && !seen.has(j.b)) {
        order.push({ j, parent: j.a, child: j.b, sign: 1 });
        seen.add(j.b);
        grew = true;
      } else if (seen.has(j.b) && !seen.has(j.a)) {
        order.push({ j, parent: j.b, child: j.a, sign: -1 });
        seen.add(j.a);
        grew = true;
      }
    }
  }
  return order;
}

/** Ray vs. terrain: distance to the first hit within range, or null. */
function rayHit(lines: Vec2[][], o: Vec2, dir: Vec2, range: number): number | null {
  let best: number | null = null;
  for (const pts of lines) {
    for (let i = 0; i + 1 < pts.length; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const ex = b.x - a.x;
      const ey = b.y - a.y;
      const den = dir.x * ey - dir.y * ex;
      if (Math.abs(den) < 1e-9) continue;
      const t = ((a.x - o.x) * ey - (a.y - o.y) * ex) / den;
      const u = ((a.x - o.x) * dir.y - (a.y - o.y) * dir.x) / den;
      if (t >= 0 && t <= range && u >= 0 && u <= 1 && (best === null || t < best)) best = t;
    }
  }
  return best;
}

export interface SynthRobot {
  skill: number;
  memberSeed: number;
}

export interface SynthReplay {
  nFrames: number;
  extra: number;
  data: Float32Array;
  robots: ReplayRobotInfo[];
  brain: BrainSnapshot | null;
  mirrored: boolean;
  fps: number;
}

/**
 * Build a replay of `members` on `course` (as authored). Member 0 is the
 * champion; when `champion` is set it alone is simulated with activations.
 */
export function synthReplay(opts: {
  robot: RobotSpec;
  cfg: TrainConfig;
  layout: IoLayout;
  runSeed: number;
  course: CourseSpec;
  difficulty: number;
  members: SynthRobot[];
  champion: boolean;
  unseen: boolean;
  /** Each member's own body (a run that tunes its body); default: `robot` for all. */
  bodies?: RobotSpec[];
}): SynthReplay {
  const { cfg, layout, course } = opts;
  const design = opts.robot;
  const mirrored = course.goal.x < course.start.x;
  const canon = mirrored ? mirrorCourse(course) : course;
  const lines = canon.terrain.map((l) => l.points);
  // Champions at 60 fps; swarms at 30 (as the real server records them).
  const fps = opts.champion ? 60 : 30;
  const nParts = design.parts.length;
  // Terrain and observation scales stay the design's (as on the server).
  const scale = robotScale(design);
  const partIndex = new Map<number, number>();
  design.parts.forEach((p, i) => partIndex.set(p.id, i));
  const coreIdx = partIndex.get(design.core) ?? 0;

  const outcomes = opts.members.map((m) => episodeOutcome(design, cfg, m.skill, canon, opts.difficulty, m.memberSeed, opts.unseen));
  const framesOf = outcomes.map((o) => Math.max(2, Math.ceil(o.result.secs * fps) + 1));
  const nFrames = Math.max(...framesOf);
  const sizes = [layout.inputs.length, ...cfg.brain.hidden, layout.outputs.length];
  const extra = opts.champion ? sizes.reduce((a, b) => a + b, 0) : 0;
  const stride = 3 * nParts + extra;
  const data = new Float32Array(opts.members.length * nFrames * stride);
  const params = opts.champion ? brainParams(cfg, layout, opts.runSeed, opts.members[0].skill) : [];
  const input = new Float32Array(sizes[0]);
  const acts = new Float32Array(extra);
  const speedRef = 2 * Math.sqrt(GRAVITY * scale);

  opts.members.forEach((m, ri) => {
    const robot = opts.bodies?.[ri] ?? design;
    const rest = robotBounds(robot);
    const restCx = (rest.minX + rest.maxX) / 2;
    const tree = jointTree(robot);
    const lowestRest = rest.minY;
    const o = outcomes[ri];
    const r = rng(hash("motion", m.memberSeed, m.skill.toFixed(4)));
    const phases = robot.joints.map((_, k) => (k % 2) * Math.PI + (r() - 0.5) * (1 - m.skill) * 2);
    const freq = 0.8 + 1.4 * m.skill + r() * 0.3;
    const travel = o.result.progress * Math.abs(canon.goal.x - canon.start.x);
    const valid = framesOf[ri];
    const tfs: Tf[] = robot.parts.map(() => ({ x: 0, y: 0, a: 0 }));
    let prevY: number | null = null;
    let prevCoreA = 0;
    let prevX = 0;
    let prevQ = robot.joints.map(() => 0);
    let jitter = robot.joints.map(() => 0);
    for (let f = 0; f < nFrames; f++) {
      const base = (ri * nFrames + f) * stride;
      if (f >= valid) {
        data.copyWithin(base, base - stride, base);
        continue;
      }
      const t = f / fps;
      const moving = Math.min(1, t / Math.max(0.01, o.moveSecs));
      const ease = moving < 1 ? moving * (0.92 + 0.08 * Math.sin(t * freq * 2 * Math.PI)) : 1;
      const dx = travel * ease;
      const X = canon.start.x - restCx + dx;
      const groundHere = groundAt(lines, X + restCx) ?? (prevY ?? canon.start.y);
      const slope = ((groundAt(lines, X + restCx + 0.2 * scale) ?? groundHere) - groundHere) / (0.2 * scale);
      // Body angle: follow slope, wobble while unskilled, topple when falling.
      let coreA = Math.atan(slope) * 0.7 + Math.sin(t * 3.1 + m.memberSeed) * 0.12 * (1 - m.skill);
      if (o.result.end === "fell") {
        const fallStart = o.moveSecs;
        if (t > fallStart) coreA += -Math.min(1, (t - fallStart) / 0.7) * 1.4;
      }
      // Joint angles.
      const q = robot.joints.map((j, k) => {
        if (!j.limits) return 0; // set during forward kinematics
        const lim = j.limits;
        const amp = ((lim.max - lim.min) / 2) * (0.25 + 0.6 * m.skill) * (moving < 1 ? 1 : 0.3);
        const centre = ((lim.max + lim.min) / 2) * 0.4;
        jitter[k] = jitter[k] * 0.9 + (r() - 0.5) * 0.25 * (1 - m.skill);
        const v = centre + amp * Math.sin(2 * Math.PI * freq * t + phases[k]) + jitter[k] * (lim.max - lim.min);
        return clamp(v, lim.min, lim.max);
      });
      // Forward kinematics with the core at the origin.
      tfs[coreIdx] = { x: 0, y: 0, a: coreA };
      for (const e of tree) {
        const pi = partIndex.get(e.parent);
        const ci = partIndex.get(e.child);
        if (pi === undefined || ci === undefined) continue;
        const P = tfs[pi];
        const k = robot.joints.indexOf(e.j);
        if (!e.j.limits) {
          // Free joints: wheels roll with the ground, anything else sways.
          const sh = robot.parts[ci].shape;
          const childA = sh.type === "circle" ? -dx / sh.radius : P.a + Math.sin(t * 2 + k) * 0.3;
          q[k] = e.sign * (childA - P.a);
        }
        const a = P.a + e.sign * q[k];
        const w = rot(e.j.anchor, P.a);
        const wc = rot(e.j.anchor, a);
        tfs[ci] = { x: P.x + w.x - wc.x, y: P.y + w.y - wc.y, a };
      }
      // Rest the lowest point on the ground below it.
      let lift = -Infinity;
      for (let i = 0; i < nParts; i++) {
        for (const ex of shapeExtremes(robot.parts[i].shape)) {
          const p = rot(ex.p, tfs[i].a);
          const wx = X + tfs[i].x + p.x;
          const g = groundAt(lines, wx);
          if (g === null) continue;
          lift = Math.max(lift, g - (tfs[i].y + p.y - ex.r));
        }
      }
      let Y: number = Number.isFinite(lift) ? lift + 0.005 : (prevY ?? canon.start.y - lowestRest) - 0.05;
      if (o.result.end === "out_of_bounds" && t > o.moveSecs) Y = (prevY ?? Y) - 9.81 * (t - o.moveSecs) * (1 / fps) * 6;
      for (let i = 0; i < nParts; i++) {
        data[base + 3 * i] = X + tfs[i].x;
        data[base + 3 * i + 1] = Y + tfs[i].y;
        data[base + 3 * i + 2] = tfs[i].a;
      }
      if (opts.champion) {
        const coreX = X + tfs[coreIdx].x;
        const coreY = Y + tfs[coreIdx].y;
        const gdx = canon.goal.x - coreX;
        const gdy = canon.goal.y - coreY;
        const gd = Math.hypot(gdx, gdy) || 1;
        let n = 0;
        const put = (v: number) => (input[n++] = clamp(v, -3, 3));
        put(Math.sin(coreA));
        put(Math.cos(coreA));
        put(((coreA - prevCoreA) * fps) / ANGULAR_SPEED_REF);
        put(((coreX - prevX) * fps) / speedRef);
        put(prevY === null ? 0 : ((Y - prevY) * fps) / speedRef);
        put(gdx / gd);
        put(gdy / gd);
        put(Math.min(1, gd / (GOAL_DIST_SCALES * scale)));
        if (cfg.brain.clock_hz > 0) {
          put(Math.sin(2 * Math.PI * cfg.brain.clock_hz * t));
          put(Math.cos(2 * Math.PI * cfg.brain.clock_hz * t));
        }
        robot.joints.forEach((j, k) => {
          const speed = ((q[k] - prevQ[k]) * fps) / ANGULAR_SPEED_REF;
          if (j.limits) {
            const v = q[k] >= 0 ? q[k] / Math.max(1e-6, j.limits.max) : -q[k] / Math.min(-1e-6, j.limits.min);
            put(v);
            put(speed);
          } else {
            put(Math.sin(q[k]));
            put(Math.cos(q[k]));
            put(speed);
          }
        });
        for (const s of robot.sensors) {
          const i = partIndex.get(s.part) ?? 0;
          if (s.type === "rangefinder") {
            const p = rot(s.origin, tfs[i].a);
            const o2 = { x: X + tfs[i].x + p.x, y: Y + tfs[i].y + p.y };
            const ang = s.angle + tfs[i].a;
            const hit = rayHit(lines, o2, { x: Math.cos(ang), y: Math.sin(ang) }, s.range);
            put(hit === null ? 0 : 1 - hit / s.range);
          } else {
            let touch = 0;
            for (const ex of shapeExtremes(robot.parts[i].shape)) {
              const p = rot(ex.p, tfs[i].a);
              const g = groundAt(lines, X + tfs[i].x + p.x);
              if (g !== null && Y + tfs[i].y + p.y - ex.r - g < 0.03 * scale) touch = 1;
            }
            put(touch);
          }
        }
        forward(params, sizes, input, acts);
        data.set(acts, base + 3 * nParts);
      }
      prevY = Y;
      prevCoreA = coreA;
      prevX = X + tfs[coreIdx].x;
      prevQ = q;
    }
  });

  return {
    nFrames,
    extra,
    data,
    robots: outcomes.map((o, i) => ({ frames: framesOf[i], result: o.result, fitness: o.fitness })),
    brain: opts.champion ? { spec: cfg.brain, layout, params } : null,
    mirrored,
    fps,
  };
}
