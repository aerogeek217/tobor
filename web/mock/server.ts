// Mock Tobor server for developing the Train workspace without the Rust
// backend. Implements the REST + WebSocket protocol of
// crates/model/src/protocol.rs closely enough to exercise every Train
// feature with believable, deterministic data.
//
//   npm run mock                      # port 7727
//   TOBOR_MOCK_PORT=7730 npm run mock
//   TOBOR_MOCK_GEN_MS=150 npm run mock    # faster generations (default 400 ms)
//   TOBOR_MOCK_EMPTY=1 npm run mock       # start with no runs (empty state)
//   curl -X POST http://127.0.0.1:7727/api/__drop-sockets   # test reconnects
//
// Then: TOBOR_BACKEND=http://127.0.0.1:7727 npm run dev -- --port 7728
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import type {
  AdoptRequest,
  AdoptResponse,
  BodySearchConfig,
  BodySearchSummary,
  BodyVariant,
  SearchDetail,
  SearchInfo,
  SearchSettings,
  StructureChange,
  CourseScore,
  SetScore,
  BodyPlanRequest,
  BodyTuning,
  ClientMsg,
  CourseRef,
  CourseSpec,
  EvalStats,
  GenStats,
  Issue,
  RobotSpec,
  RunDetail,
  RunSummary,
  ServerMsg,
  TrainConfig,
} from "../src/api/types";
import { PROTOCOL_VERSION, STATIC_TERRAIN_FEATURES, TRAJ_KIND_PLAYGROUND, TRAJ_KIND_REPLAY } from "../src/api/types";
import { validateCourse } from "../src/model/validate";
import { withMovers } from "../src/model/movers";
import { restPoseAt } from "../src/render/drawRobot";
import { robotBounds } from "../src/model/robot";
import { encodeTrajectory } from "../src/api/trajectory";
import { ioLayout } from "../src/model/layout";
import { robotScale } from "../src/model/robot";
import { acceptWebSocket, type MockSocket } from "./wsServer";
import { bodyStats, estimateBodyPlan, FALLBACK_BODY_DEFAULTS, MAX_BODY_BUDGET, MAX_BODY_RANGE } from "../src/model/body";
import { mutate } from "./structure";
import { madeFrom } from "../src/workspaces/train/searchModel";
import { fixedChanges, sameValue } from "../src/workspaces/train/settingsChange";
import { MAX_TEST_COURSES } from "../src/workspaces/train/configForm";
import { tunedRun, type TunedRun } from "./morph";
import { copyReinforcement, FALLBACK_REINFORCEMENT_DEFAULTS, learnerKind, reinforcementOf, validateReinforcement } from "../src/model/learner";
import { completionChance, courseDifficulty, episodeOutcome, generateCourse, hash, mirrorCourse, MockMovers, rng, skillAt, synthReplay } from "./sim";

const PORT = Number(process.env.TOBOR_MOCK_PORT ?? 7727);
const GEN_MS = Number(process.env.TOBOR_MOCK_GEN_MS ?? 400);
const START_EMPTY = process.env.TOBOR_MOCK_EMPTY === "1";
/** Simulated wall-clock seconds per generation (so elapsed times look real). */
const SIM_SECS_PER_GEN = 3.2;

const presetsDir = fileURLToPath(new URL("../../presets/", import.meta.url));
const loadDir = <T>(sub: string): T[] =>
  readdirSync(join(presetsDir, sub))
    .filter((f) => f.endsWith(".json"))
    .map((f) => JSON.parse(readFileSync(join(presetsDir, sub, f), "utf8")) as T);

const robots = new Map<string, RobotSpec>(loadDir<RobotSpec>("robots").map((r) => [r.id, r]));
// Starter courses saved before moving parts existed have no `movers` (serde default: none).
const courses = new Map<string, CourseSpec>(loadDir<CourseSpec>("courses").map((c) => [c.id, withMovers(c)]));

const DEFAULTS: TrainConfig = {
  seed: 1,
  brain: { hidden: [32, 32], clock_hz: 1.5 },
  population: 256,
  sigma: 0.08,
  learning_rate: 0.02,
  weight_decay: 0.002,
  courses_per_gen: 6,
  terrain: { features: STATIC_TERRAIN_FEATURES.slice(), course_length_scales: 15, start_difficulty: 0, max_difficulty: 1, auto_curriculum: true },
  use_library_courses: true,
  // null = the courses whose role is "train" (the client always sends a list).
  practice_courses: null,
  test_courses: null,
  max_episode_secs: 120,
  min_avg_speed: 0.05,
  fitness: { finish_bonus: 1, speed_bonus: 0.5, effort_penalty: 0.05, fall_penalty: 0.1, posture_penalty: 4, slip_penalty: 2, smoothness_penalty: 1 },
  randomization: { motor_strength: 0.1, friction: 0.2, sensor_noise: 0.02 },
  body: null,
  learner: { type: "evolution" },
  eval_every: 10,
  eval_tries: 5,
  fixed_test_courses: true,
  checkpoint_every: 10,
};

/** `ReinforcementConfig::default()` (GET /api/reinforcement-defaults). */
const REINFORCEMENT_DEFAULTS = copyReinforcement(FALLBACK_REINFORCEMENT_DEFAULTS);

/** `BodyTuning::default()` (GET /api/body-defaults). */
const BODY_DEFAULTS: BodyTuning = JSON.parse(JSON.stringify(FALLBACK_BODY_DEFAULTS)) as BodyTuning;

// ------------------------------------------------------------------ runs

interface Run {
  detail: RunDetail;
  seed: number;
  difficulty: number;
  /** Rolling champion completion for the curriculum. */
  recent: number[];
  /** Body tuning (null for a fixed body): bodies per generation and variation. */
  tuned: TunedRun | null;
  /** A session from before tries existed: one try, written with `tries` 0. */
  legacy?: boolean;
  /** A body a search changed: how much better or worse it learns than the design (added to the skill). */
  bias?: number;
  /**
   * A body of a search whose new settings wait for the end of the round in
   * progress: the settings it still trains with (`detail.config` already
   * reports the new ones, as the contract says).
   */
  inForce?: TrainConfig;
}

const runs = new Map<string, Run>();
const clients = new Set<MockSocket>();
let timer: ReturnType<typeof setInterval> | null = null;

const broadcast = (m: ServerMsg) => {
  const s = JSON.stringify(m);
  for (const c of clients) c.sendText(s);
};

/** The ordinary run training or paused (a body search's runs are trained by their search). */
const activeRun = (): Run | undefined => [...runs.values()].find((r) => !r.detail.summary.search && r.detail.summary.status !== "stopped");

/** The settings a run trains with now: its own, or for a body of a search with a change pending, those it began the round with. */
const trainCfg = (run: Run): TrainConfig => run.inForce ?? run.detail.config;

/** A run's skill at a generation: the mock's learning curve, shifted for a body a search changed. */
const skillOf = (run: Run, g: number): number => Math.max(0, Math.min(0.995, skillAt(run.detail.robot, trainCfg(run), g) + (run.bias ?? 0)));

/** The saved courses a session practises on (protocol: `practice_courses`, else role "train"). */
function practiceIds(cfg: TrainConfig): string[] {
  if (cfg.practice_courses) return cfg.practice_courses.filter((id) => courses.has(id));
  return cfg.use_library_courses ? [...courses.values()].filter((c) => c.role === "train").map((c) => c.id) : [];
}

/** Tested: every saved course the session does not practise on, of those `test_courses` names (null: all of them). */
function heldOutCourses(cfg: TrainConfig): CourseSpec[] {
  const p = new Set(practiceIds(cfg));
  const named = cfg.test_courses ?? null;
  return [...courses.values()].filter((c) => !p.has(c.id) && (named === null || named.includes(c.id)));
}

/** The robot's body without its name, to tell whether a session still matches it. */
const bodyKey = (r: RobotSpec) => JSON.stringify({ ...r, name: "" });

/** `robot_current`: recomputed whenever the library robot changes (and broadcast). */
function refreshRobotCurrent(robotId: string) {
  const lib = robots.get(robotId);
  for (const run of runs.values()) {
    if (run.detail.summary.robot_id !== robotId) continue;
    const current = !!lib && bodyKey(lib) === bodyKey(run.detail.robot);
    if (current !== run.detail.summary.robot_current) {
      run.detail.summary = { ...run.detail.summary, robot_current: current };
      broadcast({ type: "run_update", run: run.detail.summary });
    }
  }
}

function newRun(robot: RobotSpec, config: TrainConfig, createdAt = Date.now() / 1000): Run {
  const id = `run-${robot.id}-${Math.floor(createdAt).toString(36)}${Math.floor(Math.random() * 1296).toString(36)}`;
  const layout = ioLayout(robot, config.brain);
  const seed = hash(id);
  return {
    seed,
    tuned: tunedRun(robot, config.body, seed),
    difficulty: config.terrain.start_difficulty,
    recent: [],
    detail: {
      summary: {
        id,
        robot_id: robot.id,
        robot_name: robot.name,
        status: "running",
        generation: 0,
        created_at: createdAt,
        elapsed_secs: 0,
        difficulty: config.terrain.start_difficulty,
        last_checkpoint: null,
        validation_completion: null,
        test_completion: null,
        champion_completion: null,
        robot_current: true,
        tunes_body: config.body !== null,
        learner: learnerKind(config.learner),
        search: null,
        benchmark: null,
        settings_changes: 0,
      },
      config,
      robot: JSON.parse(JSON.stringify(robot)) as RobotSpec,
      body: null,
      layout,
      gens: [],
      evals: [],
      checkpoints: [],
      config_changes: [],
    },
  };
}

/** Generation 0: the untrained brain is evaluated and checkpointed before training starts. */
function initRun(run: Run): void {
  const d = run.detail;
  d.checkpoints.push(0);
  const ev = evaluate(run, 0);
  d.evals.push(ev);
  d.summary = { ...d.summary, last_checkpoint: 0, validation_completion: ev.validation_trained.completion, test_completion: ev.test ? ev.test.completion : null, benchmark: ev.benchmark ? ev.benchmark.completion : d.summary.benchmark };
}

/** Advance a run by one generation; returns the messages to broadcast. */
function step(run: Run): ServerMsg[] {
  const d = run.detail;
  const cfg = trainCfg(run);
  // Generation numbers count generations completed (train.rs): the first GenStats is 1.
  const g = d.summary.generation + 1;
  const r = rng(hash(run.seed, g));
  const noise = () => (r() - 0.5) * 2;
  const skill = skillOf(run, g);
  const diff = run.difficulty;
  const comp = Math.max(0, Math.min(1, completionChance(skill, diff) + noise() * 0.12));
  // Each generation's courses: the generated ones plus every practised saved course.
  const perGen = Math.max(1, cfg.courses_per_gen + practiceIds(cfg).length);
  let champComp = Math.round(comp * perGen) / perGen;
  if (cfg.courses_per_gen === 0) {
    // Saved courses only: the champion's completion is exactly its practice-course results.
    const ids = practiceIds(cfg);
    const scale = robotScale(d.robot);
    const done = ids.filter((id) => {
      const c = courses.get(id)!;
      return episodeOutcome(d.robot, cfg, Math.min(0.995, skill * 1.25 + 0.05), c, courseDifficulty(c, scale) * 0.7, 0, false).result.reached;
    }).length;
    champComp = ids.length ? done / ids.length : 0;
  }
  const progress = Math.min(1, 0.06 + skill * 0.85 - diff * 0.2 + noise() * 0.04);
  // Same shape as the real fitness: earned ÷ gait penalties − effort.
  const gaitDiv = 1 + cfg.fitness.posture_penalty * 0.5 * (1 - skill) + cfg.fitness.slip_penalty * 0.3 * (1 - skill) + cfg.fitness.smoothness_penalty * 0.25 * (1 - skill);
  const champFit = (progress + champComp * (cfg.fitness.finish_bonus + cfg.fitness.speed_bonus * 0.4 * skill)) / gaitDiv - cfg.fitness.effort_penalty * 0.4;
  const sps = 405_000 + noise() * 30_000;
  // Step by step (train.rs, `Learner::Reinforcement`): the generation's
  // statistics are over its `attempts` nudged attempts. The nudged brain does
  // a little worse than the brain without nudges on average, the luckiest
  // attempt better; the spread narrows as the nudges are learned smaller.
  const rl = reinforcementOf(cfg.learner);
  if (rl) {
    const spread = 0.35 * (1 - skill) + 0.08;
    const stats: GenStats = {
      run_id: d.summary.id,
      generation: g,
      elapsed_secs: d.summary.elapsed_secs + SIM_SECS_PER_GEN * (0.9 + 0.2 * r()),
      fitness_best: champFit + spread + Math.abs(noise()) * 0.08,
      fitness_mean: champFit - spread * 0.6 + noise() * 0.03,
      fitness_median: champFit - spread * 0.5 + noise() * 0.03,
      champion_fitness: champFit,
      champion_completion: champComp,
      population_completion: Math.max(0, Math.min(1, comp * (0.75 + 0.2 * skill) + noise() * 0.04)),
      difficulty: diff,
      episodes: rl.attempts,
      sim_steps: sps * SIM_SECS_PER_GEN,
      steps_per_sec: sps,
      sim_secs: rl.attempts * (4 + 8 * skill) * (0.9 + 0.2 * r()),
    };
    return finishStep(run, stats, champComp);
  }
  const stats: GenStats = {
    run_id: d.summary.id,
    generation: g,
    elapsed_secs: d.summary.elapsed_secs + SIM_SECS_PER_GEN * (0.9 + 0.2 * r()),
    fitness_best: champFit * 1.12 + 0.08 + Math.abs(noise()) * 0.1,
    fitness_mean: champFit * 0.55 + noise() * 0.03,
    fitness_median: champFit * 0.5 + noise() * 0.03,
    champion_fitness: champFit,
    champion_completion: champComp,
    population_completion: Math.max(0, comp * 0.55 + noise() * 0.05),
    difficulty: diff,
    episodes: cfg.population * perGen,
    sim_steps: sps * SIM_SECS_PER_GEN,
    steps_per_sec: sps,
    // Every attempt's simulated seconds: population × courses × ~4–12 s each.
    sim_secs: cfg.population * perGen * (4 + 8 * skill) * (0.9 + 0.2 * r()),
  };
  return finishStep(run, stats, champComp);
}

/** Record a generation's statistics: curriculum, checkpoints and evaluations. */
function finishStep(run: Run, stats: GenStats, champComp: number): ServerMsg[] {
  const d = run.detail;
  const cfg = trainCfg(run);
  const g = stats.generation;
  const diff = stats.difficulty;
  d.gens.push(stats);
  d.summary = { ...d.summary, generation: g, elapsed_secs: stats.elapsed_secs, difficulty: diff, champion_completion: champComp };
  const out: ServerMsg[] = [{ type: "gen", stats }];

  // Curriculum.
  run.recent.push(champComp);
  if (run.recent.length > 6) run.recent.shift();
  // Practising on saved courses only: no generated terrain, so the difficulty stays put.
  if (cfg.courses_per_gen > 0 && cfg.terrain.auto_curriculum && run.recent.length >= 6 && run.recent.reduce((a, b) => a + b, 0) / run.recent.length > 0.7) {
    run.difficulty = Math.min(cfg.terrain.max_difficulty, run.difficulty + 0.04);
    run.recent = [];
  }

  let changed = false;
  if (g % cfg.checkpoint_every === 0) {
    d.checkpoints.push(g);
    d.summary.last_checkpoint = g;
    changed = true;
  }
  if (g % cfg.eval_every === 0) {
    const ev = evaluate(run, g);
    d.evals.push(ev);
    d.summary.validation_completion = ev.validation_trained.completion;
    if (ev.benchmark) d.summary.benchmark = ev.benchmark.completion;
    d.summary.test_completion = ev.test ? ev.test.completion : null;
    out.push({ type: "eval", stats: ev });
    changed = true;
  }
  if (changed) out.push({ type: "run_update", run: d.summary });
  return out;
}

function evaluate(run: Run, g: number, triesOverride?: number): EvalStats {
  const d = run.detail;
  const cfg = trainCfg(run);
  const skill = skillOf(run, g);
  const scale = robotScale(d.robot);
  const maxD = cfg.terrain.max_difficulty;
  // A fixed validation set of 32 courses spread over [0, max_difficulty], like the server.
  const n = 32;
  // Tries per course (`TrainConfig::eval_tries`): the first is the plain one
  // (what a replay shows), the others varied. A legacy session made one try
  // and wrote `tries` 0 with no split, like a history from before tries.
  const T = run.legacy ? 1 : Math.max(1, Math.min(16, Math.round(triesOverride ?? cfg.eval_tries ?? 1)));
  const recorded = run.legacy ? 0 : T;
  const tryCourse = (c: CourseSpec, sk: number, difficulty: number, unseen: boolean) => {
    const outs = Array.from({ length: T }, (_, k) => episodeOutcome(d.robot, cfg, sk, c, difficulty, k === 0 ? 0 : 7000 + k, unseen));
    return { plain: outs[0].result, finished: outs.filter((o) => o.result.reached).length, progress: outs.reduce((a, o) => a + o.result.progress, 0) / T };
  };
  const results: Array<{ difficulty: number; finished: number; progress: number }> = [];
  for (let i = 0; i < n; i++) {
    const difficulty = (maxD * i) / (n - 1);
    const c = generateCourse({ seed: 900_000 + i, difficulty, scale, length: cfg.terrain.course_length_scales * scale, features: cfg.terrain.features });
    // Practising saved courses only teaches little about terrain in general.
    const t = tryCourse(c, cfg.courses_per_gen > 0 ? skill : skill * 0.45, difficulty, true);
    results.push({ difficulty, finished: t.finished, progress: t.progress });
  }
  const frac = (xs: Array<{ finished: number }>, f: (x: { finished: number }) => boolean) => (xs.length ? xs.filter(f).length / xs.length : 0);
  const score = (xs: Array<{ finished: number; progress: number }>): SetScore => ({
    n: xs.length,
    completion: xs.length ? xs.reduce((a, x) => a + x.finished / T, 0) / xs.length : 0,
    progress: xs.length ? xs.reduce((a, x) => a + x.progress, 0) / xs.length : 0,
    tries: recorded,
    always: run.legacy ? 0 : frac(xs, (x) => x.finished === T),
    ever: run.legacy ? 0 : frac(xs, (x) => x.finished > 0),
  });
  // Trained range: at or below the curriculum level, never fewer than the 4 easiest.
  let trained = results.filter((x) => x.difficulty <= run.difficulty + 1e-9);
  if (trained.length < 4) trained = results.slice(0, 4);
  // No generated terrain means no difficulty level: the trained range is the whole set.
  if (cfg.courses_per_gen === 0) trained = results;
  // Four equal bins over [0, max]; a boundary course belongs to the harder bin, max to the last.
  const bins = [0, 1, 2, 3].map((b) => score(results.filter((x) => Math.min(3, Math.floor((x.difficulty / (maxD || 1)) * 4 + 1e-9)) === b)));
  const courseScore = (c: CourseSpec, t: ReturnType<typeof tryCourse>): CourseScore => ({ course_id: c.id, name: c.name, difficulty: null, result: t.plain, tries: recorded, finished: run.legacy ? 0 : t.finished });
  const testTries = heldOutCourses(cfg).map((c) => ({ c, t: tryCourse(c, skill, courseDifficulty(c, scale), true) }));
  const tests = testTries.map(({ c, t }) => courseScore(c, t));
  // Practised saved courses: it gets good at these faster (they are not "unseen").
  const practice = practiceIds(cfg).map((id) => {
    const c = courses.get(id)!;
    return courseScore(c, tryCourse(c, Math.min(0.995, skill * 1.25 + 0.05), courseDifficulty(c, scale) * 0.7, false));
  });
  return {
    run_id: d.summary.id,
    generation: g,
    validation: score(results),
    validation_trained: score(trained),
    validation_bins: bins,
    test: testTries.length ? score(testTries.map(({ t }) => t)) : null,
    test_courses: tests,
    practice_courses: practice,
    body: run.tuned ? run.tuned.stats(g) : null,
    // The standard test: with fixed test courses, the standard terrain and 5 tries
    // the validation set is the standard test (train.rs); otherwise scored on its own.
    benchmark: cfg.fixed_test_courses && !run.legacy ? (isStandardTest(cfg, T) ? score(results) : benchmarkScore(run, g)) : null,
  };
}

/** `TerrainConfig::benchmark()` and `BENCHMARK_TRIES`: is this session's validation set the standard test? */
function isStandardTest(cfg: TrainConfig, tries: number): boolean {
  const t = cfg.terrain;
  return tries === 5 && t.course_length_scales === 15 && t.max_difficulty === 1 && t.features.length === STATIC_TERRAIN_FEATURES.length && STATIC_TERRAIN_FEATURES.every((f) => t.features.includes(f));
}

/** The standard test on its own: 32 fixed courses over difficulties 0 to 1 with the standard terrain, 5 tries each. */
function benchmarkScore(run: Run, g: number): SetScore {
  const d = run.detail;
  const cfg = trainCfg(run);
  const skill = skillOf(run, g) * (cfg.courses_per_gen > 0 ? 1 : 0.45);
  const scale = robotScale(d.robot);
  const xs = Array.from({ length: 32 }, (_, i) => {
    const difficulty = i / 31;
    const c = generateCourse({ seed: 900_000 + i, difficulty, scale, length: 15 * scale, features: STATIC_TERRAIN_FEATURES.slice() });
    const outs = Array.from({ length: 5 }, (_, k) => episodeOutcome(d.robot, cfg, skill, c, difficulty, k === 0 ? 0 : 7000 + k, true));
    return { finished: outs.filter((o) => o.result.reached).length, progress: outs.reduce((a, o) => a + o.result.progress, 0) / 5 };
  });
  return {
    n: 32,
    completion: xs.reduce((a, x) => a + x.finished / 5, 0) / 32,
    progress: xs.reduce((a, x) => a + x.progress, 0) / 32,
    tries: 5,
    always: xs.filter((x) => x.finished === 5).length / 32,
    ever: xs.filter((x) => x.finished > 0).length / 32,
  };
}

function ensureTimer() {
  if (timer) return;
  timer = setInterval(() => {
    // One thing trains at a time: a body search, or an ordinary run.
    const search = activeSearch();
    if (search) return searchTick(search);
    const run = activeRun();
    if (!run || run.detail.summary.status !== "running") return;
    for (const m of step(run)) broadcast(m);
  }, GEN_MS);
}

function setStatus(run: Run, status: RunSummary["status"]) {
  run.detail.summary = { ...run.detail.summary, status };
  broadcast({ type: "run_update", run: run.detail.summary });
}

/**
 * The newest champion body (`RunDetail::body`): the live champion while
 * training, else the last checkpoint's.
 */
function withBody(run: Run): RunDetail {
  const d = run.detail;
  if (!run.tuned) return { ...d, body: null };
  const g = d.summary.status === "stopped" ? (d.summary.last_checkpoint ?? 0) : d.summary.generation;
  return { ...d, body: run.tuned.body(g) };
}

// Seed: finished demo runs with history, so the list is not empty (one
// with a fixed body, one that tuned its body).
if (!START_EMPTY) {
  const rover = robots.get("rover");
  if (rover) {
    // From before tries existed: one try per course, histories with `tries` 0.
    const run = newRun(rover, { ...DEFAULTS, population: 256, eval_tries: 1, fixed_test_courses: false }, Date.now() / 1000 - 3 * 3600);
    run.detail.summary.id = "demo-rover";
    run.seed = hash("demo-rover");
    run.legacy = true;
    initRun(run);
    for (let i = 0; i < 360; i++) step(run);
    run.detail.summary.status = "stopped";
    runs.set(run.detail.summary.id, run);
  }
  const biped = robots.get("biped");
  if (biped) {
    // Scored with one try for its first 120 generations, then trained more
    // with 5: the older part of its chart has no band.
    const run = newRun(biped, { ...DEFAULTS, population: 256, eval_tries: 1, fixed_test_courses: false, body: { ...BODY_DEFAULTS, budget: { ...BODY_DEFAULTS.budget } } }, Date.now() / 1000 - 2 * 3600);
    run.detail.summary.id = "demo-biped-tuned";
    run.seed = hash("demo-biped-tuned");
    run.tuned = tunedRun(biped, run.detail.config.body, run.seed);
    initRun(run);
    for (let i = 0; i < 120; i++) step(run);
    run.detail.config = { ...run.detail.config, eval_tries: 5 };
    for (let i = 0; i < 120; i++) step(run);
    run.detail.summary.status = "stopped";
    runs.set(run.detail.summary.id, run);
  }
}

// A finished brain trained step by step, so both kinds are listed.
if (!START_EMPTY) {
  const walker = robots.get("walker");
  if (walker) {
    const run = newRun(walker, { ...DEFAULTS, learner: { type: "reinforcement", settings: copyReinforcement(REINFORCEMENT_DEFAULTS) } }, Date.now() / 1000 - 1 * 3600);
    run.detail.summary.id = "demo-walker-steps";
    run.seed = hash("demo-walker-steps");
    initRun(run);
    for (let i = 0; i < 200; i++) step(run);
    run.detail.summary.status = "stopped";
    runs.set(run.detail.summary.id, run);
  }
}

// ------------------------------------------------------------------ body searches
//
// crates/model/src/search.rs in miniature: every body is an ordinary run with
// `summary.search` set, trained one body after another up to the round's
// target, `start_generation + round × stage_generations`; then all living
// bodies are compared on the whole validation set with `tries` tries per
// course, the worst are retired and changed copies of better ones
// (mock/structure.ts) take their places, inheriting their parent's training
// age and level. Body 0 is the robot itself and its run is the robot's brain:
// a search on a robot with a brain continues that run (same id), one on a
// robot without a brain makes it. A stopped search can be reverted to a body
// (`revertSearch`): the bodies made from it are removed with their runs.
// With Body search off (`search_evolve`, `summary.evolving` false) a round
// trains and compares the living bodies, and none is retired or made.

const SEARCH_DEFAULTS: BodySearchConfig = {
  variants: 6,
  stage_generations: 50,
  grace: 2,
  tries: 9,
  changes: { grow: true, remove: true, split: true, copy_limb: true, wheels: false, sensors: true, resize: true },
  mirror: true,
  locked_parts: [],
  budget: { size: 1.2, mass: 1.2, power: 1.0 },
  max_new_parts: 4,
};

interface Search {
  info: SearchInfo;
  config: TrainConfig;
  design: RobotSpec;
  summary: BodySearchSummary;
  /** Body id → its run id and robot. */
  bodies: Map<number, { runId: string; robot: RobotSpec }>;
  rnd: () => number;
  /** Living bodies still to train in the current round, in order (empty = the round has not started). */
  queue: number[];
  /** Where the round in progress began (every living body had trained to it). */
  roundStart: number;
  /** A living body has trained in the round in progress. */
  trainedThisRound: boolean;
  /**
   * Settings changed while a body had trained in the round in progress: the
   * settings that round finishes with (`config` and `summary.config` already
   * report the new ones). Null when nothing waits.
   */
  pending: { train: TrainConfig; search: BodySearchConfig } | null;
}

const searches = new Map<string, Search>();

const activeSearch = (): Search | undefined => [...searches.values()].find((s) => s.info.status !== "stopped");

// One robot, one training (protocol.rs): a library robot has at most one brain
// (its run whose `search` is null or names body 0) and at most one body search.
const brainOf = (robotId: string): Run | undefined =>
  [...runs.values()].find((r) => r.detail.summary.robot_id === robotId && (!r.detail.summary.search || r.detail.summary.search.body === 0));
const searchOf = (robotId: string): Search | undefined => [...searches.values()].find((s) => s.info.robot_id === robotId);
const isActive = (status: RunSummary["status"]) => status !== "stopped";

/** Delete a search with the runs of all its bodies, body 0's (the robot's brain) included; adopted copies stay. */
function dropSearch(s: Search) {
  for (const b of s.bodies.values()) runs.delete(b.runId);
  searches.delete(s.info.id);
}

/** Discard: the search and its changed bodies go; body 0's run stays as the robot's brain, an ordinary run again. */
function discardSearch(s: Search) {
  const brain = runs.get(s.bodies.get(0)!.runId);
  for (const [id, b] of s.bodies) if (id !== 0) runs.delete(b.runId);
  searches.delete(s.info.id);
  if (brain) {
    brain.bias = 0;
    brain.detail.summary = { ...brain.detail.summary, search: null };
    broadcast({ type: "run_update", run: brain.detail.summary });
  }
}

function searchInfo(s: Search): SearchInfo {
  const lib = robots.get(s.design.id);
  return { ...s.info, robot_current: !!lib && bodyKey(lib) === bodyKey(s.design) };
}

function broadcastSearch(s: Search) {
  broadcast({ type: "search_update", search: searchInfo(s) });
}

/** How much better or worse a change makes a body learn, in the mock (drawn per child). */
function changeBias(changes: StructureChange[], rnd: () => number): number {
  const u = (lo: number, hi: number) => lo + (hi - lo) * rnd();
  let b = 0;
  for (const c of changes) {
    b +=
      c.type === "grow" ? u(-0.03, 0.06) : c.type === "remove" ? u(-0.12, 0.03) : c.type === "split" ? u(-0.05, 0.04) : c.type === "copy_limb" ? u(-0.07, 0.03) : c.type === "wheel" ? u(-0.08, 0.08) : c.type === "add_sensor" ? u(-0.02, 0.03) : c.type === "remove_sensor" ? u(-0.04, 0.01) : u(-0.04, 0.04);
  }
  return b;
}

/** The run of one body. A child starts at its parent's training age and level, with a checkpoint there so it can be replayed at once. */
function bodyRun(s: Search, body: number, robot: RobotSpec, parent: Run | null, bias: number): Run {
  const run = newRun(robot, s.config, s.info.created_at + body);
  run.detail.summary.id = `${s.info.id}-body${String(body).padStart(3, "0")}`;
  run.detail.summary.robot_id = s.design.id;
  run.detail.summary.robot_name = s.design.name;
  run.detail.summary.status = "stopped";
  run.detail.summary.robot_current = body === 0 && !!robots.get(s.design.id) && bodyKey(robots.get(s.design.id)!) === bodyKey(robot);
  run.detail.summary.search = { search: s.info.id, body };
  run.seed = hash(run.detail.summary.id);
  run.bias = bias;
  if (!parent) {
    initRun(run);
  } else {
    const g = parent.detail.summary.generation;
    run.difficulty = parent.difficulty;
    run.detail.summary.generation = g;
    run.detail.summary.difficulty = parent.difficulty;
    run.detail.checkpoints.push(g);
    const ev = evaluate(run, g);
    run.detail.evals.push(ev);
    run.detail.summary = { ...run.detail.summary, last_checkpoint: g, validation_completion: ev.validation_trained.completion, test_completion: ev.test ? ev.test.completion : null, benchmark: ev.benchmark ? ev.benchmark.completion : run.detail.summary.benchmark };
  }
  runs.set(run.detail.summary.id, run);
  broadcast({ type: "run_update", run: run.detail.summary });
  return run;
}

/** `brain`: for body 0 of a search on a robot with a brain, that brain's run, which carries on as body 0. */
function addBody(s: Search, parent: BodyVariant | null, robot: RobotSpec, changes: StructureChange[], brain?: Run): BodyVariant {
  const id = s.summary.variants.length;
  const parentRun = parent ? runs.get(s.bodies.get(parent.id)!.runId)! : null;
  const bias = parentRun ? Math.max(-0.3, Math.min(0.15, (parentRun.bias ?? 0) + changeBias(changes, s.rnd))) : 0;
  let run: Run;
  if (brain) {
    run = brain;
    run.bias = 0;
    run.detail.summary = { ...run.detail.summary, search: { search: s.info.id, body: 0 } };
    broadcast({ type: "run_update", run: run.detail.summary });
  } else {
    run = bodyRun(s, id, robot, parentRun, bias);
  }
  s.bodies.set(id, { runId: run.detail.summary.id, robot });
  const v: BodyVariant = {
    id,
    parent: parent ? parent.id : null,
    born: s.summary.round,
    changes,
    retired: null,
    removed: false,
    restored: null,
    generations: run.detail.summary.generation,
    stats: bodyStats(robot),
    parts: robot.parts.length,
    joints: robot.joints.length,
    sensors: robot.sensors.length,
    scores: [],
  };
  s.summary.variants.push(v);
  return v;
}

const living = (s: Search) => s.summary.variants.filter((v) => v.retired === null && !v.removed);

/**
 * Fill the places up to `variants` with changed copies of better-ranked
 * living bodies; `only` (the bodies reverted to since the round before, best
 * ranked first) are then the only parents, and each gets at least one copy
 * even when no place is free.
 */
function breed(s: Search, ranked: BodyVariant[], only: BodyVariant[] = []) {
  const cfg = s.summary.config;
  const parents = only.length ? only : ranked.length ? ranked.slice(0, Math.max(1, Math.ceil(ranked.length / 2))).filter((v) => v.retired === null) : living(s);
  // Each body reverted to gets one changed copy, even when no place is free.
  for (const parent of only) {
    for (let attempt = 0; attempt < 12; attempt++) {
      const made = mutate(s.bodies.get(parent.id)!.robot, s.design, cfg, s.rnd);
      if (made) {
        addBody(s, parent, made.robot, made.changes);
        break;
      }
    }
  }
  let guard = 0;
  while (living(s).length < cfg.variants && guard++ < cfg.variants * 4) {
    const parent = parents[Math.floor(s.rnd() * parents.length)];
    const made = mutate(s.bodies.get(parent.id)!.robot, s.design, cfg, s.rnd);
    if (made) addBody(s, parent, made.robot, made.changes);
  }
}

function refreshInfo(s: Search) {
  // Removed bodies are no longer part of the search: not counted.
  const bodies = s.summary.variants.filter((v) => !v.removed).length;
  s.info = { ...s.info, round: s.summary.round, bodies, living: living(s).length, best: s.summary.round > 0 ? s.summary.best : null };
}

/** Step 2 to 4 of a round: compare, retire, breed. */
function compare(s: Search) {
  const cfg = s.summary.config;
  const round = s.summary.round + 1;
  // A change waiting for this round's end: its comparison is still made as the round began (the old test).
  const tries = s.pending?.search.tries ?? cfg.tries;
  const scored = living(s).map((v) => {
    const run = runs.get(s.bodies.get(v.id)!.runId)!;
    const g = run.detail.summary.generation;
    return { v, g, score: evaluate(run, g, tries).validation };
  });
  scored.sort((a, b) => b.score.completion - a.score.completion || b.score.progress - a.score.progress || a.v.id - b.v.id);
  const keep = Math.ceil(cfg.variants / 2);
  scored.forEach((x, i) => {
    x.v.scores.push({ round, generations: x.g, score: x.score, rank: i + 1 });
    x.v.generations = x.g;
    // A body reverted to is protected as a new one: only its comparisons since then count.
    const counted = x.v.scores.filter((c) => c.round > (x.v.restored ?? 0)).length;
    // Body search off: no body is retired (the comparison still counts toward protection).
    if (s.summary.evolving && i >= keep && x.v.id !== 0 && counted > (x.v.restored !== null ? Math.max(cfg.grace, 1) : cfg.grace)) x.v.retired = round;
  });
  s.summary.round = round;
  s.summary.best = scored[0].v.id;
  const design = scored.find((x) => x.v.id === 0);
  s.info = { ...s.info, best_completion: scored[0].score.completion, design_completion: design ? design.score.completion : null };
  // The first breed step after a revert makes its new bodies from the bodies reverted to only.
  const reverted = scored.map((x) => x.v).filter((v) => v.retired === null && v.restored !== null && v.restored === round - 1);
  // The new settings take hold now, for every living body at once; a body retired
  // in this comparison keeps the settings it had. New bodies are made with the new ones.
  if (s.pending) {
    for (const x of scored) {
      const run = runs.get(s.bodies.get(x.v.id)!.runId)!;
      if (x.v.retired !== null) {
        if (run.inForce) run.detail.config = run.inForce;
        run.inForce = undefined;
      } else takeSettings(run, s.config);
    }
    s.pending = null;
  }
  // The next round: from where this one ended, as long as the length that holds now.
  s.roundStart = s.summary.round_end;
  s.summary.round_end = s.summary.round_end + s.summary.config.stage_generations;
  s.trainedThisRound = false;
  // Body search off: none is made either, the copy owed to a body reverted to included (it is not made later).
  if (s.summary.evolving) breed(s, scored.map((x) => x.v), reverted);
  refreshInfo(s);
  s.queue = [];
  // The round limit (`stop_at_round`): stop by itself once that round is compared.
  if (s.info.stop_at_round !== null && s.summary.round >= s.info.stop_at_round) s.info = { ...s.info, status: "stopped", training: null };
  broadcastSearch(s);
}

/**
 * Revert a stopped search to body `id` (search.rs, "Reverting to a body"):
 * every body made from it is removed with its run, keeping only its place in
 * `variants`; it lives again if it was retired; `restored` is the rounds done,
 * so its protection counts from here and the next breed step makes its new
 * bodies from it; `best` becomes the best living body of the latest
 * comparison still in the search. Returns an error message when refused.
 */
function revertSearch(s: Search, id: number): string | null {
  if (s.info.status !== "stopped") return "Stop the body search before reverting it to a body.";
  const v = s.summary.variants.find((x) => x.id === id);
  if (!v) return `No body ${id} in this search.`;
  if (v.removed) return `Body ${id} was removed from this search.`;
  const gone = madeFrom(s.summary.variants, id);
  if (v.retired === null && !gone.length) return `Body ${id} lives and nothing was made from it: there is nothing to take back.`;
  const round = s.summary.round;
  for (const g of gone) {
    const x = s.summary.variants[g];
    x.removed = true;
    if (x.retired === null) x.retired = round;
    const b = s.bodies.get(g);
    if (b) runs.delete(b.runId);
    s.bodies.delete(g);
  }
  // A body revived takes the search's settings (it kept its own while retired).
  const revived = v.retired !== null ? runs.get(s.bodies.get(id)!.runId) : undefined;
  if (revived) {
    takeSettings(revived, s.pending ? s.pending.train : s.config);
    if (s.pending) {
      revived.inForce = revived.detail.config;
      revived.detail.config = s.config;
    }
  }
  v.retired = null;
  v.restored = round;
  // A round half trained carries on without the removed bodies; the body reverted to trains in it too.
  if (s.queue.length) {
    s.queue = s.queue.filter((b) => !gone.includes(b));
    if (!s.queue.includes(id)) s.queue.push(id);
  }
  // The best: the best-ranked living body of the latest comparison still in the search.
  let best: { id: number; rank: number; round: number } | null = null;
  for (let r = round; r >= 1 && best === null; r--) {
    for (const x of living(s)) {
      const sc = x.scores.find((c) => c.round === r);
      if (sc && (best === null || sc.rank < best.rank)) best = { id: x.id, rank: sc.rank, round: r };
    }
  }
  s.summary.best = best ? best.id : 0;
  if (best) {
    const at = best.round;
    const n = (vid: number) => s.summary.variants[vid].scores.find((c) => c.round === at)?.score.completion ?? null;
    s.info = { ...s.info, best_completion: n(best.id), design_completion: n(0) };
  }
  refreshInfo(s);
  broadcastSearch(s);
  return null;
}

/**
 * A run takes new settings (protocol.rs, "Changing the settings"): nothing is
 * reset; the change is recorded at the generations completed
 * (`config_changes`, no value twice), and the difficulty level moves only as
 * far as the new limits require (its average starts again when it moves).
 */
function takeSettings(run: Run, next: TrainConfig) {
  const d = run.detail;
  const was = trainCfg(run);
  run.inForce = undefined;
  d.config = next;
  if (sameValue(was, next)) return;
  const g = d.summary.generation;
  if (d.config_changes[d.config_changes.length - 1] !== g) d.config_changes.push(g);
  d.summary = { ...d.summary, settings_changes: d.config_changes.length };
  const level = Math.min(next.terrain.max_difficulty, Math.max(next.terrain.start_difficulty, run.difficulty));
  if (level !== run.difficulty) {
    run.difficulty = level;
    run.recent = [];
    d.summary = { ...d.summary, difficulty: level };
  }
}

/** `validate_train_config_change`: the checks of any settings, plus one error per fixed setting that differs. */
function validateChange(robotId: string, old: TrainConfig, next: TrainConfig): Issue[] {
  const issues = validateStart(robotId, next);
  for (const message of fixedChanges(old, next)) issues.push({ severity: "error", target: { type: "config" }, message });
  return issues;
}

/**
 * `PUT /searches/{id}/config`: the newest settings are reported at once; they
 * hold at once when no living body has trained in the round in progress (its
 * length included), else when that round ends (`pending`), for every living
 * body together.
 */
function changeSearch(s: Search, q: SearchSettings) {
  const inForce = s.pending ?? { train: s.config, search: s.summary.config };
  s.config = { ...q.train, body: null };
  s.summary.config = q.search;
  const bodies = living(s).map((v) => runs.get(s.bodies.get(v.id)!.runId)!).filter(Boolean);
  if (!s.trainedThisRound) {
    s.pending = null;
    for (const run of bodies) takeSettings(run, s.config);
    s.summary.round_end = s.roundStart + q.search.stage_generations;
    return;
  }
  s.pending = inForce;
  for (const run of bodies) {
    if (!run.inForce) run.inForce = run.detail.config;
    run.detail.config = s.config;
  }
}

function setBodyStatus(s: Search, body: number, status: RunSummary["status"]) {
  const run = runs.get(s.bodies.get(body)!.runId);
  if (run && run.detail.summary.status !== status) setStatus(run, status);
}

/** Where the round being trained ends (`round_end`): every living body trains to it; it keeps its length when the setting changes. */
const roundTarget = (s: Search): number => s.summary.round_end;

/** One generation of the search: the body at the head of the queue trains to the round's target; a finished round is compared. */
function searchTick(s: Search) {
  if (s.info.status !== "running") return;
  if (!s.queue.length) s.queue = living(s).map((v) => v.id);
  const body = s.queue[0];
  const run = runs.get(s.bodies.get(body)!.runId)!;
  const target = roundTarget(s);
  if (run.detail.summary.generation < target) {
    if (s.info.training !== body) {
      s.info = { ...s.info, training: body };
      broadcastSearch(s);
    }
    setBodyStatus(s, body, "running");
    s.trainedThisRound = true;
    for (const m of step(run)) broadcast(m);
    if (run.detail.summary.generation < target) return;
  }
  // This body's share of the round is done: checkpoint it exactly, then the next body.
  const g = run.detail.summary.generation;
  if (!run.detail.checkpoints.includes(g)) run.detail.checkpoints.push(g);
  run.detail.summary.last_checkpoint = g;
  const v = s.summary.variants.find((x) => x.id === body)!;
  v.generations = g;
  setBodyStatus(s, body, "stopped");
  s.queue.shift();
  // As the real server: leaving a body says `training: null`; entering the next says its id (next tick).
  s.info = { ...s.info, training: null };
  broadcastSearch(s);
  if (s.queue.length) return;
  compare(s);
}

/**
 * A new search on `robot`. `brain`: the robot's brain, which carries on as
 * body 0 with its own settings from its newest saved state; without one the
 * search makes the brain with `config`.
 */
function newSearch(robot: RobotSpec, config: TrainConfig, cfg: BodySearchConfig, rounds: number | null, createdAt = Date.now() / 1000, brain?: Run): Search {
  // As the real server names them: 20261209-162131-rover-search.
  const d = new Date(createdAt * 1000);
  const p2 = (n: number) => String(n).padStart(2, "0");
  let id = `${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}-${robot.id}-search`;
  while (searches.has(id)) id += "x";
  const s: Search = {
    info: {
      id,
      robot_id: robot.id,
      robot_name: robot.name,
      status: "running",
      created_at: createdAt,
      learner: learnerKind(config.learner),
      round: 0,
      training: null,
      bodies: 0,
      living: 0,
      best: null,
      best_completion: null,
      design_completion: null,
      courses: 32,
      robot_current: true,
      stop_at_round: rounds,
      evolving: true,
    },
    config: { ...config, body: null },
    design: JSON.parse(JSON.stringify(robot)) as RobotSpec,
    summary: { config: cfg, round: 0, variants: [], best: 0, start_generation: 0, round_end: cfg.stage_generations, evolving: true },
    bodies: new Map(),
    rnd: rng(hash(id)),
    queue: [],
    roundStart: 0,
    trainedThisRound: false,
    pending: null,
  };
  searches.set(id, s);
  if (brain) {
    // From the brain's newest saved state (stopping keeps the exact state, as the real server's stop does).
    const d = brain.detail;
    const g = d.summary.generation;
    if (!d.checkpoints.includes(g)) d.checkpoints.push(g);
    d.summary = { ...d.summary, last_checkpoint: g };
    s.summary.start_generation = g;
    s.summary.round_end = g + cfg.stage_generations;
    s.roundStart = g;
  }
  addBody(s, null, s.design, [], brain);
  // Bodies made before the first round: changed copies of the design.
  breed(s, []);
  refreshInfo(s);
  return s;
}

function searchDetail(s: Search): SearchDetail {
  return {
    info: searchInfo(s),
    config: s.config,
    design: s.design,
    summary: s.summary,
    bodies: [...s.bodies.entries()].map(([variant, b]) => ({ variant, run_id: b.runId, robot: b.robot })),
  };
}

/** `config` null: the search starts from the robot's brain and only its own settings are checked. */
function validateSearchStart(robotId: string, config: TrainConfig | null, cfg: BodySearchConfig, rounds: number | null): Issue[] {
  const issues = config ? validateStart(robotId, { ...config, body: null }) : [];
  const bad = (message: string) => issues.push({ severity: "error", target: { type: "config" }, message });
  if (config?.body) bad("A body search cannot also tune the body's proportions.");
  if (!Number.isInteger(cfg.variants) || cfg.variants < 2 || cfg.variants > 16) bad("Bodies at once must be a whole number from 2 to 16.");
  if (!Number.isInteger(cfg.stage_generations) || cfg.stage_generations < 1 || cfg.stage_generations > 10_000) bad("Generations per round must be from 1 to 10000.");
  if (!Number.isInteger(cfg.grace) || cfg.grace < 0 || cfg.grace > 20) bad("Protection for a new body must be from 0 to 20 comparisons.");
  if (!Number.isInteger(cfg.tries) || cfg.tries < 1 || cfg.tries > 16) bad("Tries per course must be from 1 to 16.");
  if (!Object.values(cfg.changes).some(Boolean)) bad("Switch on at least one kind of change.");
  for (const [k, v] of Object.entries(cfg.budget)) if (!(v >= 1 && v <= MAX_BODY_BUDGET)) bad(`The ${k} budget must be between 1 and ${MAX_BODY_BUDGET}.`);
  if (rounds !== null && !(Number.isInteger(rounds) && rounds >= 1)) bad("Rounds must be at least 1.");
  return issues;
}

/** A finished search on the dog (or the first robot), so the view is not empty on first load. */
if (!START_EMPTY) {
  const dog = robots.get("dog") ?? robots.get("walker");
  if (dog) {
    const s = newSearch(dog, { ...DEFAULTS, eval_every: 10 }, { ...SEARCH_DEFAULTS, stage_generations: 60, grace: 1, tries: 5 }, 6, Date.now() / 1000 - 40 * 60);
    let guard = 0;
    while (s.info.status === "running" && guard++ < 100_000) searchTick(s);
  }
}

// ------------------------------------------------------------------ replays

function resolveCourse(ref: CourseRef, run: Run): CourseSpec | null {
  if (ref.type === "library") return courses.get(ref.id) ?? null;
  if (ref.type === "generated") return generateCourse(ref.params);
  if (ref.type === "run_generated") {
    const d = run.detail;
    const scale = robotScale(d.robot);
    return generateCourse({ seed: ref.seed, difficulty: ref.difficulty, scale, length: d.config.terrain.course_length_scales * scale, features: d.config.terrain.features });
  }
  return ref.course;
}

let replaySeq = 1;

function handleReplay(sock: MockSocket, m: Extract<ClientMsg, { type: "replay_request" }>) {
  const err = (message: string) => sock.sendText(JSON.stringify({ type: "error", message, request_id: m.request_id, issues: [] } satisfies ServerMsg));
  const run = runs.get(m.run_id);
  if (!run) return err(`No run "${m.run_id}".`);
  const d = run.detail;
  let gen: number;
  if (m.generation === null) {
    if (d.summary.status !== "stopped") gen = d.summary.generation;
    else if (d.summary.last_checkpoint !== null) gen = d.summary.last_checkpoint;
    else return err("This run has no checkpoint yet.");
  } else {
    if (!d.checkpoints.includes(m.generation)) return err(`Generation ${m.generation} has no checkpoint.`);
    gen = m.generation;
  }
  const course = resolveCourse(m.course, run);
  if (!course) return err("Unknown course.");
  const scale = robotScale(d.robot);
  const skill = skillOf(run, gen);
  const difficulty = m.course.type === "generated" ? m.course.params.difficulty : m.course.type === "run_generated" ? m.course.difficulty : courseDifficulty(course, scale);
  const count = m.who.type === "champion" ? 1 : Math.max(1, Math.min(512, m.who.count));
  const r = rng(hash("swarm", gen, m.run_id));
  // Step by step: the others are the same brain with nudges, which mostly cost
  // it a little (and less as it learns smaller nudges); evolution's variations
  // spread wider.
  const nudged = d.summary.learner === "reinforcement";
  const members = Array.from({ length: count }, (_, i) => ({
    skill:
      i === 0
        ? skill
        : nudged
          ? Math.max(0, Math.min(0.995, skill - Math.abs((r() - 0.4) * 0.25) * (1.1 - skill)))
          : Math.max(0, Math.min(0.995, skill - Math.abs((r() - 0.3) * 0.35) * (0.3 + skill))),
    memberSeed: i,
  }));
  const unseen = m.course.type !== "library" || course.role === "test";
  const t0 = Date.now();
  // A run that tunes its body: every robot has its own body (the champion's is the generation's).
  const bodies = run.tuned ? members.map((_, i) => run.tuned!.body(gen, i)) : [];
  const rep = synthReplay({ robot: d.robot, cfg: d.config, layout: d.layout, runSeed: run.seed, course, difficulty, members, champion: m.who.type === "champion", unseen, bodies: bodies.length ? bodies : undefined });
  const id = replaySeq++;
  const header: Extract<ServerMsg, { type: "replay" }> = {
    type: "replay",
    request_id: m.request_id,
    header: {
      replay_id: id,
      run_id: m.run_id,
      generation: gen,
      course,
      mirrored: rep.mirrored,
      fps: rep.fps,
      n_parts: d.robot.parts.length,
      n_movers: rep.nMovers,
      n_frames: rep.nFrames,
      extra: rep.extra,
      robots: rep.robots,
      brain: rep.brain,
      bodies,
    },
  };
  const bin = encodeTrajectory({ id, nRobots: count, nParts: d.robot.parts.length, nFrames: rep.nFrames, extra: rep.extra, fps: rep.fps, kind: TRAJ_KIND_REPLAY, nMovers: rep.nMovers }, rep.data);
  // A little latency so loading states are visible.
  const delay = Math.max(0, 120 + Math.random() * 250 - (Date.now() - t0));
  setTimeout(() => {
    sock.sendText(JSON.stringify(header));
    sock.sendBinary(bin);
  }, delay);
}

// ------------------------------------------------------------------ playground

/**
 * A stand-in for the test drive (no physics): the robot rests at the start
 * and creeps forward or back with the mean of the commands; moving parts move
 * as in mock replays (slide and turn by the contract's schedule). Frames go
 * out at 60 Hz in the simulator's frame (mirrored for leftward courses).
 */
interface Playground {
  timer: ReturnType<typeof setInterval>;
  actions: number[];
  reset(): void;
}
const playgrounds = new Map<MockSocket, Playground>();

function stopPlayground(sock: MockSocket) {
  const p = playgrounds.get(sock);
  if (!p) return;
  clearInterval(p.timer);
  playgrounds.delete(sock);
}

function startPlayground(sock: MockSocket, robot: RobotSpec, authored: CourseSpec) {
  stopPlayground(sock);
  const send = (x: ServerMsg) => sock.sendText(JSON.stringify(x));
  const course = withMovers(authored);
  const issues = validateCourse(course).filter((i) => i.severity === "error");
  if (!robot.parts.length) issues.push({ severity: "error", target: { type: "robot" }, message: "The robot has no parts." });
  if (issues.length) return send({ type: "error", message: "The robot or course is not valid.", request_id: null, issues });
  const mirrored = course.goal.x < course.start.x;
  const canon = mirrored ? mirrorCourse(course) : course;
  const layout = ioLayout(robot);
  const nParts = robot.parts.length;
  const nMovers = canon.movers.length;
  const extra = layout.inputs.length + layout.outputs.length;
  const rest = restPoseAt(robot, canon.start);
  const b = robotBounds(robot);
  let t = 0;
  let dx = 0;
  let world = new MockMovers(canon.movers);
  const pg: Playground = {
    actions: layout.outputs.map(() => 0),
    reset() {
      t = 0;
      dx = 0;
      world = new MockMovers(canon.movers);
    },
    timer: setInterval(() => {
      if (!sock.open) return stopPlayground(sock);
      t += 1 / 60;
      const mean = pg.actions.length ? pg.actions.reduce((a, v) => a + v, 0) / pg.actions.length : 0;
      dx += (mean * 1.5 * robotScale(robot)) / 60;
      const data = new Float32Array(3 * nParts + 3 * nMovers + extra);
      for (let i = 0; i < nParts; i++) {
        data[3 * i] = rest[3 * i] + dx;
        data[3 * i + 1] = rest[3 * i + 1];
      }
      world.step(t, rest[0] + dx + b.minX, rest[0] + dx + b.maxX, data, 3 * nParts);
      data.set(pg.actions, 3 * nParts + 3 * nMovers + layout.inputs.length);
      sock.sendBinary(encodeTrajectory({ id: 0, nRobots: 1, nParts, nFrames: 1, extra, fps: 60, kind: TRAJ_KIND_PLAYGROUND, nMovers }, data));
    }, 1000 / 60),
  };
  playgrounds.set(sock, pg);
  send({ type: "playground_started", layout, n_parts: nParts, n_movers: nMovers, mirrored });
}

// ------------------------------------------------------------------ ws

function validateStart(robotId: string, cfg: TrainConfig): Issue[] {
  const issues: Issue[] = [];
  const bad = (message: string) => issues.push({ severity: "error", target: { type: "config" }, message });
  if (!robots.has(robotId)) issues.push({ severity: "error", target: { type: "robot" }, message: `No robot "${robotId}" in the library.` });
  if (!cfg.terrain.features.length) bad("Choose at least one terrain feature.");
  if (cfg.eval_every < 1 || cfg.checkpoint_every < 1) bad("Evaluation and checkpoint intervals must be at least 1.");
  if (!Number.isInteger(cfg.eval_tries) || cfg.eval_tries < 1 || cfg.eval_tries > 16) bad("Tries per test course must be a whole number from 1 to 16.");
  if (cfg.terrain.start_difficulty > cfg.terrain.max_difficulty) bad("Start difficulty is above the maximum difficulty.");
  const unknown = (cfg.practice_courses ?? []).filter((id) => !courses.has(id));
  if (unknown.length) bad(`No saved course ${unknown.map((u) => `"${u}"`).join(", ")}.`);
  if (cfg.courses_per_gen < 0) bad("Courses per generation cannot be negative.");
  if (cfg.courses_per_gen === 0 && !(cfg.practice_courses && cfg.practice_courses.length)) bad("With generated terrain off it needs at least one saved course to practise on.");
  // validate.rs: unknown ids are skipped, not refused.
  const tests = cfg.test_courses ?? null;
  if (tests !== null && !Array.isArray(tests)) bad("test_courses must be a list of course ids or null.");
  else if (tests) {
    if (tests.length > MAX_TEST_COURSES) bad(`At most ${MAX_TEST_COURSES} saved courses can be chosen for testing.`);
    if (tests.some((id) => typeof id !== "string" || id === "")) bad("A test course has an empty id.");
  }
  const rl = reinforcementOf(cfg.learner);
  if (rl) {
    // The real server's checks (validate.rs), in the interface's words.
    for (const p of validateReinforcement(rl, cfg.body !== null)) bad(p.message);
  } else {
    if (cfg.population < 2 || cfg.population % 2 !== 0) bad("Population must be even and at least 2.");
    if (cfg.population > 8192) bad("Population is limited to 8192.");
    if (cfg.sigma <= 0) bad("Sigma must be positive.");
  }
  const b = cfg.body;
  if (b) {
    if (!(b.range > 0 && b.range <= MAX_BODY_RANGE)) bad(`How far a value may move must be above 0 and at most ${MAX_BODY_RANGE * 100} %.`);
    for (const [k, v] of Object.entries(b.budget)) if (!(v >= 1 && v <= MAX_BODY_BUDGET)) bad(`The ${k} budget must be between 1 and ${MAX_BODY_BUDGET}.`);
    const robot = robots.get(robotId);
    if (robot && estimateBodyPlan(robot, b).values === 0) bad("Body tuning is on but nothing can change: everything is locked or switched off.");
  }
  return issues;
}

function onMessage(sock: MockSocket, text: string) {
  const m = JSON.parse(text) as ClientMsg;
  const send = (x: ServerMsg) => sock.sendText(JSON.stringify(x));
  const error = (message: string, issues: Issue[] = []) => send({ type: "error", message, request_id: null, issues });
  const runOf = (id: string) => runs.get(id);
  // A body's run is trained, paused, stopped and resumed by its search only.
  if ((m.type === "train_pause" || m.type === "train_unpause" || m.type === "train_stop" || m.type === "train_resume") && runOf(m.run_id)?.detail.summary.search) {
    return error("This run belongs to a body search: pause, stop or resume the search instead.");
  }
  const searchBusy = activeSearch();
  switch (m.type) {
    case "search_start": {
      const busy = activeRun();
      if (busy) return error(`Run ${busy.detail.summary.id} is running; stop it before starting a body search`);
      if (searchBusy) return error(`Body search ${searchBusy.info.id} is running; stop it before starting another`);
      if (searchOf(m.robot_id)) return error(`Robot "${m.robot_id}" already has a body search; discard it before starting another`);
      if (!robots.has(m.robot_id)) return error(`No robot "${m.robot_id}" in the library.`);
      // With a brain the search starts from it, with its settings; without one it makes the brain.
      const brain = brainOf(m.robot_id);
      if (brain && m.config) return error(`Robot "${m.robot_id}" has a brain: the body search starts from it with its settings, so send no training settings`);
      if (!brain && !m.config) return error(`Robot "${m.robot_id}" has no brain yet: send the training settings for the brain the body search makes`);
      if (brain && brain.detail.config.body) return error(`Robot "${m.robot_id}"'s brain tunes its body's proportions; a body search cannot start from it. Reset the brain first`);
      if (brain && brain.detail.summary.last_checkpoint === null) return error(`Robot "${m.robot_id}"'s brain has no saved state yet`);
      const issues = validateSearchStart(m.robot_id, m.config, m.search, m.rounds);
      if (issues.length) return error("The body search settings are not valid.", issues);
      const s = brain ? newSearch(robots.get(m.robot_id)!, brain.detail.config, m.search, m.rounds, undefined, brain) : newSearch(robots.get(m.robot_id)!, m.config!, m.search, m.rounds);
      broadcastSearch(s);
      ensureTimer();
      return;
    }
    case "search_pause": {
      const s = searches.get(m.search_id);
      if (!s || s.info.status !== "running") return;
      s.info = { ...s.info, status: "paused" };
      if (s.info.training !== null) setBodyStatus(s, s.info.training, "paused");
      return broadcastSearch(s);
    }
    case "search_unpause": {
      const s = searches.get(m.search_id);
      if (!s || s.info.status !== "paused") return;
      s.info = { ...s.info, status: "running" };
      if (s.info.training !== null) setBodyStatus(s, s.info.training, "running");
      return broadcastSearch(s);
    }
    case "search_stop": {
      const s = searches.get(m.search_id);
      if (!s || s.info.status === "stopped") return;
      // The exact state is kept (queue and generations trained this round), so resume carries on.
      if (s.info.training !== null) setBodyStatus(s, s.info.training, "stopped");
      s.info = { ...s.info, status: "stopped", training: null };
      return broadcastSearch(s);
    }
    case "search_evolve": {
      // Body search on or off for one search, in every state; a running one takes it at the end of its round.
      const s = searches.get(m.search_id);
      if (!s) return error(`No body search "${m.search_id}".`);
      s.summary.evolving = m.on;
      s.info = { ...s.info, evolving: m.on };
      return broadcastSearch(s);
    }
    case "search_resume": {
      const s = searches.get(m.search_id);
      if (!s) return error(`No body search "${m.search_id}".`);
      if (s.info.status !== "stopped") return;
      const busy = activeRun();
      if (busy) return error(`Run ${busy.detail.summary.id} is running; stop it before resuming a body search`);
      if (searchBusy && searchBusy !== s) return error(`Body search ${searchBusy.info.id} is running; stop it first`);
      s.info = { ...s.info, stop_at_round: m.rounds === null ? null : s.summary.round + m.rounds };
      s.info = { ...s.info, status: "running" };
      broadcastSearch(s);
      ensureTimer();
      return;
    }
    case "train_start": {
      const busy = activeRun();
      if (searchBusy) return error(`Body search ${searchBusy.info.id} is running; stop it before starting a run`);
      // The server's wording; the web client never lets the user hit it (it stops the other brain first).
      if (busy) return error(`Run ${busy.detail.summary.id} is running; stop it before starting another`);
      if (brainOf(m.robot_id)) return error(`Robot "${m.robot_id}" already has a brain; train it more, or reset it first`);
      const issues = validateStart(m.robot_id, m.config);
      if (issues.length) return error("The training settings are not valid.", issues);
      const run = newRun(robots.get(m.robot_id)!, m.config);
      initRun(run);
      runs.set(run.detail.summary.id, run);
      broadcast({ type: "run_update", run: run.detail.summary });
      ensureTimer();
      return;
    }
    case "train_pause": {
      const run = runOf(m.run_id);
      if (run && run.detail.summary.status === "running") setStatus(run, "paused");
      return;
    }
    case "train_unpause": {
      const run = runOf(m.run_id);
      if (run && run.detail.summary.status === "paused") setStatus(run, "running");
      return;
    }
    case "train_stop": {
      const run = runOf(m.run_id);
      if (run && run.detail.summary.status !== "stopped") setStatus(run, "stopped");
      return;
    }
    case "train_resume": {
      const run = runOf(m.run_id);
      if (!run) return error(`No run "${m.run_id}".`);
      const other = activeRun();
      if (other && other !== run) return error("Another run is already training. Stop it first.");
      if (searchBusy) return error("A body search is training. Stop it first.");
      // Stop checkpoints the exact state, so resume continues with the next
      // generation and the history is unchanged (protocol.rs, TrainResume).
      run.detail.summary = { ...run.detail.summary, status: "running" };
      broadcast({ type: "run_update", run: run.detail.summary });
      ensureTimer();
      return;
    }
    case "replay_request":
      return handleReplay(sock, m);
    case "playground_start":
      return startPlayground(sock, m.robot, m.course);
    case "playground_input": {
      const p = playgrounds.get(sock);
      if (p) p.actions = m.actions.map((v) => Math.max(-1, Math.min(1, v)));
      return;
    }
    case "playground_reset":
      playgrounds.get(sock)?.reset();
      return;
    case "playground_stop":
      stopPlayground(sock);
      return send({ type: "playground_stopped" });
  }
}

// ------------------------------------------------------------------ http

function json(res: ServerResponse, status: number, body?: unknown) {
  if (body === undefined) {
    res.writeHead(status);
    res.end();
    return;
  }
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

async function readBody(req: IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = [];
  for await (const c of req) chunks.push(c as Buffer);
  const t = Buffer.concat(chunks).toString("utf8");
  return t ? JSON.parse(t) : undefined;
}

function libraryRoute<T extends { id: string }>(store: Map<string, T>, method: string, id: string | undefined, res: ServerResponse, body: () => Promise<unknown>) {
  if (!id) {
    if (method === "GET") return json(res, 200, [...store.values()]);
    return json(res, 405, { message: "method not allowed", issues: [] });
  }
  if (method === "GET") return store.has(id) ? json(res, 200, store.get(id)) : json(res, 404, { message: `No item "${id}".`, issues: [] });
  if (method === "PUT") {
    return void body().then((b) => {
      const item = b as T;
      store.set(id, { ...item, id });
      json(res, 200, store.get(id));
    });
  }
  if (method === "DELETE") {
    store.delete(id);
    return json(res, 204);
  }
  return json(res, 405, { message: "method not allowed", issues: [] });
}

const server = createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://x");
  const parts = url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  const method = req.method ?? "GET";
  if (parts[0] !== "api") return json(res, 404, { message: "not found", issues: [] });
  const [, what, id] = parts;
  // Mock-only: drop every WebSocket, to test the client's reconnect + re-sync.
  if (what === "__drop-sockets") {
    for (const c of [...clients]) c.close();
    return json(res, 204);
  }
  try {
    switch (what) {
      case "robots":
        if (id && method === "DELETE") {
          // The robot's brain and search go with it; refused while either trains.
          const brain = brainOf(id);
          const search = searchOf(id);
          if ((brain && isActive(brain.detail.summary.status)) || (search && isActive(search.info.status))) return json(res, 409, { message: `Robot "${id}" is training; stop it before deleting it.`, issues: [] });
          if (brain) runs.delete(brain.detail.summary.id);
          if (search) dropSearch(search);
          return libraryRoute(robots, method, id, res, () => readBody(req));
        }
        if (id && method === "PUT") {
          return void readBody(req).then((b) => {
            const next = { ...(b as RobotSpec), id };
            const prev = robots.get(id);
            const brain = brainOf(id);
            const search = searchOf(id);
            if (prev && bodyKey(prev) !== bodyKey(next) && (brain || search)) {
              if ((brain && isActive(brain.detail.summary.status)) || (search && isActive(search.info.status))) return json(res, 409, { message: `Robot "${id}" is training; stop it before changing its body.`, issues: [] });
              if (url.searchParams.get("reset") !== "true") return json(res, 409, { message: `Robot "${id}" has a brain or a body search made for its body; save with reset=true to delete them.`, issues: [] });
              if (brain) runs.delete(brain.detail.summary.id);
              if (search) dropSearch(search);
            }
            robots.set(id, next);
            json(res, 200, next);
            // A rename only: the search and the brain show the new name.
            setTimeout(() => refreshRobotCurrent(id), 50);
          });
        }
        return libraryRoute(robots, method, id, res, () => readBody(req));
      case "courses":
        if (id && method === "PUT") {
          // Validated like the real server: 422 with the issues.
          return void readBody(req).then((b) => {
            const c = withMovers({ ...(b as CourseSpec), id });
            const errors = validateCourse(c).filter((i) => i.severity === "error").map(({ severity, target, message }) => ({ severity, target, message }));
            if (errors.length) return json(res, 422, { message: "The course is not valid.", issues: errors });
            courses.set(id, c);
            json(res, 200, c);
          });
        }
        return libraryRoute(courses, method, id, res, () => readBody(req));
      case "generate-course":
        return void readBody(req).then((p) => json(res, 200, generateCourse(p as Parameters<typeof generateCourse>[0])));
      case "train-defaults":
        return json(res, 200, DEFAULTS);
      case "reinforcement-defaults":
        return json(res, 200, REINFORCEMENT_DEFAULTS);
      case "body-defaults":
        return json(res, 200, BODY_DEFAULTS);
      case "body-plan":
        if (method !== "POST") return json(res, 405, { message: "method not allowed", issues: [] });
        return void readBody(req).then((b) => {
          const q = b as BodyPlanRequest;
          // Approximate: the same estimate the local backend uses.
          json(res, 200, estimateBodyPlan(q.robot, q.tuning));
        });
      case "runs": {
        if (!id) return json(res, 200, [...runs.values()].map((r) => r.detail.summary));
        const run = runs.get(id);
        if (!run) return json(res, 404, { message: `No run "${id}".`, issues: [] });
        if (parts[3] === "benchmark") {
          // Score a stopped session's newest saved brain on the standard test (any session, old ones too).
          if (method !== "POST") return json(res, 405, { message: "method not allowed", issues: [] });
          const s = run.detail.summary;
          if (s.status !== "stopped") return json(res, 409, { message: `Run ${s.id} is training; stop it before measuring it on the standard test.`, issues: [] });
          if (s.last_checkpoint === null) return json(res, 409, { message: `Run ${s.id} has no saved brain yet.`, issues: [] });
          run.detail.summary = { ...s, benchmark: benchmarkScore(run, s.last_checkpoint).completion };
          broadcast({ type: "run_update", run: run.detail.summary });
          return json(res, 200, run.detail.summary);
        }
        if (parts[3] === "config") {
          // Change the settings of a brain without a search: from its next generation, in any state.
          if (method !== "PUT") return json(res, 405, { message: "method not allowed", issues: [] });
          if (run.detail.summary.search) return json(res, 409, { message: "This run is a body of a body search: change the search's settings instead.", issues: [] });
          return void readBody(req).then((b) => {
            const next = b as TrainConfig;
            const issues = validateChange(run.detail.summary.robot_id, run.detail.config, next);
            if (issues.length) return json(res, 400, { message: "The training settings are not valid.", issues });
            takeSettings(run, next);
            broadcast({ type: "run_update", run: run.detail.summary });
            json(res, 200, withBody(run));
          });
        }
        if (method === "DELETE") {
          const ref = run.detail.summary.search;
          if (ref && ref.body !== 0) return json(res, 409, { message: "This run is a changed body of a body search: it goes when the search is discarded.", issues: [] });
          if (ref) {
            // "Reset brain" on the brain of a robot with a search: the search goes with it.
            const s = searches.get(ref.search);
            if (s && s.info.status !== "stopped") return json(res, 409, { message: "Stop the body search before resetting the brain.", issues: [] });
            if (s) dropSearch(s);
            runs.delete(id);
            return json(res, 204);
          }
          if (run.detail.summary.status !== "stopped") return json(res, 409, { message: "Stop the run before deleting it.", issues: [] });
          runs.delete(id);
          return json(res, 204);
        }
        return json(res, 200, withBody(run));
      }
      case "search-defaults":
        return json(res, 200, SEARCH_DEFAULTS);
      case "searches": {
        if (!id) return json(res, 200, [...searches.values()].map(searchInfo));
        const s = searches.get(id);
        if (!s) return json(res, 404, { message: `No body search "${id}".`, issues: [] });
        if (parts[3] === "bodies" && parts[5] === "adopt") {
          if (method !== "POST") return json(res, 405, { message: "method not allowed", issues: [] });
          const body = Number(parts[4]);
          const b = s.bodies.get(body);
          if (!b) return json(res, 404, { message: `No body ${parts[4]} in this search.`, issues: [] });
          if (body === 0) return json(res, 409, { message: "The starting design is the robot itself: its brain is the robot's brain already.", issues: [] });
          return void readBody(req).then((q) => {
            const name = String((q as AdoptRequest | undefined)?.name ?? "").trim();
            if (!name) return json(res, 400, { message: "Give the new robot a name.", issues: [] });
            const src = runs.get(b.runId)!;
            // A new library robot with this body. The real server makes the id
            // from the name: "Rover Plus" → rover-plus, then -2, -3 if taken.
            const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "robot";
            let rid = slug;
            for (let k = 2; robots.has(rid); k++) rid = `${slug}-${k}`;
            const robot: RobotSpec = { ...JSON.parse(JSON.stringify(b.robot)), id: rid, name };
            robots.set(robot.id, robot);
            const copy = JSON.parse(JSON.stringify(src.detail)) as RunDetail;
            const runId = `run-${robot.id}-${Date.now().toString(36)}a${body}`;
            copy.summary = { ...copy.summary, id: runId, robot_id: robot.id, robot_name: robot.name, status: "stopped", search: null, robot_current: true, created_at: Date.now() / 1000 };
            copy.robot = robot;
            for (const g of copy.gens) g.run_id = runId;
            for (const e of copy.evals) e.run_id = runId;
            runs.set(runId, { ...src, detail: copy, seed: src.seed, recent: [], tuned: null });
            broadcast({ type: "run_update", run: copy.summary });
            json(res, 200, { robot, run: copy.summary } satisfies AdoptResponse);
          });
        }
        if (parts[3] === "config") {
          if (method !== "PUT") return json(res, 405, { message: "method not allowed", issues: [] });
          return void readBody(req).then((b) => {
            const q = b as SearchSettings | undefined;
            if (!q || !q.train || !q.search) return json(res, 400, { message: "Send the training settings and the search's settings.", issues: [] });
            const issues = [...validateChange(s.info.robot_id, s.config, { ...q.train, body: q.train.body ?? null }), ...validateSearchStart(s.info.robot_id, null, q.search, null)];
            if (issues.length) return json(res, 400, { message: "The body search settings are not valid.", issues });
            changeSearch(s, q);
            broadcastSearch(s);
            json(res, 200, searchDetail(s));
          });
        }
        if (parts[3] === "bodies" && parts[5] === "revert") {
          if (method !== "POST") return json(res, 405, { message: "method not allowed", issues: [] });
          const body = Number(parts[4]);
          if (!Number.isInteger(body) || !s.summary.variants[body]) return json(res, 404, { message: `No body ${parts[4]} in this search.`, issues: [] });
          const refused = revertSearch(s, body);
          if (refused) return json(res, 409, { message: refused, issues: [] });
          return json(res, 200, searchDetail(s));
        }
        if (method === "DELETE") {
          if (s.info.status !== "stopped") return json(res, 409, { message: "Stop the body search before deleting it.", issues: [] });
          discardSearch(s);
          return json(res, 204);
        }
        return json(res, 200, searchDetail(s));
      }
    }
  } catch (e) {
    return json(res, 500, { message: String(e), issues: [] });
  }
  json(res, 404, { message: "not found", issues: [] });
});

server.on("upgrade", (req, socket) => {
  if (!(req.url ?? "").startsWith("/ws")) {
    socket.destroy();
    return;
  }
  const ws = acceptWebSocket(req, socket);
  if (!ws) return;
  clients.add(ws);
  ws.onClose = () => {
    clients.delete(ws);
    stopPlayground(ws);
  };
  ws.onText = (t) => onMessage(ws, t);
  const search = activeSearch();
  // While a search trains a body, that body's run is the active run.
  const bodyRunNow = search && search.info.training !== null ? runs.get(search.bodies.get(search.info.training)!.runId) : undefined;
  const active = bodyRunNow ?? activeRun();
  ws.sendText(JSON.stringify({ type: "hello", protocol_version: PROTOCOL_VERSION, threads: 16, active_run: active ? active.detail.summary : null, active_search: search ? searchInfo(search) : null } satisfies ServerMsg));
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`tobor mock server on http://127.0.0.1:${PORT}  (generation every ${GEN_MS} ms${START_EMPTY ? ", no runs" : ""})`);
});
