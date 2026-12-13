// The "New run" settings form: a flat, editable view of TrainConfig with
// plain-language help per field, plus the brain-shape summary. Pure so the
// form <-> TrainConfig mapping can be tested.
import type { BrainSpec, IoLayout, ReinforcementConfig, TerrainFeature, TrainConfig } from "../../api/types";
import { ALL_TERRAIN_FEATURES, STATIC_TERRAIN_FEATURES } from "../../api/types";
import { DEFAULT_EVAL_TRIES, MAX_EVAL_TRIES } from "./tries";
import {
  copyReinforcement,
  FALLBACK_REINFORCEMENT_DEFAULTS,
  MAX_ATTEMPTS,
  MAX_EPOCHS,
  MAX_HIDDEN_LAYERS,
  MAX_HIDDEN_UNITS,
  MAX_MINIBATCH,
  MIN_ATTEMPTS,
  MIN_MINIBATCH,
  reinforcementOf,
  validateReinforcement,
} from "../../model/learner";

/**
 * A copy of `TrainConfig::default()` (crates/model/src/train.rs), used only
 * when the server is not reachable (browsing the form in local mode), except
 * for the learner: a new brain always learns step by step, so this copy does
 * too (the server's default is still evolution, for the command line). Runs
 * always start from `GET /api/train-defaults`.
 */
export const FALLBACK_TRAIN_DEFAULTS: TrainConfig = {
  seed: 1,
  brain: { hidden: [32, 32], clock_hz: 1.5 },
  population: 256,
  sigma: 0.08,
  learning_rate: 0.02,
  weight_decay: 0.002,
  courses_per_gen: 6,
  terrain: {
    // Static terrain only: the kinds with moving parts are opt-in.
    features: STATIC_TERRAIN_FEATURES.slice(),
    course_length_scales: 15,
    start_difficulty: 0,
    max_difficulty: 1,
    auto_curriculum: true,
  },
  use_library_courses: true,
  practice_courses: null,
  test_courses: null,
  max_episode_secs: 120,
  min_avg_speed: 0.05,
  fitness: { finish_bonus: 1, speed_bonus: 0.5, effort_penalty: 0.05, fall_penalty: 0.1, posture_penalty: 4, slip_penalty: 2, smoothness_penalty: 1 },
  randomization: { motor_strength: 0.1, friction: 0.2, sensor_noise: 0.02 },
  body: null,
  learner: { type: "reinforcement", settings: { ...FALLBACK_REINFORCEMENT_DEFAULTS, value_hidden: FALLBACK_REINFORCEMENT_DEFAULTS.value_hidden.slice() } },
  eval_every: 10,
  eval_tries: DEFAULT_EVAL_TRIES,
  fixed_test_courses: true,
  checkpoint_every: 10,
};

export const FEATURE_HELP: Record<TerrainFeature, { label: string; help: string }> = {
  flat: { label: "Flat", help: "Level ground. Always included." },
  slope: { label: "Slopes", help: "Ramps up and down." },
  rough: { label: "Rough", help: "Continuous small bumps underfoot." },
  step: { label: "Steps", help: "A single ledge up or down." },
  stairs: { label: "Stairs", help: "A run of steps in a row." },
  gap: { label: "Gaps", help: "A pit that has to be crossed." },
  hurdle: { label: "Hurdles", help: "A low wall or bump to get over." },
  platform: { label: "Moving platforms", help: "A pit crossed by riding a platform that slides across it. Puts moving parts on the training terrain." },
  seesaw: { label: "Seesaws", help: "A seesaw to walk over, which tips under the robot. Puts moving parts on the training terrain." },
  loose: { label: "Loose things", help: "Loose bars and balls lying in the way, to push past or climb over. Puts moving parts on the training terrain." },
};

/** Numeric fields shown under "Advanced", in display order. */
export interface NumericFieldDef {
  key: NumericKey;
  label: string;
  help: string;
  min: number;
  max: number;
  step: number;
  precision: number;
  unit?: string;
  integer?: boolean;
  group: "optimiser" | "episodes" | "fitness" | "gait" | "randomisation" | "bookkeeping";
}

export type NumericKey =
  | "clock_hz"
  | "courses_per_gen"
  | "course_length_scales"
  | "max_difficulty"
  | "max_episode_secs"
  | "min_avg_speed"
  | "finish_bonus"
  | "speed_bonus"
  | "effort_penalty"
  | "fall_penalty"
  | "posture_penalty"
  | "slip_penalty"
  | "smoothness_penalty"
  | "motor_strength"
  | "friction"
  | "sensor_noise"
  | "eval_every"
  | "eval_tries"
  | "checkpoint_every"
  | "seed";

export const ADVANCED_FIELDS: NumericFieldDef[] = [
  { key: "clock_hz", group: "optimiser", label: "Clock", help: "Frequency of the rhythmic clock inputs, a metronome for gaits. 0 removes them.", min: 0, max: 10, step: 0.1, precision: 2, unit: "Hz" },
  { key: "course_length_scales", group: "episodes", label: "Course length", help: "Start-to-goal distance of generated courses, in robot heights.", min: 2, max: 500, step: 1, precision: 1, unit: "× size" },
  { key: "max_difficulty", group: "episodes", label: "Max difficulty", help: "The curriculum never goes above this level.", min: 0, max: 1, step: 0.05, precision: 2 },
  { key: "min_avg_speed", group: "episodes", label: "Slowest allowed pace", help: "Each attempt gets the time it takes to cover its course at this average speed (a fraction of the robot's natural walking speed). 0 = always use the cap below.", min: 0, max: 2, step: 0.01, precision: 3, unit: "× ref" },
  { key: "max_episode_secs", group: "episodes", label: "Time limit cap", help: "No attempt lasts longer than this, however slow the pace setting allows.", min: 1, max: 600, step: 1, precision: 1, unit: "s" },
  { key: "finish_bonus", group: "fitness", label: "Finish bonus", help: "Reward for reaching the goal at all.", min: 0, max: 10, step: 0.1, precision: 2 },
  { key: "speed_bonus", group: "fitness", label: "Speed bonus", help: "Extra reward for reaching the goal quickly.", min: 0, max: 10, step: 0.1, precision: 2 },
  { key: "effort_penalty", group: "fitness", label: "Effort penalty", help: "Cost of motor effort: higher values favour calmer, efficient gaits.", min: 0, max: 2, step: 0.01, precision: 3 },
  { key: "fall_penalty", group: "fitness", label: "Fall penalty", help: "Cost of touching the ground with a fragile part.", min: 0, max: 5, step: 0.05, precision: 2 },
  { key: "posture_penalty", group: "gait", label: "Upright posture", help: "Rewards keeping the body upright and at its designed height instead of pitching, rocking or crouching. 0 switches it off.", min: 0, max: 20, step: 0.1, precision: 2 },
  { key: "slip_penalty", group: "gait", label: "Planted feet", help: "Rewards feet and wheels that grip instead of skating, scuffing or spinning. 0 switches it off.", min: 0, max: 20, step: 0.1, precision: 2 },
  { key: "smoothness_penalty", group: "gait", label: "Smooth motor commands", help: "Rewards smooth motor commands over jittery ones. 0 switches it off.", min: 0, max: 20, step: 0.1, precision: 2 },
  { key: "motor_strength", group: "randomisation", label: "Motor strength jitter", help: "Each attempt scales motor torque by up to ± this fraction, so the brain cannot rely on exact strength.", min: 0, max: 0.9, step: 0.01, precision: 2, unit: "±" },
  { key: "friction", group: "randomisation", label: "Friction jitter", help: "Each attempt scales friction by up to ± this fraction.", min: 0, max: 0.9, step: 0.01, precision: 2, unit: "±" },
  { key: "sensor_noise", group: "randomisation", label: "Sensor noise", help: "Random noise added to every input, in input units.", min: 0, max: 1, step: 0.01, precision: 3 },
  { key: "checkpoint_every", group: "bookkeeping", label: "Checkpoint every", help: "Generations between saved brains. The arena and the timeline use them.", min: 1, max: 1000, step: 1, precision: 0, integer: true, unit: "gens" },
  { key: "seed", group: "bookkeeping", label: "Seed", help: "Random seed. The same seed and settings reproduce the same run.", min: 0, max: 4294967295, step: 1, precision: 0, integer: true },
];

/** A numeric setting of the step-by-step learner. */
export type ReinforcementKey = Exclude<keyof ReinforcementConfig, "value_hidden">;

export interface ReinforcementFieldDef {
  key: ReinforcementKey;
  label: string;
  help: string;
  min: number;
  max: number;
  step: number;
  precision: number;
  unit?: string;
  integer?: boolean;
  /** Shown near the top of the dialog; the rest are under Advanced. */
  main?: boolean;
}

/**
 * Settings of the step-by-step learner, in display order. The limits are those of
 * `validate_train_config` (a value that must be above 0 gets a small
 * positive minimum here).
 */
export const REINFORCEMENT_FIELDS: ReinforcementFieldDef[] = [
  { key: "attempts", main: true, label: "Attempts per generation", help: "Attempts the brain makes each generation before it learns from them. More is steadier and slower.", min: MIN_ATTEMPTS, max: MAX_ATTEMPTS, step: 8, precision: 0, integer: true },
  { key: "action_noise", main: true, label: "Random nudges", help: "Size of the random nudges added to motor commands when training starts (a command goes from −1 to 1). Bigger tries out more; the size then adjusts by itself.", min: 0.01, max: 2, step: 0.05, precision: 2 },
  { key: "learning_rate", main: true, label: "Starting step size", help: "Size of a learning step when training starts. It then adjusts by itself: smaller after a step that changed the brain too much, larger after one that barely changed it.", min: 0.000001, max: 1, step: 0.00005, precision: 6 },
  { key: "horizon_secs", label: "Looks ahead", help: "Roughly the time ahead that still counts toward a motor command. Longer helps moves that take a while to pay off; shorter learns quicker.", min: 0.1, max: 60, step: 0.5, precision: 1, unit: "s" },
  { key: "gae_lambda", label: "Trust in what happened", help: "When it judges a command: 1 trusts only what actually happened afterwards, 0 trusts only its own expectation. Higher is fairer but noisier.", min: 0, max: 1, step: 0.01, precision: 3 },
  { key: "clip", label: "Largest change per update", help: "Most that one update may change the likelihood of a command, as a fraction. Smaller is steadier but slower.", min: 0.01, max: 1, step: 0.01, precision: 2 },
  { key: "epochs", label: "Passes per update", help: "Passes over a generation's attempts when it learns from them.", min: 1, max: MAX_EPOCHS, step: 1, precision: 0, integer: true },
  { key: "minibatch", label: "Moments per learning step", help: "Moments of the attempts in each small learning step. Larger is steadier; smaller takes more steps.", min: MIN_MINIBATCH, max: MAX_MINIBATCH, step: 256, precision: 0, integer: true },
];

/** A setting of the earlier learner, evolution (only brains trained that way show these). */
export type EvolutionKey = "population" | "sigma" | "learning_rate" | "weight_decay";

export interface EvolutionFieldDef {
  key: EvolutionKey;
  label: string;
  help: string;
  min: number;
  max: number;
  step: number;
  precision: number;
  integer?: boolean;
}

/** `MAX_POPULATION` (limits.rs). */
export const MAX_POPULATION = 8192;

/**
 * Evolution's own settings, in display order, with the limits of
 * `validate_train_config`. Shown only when a brain that learned by
 * evolution has its settings changed: a new brain always learns step by step.
 */
export const EVOLUTION_FIELDS: EvolutionFieldDef[] = [
  { key: "population", label: "Variations per generation", help: `Changed copies of the brain that try the courses each generation: an even number from 8 to ${MAX_POPULATION}. More is steadier and slower.`, min: 8, max: MAX_POPULATION, step: 2, precision: 0, integer: true },
  { key: "sigma", label: "Size of a change", help: "Distance of each copy's numbers from the brain's. Bigger tries out more; smaller fine-tunes.", min: 0.0001, max: 10, step: 0.005, precision: 4 },
  { key: "learning_rate", label: "Step size", help: "Step of the brain toward the copies that did better, each generation.", min: 0.00001, max: 10, step: 0.005, precision: 5 },
  { key: "weight_decay", label: "Pull toward zero", help: "Pull of the brain's numbers back toward zero each generation, which keeps them from growing without need. 0 switches it off.", min: 0, max: 1, step: 0.001, precision: 4 },
];

export const VALUE_HIDDEN_HELP = `Neurons per hidden layer of a second network that guesses how well things will go from each moment. It is used only while training and is never part of the brain. Up to ${MAX_HIDDEN_LAYERS} layers of 1 to ${MAX_HIDDEN_UNITS}.`;

/** Shown with the generated-terrain switch, not under Advanced. */
export const COURSES_PER_GEN_FIELD: NumericFieldDef = {
  key: "courses_per_gen",
  group: "episodes",
  label: "Generated courses per generation",
  help: "Freshly generated courses every variation tries each generation. More is fairer but slower.",
  min: 1,
  max: 64,
  step: 1,
  precision: 0,
  integer: true,
};

/** Shown under "Test courses", not under Advanced. */
export const EVAL_EVERY_FIELD: NumericFieldDef = {
  key: "eval_every",
  group: "bookkeeping",
  label: "Test every",
  help: "Generations between tests of the best brain.",
  min: 1,
  max: 1000,
  step: 1,
  precision: 0,
  integer: true,
  unit: "gens",
};

/** Shown under "Test courses", not under Advanced. */
export const EVAL_TRIES_FIELD: NumericFieldDef = {
  key: "eval_tries",
  group: "bookkeeping",
  label: "Tries per course",
  help: "Tries per test course: one as it is, the others with slightly different motor strength, grip and sensor noise. The score is the share of tries that reach the goal; more tries give a steadier score.",
  min: 1,
  max: MAX_EVAL_TRIES,
  step: 1,
  precision: 0,
  integer: true,
};

export const GROUP_LABELS: Record<NumericFieldDef["group"], string> = {
  optimiser: "Learning",
  episodes: "Courses & episodes",
  fitness: "Fitness",
  gait: "Gait quality (divides the score)",
  randomisation: "Randomisation",
  bookkeeping: "Checkpoints & seed",
};

/** The editable form. Everything is a plain value; `hidden` is text like "32, 32". */
export interface ConfigForm {
  features: TerrainFeature[];
  auto_curriculum: boolean;
  start_difficulty: number;
  use_library_courses: boolean;
  /** Train on terrain generated fresh each generation. */
  generatedTerrain: boolean;
  /** Saved courses set to Training (`practice_courses`). */
  practiceCourses: string[];
  /**
   * Saved courses set to Test (`test_courses`): null when no saved course is
   * set to Neither, so every saved course not trained on is tested (also one
   * saved later). See `courseRole` and `setCourseRole`.
   */
  testCourses: string[] | null;
  hidden: string;
  numbers: Record<NumericKey, number>;
  /** Step-by-step settings; `value_hidden` is edited as `valueHidden`. */
  reinforcement: ReinforcementConfig;
  /** Hidden layers of the expectation network, as text like "64, 64". */
  valueHidden: string;
  /** Evolution's settings (used only for a brain that learns by evolution). */
  evolution: Record<EvolutionKey, number>;
}

/**
 * The saved courses a config practises on: `practice_courses` when set,
 * otherwise (older sessions) the courses whose role is "train".
 */
export function practiceIds(c: TrainConfig, library: ReadonlyArray<{ id: string; role: string }>): string[] {
  if (c.practice_courses) return c.practice_courses.slice();
  return c.use_library_courses ? library.filter((x) => x.role === "train").map((x) => x.id) : [];
}

/** What a run does with a saved course. */
export type CourseRole = "training" | "test" | "neither";

/** `VALIDATION_COURSES` (trainer.rs): the generated test courses, fixed seeds, never trained on. */
export const VALIDATION_COURSES = 32;
/** `MAX_PRACTICE_COURSES` (limits.rs). */
export const MAX_PRACTICE_COURSES = 64;
/** `MAX_TEST_COURSES` (limits.rs). */
export const MAX_TEST_COURSES = 256;

/** A saved course's role in a form: Training if trained on, else Test if tested, else Neither. */
export function courseRole(f: Pick<ConfigForm, "practiceCourses" | "testCourses">, id: string): CourseRole {
  if (f.practiceCourses.includes(id)) return "training";
  return f.testCourses === null || f.testCourses.includes(id) ? "test" : "neither";
}

/**
 * The test list as the form keeps it: null when no saved course in
 * `library` is Neither, else the named ids that are not trained on.
 */
function normalTests(practice: string[], tests: string[] | null, library: ReadonlyArray<{ id: string }>): string[] | null {
  if (tests === null) return null;
  const named = tests.filter((id) => !practice.includes(id));
  return library.every((c) => practice.includes(c.id) || named.includes(c.id)) ? null : named;
}

/** The saved courses a config tests (`test_courses`, kept as the form keeps it). */
export function testIds(c: TrainConfig, library: ReadonlyArray<{ id: string; role: string }>): string[] | null {
  const practice = practiceIds(c, library);
  return normalTests(practice, c.test_courses ?? null, library);
}

/** The saved courses a config tests, in library order (those in `library` only). */
export function testedCourses<T extends { id: string; role: string }>(c: TrainConfig, library: readonly T[]): T[] {
  const f = { practiceCourses: practiceIds(c, library), testCourses: c.test_courses ?? null };
  return library.filter((x) => courseRole(f, x.id) === "test");
}

/** The form with one saved course set to `role`; Training and Test lists follow the library's order. */
export function setCourseRole(f: ConfigForm, id: string, role: CourseRole, library: ReadonlyArray<{ id: string }>): ConfigForm {
  const order = (ids: Set<string>) => [...library.map((c) => c.id).filter((x) => ids.has(x)), ...[...ids].filter((x) => !library.some((c) => c.id === x))];
  const practice = new Set(f.practiceCourses);
  if (role === "training") practice.add(id);
  else practice.delete(id);
  // Every saved course that is Test now (a null list names all of them).
  const tests = new Set(f.testCourses ?? library.map((c) => c.id).filter((x) => !f.practiceCourses.includes(x)));
  if (role === "test") tests.add(id);
  else tests.delete(id);
  const practiceCourses = order(practice);
  const wasNull = f.testCourses === null && role !== "neither";
  return { ...f, practiceCourses, testCourses: wasNull ? null : normalTests(practiceCourses, order(tests), library) };
}

/** How many saved courses have each role. */
export function roleCounts(f: Pick<ConfigForm, "practiceCourses" | "testCourses">, library: ReadonlyArray<{ id: string }>): Record<CourseRole, number> {
  const n: Record<CourseRole, number> = { training: 0, test: 0, neither: 0 };
  for (const c of library) n[courseRole(f, c.id)]++;
  return n;
}

/**
 * The form for a config. `library` supplies the default ticks (role "train")
 * when the config does not name its practice courses. The step-by-step
 * settings come from the config when it learns step by step, else (a server
 * default or an old brain by evolution) from `reinforcementDefaults`.
 */
export function toForm(
  c: TrainConfig,
  library: Array<{ id: string; role: string }> = [],
  reinforcementDefaults: ReinforcementConfig = FALLBACK_REINFORCEMENT_DEFAULTS,
): ConfigForm {
  const rl = copyReinforcement(reinforcementOf(c.learner) ?? reinforcementDefaults);
  return {
    reinforcement: rl,
    valueHidden: rl.value_hidden.join(", "),
    evolution: { population: c.population, sigma: c.sigma, learning_rate: c.learning_rate, weight_decay: c.weight_decay },
    generatedTerrain: c.courses_per_gen > 0,
    practiceCourses: practiceIds(c, library),
    testCourses: testIds(c, library),
    features: c.terrain.features.slice(),
    auto_curriculum: c.terrain.auto_curriculum,
    start_difficulty: c.terrain.start_difficulty,
    use_library_courses: c.use_library_courses,
    hidden: c.brain.hidden.join(", "),
    numbers: {
      clock_hz: c.brain.clock_hz,
      // Keep a sensible count to switch generated terrain back on with.
      courses_per_gen: c.courses_per_gen > 0 ? c.courses_per_gen : 6,
      course_length_scales: c.terrain.course_length_scales,
      max_difficulty: c.terrain.max_difficulty,
      max_episode_secs: c.max_episode_secs,
      min_avg_speed: c.min_avg_speed,
      finish_bonus: c.fitness.finish_bonus,
      speed_bonus: c.fitness.speed_bonus,
      effort_penalty: c.fitness.effort_penalty,
      fall_penalty: c.fitness.fall_penalty,
      posture_penalty: c.fitness.posture_penalty,
      slip_penalty: c.fitness.slip_penalty,
      smoothness_penalty: c.fitness.smoothness_penalty,
      motor_strength: c.randomization.motor_strength,
      friction: c.randomization.friction,
      sensor_noise: c.randomization.sensor_noise,
      eval_every: c.eval_every,
      // Sessions from before tries existed made one.
      eval_tries: c.eval_tries ?? 1,
      checkpoint_every: c.checkpoint_every,
      seed: c.seed,
    },
  };
}

/** Parse "32, 32" / "64 32" / "" into layer widths; null if malformed. */
export function parseHidden(text: string): number[] | null {
  const t = text.trim();
  if (t === "") return [];
  const parts = t.split(/[\s,x×]+/).filter(Boolean);
  const out: number[] = [];
  for (const p of parts) {
    const n = Number(p);
    if (!Number.isInteger(n) || n < 1 || n > 1024) return null;
    out.push(n);
  }
  return out.length > 8 ? null : out;
}

export interface FormProblem {
  field: string;
  message: string;
}

/** The step-by-step settings a form sends; null when its expectation network text does not parse. */
export function reinforcementFromForm(f: ConfigForm): ReinforcementConfig | null {
  const valueHidden = parseHidden(f.valueHidden);
  if (valueHidden === null) return null;
  const s = f.reinforcement;
  return { ...s, attempts: Math.round(s.attempts), epochs: Math.round(s.epochs), minibatch: Math.round(s.minibatch), value_hidden: valueHidden };
}

/** The checks of `validate_train_config` on evolution's settings, in the interface's words. */
export function validateEvolution(e: ConfigForm["evolution"]): FormProblem[] {
  const p: FormProblem[] = [];
  if (!Number.isInteger(e.population) || e.population < 8 || e.population > MAX_POPULATION || e.population % 2 !== 0) p.push({ field: "evo.population", message: `Variations per generation: an even number from 8 to ${MAX_POPULATION}.` });
  if (!(e.sigma > 0 && e.sigma <= 10)) p.push({ field: "evo.sigma", message: "Size of a change: above 0, at most 10." });
  if (!(e.learning_rate > 0 && e.learning_rate <= 10)) p.push({ field: "evo.learning_rate", message: "Step size: above 0, at most 10." });
  if (!(e.weight_decay >= 0 && e.weight_decay <= 1)) p.push({ field: "evo.weight_decay", message: "Pull toward zero: between 0 and 1." });
  return p;
}

/** The form's problems. `learner` "evolution": a brain that learns by evolution, whose evolution settings are checked instead of the step-by-step ones. */
export function validateForm(f: ConfigForm, learner: "evolution" | "reinforcement" = "reinforcement"): FormProblem[] {
  const p: FormProblem[] = [];
  if (parseHidden(f.hidden) === null) p.push({ field: "hidden", message: "Hidden layers: up to 8 whole numbers between 1 and 1024, e.g. 32, 32." });
  if (f.start_difficulty > f.numbers.max_difficulty) p.push({ field: "start_difficulty", message: "Start difficulty is above the maximum difficulty." });
  if (!f.generatedTerrain && f.practiceCourses.length === 0) p.push({ field: "practice", message: "Nothing to train on: set a saved course to Training, or switch generated terrain on." });
  if (f.practiceCourses.length > MAX_PRACTICE_COURSES) p.push({ field: "practice.max", message: `At most ${MAX_PRACTICE_COURSES} training courses.` });
  if (f.testCourses !== null && f.testCourses.length > MAX_TEST_COURSES) p.push({ field: "test.max", message: `At most ${MAX_TEST_COURSES} saved test courses.` });
  if (learner === "evolution") return [...p, ...validateEvolution(f.evolution)];
  const rl = reinforcementFromForm(f);
  if (rl === null) p.push({ field: "rl.value_hidden", message: `Expectation network: up to ${MAX_HIDDEN_LAYERS} whole numbers between 1 and ${MAX_HIDDEN_UNITS}, e.g. 64, 64.` });
  for (const x of validateReinforcement(rl ?? { ...f.reinforcement, value_hidden: [] })) p.push({ field: `rl.${x.field}`, message: x.message });
  return p;
}

/**
 * Build a TrainConfig from the form. Fields the form does not show are taken
 * from `base` (normally the server defaults). A new brain always learns step
 * by step and never tunes its body, whatever `base` says. Throws if the form
 * is invalid.
 */
export function fromForm(f: ConfigForm, base: TrainConfig): TrainConfig {
  const hidden = parseHidden(f.hidden);
  if (hidden === null) throw new Error("invalid hidden layers");
  const n = f.numbers;
  const int = (v: number) => Math.round(v);
  const features = ALL_TERRAIN_FEATURES.filter((x) => f.features.includes(x));
  const settings = reinforcementFromForm(f);
  if (settings === null) throw new Error("invalid expectation network layers");
  return {
    ...base,
    seed: int(n.seed),
    brain: { ...base.brain, hidden, clock_hz: n.clock_hz },
    courses_per_gen: f.generatedTerrain ? int(n.courses_per_gen) : 0,
    terrain: {
      ...base.terrain,
      features,
      course_length_scales: n.course_length_scales,
      start_difficulty: f.start_difficulty,
      max_difficulty: n.max_difficulty,
      auto_curriculum: f.auto_curriculum,
    },
    use_library_courses: f.practiceCourses.length > 0,
    practice_courses: f.practiceCourses.slice(),
    test_courses: f.testCourses === null ? null : f.testCourses.filter((id) => !f.practiceCourses.includes(id)),
    max_episode_secs: n.max_episode_secs,
    min_avg_speed: n.min_avg_speed,
    fitness: {
      ...base.fitness,
      finish_bonus: n.finish_bonus,
      speed_bonus: n.speed_bonus,
      effort_penalty: n.effort_penalty,
      fall_penalty: n.fall_penalty,
      posture_penalty: n.posture_penalty,
      slip_penalty: n.slip_penalty,
      smoothness_penalty: n.smoothness_penalty,
    },
    randomization: { motor_strength: n.motor_strength, friction: n.friction, sensor_noise: n.sensor_noise },
    body: null,
    learner: { type: "reinforcement", settings },
    eval_every: int(n.eval_every),
    eval_tries: Math.max(1, Math.min(MAX_EVAL_TRIES, int(n.eval_tries))),
    // A new session always tests on the fixed courses (the standard test needs them).
    fixed_test_courses: true,
    checkpoint_every: int(n.checkpoint_every),
  };
}

/** Widths of every layer including input and output (`BrainSpec::layer_sizes`). */
export function layerSizes(spec: BrainSpec, nInputs: number, nOutputs: number): number[] {
  return [nInputs, ...spec.hidden, nOutputs];
}

/** `BrainSpec::param_count`. */
export function paramCount(spec: BrainSpec, nInputs: number, nOutputs: number): number {
  const s = layerSizes(spec, nInputs, nOutputs);
  let total = 0;
  for (let i = 0; i + 1 < s.length; i++) total += s[i] * s[i + 1] + s[i + 1];
  return total;
}

export function brainSummary(spec: BrainSpec, layout: IoLayout): { sizes: number[]; params: number } {
  return {
    sizes: layerSizes(spec, layout.inputs.length, layout.outputs.length),
    params: paramCount(spec, layout.inputs.length, layout.outputs.length),
  };
}
