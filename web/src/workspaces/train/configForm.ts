// The "New run" settings form: a flat, editable view of TrainConfig with
// plain-language help per field, plus the brain-shape summary. Pure so the
// form <-> TrainConfig mapping can be tested.
import type { BodyTuning, BrainSpec, IoLayout, Learner, LearnerKind, ReinforcementConfig, TerrainFeature, TrainConfig } from "../../api/types";
import { ALL_TERRAIN_FEATURES, STATIC_TERRAIN_FEATURES } from "../../api/types";
import { FALLBACK_BODY_DEFAULTS, MAX_BODY_BUDGET, MAX_BODY_RANGE } from "../../model/body";
import { DEFAULT_EVAL_TRIES, MAX_EVAL_TRIES } from "./tries";
import {
  copyReinforcement,
  FALLBACK_REINFORCEMENT_DEFAULTS,
  learnerKind,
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
 * when the server is not reachable (browsing the form in local mode). Runs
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
  max_episode_secs: 120,
  min_avg_speed: 0.05,
  fitness: { finish_bonus: 1, speed_bonus: 0.5, effort_penalty: 0.05, fall_penalty: 0.1, posture_penalty: 4, slip_penalty: 2, smoothness_penalty: 1 },
  randomization: { motor_strength: 0.1, friction: 0.2, sensor_noise: 0.02 },
  body: null,
  learner: { type: "evolution" },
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
  platform: { label: "Moving platforms", help: "A pit crossed by riding a platform that slides across it. Puts moving parts on the practice terrain." },
  seesaw: { label: "Seesaws", help: "A seesaw to walk over, which tips under the robot. Puts moving parts on the practice terrain." },
  loose: { label: "Loose things", help: "Loose bars and balls lying in the way, to push past or climb over. Puts moving parts on the practice terrain." },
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
  /** Only shown for these learners (default: both). */
  learners?: LearnerKind[];
}

export type NumericKey =
  | "sigma"
  | "learning_rate"
  | "weight_decay"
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
  { key: "sigma", group: "optimiser", learners: ["evolution"], label: "Exploration (sigma)", help: "How far each trial brain strays from the current best guess. Larger explores more but learns noisier.", min: 0.001, max: 1, step: 0.005, precision: 3 },
  { key: "learning_rate", group: "optimiser", learners: ["evolution"], label: "Learning rate", help: "How big a step the brain takes toward better trials each generation.", min: 0.0001, max: 0.5, step: 0.005, precision: 4 },
  { key: "weight_decay", group: "optimiser", learners: ["evolution"], label: "Weight decay", help: "Gently pulls weights toward zero so the brain stays simple and generalises.", min: 0, max: 0.1, step: 0.001, precision: 4 },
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
  { key: "eval_every", group: "bookkeeping", label: "Evaluate every", help: "Test the champion on never-seen courses every this many generations.", min: 1, max: 1000, step: 1, precision: 0, integer: true, unit: "gens" },
  { key: "checkpoint_every", group: "bookkeeping", label: "Checkpoint every", help: "Save the brain every this many generations. The arena and the timeline use these saved brains.", min: 1, max: 1000, step: 1, precision: 0, integer: true, unit: "gens" },
  { key: "seed", group: "bookkeeping", label: "Seed", help: "Random seed. The same seed and settings reproduce the same run.", min: 0, max: 4294967295, step: 1, precision: 0, integer: true },
];

/** The Advanced fields shown for a learner. */
export function advancedFieldsFor(kind: LearnerKind): NumericFieldDef[] {
  return ADVANCED_FIELDS.filter((d) => !d.learners || d.learners.includes(kind));
}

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
  /** Shown with the choice of learner; the rest are under Advanced. */
  main?: boolean;
}

/**
 * Settings of "step by step", in display order. The limits are those of
 * `validate_train_config` (a value that must be above 0 gets a small
 * positive minimum here).
 */
export const REINFORCEMENT_FIELDS: ReinforcementFieldDef[] = [
  { key: "attempts", main: true, label: "Attempts per generation", help: "How many attempts the brain makes each generation before it learns from them. More learns steadier; each generation takes longer.", min: MIN_ATTEMPTS, max: MAX_ATTEMPTS, step: 8, precision: 0, integer: true },
  { key: "action_noise", main: true, label: "Random nudges", help: "How big the random nudges added to its motor commands are when training starts (a command goes from −1 to 1). Bigger nudges try out more; it learns how big they should be as it goes.", min: 0.01, max: 2, step: 0.05, precision: 2 },
  { key: "learning_rate", main: true, label: "Starting step size", help: "How big a step the brain takes each time it learns, when training starts. From then on the step adjusts by itself: it shrinks when a step changed the brain too much and grows when it barely changed it.", min: 0.000001, max: 1, step: 0.00005, precision: 6 },
  { key: "horizon_secs", label: "Looks ahead", help: "How far ahead what happens still counts toward a motor command, roughly. Longer helps moves that take a while to pay off; shorter learns quicker.", min: 0.1, max: 60, step: 0.5, precision: 1, unit: "s" },
  { key: "gae_lambda", label: "Trust in what happened", help: "When it judges a command: 1 trusts only what actually happened afterwards, 0 trusts only its own expectation. Higher is fairer but noisier.", min: 0, max: 1, step: 0.01, precision: 3 },
  { key: "clip", label: "Largest change per update", help: "How much one update may change how likely a command is, as a fraction. Smaller is steadier but slower.", min: 0.01, max: 1, step: 0.01, precision: 2 },
  { key: "epochs", label: "Passes per update", help: "How many times it goes over a generation's attempts when it learns from them.", min: 1, max: MAX_EPOCHS, step: 1, precision: 0, integer: true },
  { key: "minibatch", label: "Moments per learning step", help: "How many moments of the attempts each small learning step looks at. Larger is steadier; smaller takes more steps.", min: MIN_MINIBATCH, max: MAX_MINIBATCH, step: 256, precision: 0, integer: true },
];

export const VALUE_HIDDEN_HELP = `Neurons per hidden layer of a second network that guesses how well things will go from each moment. It is used only while training and is never part of the brain. Up to ${MAX_HIDDEN_LAYERS} layers of 1 to ${MAX_HIDDEN_UNITS}.`;

/** Shown with the generated-terrain switch, not under Advanced. */
export const COURSES_PER_GEN_FIELD: NumericFieldDef = {
  key: "courses_per_gen",
  group: "episodes",
  label: "Generated courses per generation",
  help: "How many freshly generated courses every variation of the brain tries each generation. More is fairer but slower.",
  min: 1,
  max: 64,
  step: 1,
  precision: 0,
  integer: true,
};

/** Shown with the saved courses (what tests it), not under Advanced. */
export const EVAL_TRIES_FIELD: NumericFieldDef = {
  key: "eval_tries",
  group: "bookkeeping",
  label: "Tries per test course",
  help: "Each time the brain is tested, every test course is tried this many times: once exactly as it is, and the other times with slightly different motor strength, grip and sensor noise. The score is the share of tries that reach the goal, so more tries give a steadier score that luck moves less. Testing is quick next to training.",
  min: 1,
  max: MAX_EVAL_TRIES,
  step: 1,
  precision: 0,
  integer: true,
};

export const GROUP_LABELS: Record<NumericFieldDef["group"], string> = {
  optimiser: "Learning",
  episodes: "Courses & episodes",
  fitness: "Fitness (what counts as good)",
  gait: "Gait quality (divides what an attempt earned, so moving always beats standing still)",
  randomisation: "Randomisation",
  bookkeeping: "Evaluation & checkpoints",
};

/** The editable form. Everything is a plain value; `hidden` is text like "32, 32". */
export interface ConfigForm {
  population: number;
  features: TerrainFeature[];
  auto_curriculum: boolean;
  start_difficulty: number;
  use_library_courses: boolean;
  /** Practise on terrain generated fresh each generation. */
  generatedTerrain: boolean;
  /** Saved courses it practises on (ticked); the rest are held out to test it. */
  practiceCourses: string[];
  hidden: string;
  numbers: Record<NumericKey, number>;
  /** "Tune the body": off sends `body: null`. */
  tuneBody: boolean;
  /** The tuning sent when `tuneBody` is on (kept while it is off, so switching back restores it). */
  body: BodyTuning;
  /** How it learns. Body tuning is only sent with evolution. */
  learner: LearnerKind;
  /** Step-by-step settings (kept while evolution is chosen); `value_hidden` is edited as `valueHidden`. */
  reinforcement: ReinforcementConfig;
  /** Hidden layers of the expectation network, as text like "64, 64". */
  valueHidden: string;
}

const copyTuning = (t: BodyTuning): BodyTuning => ({
  ...t,
  locked_parts: t.locked_parts.slice(),
  locked_joints: t.locked_joints.slice(),
  locked_sensors: t.locked_sensors.slice(),
  budget: { ...t.budget },
});

/** The six "what may change" switches, in display order, in plain words. */
export const BODY_SWITCHES: Array<{ key: "lengths" | "radii" | "densities" | "motors" | "joint_limits" | "sensors"; label: string; help: string }> = [
  { key: "lengths", label: "Bone lengths", help: "Bones get longer or shorter along their own line; whatever is attached further out moves with them. Bones in a closed loop of joints keep their length." },
  { key: "radii", label: "Thickness and wheel size", help: "How thick each bone is and how big each wheel is." },
  { key: "densities", label: "Weight", help: "How heavy each part is for its size (its density)." },
  { key: "motors", label: "Motors", help: "How strong and how fast each motor is." },
  { key: "joint_limits", label: "Joint limits", help: "How far each limited joint can bend either way." },
  { key: "sensors", label: "Sensors", help: "Which way each rangefinder looks and how far it sees." },
];

export type LockKind = "part" | "joint" | "sensor";

const LOCK_FIELD: Record<LockKind, "locked_parts" | "locked_joints" | "locked_sensors"> = { part: "locked_parts", joint: "locked_joints", sensor: "locked_sensors" };

export function isLocked(t: BodyTuning, kind: LockKind, id: number): boolean {
  return t[LOCK_FIELD[kind]].includes(id);
}

/**
 * Lock or unlock a part, joint or sensor. With `partner` (its mirror image,
 * when mirror pairs are kept identical) both change together, since a pair
 * shares one set of values.
 */
export function toggleLock(t: BodyTuning, kind: LockKind, id: number, partner?: number): BodyTuning {
  const field = LOCK_FIELD[kind];
  const set = new Set(t[field]);
  const ids = partner !== undefined ? [id, partner] : [id];
  const lock = !set.has(id);
  for (const x of ids) {
    if (lock) set.add(x);
    else set.delete(x);
  }
  return { ...copyTuning(t), [field]: [...set].sort((a, b) => a - b) };
}

/**
 * The saved courses a config practises on: `practice_courses` when set,
 * otherwise (older sessions) the courses whose role is "train".
 */
export function practiceIds(c: TrainConfig, library: Array<{ id: string; role: string }>): string[] {
  if (c.practice_courses) return c.practice_courses.slice();
  return c.use_library_courses ? library.filter((x) => x.role === "train").map((x) => x.id) : [];
}

/**
 * The form for a config. `library` supplies the default ticks (role "train")
 * when the config does not name its practice courses.
 */
export function toForm(
  c: TrainConfig,
  library: Array<{ id: string; role: string }> = [],
  bodyDefaults: BodyTuning = FALLBACK_BODY_DEFAULTS,
  reinforcementDefaults: ReinforcementConfig = FALLBACK_REINFORCEMENT_DEFAULTS,
): ConfigForm {
  const kind = learnerKind(c.learner);
  const rl = copyReinforcement(reinforcementOf(c.learner) ?? reinforcementDefaults);
  return {
    learner: kind,
    reinforcement: rl,
    valueHidden: rl.value_hidden.join(", "),
    tuneBody: c.body !== null && kind === "evolution",
    body: copyTuning(c.body ?? bodyDefaults),
    generatedTerrain: c.courses_per_gen > 0,
    practiceCourses: practiceIds(c, library),
    population: c.population,
    features: c.terrain.features.slice(),
    auto_curriculum: c.terrain.auto_curriculum,
    start_difficulty: c.terrain.start_difficulty,
    use_library_courses: c.use_library_courses,
    hidden: c.brain.hidden.join(", "),
    numbers: {
      sigma: c.sigma,
      learning_rate: c.learning_rate,
      weight_decay: c.weight_decay,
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

export function validateForm(f: ConfigForm): FormProblem[] {
  const p: FormProblem[] = [];
  const evolution = f.learner === "evolution";
  if (evolution && (!Number.isInteger(f.population) || f.population < 2 || f.population % 2 !== 0)) {
    p.push({ field: "population", message: "Population must be an even number of at least 2 (trial brains come in mirrored pairs)." });
  }
  if (parseHidden(f.hidden) === null) p.push({ field: "hidden", message: "Hidden layers: up to 8 whole numbers between 1 and 1024, e.g. 32, 32." });
  if (f.start_difficulty > f.numbers.max_difficulty) p.push({ field: "start_difficulty", message: "Start difficulty is above the maximum difficulty." });
  if (!f.generatedTerrain && f.practiceCourses.length === 0) p.push({ field: "practice", message: "Tick at least one saved course to practise on, or switch generated terrain on." });
  if (!evolution) {
    const rl = reinforcementFromForm(f);
    if (rl === null) p.push({ field: "rl.value_hidden", message: `Expectation network: up to ${MAX_HIDDEN_LAYERS} whole numbers between 1 and ${MAX_HIDDEN_UNITS}, e.g. 64, 64.` });
    for (const x of validateReinforcement(rl ?? { ...f.reinforcement, value_hidden: [] })) p.push({ field: `rl.${x.field}`, message: x.message });
  }
  if (f.tuneBody && evolution) {
    const b = f.body;
    if (!(b.range > 0 && b.range <= MAX_BODY_RANGE)) p.push({ field: "body.range", message: `How far a value may move: above 0 and at most ${Math.round(MAX_BODY_RANGE * 100)} %.` });
    const ok = (v: number) => v >= 1 && v <= MAX_BODY_BUDGET;
    if (!ok(b.budget.size) || !ok(b.budget.mass) || !ok(b.budget.power)) p.push({ field: "body.budget", message: `Each limit on the whole body must be between 1× and ${MAX_BODY_BUDGET}× the design.` });
  }
  return p;
}

/**
 * Build a TrainConfig from the form. Fields the form does not show are taken
 * from `base` (normally the server defaults). Throws if the form is invalid.
 */
export function fromForm(f: ConfigForm, base: TrainConfig): TrainConfig {
  const hidden = parseHidden(f.hidden);
  if (hidden === null) throw new Error("invalid hidden layers");
  const n = f.numbers;
  const int = (v: number) => Math.round(v);
  const features = ALL_TERRAIN_FEATURES.filter((x) => f.features.includes(x));
  let learner: Learner = { type: "evolution" };
  if (f.learner === "reinforcement") {
    const settings = reinforcementFromForm(f);
    if (settings === null) throw new Error("invalid expectation network layers");
    learner = { type: "reinforcement", settings };
  }
  return {
    ...base,
    seed: int(n.seed),
    brain: { ...base.brain, hidden, clock_hz: n.clock_hz },
    population: int(f.population),
    sigma: n.sigma,
    learning_rate: n.learning_rate,
    weight_decay: n.weight_decay,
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
    // Body tuning needs evolution.
    body: f.tuneBody && f.learner === "evolution" ? copyTuning(f.body) : null,
    learner,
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
