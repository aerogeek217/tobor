use crate::course::CourseSpec;
use crate::layout::IoLayout;
use crate::robot::RobotSpec;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

// ---------------------------------------------------------------------------
// Brain
// ---------------------------------------------------------------------------

/// Shape of the policy network: a fully connected MLP with tanh hidden units
/// and tanh outputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BrainSpec {
    /// Hidden layer widths, input side first. May be empty (a linear policy).
    pub hidden: Vec<u32>,
    /// Frequency of the rhythmic clock inputs, Hz. 0 removes them.
    pub clock_hz: f32,
}

impl Default for BrainSpec {
    fn default() -> Self {
        Self {
            hidden: vec![32, 32],
            clock_hz: 1.5,
        }
    }
}

impl BrainSpec {
    /// Widths of every layer including input and output.
    pub fn layer_sizes(&self, n_inputs: usize, n_outputs: usize) -> Vec<usize> {
        let mut sizes = Vec::with_capacity(self.hidden.len() + 2);
        sizes.push(n_inputs);
        sizes.extend(self.hidden.iter().map(|&h| h as usize));
        sizes.push(n_outputs);
        sizes
    }

    /// Length of the flat parameter vector. See [`BrainSnapshot::params`] for
    /// its layout.
    pub fn param_count(&self, n_inputs: usize, n_outputs: usize) -> usize {
        self.layer_sizes(n_inputs, n_outputs)
            .windows(2)
            .map(|w| w[0] * w[1] + w[1])
            .sum()
    }
}

/// A complete, runnable brain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BrainSnapshot {
    pub spec: BrainSpec,
    pub layout: IoLayout,
    /// Flat parameters. For each layer in order (input side first): the weight
    /// matrix row-major as `[out][in]`, then the bias vector `[out]`.
    /// Layer output = `tanh(W · input + b)`, including the final layer.
    pub params: Vec<f32>,
}

// ---------------------------------------------------------------------------
// Procedural terrain
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum TerrainFeature {
    /// Level ground.
    Flat,
    /// Ramps up and down.
    Slope,
    /// Continuous small bumps.
    Rough,
    /// A single ledge up or down.
    Step,
    /// A run of steps.
    Stairs,
    /// A pit that must be crossed.
    Gap,
    /// A low wall or bump to get over.
    Hurdle,
}

impl TerrainFeature {
    pub const ALL: [TerrainFeature; 7] = [
        TerrainFeature::Flat,
        TerrainFeature::Slope,
        TerrainFeature::Rough,
        TerrainFeature::Step,
        TerrainFeature::Stairs,
        TerrainFeature::Gap,
        TerrainFeature::Hurdle,
    ];
}

/// Inputs to the procedural course generator. The same params always produce
/// the same course.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct GenParams {
    pub seed: u32,
    /// 0 = trivial (nearly flat), 1 = hardest.
    pub difficulty: f32,
    /// Robot scale in metres (`RobotSpec::scale`). Obstacle sizes are
    /// proportional to it.
    pub scale: f32,
    /// Start-to-goal distance in metres.
    pub length: f32,
    /// Which obstacle kinds may appear. `Flat` is always allowed.
    pub features: Vec<TerrainFeature>,
}

// ---------------------------------------------------------------------------
// Training configuration
// ---------------------------------------------------------------------------

/// Everything that defines a training run besides the robot itself.
/// `GET /api/train-defaults` returns `TrainConfig::default()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct TrainConfig {
    pub seed: u32,
    pub brain: BrainSpec,
    /// Individuals per generation. Must be even (antithetic pairs).
    pub population: u32,
    /// Standard deviation of parameter perturbations.
    pub sigma: f32,
    pub learning_rate: f32,
    pub weight_decay: f32,
    /// Fresh generated courses each individual runs per generation. May be 0
    /// only when `practice_courses` names at least one course: the run then
    /// practises on saved courses alone (the curriculum difficulty stays at
    /// `terrain.start_difficulty`, since no generated course is trained on).
    pub courses_per_gen: u32,
    pub terrain: TerrainConfig,
    /// Also train on library courses whose role is `train`. Only consulted
    /// when `practice_courses` is `None`.
    pub use_library_courses: bool,
    /// Which saved (library) courses this run practises on, by id.
    ///
    /// * `None` (runs created before this field existed, and
    ///   `TrainConfig::default()`): every library course whose role is
    ///   `train`, when `use_library_courses`; courses whose role is `test`
    ///   are held out.
    /// * `Some(ids)`: exactly these courses, whatever their role. Every other
    ///   library course is held out: never trained on, and scored by each
    ///   evaluation (`EvalStats::test`). Ids that are not in the library, or
    ///   whose course is invalid, are skipped.
    ///
    /// The course's `role` is then only the default for a new run's choice.
    #[serde(default)]
    pub practice_courses: Option<Vec<String>>,
    /// Hard cap on the time limit of an episode, seconds.
    pub max_episode_secs: f32,
    /// Each episode's time limit is the time needed to cover the course's
    /// start-to-goal distance at this average speed, given as a fraction of
    /// `speed_ref(robot scale)`, capped at `max_episode_secs` (and at least
    /// `MIN_EPISODE_SECS`). A slow, steady gait is therefore never timed out
    /// on a long course, and a small robot is not given a tall robot's time.
    /// 0 = every episode gets `max_episode_secs`.
    #[serde(default)]
    pub min_avg_speed: f32,
    pub fitness: FitnessWeights,
    pub randomization: Randomization,
    /// Run the held-out evaluation every this many generations.
    pub eval_every: u32,
    /// Save a checkpoint every this many generations.
    pub checkpoint_every: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct TerrainConfig {
    pub features: Vec<TerrainFeature>,
    /// Start-to-goal distance of generated courses, in robot scales.
    pub course_length_scales: f32,
    pub start_difficulty: f32,
    pub max_difficulty: f32,
    /// Raise difficulty automatically as the champion masters the current
    /// level. When false, difficulty stays at `start_difficulty`.
    pub auto_curriculum: bool,
}

/// Fitness of one episode =
/// `(progress + reached · (finish_bonus + speed_bonus · (1 − secs / max_secs)))
///  / (1 + posture_penalty · posture + slip_penalty · slip
///       + smoothness_penalty · action_change)
///  − effort_penalty · effort − fall_penalty · fell`,
/// where `max_secs` is the episode's time limit and `posture`, `slip` and
/// `action_change` are the gait-quality measures of [`EpisodeResult`].
///
/// The gait-quality terms *divide* what the episode earned instead of being
/// subtracted from it: a clumsy gait earns less for the same progress, but
/// progress always beats standing still, so the terms shape *how* a robot
/// moves without ever making "do nothing" the best strategy (which large
/// subtractive penalties do early in training). Every weight may be 0 to
/// switch its term off.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct FitnessWeights {
    pub finish_bonus: f32,
    pub speed_bonus: f32,
    pub effort_penalty: f32,
    pub fall_penalty: f32,
    /// Weight of [`EpisodeResult::posture`]: keeps the core upright and at
    /// its designed height instead of pitching, rocking or crouching.
    #[serde(default)]
    pub posture_penalty: f32,
    /// Weight of [`EpisodeResult::slip`]: keeps feet planted while they
    /// touch the ground (no skating, scuffing, dragging or wheelspin).
    #[serde(default)]
    pub slip_penalty: f32,
    /// Weight of [`EpisodeResult::action_change`]: favours smooth motor
    /// commands over jittery ones.
    #[serde(default)]
    pub smoothness_penalty: f32,
}

impl FitnessWeights {
    /// The most the subtractive terms can take away (`effort_penalty +
    /// fall_penalty`; each measure is at most 1). The gait-quality terms
    /// only scale the earned part, which is never negative.
    pub fn total_penalty(&self) -> f32 {
        self.effort_penalty + self.fall_penalty
    }

    /// The divisor applied to what an episode earned:
    /// `1 + posture_penalty · posture + slip_penalty · slip +
    /// smoothness_penalty · action_change` (≥ 1 for valid weights).
    pub fn gait_divisor(&self, r: &EpisodeResult) -> f32 {
        1.0 + self.posture_penalty * r.posture + self.slip_penalty * r.slip + self.smoothness_penalty * r.action_change
    }
}

/// Per-episode physics jitter, each drawn uniformly. Values are fractions:
/// 0.1 means ±10 %.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct Randomization {
    /// Scales every motor's `max_torque`.
    pub motor_strength: f32,
    /// Scales every part's friction.
    pub friction: f32,
    /// Additive uniform noise on every observation, in observation units.
    pub sensor_noise: f32,
}

impl Randomization {
    pub const NONE: Randomization = Randomization {
        motor_strength: 0.0,
        friction: 0.0,
        sensor_noise: 0.0,
    };
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            brain: BrainSpec::default(),
            // 256 gave the biped twice the generations per minute of 512 with
            // a gradient that was still good enough (measured in wave 2).
            population: 256,
            sigma: 0.08,
            learning_rate: 0.02,
            weight_decay: 0.002,
            courses_per_gen: 6,
            terrain: TerrainConfig {
                features: TerrainFeature::ALL.to_vec(),
                // At 30 the biped (46 m courses) ran out of time rather than
                // skill and never completed a validation course; at 15 it
                // reached 84 % in 12 minutes (measured in wave 2).
                course_length_scales: 15.0,
                start_difficulty: 0.0,
                max_difficulty: 1.0,
                auto_curriculum: true,
            },
            use_library_courses: true,
            practice_courses: None,
            // Time limits scale with course length and robot size; the cap
            // only matters for very long courses.
            max_episode_secs: 120.0,
            min_avg_speed: 0.05,
            fitness: FitnessWeights {
                finish_bonus: 1.0,
                speed_bonus: 0.5,
                effort_penalty: 0.05,
                fall_penalty: 0.1,
                // Measured on the biped (tobor-train gait): mean torso tilt
                // 37–54° → ~15°, flight 29–45 % → ~18 %, feet alternating
                // instead of bounding or scooting; it also learned faster.
                posture_penalty: 4.0,
                slip_penalty: 2.0,
                smoothness_penalty: 1.0,
            },
            randomization: Randomization {
                motor_strength: 0.1,
                friction: 0.2,
                sensor_noise: 0.02,
            },
            eval_every: 10,
            checkpoint_every: 10,
        }
    }
}

// ---------------------------------------------------------------------------
// Results and statistics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum EndReason {
    /// A part came within `goal_radius` of the goal.
    Reached,
    /// A fragile part touched terrain.
    Fell,
    /// No new best progress for too long.
    Stalled,
    /// The time limit ran out.
    TimeUp,
    /// The robot left the course (fell off the bottom or strayed far away),
    /// or the simulation became non-finite.
    OutOfBounds,
}

/// Outcome of one episode, as reported by the simulator. Positions are in the
/// simulator's canonical frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct EpisodeResult {
    pub end: EndReason,
    pub reached: bool,
    /// Best progress achieved, 0..=1:
    /// `1 − (closest core-to-goal distance) / (start-to-goal distance)`,
    /// and exactly 1 if the goal was reached.
    pub progress: f32,
    /// Simulated seconds elapsed.
    pub secs: f32,
    /// Dimensionless motor effort, 0..=1: time-averaged motor power as a
    /// fraction of the robot's maximum available power. 0 = motors idle.
    pub effort: f32,
    /// Where the core was when the episode ended.
    pub final_x: f32,
    pub final_y: f32,
    /// How far the core part's pose was from its rest pose, time-averaged,
    /// 0..=1: per tick `|θ| / π + max(0, 1 − h / h_rest)` capped at 1, where
    /// `θ` is the core's rotation from rest and `h` the height of the core's
    /// centre above the robot's lowest point (`h_rest` the same in the rest
    /// pose). 0 = upright at full height; a steady 18° lean scores 0.1, as
    /// does crouching to 90 % of the rest height.
    #[serde(default)]
    pub posture: f32,
    /// How much touching parts slid along the ground, 0..=1: the distance
    /// skated (every tick, the horizontal speed of each touching part's
    /// contact point, summed over parts and time) ÷ the distance progressed
    /// toward the goal (at least one robot scale), capped at 1. 0 = planted
    /// feet and rolling wheels; 0.3 = 30 % of the way was covered by
    /// skating, scuffing, dragging a part or spinning wheels.
    #[serde(default)]
    pub slip: f32,
    /// How abruptly the brain changed its outputs: mean over ticks and
    /// outputs of `|a(t) − a(t−1)| / 2`, 0..=1 (0 = constant outputs, 1 =
    /// every output flipping between −1 and +1 every tick).
    #[serde(default)]
    pub action_change: f32,
}

/// Per-generation statistics, pushed live during training.
///
/// **Generation numbering, everywhere in the protocol:** a generation number
/// is the count of generations *completed*. The untrained brain is generation
/// 0 (it is evaluated and checkpointed before training starts). The first
/// `GenStats` therefore has `generation == 1`, and `RunSummary::generation`
/// equals the `generation` of the latest `GenStats`. `EvalStats::generation`
/// and checkpoint generations use the same count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct GenStats {
    pub run_id: String,
    /// Generations completed, including this one (the first is 1).
    pub generation: u32,
    /// Wall-clock training time so far, seconds (excludes paused time).
    pub elapsed_secs: f32,
    pub fitness_best: f32,
    pub fitness_mean: f32,
    pub fitness_median: f32,
    /// Fitness of the champion (the optimiser's current mean parameters) on
    /// this generation's courses.
    pub champion_fitness: f32,
    /// Fraction of this generation's courses the champion completed.
    pub champion_completion: f32,
    /// Fraction of all episodes in this generation that reached the goal.
    pub population_completion: f32,
    /// Curriculum difficulty used for this generation, 0..=1.
    pub difficulty: f32,
    pub episodes: u32,
    /// Physics steps simulated in this generation.
    pub sim_steps: f64,
    /// Physics steps per wall-clock second in this generation.
    pub steps_per_sec: f32,
    /// Simulated seconds in this generation, summed over every episode.
    /// `sim_secs / wall-clock seconds of the generation` is the "× real time"
    /// rate, independent of what a backend calls a physics step.
    #[serde(default)]
    pub sim_secs: f32,
}

/// Aggregate score over a set of courses.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SetScore {
    /// Number of courses in the set.
    pub n: u32,
    /// Fraction completed, 0..=1.
    pub completion: f32,
    /// Mean progress, 0..=1.
    pub progress: f32,
}

/// The champion's result on one held-out course.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct CourseScore {
    /// Library course id, or `None` for a generated validation course.
    pub course_id: Option<String>,
    pub name: String,
    pub difficulty: Option<f32>,
    pub result: EpisodeResult,
}

/// Held-out evaluation of the champion: the generalisation measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct EvalStats {
    pub run_id: String,
    /// Generations completed when this evaluation ran (0 = untrained).
    pub generation: u32,
    /// Fixed set of generated courses whose seeds are never used in training,
    /// spread over the full difficulty range `[0, max_difficulty]`.
    pub validation: SetScore,
    /// The validation courses whose difficulty is at or below the curriculum
    /// level at the time of the evaluation (never fewer than the
    /// `VALIDATION_TRAINED_MIN` easiest ones): generalisation to unseen
    /// terrain of the kind the brain has been trained on. This is the
    /// headline number (`RunSummary::validation_completion`).
    ///
    /// A run with no generated courses (`courses_per_gen == 0`) has no
    /// curriculum level, so for it this is the whole validation set (equal
    /// to `validation`).
    #[serde(default)]
    pub validation_trained: SetScore,
    /// Validation completion in four equal difficulty bins over
    /// `[0, max_difficulty]`, easiest first (a course on a boundary belongs
    /// to the harder bin; `max_difficulty` itself to the last). Empty only in
    /// histories written before this field existed.
    #[serde(default)]
    pub validation_bins: Vec<SetScore>,
    /// The held-out library courses: those the run does not practise on (see
    /// `TrainConfig::practice_courses`; for older runs, the courses with role
    /// `test`). `None` if there are none.
    pub test: Option<SetScore>,
    /// Per-course detail for the `test` set, in library order.
    pub test_courses: Vec<CourseScore>,
    /// The champion's result on each library course the run practises on, in
    /// library order. These are *seen* courses: how well it has learned them,
    /// not a generalisation measurement. Empty when the run practises on no
    /// library course, and in histories written before this field existed.
    #[serde(default)]
    pub practice_courses: Vec<CourseScore>,
}

impl EvalStats {
    /// The headline generalisation number: `validation_trained` completion,
    /// or `validation` completion for histories written before
    /// `validation_trained` existed.
    pub fn headline_completion(&self) -> f32 {
        if self.validation_trained.n > 0 {
            self.validation_trained.completion
        } else {
            self.validation.completion
        }
    }
}

/// Shortest time limit `TrainConfig::min_avg_speed` can produce, seconds.
pub const MIN_EPISODE_SECS: f32 = 10.0;

impl TrainConfig {
    /// Time limit of an episode on `course` for a robot of `scale` metres;
    /// see [`TrainConfig::min_avg_speed`].
    pub fn episode_secs(&self, scale: f32, course: &CourseSpec) -> f32 {
        let cap = self.max_episode_secs;
        if !(self.min_avg_speed > 0.0) {
            return cap;
        }
        let speed = self.min_avg_speed * crate::speed_ref(scale);
        let secs = course.start.distance(course.goal) / speed;
        if secs.is_finite() { secs.clamp(MIN_EPISODE_SECS.min(cap), cap) } else { cap }
    }
}

/// Minimum number of validation courses in `EvalStats::validation_trained`.
pub const VALIDATION_TRAINED_MIN: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum RunStatus {
    Running,
    Paused,
    /// Not currently training; can be resumed from its last checkpoint.
    Stopped,
}

/// One training run, as listed by `GET /api/runs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct RunSummary {
    pub id: String,
    pub robot_id: String,
    pub robot_name: String,
    pub status: RunStatus,
    /// Generations completed.
    pub generation: u32,
    /// Unix time the run was created, seconds.
    pub created_at: f64,
    pub elapsed_secs: f32,
    pub difficulty: f32,
    /// Most recent checkpointed generation, if any. Replays can be requested
    /// at any checkpointed generation.
    pub last_checkpoint: Option<u32>,
    /// Latest held-out validation completion on the trained difficulty range
    /// (`EvalStats::headline_completion`), if evaluated yet.
    pub validation_completion: Option<f32>,
    /// Latest held-out test-course completion, if any test courses exist.
    pub test_completion: Option<f32>,
    /// `GenStats::champion_completion` of the latest generation: the fraction
    /// of the courses it is practising on that the champion finished. `None`
    /// before the first generation.
    #[serde(default)]
    pub champion_completion: Option<f32>,
    /// True while the library still holds a robot with `robot_id` whose body
    /// (everything except its name) is identical to the snapshot this run
    /// trains. False once that robot has been edited or deleted: the run's
    /// brain then belongs to an earlier body. The server computes this each
    /// time it reports a summary; the stored value means nothing.
    #[serde(default)]
    pub robot_current: bool,
}

/// Everything about a run, as returned by `GET /api/runs/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct RunDetail {
    pub summary: RunSummary,
    pub config: TrainConfig,
    /// The robot exactly as it was when the run started (later edits to the
    /// library robot do not affect the run).
    pub robot: RobotSpec,
    pub layout: IoLayout,
    pub gens: Vec<GenStats>,
    pub evals: Vec<EvalStats>,
    /// Generations for which a checkpoint exists (replays can be requested at
    /// these).
    pub checkpoints: Vec<u32>,
}

/// Convenience bundle used by tests and tools: a robot with a course.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scenario {
    pub robot: RobotSpec,
    pub course: CourseSpec,
}
