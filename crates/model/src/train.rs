use crate::course::CourseSpec;
use crate::layout::IoLayout;
use crate::robot::{JointId, PartId, RobotSpec, SensorId};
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
    /// A pit crossed by riding a platform that slides across it
    /// (`Motion::Slide`).
    Platform,
    /// A seesaw to walk over (`Motion::Hinge`).
    Seesaw,
    /// Loose bars and balls lying in the way (`Motion::Loose`).
    Loose,
}

impl TerrainFeature {
    /// The kinds made of static terrain only. This is what a new run uses
    /// unless told otherwise (`TrainConfig::default()`).
    pub const STATIC: [TerrainFeature; 7] = [
        TerrainFeature::Flat,
        TerrainFeature::Slope,
        TerrainFeature::Rough,
        TerrainFeature::Step,
        TerrainFeature::Stairs,
        TerrainFeature::Gap,
        TerrainFeature::Hurdle,
    ];

    /// The kinds that put moving parts on the course.
    pub const MOVING: [TerrainFeature; 3] = [
        TerrainFeature::Platform,
        TerrainFeature::Seesaw,
        TerrainFeature::Loose,
    ];

    /// Every kind: [`TerrainFeature::STATIC`] then [`TerrainFeature::MOVING`].
    pub const ALL: [TerrainFeature; 10] = [
        TerrainFeature::Flat,
        TerrainFeature::Slope,
        TerrainFeature::Rough,
        TerrainFeature::Step,
        TerrainFeature::Stairs,
        TerrainFeature::Gap,
        TerrainFeature::Hurdle,
        TerrainFeature::Platform,
        TerrainFeature::Seesaw,
        TerrainFeature::Loose,
    ];

    /// True for the kinds that put moving parts on the course.
    pub fn is_moving(self) -> bool {
        Self::MOVING.contains(&self)
    }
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
///
/// Most of it can be changed after the run has started (see "Changing the
/// settings" in [`crate::protocol`]);
/// [`validate_train_config_change`](crate::validate::validate_train_config_change)
/// names the settings that are fixed.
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
    ///   evaluation (`EvalStats::test`) unless `test_courses` leaves it out.
    ///   Ids that are not in the library, or whose course is invalid, are
    ///   skipped.
    ///
    /// The course's `role` is then only the default for a new run's choice.
    #[serde(default)]
    pub practice_courses: Option<Vec<String>>,
    /// Which of the held-out saved (library) courses each evaluation tests
    /// the run on, by id.
    ///
    /// * `None` (runs created before this field existed, and
    ///   `TrainConfig::default()`): every held-out course (see
    ///   `practice_courses`).
    /// * `Some(ids)`: of the held-out courses, only these. A held-out course
    ///   that is not named is used for nothing: it is neither trained on nor
    ///   tested. An id that is also practised on stays a practice course,
    ///   and ids that are not in the library are skipped.
    ///
    /// The generated validation courses are tested whatever this says. Not a
    /// fixed setting: it can change while the run exists.
    #[serde(default)]
    pub test_courses: Option<Vec<String>>,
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
    /// Let training change the robot's proportions as well as its brain.
    /// `None` (the default, and every run created before this field existed):
    /// the body stays exactly as designed.
    #[serde(default)]
    pub body: Option<BodyTuning>,
    /// How the brain is trained. The default, and every run created before
    /// this field existed, is evolution.
    #[serde(default)]
    pub learner: Learner,
    /// Run the held-out evaluation every this many generations.
    pub eval_every: u32,
    /// How many times each evaluation tries every course it scores (the
    /// validation set, the held-out courses and the practised ones),
    /// `1..=MAX_EVAL_TRIES`.
    ///
    /// The first try is always the plain one: no randomisation, exactly what
    /// a replay shows. Every further try runs under [`EVAL_VARIATION`] with a
    /// seed of its own, fixed by the run's seed, the course and the try's
    /// number. Every evaluation of a run therefore repeats the same
    /// conditions, and a change in the score comes from the brain, not from
    /// the draw. Evaluation never affects training: a run's `GenStats` are
    /// the same whatever this is.
    ///
    /// 1 (the value of every run created before this field existed) scores
    /// each course on the plain try alone.
    #[serde(default = "one_eval_try")]
    pub eval_tries: u32,
    /// The validation courses and the seeds of their tries do not depend on
    /// `seed`: every run of a robot of the same size with the same terrain
    /// settings is tested on the same courses under the same conditions.
    /// True for a new run. False (the value of every run created before
    /// this field existed) keeps that run's own courses, drawn from its
    /// seed, so its history stays comparable with itself.
    ///
    /// With this on, the standard terrain settings
    /// ([`TerrainConfig::benchmark`]) and `eval_tries == BENCHMARK_TRIES`,
    /// the validation set *is* the standard test, and `EvalStats::benchmark`
    /// equals `EvalStats::validation`.
    #[serde(default)]
    pub fixed_test_courses: bool,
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

/// The conditions every evaluation try after the first runs under (see
/// [`TrainConfig::eval_tries`]): motors up to 10 % stronger or weaker,
/// friction up to 20 % higher or lower, and a little sensor noise. The same
/// for every run, whatever its own training `randomization`, so scores from
/// different runs mean the same thing.
pub const EVAL_VARIATION: Randomization = Randomization {
    motor_strength: 0.1,
    friction: 0.2,
    sensor_noise: 0.02,
};

/// Largest [`TrainConfig::eval_tries`].
pub const MAX_EVAL_TRIES: u32 = 16;
/// [`TrainConfig::eval_tries`] of a new run.
pub const DEFAULT_EVAL_TRIES: u32 = 5;

fn one_eval_try() -> u32 {
    1
}

// ---------------------------------------------------------------------------
// Body tuning (evolving bodies, stage 1)
// ---------------------------------------------------------------------------

/// Lets a run tune the robot's proportions while it trains the brain.
///
/// The set of parts, joints and sensors never changes, so the brain's inputs
/// and outputs stay the same. Every individual of a generation is a slightly
/// different body together with a slightly different brain; the champion is
/// the optimiser's mean of both. The design the run started from
/// (`RunDetail::robot`) is the reference for everything below.
///
/// **What a value may do.** Each tuned value is the design's value times a
/// factor within `1 / (1 + range) ..= 1 + range` (a rangefinder direction
/// instead turns by at most `range` radians either way), and always stays
/// inside the hard limits of `limits.rs`:
///
/// - `lengths`: the length of each bone (capsule). A bone is stretched along
///   its own axis about the hinge that joins it to the rest of the body on
///   the core's side; hinges and rangefinders on it move in proportion, and
///   everything attached beyond it moves with them, unchanged in shape. The
///   core part is stretched about the middle of its hinges. A bone that is
///   part of a closed loop of joints keeps its length.
/// - `radii`: the thickness of each bone and the radius of each wheel.
/// - `densities`: the density of each part.
/// - `motors`: `max_torque` and `max_speed` of each driven joint.
/// - `joint_limits`: `min` and `max` of each limited joint (0 stays 0).
/// - `sensors`: the direction and the range of each rangefinder.
///
/// **What keeps it honest.**
///
/// - Terrain, time limits and observation scales stay those of the design
///   (`RobotSpec::scale` of the design), so a longer leg really is longer
///   against the same obstacle.
/// - After the factors are applied the body is brought inside `budget`
///   using only values that are being tuned, so locked and switched-off
///   things never change. In this order: the tuned lengths and radii are
///   shrunk by one common factor until the rest pose fits the size budget;
///   the tuned densities are scaled by one factor until the mass is inside
///   the mass budget, and if the body is still too heavy (densities locked
///   or switched off) the tuned lengths and radii are shrunk further; the
///   tuned motor torques are scaled down by one factor until the total
///   motor power fits the power budget. The upper limits therefore always
///   hold; the lower mass limit holds whenever densities are tuned.
/// - The result always passes `validate_robot` with no error, and every
///   hinge stays inside the parts it joins.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodyTuning {
    /// How far one value may move from the design, as a fraction above 0:
    /// 0.3 keeps every factor between 1 / 1.3 and 1.3.
    pub range: f32,
    pub lengths: bool,
    pub radii: bool,
    pub densities: bool,
    pub motors: bool,
    pub joint_limits: bool,
    pub sensors: bool,
    /// Keep mirror-image parts (with their joints and sensors) identical: a
    /// pair shares one set of values. Two parts are a pair when reflecting
    /// one across the vertical line through the core part's centre gives the
    /// other, with the same density and friction. Pairs are found once, on
    /// the design. Locking either half of a pair (a part, or one of the
    /// pair's matching joints or sensors) locks both halves. A pair's joints
    /// keep the relation the design gives their limits: equal, or reflected.
    pub mirror: bool,
    /// Parts that stay exactly as designed (length, radius and density).
    /// Ids that are not in the robot are ignored.
    pub locked_parts: Vec<PartId>,
    /// Joints whose motor and limits stay exactly as designed.
    pub locked_joints: Vec<JointId>,
    /// Sensors that stay exactly as designed.
    pub locked_sensors: Vec<SensorId>,
    pub budget: BodyBudget,
}

/// Limits on the whole body, each a multiple (≥ 1) of the design's own value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodyBudget {
    /// The rest pose's bounding box may be at most `size ×` as wide and at
    /// most `size ×` as tall as the design's.
    pub size: f32,
    /// Total mass stays within `design mass / mass ..= design mass × mass`.
    pub mass: f32,
    /// Total motor power, `Σ max_torque × max_speed` over driven joints, may
    /// be at most `power ×` the design's. 1 = the motors may only be
    /// rearranged, not strengthened.
    pub power: f32,
}

impl Default for BodyTuning {
    /// What the interface starts from when body tuning is switched on
    /// (`GET /api/body-defaults`).
    fn default() -> Self {
        Self {
            range: 0.3,
            lengths: true,
            radii: true,
            densities: true,
            motors: true,
            joint_limits: true,
            sensors: true,
            mirror: true,
            locked_parts: Vec::new(),
            locked_joints: Vec::new(),
            locked_sensors: Vec::new(),
            budget: BodyBudget {
                size: 1.2,
                mass: 1.2,
                power: 1.0,
            },
        }
    }
}

/// Largest [`BodyTuning::range`].
pub const MAX_BODY_RANGE: f32 = 1.0;
/// Largest value of any [`BodyBudget`] field.
pub const MAX_BODY_BUDGET: f32 = 4.0;

/// Size of a body, for comparing a tuned body with its design.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodyStats {
    /// Total mass, kg.
    pub mass: f32,
    /// Width and height of the rest pose's bounding box, metres.
    pub width: f32,
    pub height: f32,
    /// Total motor power, `Σ max_torque × max_speed` over driven joints.
    pub power: f32,
    /// How far the tuned values have moved from the design: the mean over
    /// them of `|ln factor| / ln(1 + range)` (for a rangefinder direction,
    /// `|turn| / range`). 0 = the design, 1 = every value at its limit.
    pub change: f32,
}

/// `POST /api/body-plan`: what a [`BodyTuning`] would tune on a robot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodyPlanRequest {
    pub robot: RobotSpec,
    pub tuning: BodyTuning,
}

/// The answer to a [`BodyPlanRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodyPlan {
    /// How many independent values evolution would tune (0 = nothing to
    /// tune: everything is locked or switched off).
    pub values: u32,
    /// The mirror-image part pairs that would be kept identical. Empty
    /// unless `tuning.mirror`.
    pub pairs: Vec<[PartId; 2]>,
    /// Parts whose length cannot be tuned because they are in a closed loop
    /// of joints.
    pub loop_parts: Vec<PartId>,
    /// The design's own size, which the budgets are multiples of.
    pub design: BodyStats,
}

// ---------------------------------------------------------------------------
// Learner
// ---------------------------------------------------------------------------

/// How a run trains its brain. Both learners produce the same thing, a
/// [`BrainSnapshot`] that drives the robot with no randomness, and are
/// judged by the same evaluation.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum Learner {
    /// Evolution (the default, and every run created before this field
    /// existed). Each generation a population of slightly different brains
    /// each runs every course of the generation; an attempt is scored as a
    /// whole, and the brain moves toward the variations that scored better.
    /// Uses `population`, `sigma`, `learning_rate` and `weight_decay`.
    #[default]
    Evolution,
    /// Reinforcement: one brain learns from feedback at every tick of every
    /// attempt, instead of one score per attempt.
    ///
    /// A round (it counts as a generation everywhere: statistics,
    /// checkpoints, the curriculum, replays) is:
    ///
    /// 1. `settings.attempts` complete attempts in all, shared among the
    ///    round's courses, which are chosen exactly as evolution chooses a
    ///    generation's courses
    ///    (`courses_per_gen` generated ones at the curriculum's difficulties
    ///    plus the practised saved courses), with the usual randomisation.
    ///    The brain's motor commands get small random nudges (independent
    ///    Gaussian noise per command and tick, whose size is learned).
    /// 2. One update of the brain from those attempts: commands that led to
    ///    better feedback than expected become more likely (proximal policy
    ///    optimisation with generalised advantage estimates; a second
    ///    network, kept in the checkpoint and never shown, estimates what to
    ///    expect).
    ///
    /// The feedback per tick is built from the same ingredients as an
    /// attempt's score (`FitnessWeights`): progress toward the goal as it
    /// happens, the finish and speed bonuses on arrival, the fall penalty on
    /// a fall, and running costs for effort, posture, slipping and jerky
    /// commands. `crates/train` documents the exact formula.
    ///
    /// The champion is the brain without nudges. As with evolution it runs
    /// the round's courses once per round: that gives
    /// `GenStats::champion_fitness` and `champion_completion` and drives
    /// the curriculum. `fitness_best`, `fitness_mean` and `fitness_median`
    /// are over the round's attempts, scored with the usual attempt score;
    /// `population_completion` is the share of attempts that reached the
    /// goal. In a swarm replay robot 0 is the champion and the others are
    /// the same brain with nudges.
    ///
    /// Not used: `population`, `sigma`, `learning_rate`, `weight_decay`.
    /// Body tuning (`TrainConfig::body`) needs evolution.
    Reinforcement { settings: ReinforcementConfig },
}

impl Learner {
    pub fn kind(&self) -> LearnerKind {
        match self {
            Learner::Evolution => LearnerKind::Evolution,
            Learner::Reinforcement { .. } => LearnerKind::Reinforcement,
        }
    }
}

/// Which [`Learner`] a run uses, without its settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum LearnerKind {
    #[default]
    Evolution,
    Reinforcement,
}

/// Settings of [`Learner::Reinforcement`]. `GET /api/reinforcement-defaults`
/// returns `ReinforcementConfig::default()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct ReinforcementConfig {
    /// Attempts per round: the total number of nudged attempts in a round,
    /// shared as evenly as possible among the round's courses (attempt `i`
    /// runs course `i mod C`), not a number per course.
    /// `GenStats::episodes` counts these plus the champion's one episode
    /// per course.
    pub attempts: u32,
    /// Step size of the brain's updates when training starts. From then on
    /// it adapts after every gradient step so that one step changes the
    /// chances of the commands by about the same amount (an approximate KL
    /// divergence near 0.01): it shrinks when a step moved the brain too
    /// far and grows when it barely moved it, within 1e-5..1e-2.
    pub learning_rate: f32,
    /// Size of the random nudges when training starts: the standard
    /// deviation of the noise added to each motor command, in command units
    /// (a command ranges over −1..1). It is learned from then on.
    pub action_noise: f32,
    /// How far ahead feedback counts, seconds: feedback `t` seconds after a
    /// command is weighted by `exp(−t / horizon_secs)`.
    pub horizon_secs: f32,
    /// How much an advantage estimate trusts the feedback actually received
    /// over the value estimate, 0..=1 (the λ of generalised advantage
    /// estimation).
    pub gae_lambda: f32,
    /// How far one update may move the chance of a command, as a ratio
    /// (the clip range of proximal policy optimisation).
    pub clip: f32,
    /// Passes over a round's attempts per update.
    pub epochs: u32,
    /// Ticks per gradient step.
    pub minibatch: u32,
    /// Hidden layer widths of the network that estimates what to expect.
    pub value_hidden: Vec<u32>,
}

impl Default for ReinforcementConfig {
    fn default() -> Self {
        Self {
            attempts: 128,
            // Measured on the Walker (crates/train/src/reinforce.rs docs and
            // docs/measurements.md): a fixed 3e-4 learned a third as fast; 10 s instead of
            // 3 s weighs speed less against gait quality.
            learning_rate: 1.0e-3,
            action_noise: 0.5,
            horizon_secs: 10.0,
            gae_lambda: 0.95,
            clip: 0.2,
            epochs: 6,
            minibatch: 4096,
            value_hidden: vec![64, 64],
        }
    }
}

/// Limits of [`ReinforcementConfig`].
pub const MAX_ATTEMPTS: u32 = 4096;
pub const MIN_ATTEMPTS: u32 = 8;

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
                // Static terrain only: the moving kinds are opt-in.
                features: TerrainFeature::STATIC.to_vec(),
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
            test_courses: None,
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
            body: None,
            learner: Learner::Evolution,
            eval_every: 10,
            eval_tries: DEFAULT_EVAL_TRIES,
            fixed_test_courses: true,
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
    /// Share of the tries that reached the goal, 0..=1: per course the
    /// fraction of its tries that finished, averaged over the courses. With
    /// one try per course this is the fraction of courses completed.
    pub completion: f32,
    /// Mean progress over every try of every course, 0..=1.
    pub progress: f32,
    /// Tries per course ([`TrainConfig::eval_tries`]). 0 in histories
    /// written before this field existed, which made one try.
    #[serde(default)]
    pub tries: u32,
    /// Fraction of the courses finished at every try, 0..=1. Read it through
    /// [`SetScore::always_completion`], which also covers old histories.
    #[serde(default)]
    pub always: f32,
    /// Fraction of the courses finished at one try or more, 0..=1. Read it
    /// through [`SetScore::ever_completion`].
    #[serde(default)]
    pub ever: f32,
}

impl SetScore {
    /// Fraction of the courses finished at every try. For a history written
    /// before tries existed (`tries == 0`) that is `completion`.
    pub fn always_completion(&self) -> f32 {
        if self.tries == 0 { self.completion } else { self.always }
    }

    /// Fraction of the courses finished at one try or more. For a history
    /// written before tries existed (`tries == 0`) that is `completion`.
    pub fn ever_completion(&self) -> f32 {
        if self.tries == 0 { self.completion } else { self.ever }
    }
}

/// The champion's result on one held-out course.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct CourseScore {
    /// Library course id, or `None` for a generated validation course.
    pub course_id: Option<String>,
    pub name: String,
    pub difficulty: Option<f32>,
    /// The first try: no randomisation, which is what a replay of this
    /// course shows.
    pub result: EpisodeResult,
    /// Tries made on this course ([`TrainConfig::eval_tries`]). 0 in
    /// histories written before this field existed: one try, `result`.
    #[serde(default)]
    pub tries: u32,
    /// How many of the tries reached the goal. Read it through
    /// [`CourseScore::tally`], which also covers old histories.
    #[serde(default)]
    pub finished: u32,
}

impl CourseScore {
    /// `(tries that reached the goal, tries made)`; for a history written
    /// before tries existed, the single try in `result`.
    pub fn tally(&self) -> (u32, u32) {
        if self.tries == 0 {
            (self.result.reached as u32, 1)
        } else {
            (self.finished, self.tries)
        }
    }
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
    /// The held-out library courses the run is tested on: those it does not
    /// practise on (see `TrainConfig::practice_courses`; for older runs, the
    /// courses with role `test`), without the ones `TrainConfig::test_courses`
    /// leaves out. `None` if there are none.
    pub test: Option<SetScore>,
    /// Per-course detail for the `test` set, in library order.
    pub test_courses: Vec<CourseScore>,
    /// The champion's result on each library course the run practises on, in
    /// library order. These are *seen* courses: how well it has learned them,
    /// not a generalisation measurement. Empty when the run practises on no
    /// library course, and in histories written before this field existed.
    #[serde(default)]
    pub practice_courses: Vec<CourseScore>,
    /// The champion's body at this evaluation, when the run tunes its body
    /// (`TrainConfig::body`). `None` for a fixed body.
    #[serde(default)]
    pub body: Option<BodyStats>,
    /// The standard test, the one score that means the same for every brain
    /// of every robot: [`BENCHMARK_COURSES`] generated courses with fixed
    /// seeds, spread over difficulties 0..=1 like a validation set, made
    /// with the standard terrain settings ([`TerrainConfig::benchmark`]) and
    /// sized to the robot (to the run's reference scale for a body of a
    /// body search), each tried [`BENCHMARK_TRIES`] times: the first try
    /// plain, the others under `EVAL_VARIATION` with fixed seeds. Time
    /// limits are those of `TrainConfig::default()` (`max_episode_secs`,
    /// `min_avg_speed`), whatever the run's own. Nothing in it depends on
    /// the run's seed, its terrain settings, its time limits or its
    /// `eval_tries`, and its courses are never trained on.
    /// `SetScore::completion × n` is the number an interface shows as
    /// "courses out of 32". `None` in histories written before this field
    /// existed.
    #[serde(default)]
    pub benchmark: Option<SetScore>,
}

/// Courses in the standard test (`EvalStats::benchmark`).
pub const BENCHMARK_COURSES: u32 = 32;
/// Tries per course in the standard test.
pub const BENCHMARK_TRIES: u32 = 5;

impl TerrainConfig {
    /// The terrain settings of the standard test: static terrain kinds, the
    /// default course length, difficulties from 0 to 1. Equal to the terrain
    /// settings of `TrainConfig::default()`.
    pub fn benchmark() -> TerrainConfig {
        TerrainConfig {
            features: TerrainFeature::STATIC.to_vec(),
            course_length_scales: 15.0,
            start_difficulty: 0.0,
            max_difficulty: 1.0,
            auto_curriculum: true,
        }
    }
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
    /// True if the run tunes its body (`TrainConfig::body` is set): its
    /// champion then has its own body, which may differ from the robot the
    /// run started from.
    #[serde(default)]
    pub tunes_body: bool,
    /// How this run trains its brain (`TrainConfig::learner`, without its
    /// settings).
    #[serde(default)]
    pub learner: LearnerKind,
    /// Set when this run holds one body of a body search. Such a run's
    /// `robot_id` is the design's, and its robot (`RunDetail::robot`) is the
    /// body, so `robot_current` is true only for body 0. It is trained,
    /// stopped and deleted by its search, never on its own.
    #[serde(default)]
    pub search: Option<crate::search::SearchRef>,
    /// The newest brain's score on the standard test
    /// (`EvalStats::benchmark` completion, 0..=1), if it has been measured:
    /// by an evaluation while training, or by `POST /runs/{id}/benchmark`
    /// for a run from before the standard test existed. The one number that
    /// is comparable between any two runs.
    #[serde(default)]
    pub benchmark: Option<f32>,
    /// How many times new settings have taken hold in this run: the length
    /// of [`RunDetail::config_changes`]. A client that holds the run's
    /// detail reads it again when this differs from the summary it has.
    #[serde(default)]
    pub settings_changes: u32,
}

/// Everything about a run, as returned by `GET /api/runs/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct RunDetail {
    pub summary: RunSummary,
    pub config: TrainConfig,
    /// The robot exactly as it was when the run started (later edits to the
    /// library robot do not affect the run). For a run that tunes its body
    /// this is the design every tuned body is measured against.
    pub robot: RobotSpec,
    /// The champion's body at the newest brain (the live champion while the
    /// run trains, otherwise its last checkpoint), when the run tunes its
    /// body. Same ids, parts, joints and sensors as `robot`; only
    /// proportions differ. `None` for a fixed body.
    #[serde(default)]
    pub body: Option<RobotSpec>,
    pub layout: IoLayout,
    pub gens: Vec<GenStats>,
    pub evals: Vec<EvalStats>,
    /// Generations for which a checkpoint exists (replays can be requested at
    /// these).
    pub checkpoints: Vec<u32>,
    /// Where the run's settings changed (`PUT /runs/{id}/config`, or its
    /// search's): for each change, the generations completed when the new
    /// settings took hold, so generation `g + 1` is the first trained with
    /// them. Oldest first, no value twice. `config` is the newest; earlier
    /// settings are not kept. Charts mark these: scores before and after
    /// one can be on different courses and different rewards.
    #[serde(default)]
    pub config_changes: Vec<u32>,
}

/// Convenience bundle used by tests and tools: a robot with a course.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scenario {
    pub robot: RobotSpec,
    pub course: CourseSpec,
}
