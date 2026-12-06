//! Tobor's training loop: parallel rollouts, fitness, curriculum, held-out
//! evaluation, checkpoints and replay recording.
//!
//! # One generation ([`Trainer::step`])
//!
//! 1. **Courses.** `courses_per_gen` fresh courses from
//!    [`tobor_terrain::generate`] (seeds from the training stream, see
//!    [`seeds`]; difficulties spread below the curriculum level, see
//!    [`curriculum`]), plus up to [`LIBRARY_COURSES_PER_GEN`] library courses
//!    with role `train` when `config.use_library_courses` (rotating through
//!    the library, sorted by id, when it holds more). Each course's
//!    `CourseBlueprint` is built once per generation; library blueprints are
//!    cached across generations.
//! 2. **Common random numbers.** Every individual — and the champion — runs
//!    every course of the generation with the *same* episode seed for that
//!    course slot, so randomization (motor strength, friction, sensor noise)
//!    is identical across the population and fitness differences come from
//!    the parameters alone.
//! 3. **Rollouts** over (individual × course) on the rayon pool, with
//!    per-thread reusable policy and observation/action buffers. The
//!    champion (the optimiser mean) is one extra individual.
//! 4. **Fitness** of an individual = mean of [`episode_fitness`] over its
//!    episodes. A non-finite episode fitness is replaced by
//!    [`NON_FINITE_FITNESS_FLOOR`] below the worst finite value (and counted),
//!    so it never reaches the optimiser unguarded.
//! 5. `tell` the optimiser, update the curriculum from the champion's
//!    completion of the harder half of the generated courses, and report
//!    [`GenStats`].
//!
//! # Determinism
//!
//! Everything derives from `config.seed` and the generation number through
//! counter-based hashes ([`seeds`]); there is no sequential RNG state. Results
//! are collected by index and reduced in a fixed order, so the `GenStats`
//! sequence (apart from timing fields) is identical for any thread count, and
//! `checkpoint()` → JSON → `restore()` continues bit-identically (given the
//! same library).

pub mod curriculum;
pub mod gait;
mod replay;
mod rollout;
pub mod seeds;
mod trainer;

pub use curriculum::Curriculum;
pub use replay::{MAX_SWARM, ReplayData, ReplayRequest, replay};
pub use trainer::{
    Checkpoint, LIBRARY_COURSES_PER_GEN, NON_FINITE_FITNESS_FLOOR, Trainer, VALIDATION_BINS, VALIDATION_COURSES,
    difficulty_bin, trained_validation_indices, validation_params,
};

use std::fmt;
use tobor_model::{EndReason, EpisodeResult, FitnessWeights, Issue};

/// Why a run could not be created, restored or replayed.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainError {
    /// The robot cannot be trained (validation errors, or no driven joint).
    InvalidRobot(Vec<Issue>),
    /// The training configuration has validation errors.
    InvalidConfig(Vec<Issue>),
    /// A course (e.g. a replay course) cannot be simulated.
    InvalidCourse(Vec<Issue>),
    /// The simulator refused the robot, course or brain settings.
    Sim(tobor_sim::SimError),
    /// A checkpoint is inconsistent or corrupt.
    BadCheckpoint(String),
    /// A brain snapshot does not fit the robot.
    BadBrain(String),
    /// A replay request is unusable (e.g. a swarm of 0).
    BadRequest(String),
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |f: &mut fmt::Formatter<'_>, what: &str, issues: &[Issue]| {
            write!(f, "invalid {what}")?;
            for i in issues
                .iter()
                .filter(|i| i.severity == tobor_model::Severity::Error)
            {
                write!(f, "; {}", i.message)?;
            }
            Ok(())
        };
        match self {
            TrainError::InvalidRobot(i) => list(f, "robot", i),
            TrainError::InvalidConfig(i) => list(f, "training config", i),
            TrainError::InvalidCourse(i) => list(f, "course", i),
            TrainError::Sim(e) => write!(f, "{e}"),
            TrainError::BadCheckpoint(m) => write!(f, "bad checkpoint: {m}"),
            TrainError::BadBrain(m) => write!(f, "bad brain: {m}"),
            TrainError::BadRequest(m) => write!(f, "bad replay request: {m}"),
        }
    }
}

impl std::error::Error for TrainError {}

impl From<tobor_sim::SimError> for TrainError {
    fn from(e: tobor_sim::SimError) -> Self {
        match e {
            tobor_sim::SimError::InvalidRobot(i) => TrainError::InvalidRobot(i),
            tobor_sim::SimError::InvalidCourse(i) => TrainError::InvalidCourse(i),
            other => TrainError::Sim(other),
        }
    }
}

/// Fitness of one episode, exactly as documented on [`FitnessWeights`]:
///
/// `(progress + reached · (finish_bonus + speed_bonus · (1 − secs / max_secs)))
///  / (1 + posture_penalty · posture + slip_penalty · slip
///       + smoothness_penalty · action_change)
///  − effort_penalty · effort − fall_penalty · fell`
///
/// where `fell` is 1 when the episode ended with [`EndReason::Fell`] and
/// `max_secs` is the episode's time limit. The time fraction
/// `secs / max_secs` is clamped to [0, 1] (it can only leave that range for
/// a non-positive or non-finite `max_secs`, in which case the speed term is
/// 0). The result may be non-finite only if `result` is.
pub fn episode_fitness(result: &EpisodeResult, weights: &FitnessWeights, max_secs: f32) -> f32 {
    let reached = if result.reached { 1.0 } else { 0.0 };
    let fell = if result.end == EndReason::Fell { 1.0 } else { 0.0 };
    let time_frac = if max_secs.is_finite() && max_secs > 0.0 {
        (result.secs / max_secs).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let earned = result.progress + reached * (weights.finish_bonus + weights.speed_bonus * (1.0 - time_frac));
    earned / weights.gait_divisor(result) - weights.effort_penalty * result.effort - weights.fall_penalty * fell
}

/// Time limit of an episode on `course` for a robot of `scale` metres
/// ([`tobor_model::TrainConfig::episode_secs`]).
pub fn episode_time_limit(config: &tobor_model::TrainConfig, scale: f32, course: &tobor_model::CourseSpec) -> f32 {
    config.episode_secs(scale, course)
}
