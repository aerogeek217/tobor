//! Tobor's training loop: parallel rollouts, fitness, curriculum, held-out
//! evaluation, checkpoints and replay recording.
//!
//! # One generation ([`Trainer::step`])
//!
//! 1. **Courses.** `courses_per_gen` fresh courses from
//!    [`tobor_terrain::generate`] (seeds from the training stream, see
//!    [`seeds`]; difficulties spread below the curriculum level, see
//!    [`curriculum`]), plus up to [`LIBRARY_COURSES_PER_GEN`] practised
//!    library courses (rotating through the practice set, sorted by id, when
//!    it holds more; see *Practice and held-out courses* below). Each
//!    course's `CourseBlueprint` is built once per generation; library
//!    blueprints are cached across generations. `courses_per_gen` may be 0
//!    when the run practises on saved courses: the generation then runs only
//!    those.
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
//!    [`GenStats`]. With `courses_per_gen == 0` the curriculum is not
//!    updated: the level stays at `terrain.start_difficulty` (and
//!    `GenStats::difficulty` reports it).
//!
//! # Practice and held-out courses
//!
//! `config.practice_courses` decides which saved (library) courses a run
//! practises on; every evaluation scores the rest as held out
//! (`EvalStats::test`) and the practised ones as seen
//! (`EvalStats::practice_courses`, all of them, not one generation's
//! rotation).
//!
//! - `None` (legacy): valid courses with role `train` when
//!   `use_library_courses` (a `train` course sharing its id with a `test`
//!   course is skipped); the courses with role `test` are held out. A
//!   course that is deleted or becomes invalid simply drops out from the
//!   next generation.
//! - `Some(ids)`: the valid library courses whose id is in `ids` (repeats
//!   ignored; the first valid course in library order when the library
//!   repeats an id), whatever their role. Every other valid library course
//!   is held out. Ids not in the library are skipped.
//!
//! **Library edits during a run** ([`Trainer::set_library`]) take effect
//! from the next generation. With `Some(ids)` the trainer remembers the last
//! valid version it has seen of each practised course: an edit that keeps
//! the course valid replaces it, while deleting a practised course or making
//! it invalid leaves the trainer practising on that last valid version for
//! as long as it lives. So a run never drops to zero courses mid-run. That
//! memory is not part of a checkpoint: [`Trainer::restore`] starts from the
//! library it is given, and (like [`Trainer::new`]) fails with
//! [`TrainError::InvalidConfig`] when `courses_per_gen == 0` and none of the
//! chosen courses is in that library and valid.
//!
//! # Body tuning
//!
//! With `config.body` set, the optimiser's vector is the brain parameters
//! followed by one coordinate per body value (`tobor_morph`; a value is
//! [`BODY_STEP`] × its coordinate, which starts at 0 = the design). Every
//! individual of a generation, and the champion, is simulated with its own
//! body ([`tobor_morph::Morph::body`]), built into its own robot blueprint
//! whose reference scale is the design's: terrain, episode time limits and
//! observation scales never follow the tuned body. Evaluations report the
//! champion body's [`tobor_model::BodyStats`]; a [`Checkpoint`] rebuilds
//! the champion's body ([`Checkpoint::body`]); replays simulate and list
//! each robot's own body. With `config.body == None` nothing of this runs
//! and a run is bit-identical to one from before body tuning existed.
//!
//! # Changing structure (evolving bodies, stage 2)
//!
//! [`Trainer::new_pinned`] runs a body on a reference scale (the design's)
//! instead of its own, kept in the checkpoint; [`Trainer::inherit`] starts a
//! changed body from its parent (brain matched by id, see
//! `tobor_brain::inherit`, the learner's state, the curriculum and the
//! generation count); [`search`] is the search loop over bodies and
//! [`search_page`] its HTML page.
//!
//! # Changing the settings
//!
//! [`Trainer::set_config`] changes a run's settings from its next
//! generation, except those `tobor_model::validate_train_config_change`
//! fixes; nothing trained is reset (see its docs). [`Checkpoint::with_config`]
//! does the same to a saved run, so a run changed while stopped resumes as
//! one changed while training. A practised course the old settings did not
//! practise is taken from the library, one they did keeps the version the
//! trainer has.
//!
//! # Evaluation
//!
//! [`Trainer::evaluate`] tries every course it scores `config.eval_tries`
//! times: the plain try (seed 0, no randomisation) and further tries under
//! `EVAL_VARIATION` with seeds of their own (see [`EvalTries`]). Scores
//! follow `SetScore` and `CourseScore`; with one try they are exactly what
//! an evaluation was before tries existed. Evaluation reads only the
//! champion and draws nothing training uses, so `GenStats` and checkpoints
//! do not depend on `eval_tries`.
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
pub mod reinforce;
mod replay;
pub mod search;
pub mod search_page;
mod rollout;
pub mod seeds;
mod trainer;

pub use curriculum::Curriculum;
pub use replay::{MAX_SWARM, ReplayBody, ReplayData, ReplayRequest, replay};
pub use trainer::{
    BODY_STEP, Checkpoint, EvalTries, LIBRARY_COURSES_PER_GEN, NON_FINITE_FITNESS_FLOOR, PreparedConfig, Trainer,
    TryCourse, VALIDATION_BINS, VALIDATION_COURSES, benchmark_params, check_config_change, check_practice_courses, difficulty_bin,
    eval_try_options, set_score,
    trained_validation_indices, validation_is_benchmark, validation_params, validation_params_at,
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
