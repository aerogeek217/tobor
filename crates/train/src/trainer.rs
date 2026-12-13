//! [`Trainer`] (one run in memory) and [`Checkpoint`].

use crate::curriculum::Curriculum;
use crate::reinforce::{self, AttemptCtx, RoundDiagnostics};
use crate::rollout::{Rollout, Worker};
use crate::seeds;
use crate::{TrainError, episode_fitness};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tobor_brain::{EsConfig, Mlp, OpenAiEs, Optimizer, OptimizerState, Ppo, PpoState, restore_optimizer};
use tobor_model::{
    BodyStats, BrainSnapshot, CourseRole, CourseScore, CourseSpec, EpisodeResult, EvalStats, GenParams,
    GenStats, IoLayout, Issue, IssueTarget, Learner, Randomization, ReinforcementConfig, RobotSpec, SetScore,
    Severity, TrainConfig, has_errors, io_layout, validate_course, validate_robot, validate_train_config,
    validate_train_config_change,
};
use tobor_morph::Morph;
use tobor_sim::{CourseBlueprint, EpisodeOptions, RobotBlueprint};

/// With body tuning the optimiser's vector is the brain parameters followed
/// by one coordinate `z` per body value, and the body value is
/// `BODY_STEP × z` (see `tobor_morph` for what a value does). So the
/// evolution strategy perturbs a body value by `BODY_STEP × σ` and Adam
/// moves it by up to about `BODY_STEP × learning rate` per generation,
/// while brain weights keep σ and the learning rate as configured. Weight
/// decay pulls every `z` toward 0, the design. Stored in each checkpoint
/// (`Checkpoint::body_step`), so a change here does not alter old runs.
///
/// Chosen by measurement (Walker, default settings and tuning, 120
/// generations, seeds 1 and 2): with 1 the body barely moved (`change`
/// 0.19–0.24) and validation was level with the fixed body; with 3 it moved
/// about three times as far (0.57–0.61) and validation was again level
/// within seed noise (mean of the last three evaluations 15.0 and 15.7 of
/// 32 against 13.3 and 12.3 fixed).
pub const BODY_STEP: f32 = 3.0;

/// The body side of a run that tunes its body.
#[derive(Debug, Clone)]
struct BodyTuner {
    morph: Morph,
    /// Brain parameters in front of the body coordinates.
    n_brain: usize,
    step: f32,
    /// The design's `RobotSpec::scale`: every body's reference scale.
    scale: f32,
}

impl BodyTuner {
    fn new(robot: &RobotSpec, config: &TrainConfig, n_brain: usize, step: f32) -> Option<BodyTuner> {
        config.body.as_ref().map(|t| BodyTuner {
            morph: Morph::new(robot, t),
            n_brain,
            step,
            scale: robot.scale(),
        })
    }

    fn n_values(&self) -> usize {
        self.morph.n_values()
    }

    /// Body values of an optimiser vector (brain parameters, then `z`).
    fn values(&self, full: &[f32]) -> Vec<f32> {
        full.get(self.n_brain..).unwrap_or(&[]).iter().map(|z| z * self.step).collect()
    }

    fn body(&self, full: &[f32]) -> RobotSpec {
        self.morph.body(&self.values(full))
    }

    /// The blueprint of the body of `full`, with the design's reference
    /// scale. `tobor_morph` guarantees a valid body; should one ever fail,
    /// the design itself is simulated instead.
    fn blueprint(&self, full: &[f32], brain: &tobor_model::BrainSpec, fallback: &RobotBlueprint) -> RobotBlueprint {
        let body = self.body(full);
        match RobotBlueprint::with_reference_scale(&body, brain, self.scale) {
            Ok(bp) => bp,
            Err(_) => {
                debug_assert!(false, "tobor-morph produced an invalid body");
                fallback.clone()
            }
        }
    }
}

/// At most this many library `train` courses join a generation; with more in
/// the library, consecutive generations rotate through them (sorted by id).
pub const LIBRARY_COURSES_PER_GEN: usize = 4;

/// Size of the fixed validation set (difficulties evenly spread over
/// `[0, max_difficulty]`).
pub const VALIDATION_COURSES: u32 = 32;

/// A non-finite episode fitness is replaced by the worst finite fitness the
/// formula can produce (`−FitnessWeights::total_penalty()`) minus this.
pub const NON_FINITE_FITNESS_FLOOR: f32 = 1.0;

/// Number of equal difficulty bins in `EvalStats::validation_bins`.
pub const VALIDATION_BINS: usize = 4;

/// Bin of a validation course of difficulty `d` among [`VALIDATION_BINS`]
/// equal bins over `[0, max_d]`: a course on a boundary belongs to the
/// harder bin, `max_d` itself to the last.
pub fn difficulty_bin(d: f32, max_d: f32) -> usize {
    if !(max_d > 0.0) || !d.is_finite() {
        return 0;
    }
    // A small tolerance keeps exact boundaries (i/4 · max_d computed in f32)
    // in the harder bin.
    (((d / max_d) * VALIDATION_BINS as f32 + 1e-4).floor() as isize).clamp(0, VALIDATION_BINS as isize - 1) as usize
}

/// Indices of the validation courses in `EvalStats::validation_trained`:
/// every course with difficulty ≤ `level` (with a little tolerance), and at
/// least the [`tobor_model::VALIDATION_TRAINED_MIN`] easiest ones.
pub fn trained_validation_indices(difficulties: &[f32], level: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..difficulties.len()).collect();
    order.sort_by(|&a, &b| difficulties[a].total_cmp(&difficulties[b]).then(a.cmp(&b)));
    let min = (tobor_model::VALIDATION_TRAINED_MIN as usize).min(order.len());
    let mut out: Vec<usize> = order
        .iter()
        .enumerate()
        .filter(|&(rank, &i)| rank < min || difficulties[i] <= level + 1e-4)
        .map(|(_, &i)| i)
        .collect();
    out.sort_unstable();
    out
}

/// Checkpoint format version.
const CHECKPOINT_FORMAT: u32 = 1;

/// Everything needed to resume a run or to replay from it. Plain JSON via
/// serde. Randomness is counter-based (see [`crate::seeds`]), so no RNG state
/// is stored: `config.seed` plus `generation` determine every future draw.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    format: u32,
    run_id: String,
    robot: RobotSpec,
    config: TrainConfig,
    /// Generations completed.
    generation: u32,
    curriculum: Curriculum,
    /// The evolution strategy's state; absent for a reinforcement run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    optimizer: Option<OptimizerState>,
    /// The reinforcement learner's state (both networks and their
    /// optimisers); absent for an evolution run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reinforcement: Option<PpoState>,
    elapsed_secs: f64,
    /// [`BODY_STEP`] when the run was created, for runs that tune their
    /// body; absent otherwise (and in checkpoints written before body
    /// tuning existed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    body_step: Option<f32>,
    /// The scale the run is pinned to (see [`Trainer::new_pinned`]); absent
    /// for a run on its own robot's scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_scale: Option<f32>,
    /// Experimental reward terms of a reinforcement run (see
    /// [`reinforce::RewardExperiment`]); absent when they are all off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reward_experiment: Option<reinforce::RewardExperiment>,
}

impl Checkpoint {
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// The scale this run is pinned to, if any (see
    /// [`Trainer::new_pinned`]).
    pub fn reference_scale(&self) -> Option<f32> {
        self.reference_scale
    }

    /// A copy belonging to another run (`run_id`) whose robot has another
    /// id and name; everything else, the body, brain, learner state and
    /// reference scale included, is unchanged (for adopting a search's body
    /// as an ordinary run).
    pub fn renamed(&self, run_id: &str, robot_id: &str, robot_name: &str) -> Checkpoint {
        let mut c = self.clone();
        c.run_id = run_id.to_string();
        c.robot.id = robot_id.to_string();
        c.robot.name = robot_name.to_string();
        c
    }

    /// The scale terrain, time limits, observations and the validation set
    /// use: the pinned scale, or the robot's own.
    pub fn scale(&self) -> f32 {
        self.reference_scale.unwrap_or_else(|| self.robot.scale())
    }

    /// Generations completed when the checkpoint was taken.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn robot(&self) -> &RobotSpec {
        &self.robot
    }

    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    pub fn curriculum(&self) -> &Curriculum {
        &self.curriculum
    }

    /// Curriculum level at the checkpoint.
    pub fn difficulty(&self) -> f32 {
        self.curriculum.level
    }

    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed_secs as f32
    }

    /// The optimiser's mean: brain parameters, then any body coordinates.
    /// For a reinforcement run, the policy's parameters.
    fn mean(&self) -> Vec<f32> {
        match (&self.optimizer, &self.reinforcement) {
            (Some(OptimizerState::OpenAiEs(s)), _) => s.mean.clone(),
            (Some(other), _) => restore_optimizer(other.clone())
                .map(|o| o.mean().to_vec())
                .unwrap_or_default(),
            (None, Some(r)) => r.policy.clone(),
            (None, None) => Vec::new(),
        }
    }

    /// The spread of the random nudges per output (`exp(log_std)`), for a
    /// reinforcement run: what a swarm replay adds to the champion's
    /// commands. `None` for evolution.
    pub fn nudges(&self) -> Option<Vec<f32>> {
        self.reinforcement
            .as_ref()
            .map(|r| r.log_std.iter().map(|l| l.exp()).collect())
    }

    fn n_brain(&self) -> usize {
        let layout = io_layout(&self.robot, &self.config.brain);
        self.config.brain.param_count(layout.n_inputs(), layout.n_outputs())
    }

    /// The champion (optimiser mean) at this generation.
    pub fn brain(&self) -> BrainSnapshot {
        let mut params = self.mean();
        if self.config.body.is_some() {
            params.truncate(self.n_brain());
        }
        BrainSnapshot {
            spec: self.config.brain.clone(),
            layout: io_layout(&self.robot, &self.config.brain),
            params,
        }
    }

    /// How body coordinates map to body values ([`BODY_STEP`] at the run's
    /// creation).
    pub fn body_step(&self) -> f32 {
        self.body_step.unwrap_or(BODY_STEP)
    }

    /// The champion's body values at this generation (see `tobor_morph`),
    /// when the run tunes its body.
    pub fn body_values(&self) -> Option<Vec<f32>> {
        self.config.body.as_ref()?;
        let n = self.n_brain();
        let step = self.body_step();
        Some(self.mean().get(n..).unwrap_or(&[]).iter().map(|z| z * step).collect())
    }

    /// The champion's body at this generation, when the run tunes its body:
    /// rebuilt from the design (`robot`), the tuning and the body values.
    pub fn body(&self) -> Option<RobotSpec> {
        let tuning = self.config.body.as_ref()?;
        Some(Morph::new(&self.robot, tuning).body(&self.body_values()?))
    }

    /// Current perturbation σ (for swarm replays of an evolution run). For
    /// a reinforcement run, the mean spread of its nudges (see
    /// [`Self::nudges`]).
    pub fn sigma(&self) -> f32 {
        match (&self.optimizer, &self.reinforcement) {
            (Some(OptimizerState::OpenAiEs(s)), _) => s.sigma,
            (None, Some(r)) => mean_spread(&r.log_std),
            _ => self.config.sigma,
        }
    }

    /// This checkpoint with the settings changed to `new`, exactly as
    /// [`Trainer::set_config`] changes a trainer: restoring the result is
    /// the same as restoring this one and calling `set_config(new)` (a
    /// trainer's practised courses aside, which a restore always takes
    /// from the library). For changing the settings of a run that is not
    /// training. Refused, with the issues, when `new` is invalid or changes
    /// a fixed setting (see `tobor_model::validate_train_config_change`).
    /// Whether the run then has anything to practise on depends on the
    /// library and is checked when it is resumed (see
    /// [`check_practice_courses`]).
    pub fn with_config(&self, new: TrainConfig) -> Result<Checkpoint, TrainError> {
        check_config_change(&self.config, &new)?;
        let mut c = self.clone();
        c.curriculum.set_limits(&new.terrain);
        if let Some(state) = &c.optimizer {
            let mut es = OpenAiEs::restore(state.clone()).map_err(|e| TrainError::BadCheckpoint(e.to_string()))?;
            es.retune(new.population as usize, new.sigma, new.learning_rate, new.weight_decay)
                .map_err(|e| config_issue(e.to_string()))?;
            c.optimizer = Some(es.save());
        }
        c.config = new;
        Ok(c)
    }
}

/// Refuses `new` as a change of a run's settings `old`: any error of
/// `tobor_model::validate_train_config_change` (an invalid setting or a
/// changed fixed one), and optimiser settings the evolution strategy
/// cannot use. What [`Trainer::set_config`] checks before anything that
/// depends on the trainer or the library.
pub fn check_config_change(old: &TrainConfig, new: &TrainConfig) -> Result<(), TrainError> {
    let issues = validate_train_config_change(old, new);
    if has_errors(&issues) {
        return Err(TrainError::InvalidConfig(issues));
    }
    if EsConfig::from(new).validate().is_err() {
        return Err(config_issue("The optimiser settings are unusable.".into()));
    }
    Ok(())
}

/// The practised courses for `config` (see the crate docs): `old`, the
/// versions kept so far, without the ids `config` no longer practises,
/// plus the current valid version of every practised course in `library`
/// (the first valid one in library order when an id repeats). Empty with
/// `practice_courses = None`.
fn practised_for(config: &TrainConfig, library: &[CourseSpec], mut old: BTreeMap<String, Practised>) -> BTreeMap<String, Practised> {
    let Some(ids) = &config.practice_courses else {
        return BTreeMap::new();
    };
    let wanted: HashSet<&str> = ids.iter().map(String::as_str).collect();
    old.retain(|id, _| wanted.contains(id.as_str()));
    let mut done: HashSet<&str> = HashSet::new();
    for c in library {
        let id = c.id.as_str();
        if !wanted.contains(id) || done.contains(id) {
            continue;
        }
        if old.get(id).is_some_and(|p| p.spec == *c) {
            done.insert(id);
            continue;
        }
        if has_errors(&validate_course(c)) {
            continue;
        }
        let Ok(bp) = CourseBlueprint::new(c) else {
            continue;
        };
        old.insert(
            c.id.clone(),
            Practised {
                spec: c.clone(),
                bp,
            },
        );
        done.insert(id);
    }
    old
}

/// The error when a generation would run no course: no generated courses
/// and none of the practised ones available. `resuming` picks the wording.
fn no_courses_error(config: &TrainConfig, resuming: bool) -> TrainError {
    let mut ids: Vec<&str> = Vec::new();
    for id in config.practice_courses.iter().flatten() {
        if !ids.contains(&id.as_str()) {
            ids.push(id);
        }
    }
    let list = ids.join(", ");
    config_issue(if resuming {
        format!(
            "Cannot continue this run: none of the saved courses it practises on ({list}) is in the library and valid any more, and it uses no generated courses. Restore one of those courses to resume it."
        )
    } else {
        format!(
            "Nothing to practise on: none of the chosen saved courses ({list}) is in the library and valid, and no generated courses are used. Choose a saved course that exists, or use at least one generated course per generation."
        )
    })
}

/// Refuses settings under which a run would have nothing to practise on
/// with `library`: no generated courses, and none of the chosen saved
/// courses in the library and valid. What a new run, a resumed run and a
/// change of settings all require (a running trainer also keeps the last
/// valid version of a course it already practised, so it may accept what
/// this refuses).
pub fn check_practice_courses(config: &TrainConfig, library: &[CourseSpec]) -> Result<(), TrainError> {
    if config.courses_per_gen > 0 || !practised_for(config, library, BTreeMap::new()).is_empty() {
        Ok(())
    } else {
        Err(no_courses_error(config, false))
    }
}

/// New settings for a [`Trainer`], with everything built from them that
/// can fail, ready to be put in place by [`Trainer::commit_config`].
pub struct PreparedConfig {
    config: TrainConfig,
    engine: Option<PreparedEngine>,
    validation: Option<Vec<(f32, CourseBlueprint)>>,
    practised: BTreeMap<String, Practised>,
    curriculum: Curriculum,
}

enum PreparedEngine {
    Evolution(OpenAiEs),
    Reinforcement(Ppo, ReinforcementConfig),
}

/// Mean of `exp(log_std)`.
fn mean_spread(log_std: &[f32]) -> f32 {
    if log_std.is_empty() {
        return 0.0;
    }
    (log_std.iter().map(|l| l.exp() as f64).sum::<f64>() / log_std.len() as f64) as f32
}

/// The reinforcement learner's side of a [`Trainer`].
struct Reinforce {
    ppo: Ppo,
    state: PpoState,
    settings: ReinforcementConfig,
    last: Option<RoundDiagnostics>,
}

/// How a [`Trainer`] learns (`TrainConfig::learner`).
#[allow(clippy::large_enum_variant)] // one per trainer
enum Engine {
    Evolution(OpenAiEs),
    Reinforcement(Box<Reinforce>),
}

struct LibEntry {
    spec: CourseSpec,
    bp: Option<CourseBlueprint>,
}

/// A practised library course (`config.practice_courses = Some(..)`): the
/// last valid version of it this trainer has seen.
#[derive(Clone)]
struct Practised {
    spec: CourseSpec,
    bp: CourseBlueprint,
}

/// Up to [`LIBRARY_COURSES_PER_GEN`] courses of `pool` (sorted by id) for
/// generation `generation`, rotating through the pool when it is larger.
fn rotate<T: Copy>(pool: &[T], generation: u32) -> Vec<T> {
    let n = pool.len();
    if n <= LIBRARY_COURSES_PER_GEN {
        return pool.to_vec();
    }
    let start = (generation as usize * LIBRARY_COURSES_PER_GEN) % n;
    (0..LIBRARY_COURSES_PER_GEN)
        .map(|j| pool[(start + j) % n])
        .collect()
}

fn config_issue(message: String) -> TrainError {
    TrainError::InvalidConfig(vec![Issue {
        severity: Severity::Error,
        target: IssueTarget::Config,
        message,
    }])
}

/// One training run in memory. Not tied to disk or network.
pub struct Trainer {
    run_id: String,
    robot: RobotSpec,
    config: TrainConfig,
    layout: IoLayout,
    /// The design's blueprint (every individual's, for a fixed body).
    robot_bp: RobotBlueprint,
    /// `Some` when the run tunes its body (`config.body`).
    body: Option<BodyTuner>,
    mlp: Mlp,
    engine: Engine,
    curriculum: Curriculum,
    generation: u32,
    elapsed: f64,
    library: Vec<CourseSpec>,
    /// Library blueprints by course id (rebuilt when the spec changes).
    lib_cache: HashMap<String, LibEntry>,
    /// With `config.practice_courses = Some(ids)`: the last valid version of
    /// each id in `ids` seen in any library this trainer was given, by id.
    /// Empty with `None`. Never shrinks (see the crate docs).
    practised: BTreeMap<String, Practised>,
    /// The fixed validation set: (difficulty, blueprint).
    validation: Vec<(f32, CourseBlueprint)>,
    /// [`Trainer::set_eval_tries`]; `None` = `config.eval_tries`.
    eval_tries_override: Option<u32>,
    /// [`Trainer::new_pinned`]; `None` = the robot's own scale.
    reference_scale: Option<f32>,
    /// The standard test's courses at `(scale, blueprints)`, built the first
    /// time an evaluation has to run them (see [`Trainer::evaluate`]).
    benchmark_courses: Option<(f32, Vec<CourseBlueprint>)>,
    /// [`Trainer::set_reward_experiment`]; all off by default.
    reward_experiment: reinforce::RewardExperiment,
}

/// The run's fixed validation courses: [`VALIDATION_COURSES`] seeds from the
/// validation stream (top bit set, see [`crate::seeds`]), difficulties evenly
/// spread over `[0, max_difficulty]`, same length and features as training.
/// The seeds are the run's own ([`seeds::validation_course_seed`]), or with
/// `config.fixed_test_courses` the fixed ones of
/// [`seeds::fixed_test_course_seed`], the same for every run.
pub fn validation_params(robot: &RobotSpec, config: &TrainConfig) -> Vec<GenParams> {
    validation_params_at(robot.scale(), config)
}

/// [`validation_params`] for a run pinned to `scale` (see
/// [`Trainer::new_pinned`]).
pub fn validation_params_at(scale: f32, config: &TrainConfig) -> Vec<GenParams> {
    let n = VALIDATION_COURSES;
    (0..n)
        .map(|i| GenParams {
            seed: if config.fixed_test_courses {
                seeds::fixed_test_course_seed(i)
            } else {
                seeds::validation_course_seed(config.seed, i)
            },
            difficulty: config.terrain.max_difficulty * i as f32 / (n - 1).max(1) as f32,
            scale,
            length: config.terrain.course_length_scales * scale,
            features: config.terrain.features.clone(),
        })
        .collect()
}

/// The standard test's courses for a robot of `scale` metres (its reference
/// scale for a body of a body search): [`tobor_model::BENCHMARK_COURSES`]
/// courses from [`seeds::fixed_test_course_seed`], with the standard terrain
/// settings ([`tobor_model::TerrainConfig::benchmark`]), difficulties evenly
/// spread over `[0, max_difficulty]`. Equal to [`validation_params_at`] of a
/// run with `fixed_test_courses` and those terrain settings.
pub fn benchmark_params(scale: f32) -> Vec<GenParams> {
    let terrain = tobor_model::TerrainConfig::benchmark();
    let n = tobor_model::BENCHMARK_COURSES;
    (0..n)
        .map(|i| GenParams {
            seed: seeds::fixed_test_course_seed(i),
            difficulty: terrain.max_difficulty * i as f32 / (n - 1).max(1) as f32,
            scale,
            length: terrain.course_length_scales * scale,
            features: terrain.features.clone(),
        })
        .collect()
}

/// The time-limit settings of the standard test: those of
/// `TrainConfig::default()` (`max_episode_secs`, `min_avg_speed`), whatever
/// the run's own.
fn benchmark_time_config() -> TrainConfig {
    TrainConfig::default()
}

/// True when `config`'s validation set, tried `tries` times, *is* the
/// standard test: fixed test courses, the standard terrain settings (the
/// fields that shape a course: kinds, length, highest difficulty), the
/// standard time limits and [`tobor_model::BENCHMARK_TRIES`] tries. Its
/// result then serves as `EvalStats::benchmark` as well.
pub fn validation_is_benchmark(config: &TrainConfig, tries: u32) -> bool {
    let std = tobor_model::TerrainConfig::benchmark();
    let time = benchmark_time_config();
    config.fixed_test_courses
        && VALIDATION_COURSES == tobor_model::BENCHMARK_COURSES
        && tries == tobor_model::BENCHMARK_TRIES
        && config.terrain.features == std.features
        && config.terrain.course_length_scales == std.course_length_scales
        && config.terrain.max_difficulty == std.max_difficulty
        && config.max_episode_secs == time.max_episode_secs
        && config.min_avg_speed == time.min_avg_speed
}

fn robot_issue(message: &str) -> Issue {
    Issue {
        severity: Severity::Error,
        target: IssueTarget::Robot,
        message: message.to_string(),
    }
}

struct Parts {
    layout: IoLayout,
    robot_bp: RobotBlueprint,
    mlp: Mlp,
    validation: Vec<(f32, CourseBlueprint)>,
}

/// Length of a run's optimiser vector: brain parameters plus body values.
fn optimiser_dim(parts: &Parts, body: &Option<BodyTuner>) -> usize {
    parts.mlp.param_count() + body.as_ref().map_or(0, BodyTuner::n_values)
}

fn build_parts(robot: &RobotSpec, config: &TrainConfig, reference: Option<f32>) -> Result<Parts, TrainError> {
    if let Some(s) = reference
        && !(s.is_finite() && s > 0.0)
    {
        return Err(config_issue("The reference scale must be a positive number.".into()));
    }
    let issues = validate_robot(robot);
    if has_errors(&issues) {
        return Err(TrainError::InvalidRobot(issues));
    }
    if robot.driven_joint_count() == 0 {
        return Err(TrainError::InvalidRobot(vec![robot_issue(
            "No motors: the brain has nothing to control, so there is nothing to train.",
        )]));
    }
    let issues = validate_train_config(config);
    if has_errors(&issues) {
        return Err(TrainError::InvalidConfig(issues));
    }
    if EsConfig::from(config).validate().is_err() {
        return Err(TrainError::InvalidConfig(vec![Issue {
            severity: Severity::Error,
            target: IssueTarget::Config,
            message: "The optimiser settings are unusable.".into(),
        }]));
    }
    let robot_bp = match reference {
        None => RobotBlueprint::new(robot, &config.brain)?,
        Some(s) => RobotBlueprint::with_reference_scale(robot, &config.brain, s)?,
    };
    let layout = io_layout(robot, &config.brain);
    let mlp = Mlp::new(&config.brain, layout.n_inputs(), layout.n_outputs());
    // Not on the thread pool: restoring a trainer must not wait behind
    // other work queued there.
    let validation = validation_params_at(reference.unwrap_or_else(|| robot.scale()), config)
        .iter()
        .map(|p| {
            CourseBlueprint::new(&tobor_terrain::generate(p)).map(|bp| (p.difficulty, bp))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Parts {
        layout,
        robot_bp,
        mlp,
        validation,
    })
}

impl Trainer {
    /// A new run. `library`: the user's saved courses. Which of them are
    /// practised on and which are held out is set by
    /// `config.practice_courses` (see the crate docs).
    ///
    /// Fails with [`TrainError::InvalidConfig`] when the run uses no
    /// generated courses (`courses_per_gen == 0`) and none of the chosen
    /// practice courses is in `library` and valid.
    pub fn new(
        run_id: &str,
        robot: RobotSpec,
        config: TrainConfig,
        library: Vec<CourseSpec>,
    ) -> Result<Self, TrainError> {
        Self::new_pinned(run_id, robot, config, library, None)
    }

    /// A new run pinned to `reference_scale` (metres) instead of its robot's
    /// own scale: obstacle sizes, course lengths, time limits, observation
    /// scales and the validation set all use it, so a changed body is trained
    /// and tested on its design's terms (as a tuned body is, see
    /// `RobotBlueprint::with_reference_scale`). The scale is kept in the
    /// checkpoint, so resume, replays, `gait` and `score` use it too.
    /// `None` is [`Trainer::new`].
    pub fn new_pinned(
        run_id: &str,
        robot: RobotSpec,
        config: TrainConfig,
        library: Vec<CourseSpec>,
        reference_scale: Option<f32>,
    ) -> Result<Self, TrainError> {
        let parts = build_parts(&robot, &config, reference_scale)?;
        let (body, engine) = match &config.learner {
            Learner::Evolution => {
                let body = BodyTuner::new(&robot, &config, parts.mlp.param_count(), BODY_STEP);
                let mut init = parts.mlp.init_params(seeds::init_seed(config.seed));
                // Body coordinates start at 0: the design.
                init.resize(optimiser_dim(&parts, &body), 0.0);
                let es = OpenAiEs::new(init, EsConfig::from(&config), seeds::es_seed(config.seed));
                (body, Engine::Evolution(es))
            }
            Learner::Reinforcement { settings } => {
                // Validation rejects body tuning with this learner.
                let ppo = reinforce::ppo_for(&parts.mlp, settings);
                // The same untrained brain evolution starts from.
                let policy = parts.mlp.init_params(seeds::init_seed(config.seed));
                let value = ppo
                    .value
                    .init_params_scaled(seeds::value_init_seed(config.seed), reinforce::VALUE_OUT_INIT);
                let state = ppo.init_state(policy, value, settings.action_noise, seeds::shuffle_seed(config.seed));
                let r = Reinforce {
                    ppo,
                    state,
                    settings: settings.clone(),
                    last: None,
                };
                (None, Engine::Reinforcement(Box::new(r)))
            }
        };
        let curriculum = Curriculum::new(&config.terrain);
        let mut t = Self::assemble(
            run_id.to_string(),
            robot,
            config,
            library,
            parts,
            body,
            engine,
            curriculum,
            0,
            0.0,
        );
        t.reference_scale = reference_scale;
        let s = t.scale();
        if let Some(b) = &mut t.body {
            b.scale = s;
        }
        t.check_has_courses(false)?;
        Ok(t)
    }

    /// A changed body's run, started from `parent` (evolving bodies, stage
    /// 2): the parent's brain inherited by id
    /// ([`tobor_brain::inherit`]), the same config and reference scale (the
    /// parent's own scale if it has none), the parent's curriculum state
    /// and generation count, so its generations continue the parent's
    /// numbering and it trains on the same courses, generation for
    /// generation, as every other body with the same run seed.
    ///
    /// The learner's state comes along: for reinforcement the value
    /// network's inputs are matched the same way, each surviving output
    /// keeps its nudge size (a new one gets `action_noise`), the step size
    /// is kept, and the optimiser moments start fresh; for evolution the
    /// optimiser restarts around the inherited brain (σ, learning rate and
    /// the generation counter carried over), as [`Trainer::warm_start`] does.
    pub fn inherit(run_id: &str, robot: RobotSpec, parent: &Trainer, library: Vec<CourseSpec>) -> Result<Self, TrainError> {
        if parent.body.is_some() || parent.config.body.is_some() {
            return Err(config_issue("A run that tunes its body cannot be a parent.".into()));
        }
        let config = parent.config.clone();
        let mut t = Self::new_pinned(run_id, robot, config, library, Some(parent.scale()))?;
        let in_map = tobor_brain::inherit::match_labels(&parent.layout.inputs, &t.layout.inputs);
        let out_map = tobor_brain::inherit::match_labels(&parent.layout.outputs, &t.layout.outputs);
        let generation = parent.generation;
        let engine = match (&parent.engine, &t.engine) {
            (Engine::Evolution(pes), Engine::Evolution(_)) => {
                let params = tobor_brain::inherit::inherit_params(&parent.mlp, pes.mean(), &t.mlp, &in_map, &out_map);
                let mut s = match OpenAiEs::new(params, EsConfig::from(&t.config), seeds::es_seed(t.config.seed)).save() {
                    OptimizerState::OpenAiEs(s) => s,
                    _ => unreachable!("an OpenAiEs saves its own state"),
                };
                s.generation = generation;
                s.sigma = pes.sigma();
                s.learning_rate = pes.learning_rate();
                Engine::Evolution(OpenAiEs::restore_state(s).map_err(|e| config_issue(e.to_string()))?)
            }
            (Engine::Reinforcement(pr), Engine::Reinforcement(cr)) => {
                let ppo = cr.ppo.clone();
                let policy = tobor_brain::inherit::inherit_params(&pr.ppo.policy, &pr.state.policy, &ppo.policy, &in_map, &out_map);
                let value =
                    tobor_brain::inherit::inherit_params(&pr.ppo.value, &pr.state.value, &ppo.value, &in_map, &[Some(0)]);
                let fresh = cr.state.log_std[0];
                let log_std: Vec<f32> = out_map.iter().map(|o| o.map_or(fresh, |p| pr.state.log_std[p])).collect();
                let mut state = ppo.init_state(policy, value, 1.0, pr.state.seed);
                state.log_std = log_std;
                state.learning_rate = pr.state.learning_rate;
                state.updates = generation;
                Engine::Reinforcement(Box::new(Reinforce {
                    ppo,
                    state,
                    settings: cr.settings.clone(),
                    last: None,
                }))
            }
            _ => unreachable!("parent and child share one config"),
        };
        t.engine = engine;
        t.generation = generation;
        t.curriculum = parent.curriculum.clone();
        t.elapsed = parent.elapsed;
        Ok(t)
    }

    /// The scale this run is pinned to, if any (see [`Trainer::new_pinned`]).
    pub fn reference_scale(&self) -> Option<f32> {
        self.reference_scale
    }

    /// The scale terrain, time limits, observations and the validation set
    /// use: the pinned scale, or the robot's own.
    pub fn scale(&self) -> f32 {
        self.reference_scale.unwrap_or_else(|| self.robot.scale())
    }

    /// The champion's score on the whole validation set, `tries` tries per
    /// course (as an evaluation tries them), without the held-out and
    /// practised courses. Not counted in `elapsed_secs`.
    pub fn validation_score(&self, tries: u32) -> SetScore {
        self.score_validation(tries, None).expect("an uncancelled score always finishes")
    }

    /// [`Self::validation_score`], given up as soon as `cancel` is raised:
    /// `None` then. Otherwise exactly what `validation_score` gives.
    pub fn validation_score_until(&self, tries: u32, cancel: &AtomicBool) -> Option<SetScore> {
        self.score_validation(tries, Some(cancel))
    }

    fn score_validation(&self, tries: u32, cancel: Option<&AtomicBool>) -> Option<SetScore> {
        let courses: Vec<(&CourseBlueprint, TryCourse)> = self
            .validation
            .iter()
            .enumerate()
            .map(|(i, (_, bp))| (bp, TryCourse::Validation(i as u32)))
            .collect();
        let r = self.run_tries_until(&courses, tries.clamp(1, tobor_model::MAX_EVAL_TRIES), cancel)?;
        let refs: Vec<&Vec<EpisodeResult>> = r.iter().collect();
        Some(set_score(&refs))
    }

    /// For experiments: before the first generation, replace the untrained
    /// brain with `cp`'s champion (same robot layout and brain shape). For a
    /// reinforcement run whose `cp` is one too, its value network, nudge
    /// spreads and step size come along, with fresh optimiser moments. For
    /// evolution the optimiser restarts around that brain. Not available
    /// with body tuning.
    pub fn warm_start(&mut self, cp: &Checkpoint) -> Result<(), TrainError> {
        let bad = |m: &str| Err(config_issue(format!("Cannot start from that checkpoint: {m}.")));
        if self.generation != 0 {
            return bad("the run has already trained");
        }
        if self.body.is_some() {
            return bad("the run tunes its body");
        }
        let brain = cp.brain();
        if brain.layout != self.layout || brain.spec != self.config.brain {
            return bad("its brain has another shape");
        }
        match &mut self.engine {
            Engine::Evolution(_) => {
                let es = OpenAiEs::new(brain.params, EsConfig::from(&self.config), seeds::es_seed(self.config.seed));
                self.engine = Engine::Evolution(es);
            }
            Engine::Reinforcement(r) => {
                r.state.policy = brain.params;
                if let Some(src) = &cp.reinforcement
                    && src.value.len() == r.state.value.len()
                {
                    r.state.value = src.value.clone();
                    r.state.log_std = src.log_std.clone();
                    r.state.learning_rate = src.learning_rate;
                }
            }
        }
        Ok(())
    }

    /// A generation must never run zero courses: with no generated courses,
    /// at least one practice course must be available.
    fn check_has_courses(&self, resuming: bool) -> Result<(), TrainError> {
        if self.config.courses_per_gen > 0 || !self.practised.is_empty() {
            return Ok(());
        }
        Err(no_courses_error(&self.config, resuming))
    }

    /// Changes the settings the run trains with, from the next generation
    /// on (see "Changing the settings" in `tobor_model::protocol`). Nothing
    /// trained is reset: the brain, the optimiser's state, the training age
    /// and elapsed time stay. The evolution strategy takes the new
    /// population, σ, learning rate and weight decay
    /// ([`OpenAiEs::retune`]); the step-by-step learner its new attempts,
    /// horizon, λ, clip, epochs and minibatch. The curriculum takes the new
    /// limits and switch ([`Curriculum::set_limits`]). The validation set
    /// is rebuilt when what shapes it changed; practised and held-out
    /// courses, time limits, fitness weights, randomisation, tries and
    /// intervals all follow the new settings, and whether an evaluation's
    /// validation set is the standard test is decided from them at every
    /// evaluation. A checkpoint taken afterwards holds the new settings.
    ///
    /// Refused, with nothing changed, when `new` is invalid, changes a
    /// fixed setting (`tobor_model::validate_train_config_change`), or
    /// leaves nothing to practise on.
    pub fn set_config(&mut self, new: TrainConfig) -> Result<(), TrainError> {
        let p = self.prepare_config(new)?;
        self.commit_config(p);
        Ok(())
    }

    /// The fallible half of [`Self::set_config`]: checks `new` and builds
    /// what it needs, changing nothing.
    pub fn prepare_config(&self, new: TrainConfig) -> Result<PreparedConfig, TrainError> {
        check_config_change(&self.config, &new)?;
        let engine = match (&self.engine, &new.learner) {
            (Engine::Evolution(es), _) => {
                let mut es = es.clone();
                es.retune(new.population as usize, new.sigma, new.learning_rate, new.weight_decay)
                    .map_err(|e| config_issue(e.to_string()))?;
                Some(PreparedEngine::Evolution(es))
            }
            (Engine::Reinforcement(_), Learner::Reinforcement { settings }) => Some(PreparedEngine::Reinforcement(
                reinforce::ppo_for(&self.mlp, settings),
                settings.clone(),
            )),
            // `check_config_change` refuses another kind of learner.
            (Engine::Reinforcement(_), Learner::Evolution) => None,
        };
        let scale = self.scale();
        let params = validation_params_at(scale, &new);
        let validation = if params == validation_params_at(scale, &self.config) {
            None
        } else {
            Some(
                params
                    .par_iter()
                    .map(|p| CourseBlueprint::new(&tobor_terrain::generate(p)).map(|bp| (p.difficulty, bp)))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        };
        let practised = practised_for(&new, &self.library, self.practised.clone());
        if new.courses_per_gen == 0 && practised.is_empty() {
            return Err(no_courses_error(&new, false));
        }
        let mut curriculum = self.curriculum.clone();
        curriculum.set_limits(&new.terrain);
        Ok(PreparedConfig {
            config: new,
            engine,
            validation,
            practised,
            curriculum,
        })
    }

    /// Puts settings prepared by [`Self::prepare_config`] of this trainer in
    /// place (see [`Self::set_config`]).
    pub fn commit_config(&mut self, p: PreparedConfig) {
        let PreparedConfig {
            config,
            engine,
            validation,
            practised,
            curriculum,
        } = p;
        match (engine, &mut self.engine) {
            (Some(PreparedEngine::Evolution(es)), Engine::Evolution(cur)) => *cur = es,
            (Some(PreparedEngine::Reinforcement(ppo, settings)), Engine::Reinforcement(r)) => {
                r.ppo = ppo;
                r.settings = settings;
            }
            _ => {}
        }
        if let Some(v) = validation {
            self.validation = v;
        }
        self.practised = practised;
        self.curriculum = curriculum;
        self.config = config;
    }

    /// Resumes a run from a checkpoint; it continues exactly as the original
    /// run would have (given the same library).
    pub fn restore(checkpoint: Checkpoint, library: Vec<CourseSpec>) -> Result<Self, TrainError> {
        let bad = |m: String| Err(TrainError::BadCheckpoint(m));
        if checkpoint.format != CHECKPOINT_FORMAT {
            return bad(format!("unknown checkpoint format {}", checkpoint.format));
        }
        let Checkpoint {
            run_id,
            robot,
            config,
            generation,
            curriculum,
            optimizer,
            reinforcement,
            elapsed_secs,
            body_step,
            reference_scale,
            reward_experiment,
            ..
        } = checkpoint;
        let parts = build_parts(&robot, &config, reference_scale)?;
        let step = body_step.unwrap_or(BODY_STEP);
        if !(step.is_finite() && step > 0.0) {
            return bad("body step is invalid".into());
        }
        let (body, engine) = match (&config.learner, optimizer, reinforcement) {
            (Learner::Evolution, Some(optimizer), None) => {
                let body = BodyTuner::new(&robot, &config, parts.mlp.param_count(), step);
                let es = match OpenAiEs::restore(optimizer) {
                    Ok(es) => es,
                    Err(e) => return bad(e.to_string()),
                };
                if es.dim() != optimiser_dim(&parts, &body) {
                    return bad(match &body {
                        None => format!(
                            "optimiser has {} parameters, the brain needs {}",
                            es.dim(),
                            parts.mlp.param_count()
                        ),
                        Some(b) => format!(
                            "optimiser has {} parameters, the brain and body need {} + {}",
                            es.dim(),
                            parts.mlp.param_count(),
                            b.n_values()
                        ),
                    });
                }
                if es.population() != config.population as usize {
                    return bad("optimiser population differs from the config".into());
                }
                if es.generation() != generation {
                    return bad(format!(
                        "optimiser is at generation {}, checkpoint says {generation}",
                        es.generation()
                    ));
                }
                (body, Engine::Evolution(es))
            }
            (Learner::Reinforcement { settings }, None, Some(state)) => {
                let ppo = reinforce::ppo_for(&parts.mlp, settings);
                if let Err(e) = state.validate(&ppo.policy, &ppo.value) {
                    return bad(e);
                }
                if state.updates != generation {
                    return bad(format!(
                        "learner is at round {}, checkpoint says {generation}",
                        state.updates
                    ));
                }
                let r = Reinforce {
                    ppo,
                    state,
                    settings: settings.clone(),
                    last: None,
                };
                (None, Engine::Reinforcement(Box::new(r)))
            }
            _ => return bad("the learner's state does not match the run's learner".into()),
        };
        let c = &curriculum;
        if !(c.level.is_finite()
            && c.smoothed.is_finite()
            && (0.0..=1.0).contains(&c.floor)
            && (c.floor..=1.0).contains(&c.cap)
            && (c.floor..=c.cap).contains(&c.level))
        {
            return bad("curriculum state is out of range".into());
        }
        if !(elapsed_secs.is_finite() && elapsed_secs >= 0.0) {
            return bad("elapsed time is invalid".into());
        }
        let mut t = Self::assemble(
            run_id,
            robot,
            config,
            library,
            parts,
            body,
            engine,
            curriculum,
            generation,
            elapsed_secs,
        );
        t.reference_scale = reference_scale;
        t.reward_experiment = reward_experiment.unwrap_or_default();
        let s = t.scale();
        if let Some(b) = &mut t.body {
            b.scale = s;
        }
        t.check_has_courses(true)?;
        Ok(t)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        run_id: String,
        robot: RobotSpec,
        config: TrainConfig,
        library: Vec<CourseSpec>,
        parts: Parts,
        body: Option<BodyTuner>,
        engine: Engine,
        curriculum: Curriculum,
        generation: u32,
        elapsed: f64,
    ) -> Self {
        let mut t = Self {
            run_id,
            robot,
            config,
            layout: parts.layout,
            robot_bp: parts.robot_bp,
            body,
            mlp: parts.mlp,
            engine,
            curriculum,
            generation,
            elapsed,
            library,
            lib_cache: HashMap::new(),
            practised: BTreeMap::new(),
            validation: parts.validation,
            eval_tries_override: None,
            reference_scale: None,
            benchmark_courses: None,
            reward_experiment: reinforce::RewardExperiment::default(),
        };
        t.remember_practised();
        t
    }

    /// Replaces the course library (courses may be edited while a run
    /// exists). Takes effect from the next `step` / `evaluate`. A practised
    /// course (`config.practice_courses = Some(..)`) that is missing or
    /// invalid in the new library keeps its last valid version.
    pub fn set_library(&mut self, library: Vec<CourseSpec>) {
        self.library = library;
        let ids: HashSet<&str> = self.library.iter().map(|c| c.id.as_str()).collect();
        self.lib_cache.retain(|id, _| ids.contains(id.as_str()));
        self.remember_practised();
    }

    /// Records the current valid version of every practised course in the
    /// library (the first valid one in library order when an id repeats).
    fn remember_practised(&mut self) {
        let old = std::mem::take(&mut self.practised);
        self.practised = practised_for(&self.config, &self.library, old);
    }

    pub fn library(&self) -> &[CourseSpec] {
        &self.library
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    pub fn robot(&self) -> &RobotSpec {
        &self.robot
    }

    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    pub fn layout(&self) -> &IoLayout {
        &self.layout
    }

    /// Generations completed.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Current curriculum level (used by the next generation).
    pub fn difficulty(&self) -> f32 {
        self.curriculum.level
    }

    pub fn curriculum(&self) -> &Curriculum {
        &self.curriculum
    }

    /// Current perturbation σ. For a reinforcement run, the mean spread of
    /// its random nudges (see [`Self::nudges`]).
    pub fn sigma(&self) -> f32 {
        match &self.engine {
            Engine::Evolution(es) => es.sigma(),
            Engine::Reinforcement(r) => mean_spread(&r.state.log_std),
        }
    }

    /// For a reinforcement run, the current spread of the random nudges per
    /// output (what a swarm replay adds to the champion's commands). `None`
    /// for evolution.
    pub fn nudges(&self) -> Option<Vec<f32>> {
        match &self.engine {
            Engine::Evolution(_) => None,
            Engine::Reinforcement(r) => Some(r.state.log_std.iter().map(|l| l.exp()).collect()),
        }
    }

    /// Which learner this run uses.
    pub fn learner(&self) -> tobor_model::LearnerKind {
        self.config.learner.kind()
    }

    /// Diagnostics of the last reinforcement round (feedback terms, value
    /// fit, update statistics); `None` for evolution and before the first
    /// round of this trainer.
    pub fn reinforcement_diagnostics(&self) -> Option<RoundDiagnostics> {
        match &self.engine {
            Engine::Reinforcement(r) => r.last,
            Engine::Evolution(_) => None,
        }
    }

    /// The optimiser's mean (brain parameters, then any body coordinates),
    /// or the reinforcement learner's policy parameters.
    fn mean(&self) -> &[f32] {
        match &self.engine {
            Engine::Evolution(es) => es.mean(),
            Engine::Reinforcement(r) => &r.state.policy,
        }
    }

    /// Training time accumulated in `step` and `evaluate`, seconds.
    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed as f32
    }

    /// The current champion: the optimiser's mean (its brain part), or the
    /// reinforcement learner's brain without nudges.
    pub fn champion(&self) -> BrainSnapshot {
        let n = self.mlp.param_count();
        tobor_brain::snapshot(&self.config.brain, &self.layout, &self.mean()[..n])
    }

    /// The current champion's body values, when the run tunes its body.
    pub fn champion_body_values(&self) -> Option<Vec<f32>> {
        self.body.as_ref().map(|b| b.values(self.mean()))
    }

    /// The current champion's body, when the run tunes its body.
    pub fn champion_body(&self) -> Option<RobotSpec> {
        self.body.as_ref().map(|b| b.body(self.mean()))
    }

    /// [`BodyStats`] of the current champion's body, when the run tunes its
    /// body.
    pub fn champion_body_stats(&self) -> Option<BodyStats> {
        self.body.as_ref().map(|b| b.morph.stats(&b.body(self.mean())))
    }

    /// How body coordinates map to body values (see [`BODY_STEP`]); what
    /// [`Checkpoint::body_step`] will report.
    pub fn checkpoint_body_step(&self) -> f32 {
        self.body.as_ref().map_or(BODY_STEP, |b| b.step)
    }

    /// Number of body values the run tunes (0 for a fixed body).
    pub fn body_value_count(&self) -> usize {
        self.body.as_ref().map_or(0, BodyTuner::n_values)
    }

    /// The body mapping of a run that tunes its body.
    pub fn morph(&self) -> Option<&Morph> {
        self.body.as_ref().map(|b| &b.morph)
    }

    /// Blueprint of the current champion's body.
    fn champion_blueprint(&self) -> RobotBlueprint {
        match &self.body {
            Some(b) => b.blueprint(self.mean(), &self.config.brain, &self.robot_bp),
            None => self.robot_bp.clone(),
        }
    }

    pub fn checkpoint(&self) -> Checkpoint {
        let (optimizer, reinforcement) = match &self.engine {
            Engine::Evolution(es) => (Some(es.save()), None),
            Engine::Reinforcement(r) => (None, Some(r.state.clone())),
        };
        Checkpoint {
            format: CHECKPOINT_FORMAT,
            run_id: self.run_id.clone(),
            robot: self.robot.clone(),
            config: self.config.clone(),
            generation: self.generation,
            curriculum: self.curriculum.clone(),
            optimizer,
            reinforcement,
            elapsed_secs: self.elapsed,
            body_step: self.body.as_ref().map(|b| b.step),
            reference_scale: self.reference_scale,
            reward_experiment: (!self.reward_experiment.is_off()).then_some(self.reward_experiment),
        }
    }

    /// Generator params of the fresh courses the *next* generation will run.
    pub fn generation_course_params(&self) -> Vec<GenParams> {
        let scale = self.scale();
        let length = self.config.terrain.course_length_scales * scale;
        self.curriculum
            .course_difficulties(self.config.courses_per_gen as usize)
            .into_iter()
            .enumerate()
            .map(|(k, difficulty)| GenParams {
                seed: seeds::training_course_seed(self.config.seed, self.generation, k as u32),
                difficulty,
                scale,
                length,
                features: self.config.terrain.features.clone(),
            })
            .collect()
    }

    /// Legacy (`practice_courses = None`) practice set, in library order:
    /// valid courses with role `train` when `use_library_courses`, except
    /// any whose id is also used by a `test` course.
    fn legacy_practice(&self) -> Vec<&CourseSpec> {
        if !self.config.use_library_courses {
            return Vec::new();
        }
        let test_ids: HashSet<&str> = self
            .library
            .iter()
            .filter(|c| c.role == CourseRole::Test)
            .map(|c| c.id.as_str())
            .collect();
        self.library
            .iter()
            .filter(|c| c.role == CourseRole::Train && !test_ids.contains(c.id.as_str()))
            .filter(|c| !has_errors(&validate_course(c)))
            .collect()
    }

    /// Every library course this run practises on, sorted by id (the pool
    /// [`Self::generation_library_courses`] rotates through).
    fn practice_pool(&self) -> Vec<&CourseSpec> {
        match &self.config.practice_courses {
            // A BTreeMap: already sorted by id.
            Some(_) => self.practised.values().map(|p| &p.spec).collect(),
            None => {
                let mut train = self.legacy_practice();
                train.sort_by(|a, b| a.id.cmp(&b.id)); // stable: duplicates keep library order
                train
            }
        }
    }

    /// Every library course this run practises on, in library order (as
    /// scored in `EvalStats::practice_courses`). With `practice_courses =
    /// Some(..)` these are the versions trained on: a course that has since
    /// been deleted from the library (or made invalid) appears in its last
    /// valid version, deleted ones after the rest, sorted by id.
    pub fn practice_courses(&self) -> Vec<&CourseSpec> {
        if self.config.practice_courses.is_none() {
            return self.legacy_practice();
        }
        let mut out: Vec<&CourseSpec> = Vec::with_capacity(self.practised.len());
        let mut emitted: HashSet<&str> = HashSet::new();
        for c in &self.library {
            if let Some(p) = self.practised.get(&c.id)
                && emitted.insert(c.id.as_str())
            {
                out.push(&p.spec);
            }
        }
        out.extend(
            self.practised
                .iter()
                .filter(|(id, _)| !emitted.contains(id.as_str()))
                .map(|(_, p)| &p.spec),
        );
        out
    }

    /// The held-out library courses, in library order: never trained on,
    /// scored by every evaluation (`EvalStats::test`). With
    /// `practice_courses = Some(ids)`, every valid course whose id is not in
    /// `ids`; with `None`, the courses with role `test` (a course whose
    /// blueprint cannot be built is skipped at evaluation). Of those, with
    /// `test_courses = Some(ids)`, only the ones named there: the others
    /// are used for nothing.
    pub fn held_out_courses(&self) -> Vec<&CourseSpec> {
        let chosen: Option<HashSet<&str>> = self.config.test_courses.as_ref().map(|ids| ids.iter().map(String::as_str).collect());
        let tested = |c: &&CourseSpec| chosen.as_ref().is_none_or(|ids| ids.contains(c.id.as_str()));
        match &self.config.practice_courses {
            Some(ids) => {
                let ids: HashSet<&str> = ids.iter().map(String::as_str).collect();
                self.library
                    .iter()
                    .filter(|c| !ids.contains(c.id.as_str()))
                    .filter(|c| !has_errors(&validate_course(c)))
                    .filter(tested)
                    .collect()
            }
            None => self
                .library
                .iter()
                .filter(|c| c.role == CourseRole::Test)
                .filter(tested)
                .collect(),
        }
    }

    /// Library courses the *next* generation will run: the practice set
    /// (see [`Self::practice_courses`]) sorted by id, at most
    /// [`LIBRARY_COURSES_PER_GEN`] of them, rotating through the set when it
    /// is larger. With `practice_courses = None` this never contains a
    /// course whose id is also used by a `test` course.
    pub fn generation_library_courses(&self) -> Vec<&CourseSpec> {
        rotate(&self.practice_pool(), self.generation)
    }

    /// Blueprints of [`Self::generation_library_courses`], by position
    /// (`None` where a blueprint cannot be built).
    fn generation_library_blueprints(&mut self) -> Vec<Option<CourseBlueprint>> {
        if self.config.practice_courses.is_some() {
            return self
                .generation_library_courses()
                .into_iter()
                .map(|c| self.practised.get(&c.id).map(|p| p.bp.clone()))
                .collect();
        }
        let specs: Vec<CourseSpec> = self
            .generation_library_courses()
            .into_iter()
            .cloned()
            .collect();
        specs.iter().map(|s| self.lib_blueprint(s)).collect()
    }

    /// Held-out courses that can be simulated, in library order.
    fn test_courses(&mut self) -> Vec<(CourseSpec, CourseBlueprint)> {
        let specs: Vec<CourseSpec> = self.held_out_courses().into_iter().cloned().collect();
        specs
            .into_iter()
            .filter_map(|s| self.lib_blueprint(&s).map(|bp| (s, bp)))
            .collect()
    }

    /// Practice courses that can be simulated, in library order.
    fn practice_eval_courses(&mut self) -> Vec<(CourseSpec, CourseBlueprint)> {
        if self.config.practice_courses.is_some() {
            return self
                .practice_courses()
                .into_iter()
                .filter_map(|c| self.practised.get(&c.id).map(|p| (p.spec.clone(), p.bp.clone())))
                .collect();
        }
        let specs: Vec<CourseSpec> = self.legacy_practice().into_iter().cloned().collect();
        specs
            .into_iter()
            .filter_map(|s| self.lib_blueprint(&s).map(|bp| (s, bp)))
            .collect()
    }

    fn lib_blueprint(&mut self, spec: &CourseSpec) -> Option<CourseBlueprint> {
        if let Some(e) = self.lib_cache.get(&spec.id)
            && e.spec == *spec
        {
            return e.bp.clone();
        }
        let bp = CourseBlueprint::new(spec).ok();
        self.lib_cache.insert(
            spec.id.clone(),
            LibEntry {
                spec: spec.clone(),
                bp: bp.clone(),
            },
        );
        bp
    }

    /// Runs one generation on the current rayon pool (blocking). If `cancel`
    /// becomes true it returns `None` promptly and leaves the trainer exactly
    /// as it was before the call.
    pub fn step(&mut self, cancel: &AtomicBool) -> Option<GenStats> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        match self.engine {
            Engine::Evolution(_) => self.step_evolution(cancel, t0),
            Engine::Reinforcement(_) => self.step_reinforcement(cancel, t0),
        }
    }

    /// The courses of the generation about to run, with their episode
    /// options: generated (slots 0..K, easiest first) then library (slots
    /// K..). Returns (courses, options, K, generated courses that could be
    /// built).
    #[allow(clippy::type_complexity)]
    fn round_courses(&mut self) -> (Vec<(u32, CourseBlueprint)>, Vec<EpisodeOptions>, usize, usize) {
        let gen_index = self.generation;
        let run_seed = self.config.seed;
        let gen_params = self.generation_course_params();
        let k = gen_params.len();
        let mut courses: Vec<(u32, CourseBlueprint)> = gen_params
            .par_iter()
            .enumerate()
            .filter_map(|(slot, p)| {
                CourseBlueprint::new(&tobor_terrain::generate(p))
                    .ok()
                    .map(|bp| (slot as u32, bp))
            })
            .collect();
        let n_generated = courses.len();
        for (j, bp) in self.generation_library_blueprints().into_iter().enumerate() {
            if let Some(bp) = bp {
                courses.push(((k + j) as u32, bp));
            }
        }
        let scale = self.scale();
        let opts: Vec<EpisodeOptions> = courses
            .iter()
            .map(|(slot, bp)| EpisodeOptions {
                seed: seeds::episode_seed(run_seed, gen_index, *slot),
                randomization: self.config.randomization,
                max_secs: self.config.episode_secs(scale, bp.spec()),
                terminate: true,
            })
            .collect();
        (courses, opts, k, n_generated)
    }

    /// One reinforcement round (see [`crate::reinforce`]).
    fn step_reinforcement(&mut self, cancel: &AtomicBool, t0: Instant) -> Option<GenStats> {
        let gen_index = self.generation;
        let level = self.curriculum.level;
        let (courses, opts, k, n_generated) = self.round_courses();
        let c = courses.len();
        let Engine::Reinforcement(r) = &self.engine else {
            unreachable!("step_reinforcement on an evolution run")
        };
        let course_refs: Vec<&CourseBlueprint> = courses.iter().map(|(_, bp)| bp).collect();
        let max_secs: Vec<f32> = opts.iter().map(|o| o.max_secs).collect();
        let ctx = AttemptCtx {
            ppo: &r.ppo,
            state: &r.state,
            robot: &self.robot_bp,
            weights: self.config.fitness,
            randomization: self.config.randomization,
            run_seed: self.config.seed,
            generation: gen_index,
            experiment: self.reward_experiment,
        };
        let out = reinforce::run_round(&ctx, r.settings.attempts, &course_refs, &max_secs, &opts, &self.mlp, cancel)?;
        let rollout_secs = t0.elapsed().as_secs_f32();
        let prepared = reinforce::prepare(&out.attempts, &r.settings);
        let mut state = r.state.clone();
        let update = reinforce::update(&r.ppo, &mut state, &prepared, cancel)?;
        let update_secs = t0.elapsed().as_secs_f32() - rollout_secs;
        if cancel.load(Ordering::Relaxed) {
            return None;
        }

        // Statistics, as for a generation (see `Learner::Reinforcement`).
        let w = self.config.fitness;
        let worst = -w.total_penalty() - NON_FINITE_FITNESS_FLOOR;
        let fit = |res: &EpisodeResult, max_secs: f32| {
            let f = episode_fitness(res, &w, max_secs);
            if f.is_finite() { f } else { worst }
        };
        let scores = reinforce::attempt_scores(&out.attempts, |i| max_secs[i % c.max(1)], &w, worst);
        let a = scores.len();
        let champ = &out.champion;
        let champ_fit = if c > 0 {
            (champ.iter().zip(&opts).map(|(o, op)| fit(&o.result, op.max_secs) as f64).sum::<f64>() / c as f64) as f32
        } else {
            0.0
        };
        let champ_reached = champ.iter().filter(|o| o.result.reached).count();
        let n_frontier = n_generated.div_ceil(2);
        let champ_reached_frontier = champ[n_generated - n_frontier..n_generated]
            .iter()
            .filter(|o| o.result.reached)
            .count();
        let att_reached = out.attempts.iter().filter(|x| x.result.reached).count();
        let (fitness_best, fitness_mean, fitness_median) = if a > 0 {
            let mut sorted = scores.clone();
            sorted.sort_by(f32::total_cmp);
            let median = if a.is_multiple_of(2) {
                0.5 * (sorted[a / 2 - 1] + sorted[a / 2])
            } else {
                sorted[a / 2]
            };
            (
                sorted[a - 1],
                (scores.iter().map(|&f| f as f64).sum::<f64>() / a as f64) as f32,
                median,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let sim_steps: u64 = out.attempts.iter().map(|x| x.physics_steps).sum::<u64>()
            + champ.iter().map(|o| o.physics_steps).sum::<u64>();
        let sim_secs: f64 = out.attempts.iter().map(|x| x.result.secs as f64).sum::<f64>()
            + champ.iter().map(|o| o.result.secs as f64).sum::<f64>();
        let diag = RoundDiagnostics {
            ticks: prepared.log_probs.len() as u64,
            nudge: mean_spread(&state.log_std),
            explained_variance: prepared.explained_variance,
            terms: reinforce::mean_terms(&out.attempts),
            mean_abs_advantage: if prepared.advantages.is_empty() {
                0.0
            } else {
                (prepared.advantages.iter().map(|x| x.abs() as f64).sum::<f64>() / prepared.advantages.len() as f64)
                    as f32
            },
            update,
            learning_rate: state.learning_rate.unwrap_or(r.settings.learning_rate),
            rollout_secs,
            update_secs,
        };

        // Commit.
        if let Engine::Reinforcement(r) = &mut self.engine {
            r.state = state;
            r.last = Some(diag);
        }
        if k > 0 {
            let completion_frontier = if n_frontier > 0 {
                champ_reached_frontier as f32 / n_frontier as f32
            } else {
                0.0
            };
            self.curriculum.update(completion_frontier);
        }
        self.generation += 1;
        let secs = t0.elapsed().as_secs_f64();
        self.elapsed += secs;
        Some(GenStats {
            run_id: self.run_id.clone(),
            generation: self.generation,
            elapsed_secs: self.elapsed as f32,
            fitness_best,
            fitness_mean,
            fitness_median,
            champion_fitness: champ_fit,
            champion_completion: if c > 0 { champ_reached as f32 / c as f32 } else { 0.0 },
            population_completion: if a > 0 { att_reached as f32 / a as f32 } else { 0.0 },
            difficulty: level,
            episodes: (a + c) as u32,
            sim_steps: sim_steps as f64,
            steps_per_sec: if secs > 0.0 { (sim_steps as f64 / secs) as f32 } else { 0.0 },
            sim_secs: sim_secs as f32,
        })
    }

    /// One evolution generation.
    fn step_evolution(&mut self, cancel: &AtomicBool, t0: Instant) -> Option<GenStats> {
        let gen_index = self.generation;
        let run_seed = self.config.seed;
        let level = self.curriculum.level;

        // Courses: generated (slots 0..K) then library (slots K..).
        let gen_params = self.generation_course_params();
        let k = gen_params.len();
        let mut courses: Vec<(u32, CourseBlueprint)> = gen_params
            .par_iter()
            .enumerate()
            .filter_map(|(slot, p)| {
                CourseBlueprint::new(&tobor_terrain::generate(p))
                    .ok()
                    .map(|bp| (slot as u32, bp))
            })
            .collect();
        let n_generated = courses.len();
        for (j, bp) in self.generation_library_blueprints().into_iter().enumerate() {
            if let Some(bp) = bp {
                courses.push(((k + j) as u32, bp));
            }
        }
        let scale = self.scale();
        let opts: Vec<EpisodeOptions> = courses
            .iter()
            .map(|(slot, bp)| EpisodeOptions {
                seed: seeds::episode_seed(run_seed, gen_index, *slot),
                randomization: self.config.randomization,
                max_secs: self.config.episode_secs(scale, bp.spec()),
                terminate: true,
            })
            .collect();

        // Rollouts: individuals 0..P are candidates, P is the champion.
        let Engine::Evolution(es) = &self.engine else {
            unreachable!("step_evolution on a reinforcement run")
        };
        let p = es.population();
        let n_ind = p + 1;
        let c = courses.len();
        let mlp = &self.mlp;
        let courses_ref = &courses;
        let opts_ref = &opts;
        // With body tuning every individual has its own body.
        let bodies: Vec<RobotBlueprint> = match &self.body {
            None => Vec::new(),
            Some(b) => {
                let brain = &self.config.brain;
                let fallback = &self.robot_bp;
                (0..n_ind)
                    .into_par_iter()
                    .map_init(
                        || vec![0.0f32; es.dim()],
                        |full, ind| {
                            if ind < p {
                                es.candidate(ind, full);
                            } else {
                                full.copy_from_slice(es.mean());
                            }
                            b.blueprint(full, brain, fallback)
                        },
                    )
                    .collect()
            }
        };
        let design_bp = &self.robot_bp;
        let bodies_ref = &bodies;
        let extra = self.body_value_count();
        let outcomes: Vec<Option<Rollout>> = (0..n_ind * c)
            .into_par_iter()
            .map_init(
                || Worker::with_extra(mlp, extra),
                |w, t| {
                    if cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    let (ind, ci) = (t / c, t % c);
                    if w.loaded != Some(ind) {
                        if ind < p {
                            es.candidate(ind, &mut w.params);
                        } else {
                            w.params.copy_from_slice(es.mean());
                        }
                        w.load(ind);
                    }
                    let robot = bodies_ref.get(ind).unwrap_or(design_bp);
                    w.run(robot, &courses_ref[ci].1, &opts_ref[ci], Some(cancel))
                },
            )
            .collect();
        if cancel.load(Ordering::Relaxed) || outcomes.iter().any(Option::is_none) {
            return None;
        }
        let outcomes: Vec<Rollout> = outcomes.into_iter().flatten().collect();

        // Fitness, guarded.
        let w = self.config.fitness;
        let worst = -w.total_penalty() - NON_FINITE_FITNESS_FLOOR;
        let fit = |r: &EpisodeResult, max_secs: f32| {
            let f = episode_fitness(r, &w, max_secs);
            if f.is_finite() { f } else { worst }
        };
        let mut ind_fit = vec![0.0f32; n_ind];
        for (i, f) in ind_fit.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for (o, op) in outcomes[i * c..(i + 1) * c].iter().zip(&opts) {
                sum += fit(&o.result, op.max_secs) as f64;
            }
            *f = if c > 0 { (sum / c as f64) as f32 } else { 0.0 };
        }
        let sim_steps: u64 = outcomes.iter().map(|o| o.physics_steps).sum();
        let sim_secs: f64 = outcomes.iter().map(|o| o.result.secs as f64).sum();
        let pop_reached = outcomes[..p * c].iter().filter(|o| o.result.reached).count();
        let champ = &outcomes[p * c..];
        let champ_reached = champ.iter().filter(|o| o.result.reached).count();
        // The curriculum judges the frontier: the harder half of this
        // generation's generated courses (they are ordered easiest first).
        let n_frontier = n_generated.div_ceil(2);
        let champ_reached_frontier = champ[n_generated - n_frontier..n_generated]
            .iter()
            .filter(|o| o.result.reached)
            .count();

        let pop_fit = &ind_fit[..p];
        let fitness_best = pop_fit.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let fitness_mean = (pop_fit.iter().map(|&f| f as f64).sum::<f64>() / p as f64) as f32;
        let mut sorted = pop_fit.to_vec();
        sorted.sort_by(f32::total_cmp);
        let fitness_median = if p.is_multiple_of(2) {
            0.5 * (sorted[p / 2 - 1] + sorted[p / 2])
        } else {
            sorted[p / 2]
        };

        // Commit: nothing above has modified `self` observably (the library
        // blueprint cache aside, which does not affect results).
        if let Engine::Evolution(es) = &mut self.engine {
            es.tell(pop_fit);
        }
        // With no generated courses configured there is no frontier to
        // judge: the level stays where it is (`terrain.start_difficulty`).
        if k > 0 {
            let completion_frontier = if n_frontier > 0 {
                champ_reached_frontier as f32 / n_frontier as f32
            } else {
                0.0
            };
            self.curriculum.update(completion_frontier);
        }
        self.generation += 1;
        let secs = t0.elapsed().as_secs_f64();
        self.elapsed += secs;

        Some(GenStats {
            run_id: self.run_id.clone(),
            generation: self.generation,
            elapsed_secs: self.elapsed as f32,
            fitness_best,
            fitness_mean,
            fitness_median,
            champion_fitness: ind_fit[p],
            champion_completion: if c > 0 { champ_reached as f32 / c as f32 } else { 0.0 },
            population_completion: if c > 0 {
                pop_reached as f32 / (p * c) as f32
            } else {
                0.0
            },
            difficulty: level,
            episodes: (n_ind * c) as u32,
            sim_steps: sim_steps as f64,
            steps_per_sec: if secs > 0.0 { (sim_steps as f64 / secs) as f32 } else { 0.0 },
            sim_secs: sim_secs as f32,
        })
    }

    /// Evaluation of the current champion (blocking, parallel): the fixed
    /// validation set, every held-out library course
    /// ([`Self::held_out_courses`]) and every practised library course
    /// ([`Self::practice_courses`]), each tried `config.eval_tries` times
    /// (see [`EvalTries`]). All tries of all courses run in one parallel
    /// batch; nothing here draws from what training uses.
    pub fn evaluate(&mut self) -> EvalStats {
        self.evaluate_inner(None).expect("an uncancelled evaluation always finishes")
    }

    /// [`Self::evaluate`], given up as soon as `cancel` is raised: `None`
    /// then, with the trainer as it was (no time counted; only cached
    /// courses may have been built). Otherwise exactly what `evaluate`
    /// gives.
    pub fn evaluate_until(&mut self, cancel: &AtomicBool) -> Option<EvalStats> {
        self.evaluate_inner(Some(cancel))
    }

    fn evaluate_inner(&mut self, cancel: Option<&AtomicBool>) -> Option<EvalStats> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return None;
        }
        let t0 = Instant::now();
        let tests = self.test_courses();
        let practice = self.practice_eval_courses();
        let n_val = self.validation.len();
        // The standard test: the validation result itself when the
        // validation set is it, otherwise its own courses in the same batch.
        let reuse = validation_is_benchmark(&self.config, self.eval_tries());
        if !reuse {
            self.ensure_benchmark_courses();
        }
        // Every course scored, with what its try seeds come from.
        let mut courses: Vec<(&CourseBlueprint, TryCourse)> = Vec::with_capacity(n_val + tests.len() + practice.len());
        for (i, (_, bp)) in self.validation.iter().enumerate() {
            courses.push((bp, TryCourse::Validation(i as u32)));
        }
        for (spec, bp) in tests.iter().chain(practice.iter()) {
            courses.push((bp, TryCourse::Saved(seeds::saved_course_key(&spec.id))));
        }
        let n_eval = courses.len();
        let tries = self.run_tries_until(&courses, self.eval_tries(), cancel)?;
        let bench_tries = if reuse {
            None
        } else {
            let bench: Vec<(&CourseBlueprint, TryCourse)> = self
                .benchmark_courses
                .as_ref()
                .expect("built above")
                .1
                .iter()
                .enumerate()
                .map(|(i, bp)| (bp, TryCourse::Benchmark(i as u32)))
                .collect();
            Some(self.run_tries_until(&bench, tobor_model::BENCHMARK_TRIES, cancel)?)
        };
        debug_assert_eq!(tries.len(), n_eval);
        let (val, rest) = tries.split_at(n_val);
        let (test, practised) = rest.split_at(tests.len());
        let course_scores = |courses: &[(CourseSpec, CourseBlueprint)], rs: &[Vec<EpisodeResult>]| {
            courses
                .iter()
                .zip(rs)
                .map(|((spec, _), r)| CourseScore {
                    course_id: Some(spec.id.clone()),
                    name: spec.name.clone(),
                    difficulty: None,
                    result: r[0],
                    tries: r.len() as u32,
                    finished: r.iter().filter(|x| x.reached).count() as u32,
                })
                .collect::<Vec<_>>()
        };
        let all: Vec<&Vec<EpisodeResult>> = val.iter().collect();
        let difficulties: Vec<f32> = self.validation.iter().map(|(d, _)| *d).collect();
        // A run with no generated courses has no curriculum level to define
        // a "trained range": its headline is the whole validation set.
        let trained: Vec<&Vec<EpisodeResult>> = if self.config.courses_per_gen == 0 {
            all.clone()
        } else {
            trained_validation_indices(&difficulties, self.curriculum.level)
                .into_iter()
                .map(|i| &val[i])
                .collect()
        };
        let max_d = self.config.terrain.max_difficulty;
        let mut bins: Vec<Vec<&Vec<EpisodeResult>>> = vec![Vec::new(); VALIDATION_BINS];
        for (d, r) in difficulties.iter().zip(val) {
            bins[difficulty_bin(*d, max_d)].push(r);
        }
        let test_refs: Vec<&Vec<EpisodeResult>> = test.iter().collect();
        let validation = set_score(&all);
        let benchmark = match &bench_tries {
            None => validation.clone(),
            Some(b) => set_score(&b.iter().collect::<Vec<_>>()),
        };
        let stats = EvalStats {
            run_id: self.run_id.clone(),
            generation: self.generation,
            benchmark: Some(benchmark),
            validation,
            validation_trained: set_score(&trained),
            validation_bins: bins.iter().map(|b| set_score(b)).collect(),
            test: if test.is_empty() { None } else { Some(set_score(&test_refs)) },
            test_courses: course_scores(&tests, test),
            practice_courses: course_scores(&practice, practised),
            body: self.champion_body_stats(),
        };
        self.elapsed += t0.elapsed().as_secs_f64();
        Some(stats)
    }

    /// Builds the standard test's courses for the current scale, once.
    fn ensure_benchmark_courses(&mut self) {
        let scale = self.scale();
        if self.benchmark_courses.as_ref().is_some_and(|(s, _)| *s == scale) {
            return;
        }
        let bps = benchmark_params(scale)
            .par_iter()
            .map(|p| CourseBlueprint::new(&tobor_terrain::generate(p)).expect("generated courses are valid"))
            .collect();
        self.benchmark_courses = Some((scale, bps));
    }

    /// The current champion on the standard test alone (`EvalStats::
    /// benchmark`, see [`Self::evaluate`]): for scoring a saved brain. Draws
    /// nothing training uses and changes nothing but the cached courses; not
    /// counted in `elapsed_secs`.
    pub fn benchmark(&mut self) -> SetScore {
        self.ensure_benchmark_courses();
        let courses: Vec<(&CourseBlueprint, TryCourse)> = self
            .benchmark_courses
            .as_ref()
            .expect("built above")
            .1
            .iter()
            .enumerate()
            .map(|(i, bp)| (bp, TryCourse::Benchmark(i as u32)))
            .collect();
        let r = self.run_tries(&courses, tobor_model::BENCHMARK_TRIES);
        set_score(&r.iter().collect::<Vec<_>>())
    }

    /// Tries per course of an evaluation: `config.eval_tries`, or the
    /// override of [`Self::set_eval_tries`].
    pub fn eval_tries(&self) -> u32 {
        self.eval_tries_override
            .unwrap_or(self.config.eval_tries)
            .clamp(1, tobor_model::MAX_EVAL_TRIES)
    }

    /// Scores later evaluations with `tries` tries per course instead of
    /// `config.eval_tries` (for re-scoring a saved run). Changes nothing
    /// else: the run's config, training and checkpoints stay as they are.
    pub fn set_eval_tries(&mut self, tries: u32) {
        self.eval_tries_override = Some(tries.clamp(1, tobor_model::MAX_EVAL_TRIES));
    }

    /// Experimental reward terms for a reinforcement run, from the next
    /// round on (see [`reinforce::RewardExperiment`]; for experiments, not
    /// part of the contract). Kept in later checkpoints when any is on.
    /// Has no effect on an evolution run.
    pub fn set_reward_experiment(&mut self, e: reinforce::RewardExperiment) {
        self.reward_experiment = e;
    }

    /// The experimental reward terms in force (all off by default).
    pub fn reward_experiment(&self) -> reinforce::RewardExperiment {
        self.reward_experiment
    }

    /// Runs the champion `tries` times on each course (see [`EvalTries`]),
    /// all in one parallel batch; results by course, then by try.
    fn run_tries(&self, courses: &[(&CourseBlueprint, TryCourse)], tries: u32) -> Vec<Vec<EpisodeResult>> {
        self.run_tries_until(courses, tries, None)
            .expect("uncancellable rollout always finishes")
    }

    /// [`Self::run_tries`], given up (`None`) when `cancel` is raised.
    fn run_tries_until(
        &self,
        courses: &[(&CourseBlueprint, TryCourse)],
        tries: u32,
        cancel: Option<&AtomicBool>,
    ) -> Option<Vec<Vec<EpisodeResult>>> {
        let mean = self.mean().to_vec();
        let mlp = &self.mlp;
        let champion_bp = self.champion_blueprint();
        let robot = &champion_bp;
        let extra = self.body_value_count();
        let scale = self.scale();
        let config = &self.config;
        let t = tries.max(1) as usize;
        let flat: Vec<Option<EpisodeResult>> = (0..courses.len() * t)
            .into_par_iter()
            .map_init(
                || {
                    let mut w = Worker::with_extra(mlp, extra);
                    w.params.copy_from_slice(&mean);
                    w.load(0);
                    w
                },
                |w, k| {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return None;
                    }
                    let (bp, key) = courses[k / t];
                    let opts = eval_try_options(config, scale, bp, key, (k % t) as u32);
                    w.run(robot, bp, &opts, cancel).map(|r| r.result)
                },
            )
            .collect();
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return None;
        }
        let flat: Vec<EpisodeResult> = flat.into_iter().collect::<Option<_>>()?;
        Some(flat.chunks(t).map(|c| c.to_vec()).collect())
    }

    /// Per-course validation results of the current champion (difficulty,
    /// result) on the plain try (no randomisation), for diagnostics. Not
    /// counted in `elapsed_secs`.
    pub fn validation_detail(&self) -> Vec<(f32, EpisodeResult)> {
        let courses: Vec<(&CourseBlueprint, TryCourse)> = self
            .validation
            .iter()
            .enumerate()
            .map(|(i, (_, bp))| (bp, TryCourse::Validation(i as u32)))
            .collect();
        self.run_tries(&courses, 1)
            .into_iter()
            .zip(&self.validation)
            .map(|(r, (d, _))| (*d, r[0]))
            .collect()
    }

    /// Per-course validation results of the current champion on every try:
    /// (difficulty, results by try, the plain one first). Not counted in
    /// `elapsed_secs`.
    pub fn validation_tries(&self) -> Vec<(f32, Vec<EpisodeResult>)> {
        let courses: Vec<(&CourseBlueprint, TryCourse)> = self
            .validation
            .iter()
            .enumerate()
            .map(|(i, (_, bp))| (bp, TryCourse::Validation(i as u32)))
            .collect();
        self.run_tries(&courses, self.eval_tries())
            .into_iter()
            .zip(&self.validation)
            .map(|(r, (d, _))| (*d, r))
            .collect()
    }
}

/// How an evaluation tries a course (`TrainConfig::eval_tries`):
///
/// - try 0 is the plain one: episode seed 0 and no randomisation, exactly
///   what an evaluation was before tries existed and what a replay shows;
/// - try `t ≥ 1` runs under [`tobor_model::EVAL_VARIATION`] with the seed
///   [`seeds::eval_try_seed`]`(run seed, course key, t)`, where the course
///   key is [`seeds::validation_course_key`] of the validation index for a
///   generated course and [`seeds::saved_course_key`] of the id for a saved
///   one (so a saved course keeps its seeds when the library is reordered).
///
/// Every evaluation of a run therefore repeats the same conditions.
///
/// With `config.fixed_test_courses` a validation course's tries use
/// [`seeds::fixed_eval_try_seed`]`(index, t)` instead, the same for every
/// run; the standard test's tries always do, with the standard time limits
/// (those of `TrainConfig::default()`). Saved courses keep the run's seeds.
pub struct EvalTries;

/// Which course an evaluation try is on, which decides its seed (see
/// [`EvalTries`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryCourse {
    /// Validation course `index` of the run.
    Validation(u32),
    /// A saved course, by [`seeds::saved_course_key`] of its id.
    Saved(u64),
    /// Course `index` of the standard test.
    Benchmark(u32),
}

/// Episode options of evaluation try `try_index` on `bp` (see [`EvalTries`]).
pub fn eval_try_options(config: &TrainConfig, scale: f32, bp: &CourseBlueprint, course: TryCourse, try_index: u32) -> EpisodeOptions {
    let max_secs = match course {
        TryCourse::Benchmark(_) => benchmark_time_config().episode_secs(scale, bp.spec()),
        _ => config.episode_secs(scale, bp.spec()),
    };
    if try_index == 0 {
        return EpisodeOptions {
            seed: 0,
            randomization: Randomization::NONE,
            max_secs,
            terminate: true,
        };
    }
    let seed = match course {
        TryCourse::Validation(i) if config.fixed_test_courses => seeds::fixed_eval_try_seed(i, try_index),
        TryCourse::Validation(i) => seeds::eval_try_seed(config.seed, seeds::validation_course_key(i), try_index),
        TryCourse::Saved(key) => seeds::eval_try_seed(config.seed, key, try_index),
        TryCourse::Benchmark(i) => seeds::fixed_eval_try_seed(i, try_index),
    };
    EpisodeOptions {
        seed,
        randomization: tobor_model::EVAL_VARIATION,
        max_secs,
        terminate: true,
    }
}

/// [`SetScore`] of a set of courses, each with its tries (see
/// `SetScore`): `completion` is the per-course share of tries finished,
/// averaged over the courses; `progress` the mean over every try; `always`
/// and `ever` the fractions of courses finished at every try and at one or
/// more. With one try per course every field that existed before tries has
/// exactly its old value, and `always = ever = completion`.
pub fn set_score(courses: &[&Vec<EpisodeResult>]) -> SetScore {
    let n = courses.len();
    let tries = courses.first().map_or(0, |c| c.len());
    if n == 0 {
        return SetScore {
            tries: tries as u32,
            ..SetScore::default()
        };
    }
    let mut share = 0.0f64;
    let mut progress = 0.0f64;
    let mut n_tries = 0usize;
    let (mut always, mut ever) = (0usize, 0usize);
    for c in courses {
        let f = c.iter().filter(|r| r.reached).count();
        share += f as f64 / c.len().max(1) as f64;
        progress += c.iter().map(|r| r.progress as f64).sum::<f64>();
        n_tries += c.len();
        always += (f == c.len() && f > 0) as usize;
        ever += (f > 0) as usize;
    }
    SetScore {
        n: n as u32,
        // With one try `share` is the whole number of courses reached, so
        // this is exactly the old `count as f32 / n as f32`.
        completion: share as f32 / n as f32,
        progress: (progress / n_tries.max(1) as f64) as f32,
        tries: tries as u32,
        always: always as f32 / n as f32,
        ever: ever as f32 / n as f32,
    }
}
