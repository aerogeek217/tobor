//! [`Trainer`] (one run in memory) and [`Checkpoint`].

use crate::curriculum::Curriculum;
use crate::rollout::{Rollout, Worker};
use crate::seeds;
use crate::{TrainError, episode_fitness};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tobor_brain::{EsConfig, Mlp, OpenAiEs, Optimizer, OptimizerState, restore_optimizer};
use tobor_model::{
    BrainSnapshot, CourseRole, CourseScore, CourseSpec, EpisodeResult, EvalStats, GenParams,
    GenStats, IoLayout, Issue, IssueTarget, Randomization, RobotSpec, SetScore, Severity,
    TrainConfig, has_errors, io_layout, validate_course, validate_robot, validate_train_config,
};
use tobor_sim::{CourseBlueprint, EpisodeOptions, RobotBlueprint};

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
    optimizer: OptimizerState,
    elapsed_secs: f64,
}

impl Checkpoint {
    pub fn run_id(&self) -> &str {
        &self.run_id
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

    /// The champion (optimiser mean) at this generation.
    pub fn brain(&self) -> BrainSnapshot {
        let params = match &self.optimizer {
            OptimizerState::OpenAiEs(s) => s.mean.clone(),
            other => restore_optimizer(other.clone())
                .map(|o| o.mean().to_vec())
                .unwrap_or_default(),
        };
        BrainSnapshot {
            spec: self.config.brain.clone(),
            layout: io_layout(&self.robot, &self.config.brain),
            params,
        }
    }

    /// Current perturbation σ (for swarm replays).
    pub fn sigma(&self) -> f32 {
        match &self.optimizer {
            OptimizerState::OpenAiEs(s) => s.sigma,
            _ => self.config.sigma,
        }
    }
}

struct LibEntry {
    spec: CourseSpec,
    bp: Option<CourseBlueprint>,
}

/// One training run in memory. Not tied to disk or network.
pub struct Trainer {
    run_id: String,
    robot: RobotSpec,
    config: TrainConfig,
    layout: IoLayout,
    robot_bp: RobotBlueprint,
    mlp: Mlp,
    es: OpenAiEs,
    curriculum: Curriculum,
    generation: u32,
    elapsed: f64,
    library: Vec<CourseSpec>,
    /// Library blueprints by course id (rebuilt when the spec changes).
    lib_cache: HashMap<String, LibEntry>,
    /// The fixed validation set: (difficulty, blueprint).
    validation: Vec<(f32, CourseBlueprint)>,
}

/// The run's fixed validation courses: [`VALIDATION_COURSES`] seeds from the
/// validation stream (top bit set, see [`crate::seeds`]), difficulties evenly
/// spread over `[0, max_difficulty]`, same length and features as training.
pub fn validation_params(robot: &RobotSpec, config: &TrainConfig) -> Vec<GenParams> {
    let n = VALIDATION_COURSES;
    let scale = robot.scale();
    (0..n)
        .map(|i| GenParams {
            seed: seeds::validation_course_seed(config.seed, i),
            difficulty: config.terrain.max_difficulty * i as f32 / (n - 1).max(1) as f32,
            scale,
            length: config.terrain.course_length_scales * scale,
            features: config.terrain.features.clone(),
        })
        .collect()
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

fn build_parts(robot: &RobotSpec, config: &TrainConfig) -> Result<Parts, TrainError> {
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
    let robot_bp = RobotBlueprint::new(robot, &config.brain)?;
    let layout = io_layout(robot, &config.brain);
    let mlp = Mlp::new(&config.brain, layout.n_inputs(), layout.n_outputs());
    let validation = validation_params(robot, config)
        .par_iter()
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
    /// A new run. `library`: the user's saved courses (role `train` are
    /// trained on when `config.use_library_courses`; role `test` are held
    /// out and only evaluated).
    pub fn new(
        run_id: &str,
        robot: RobotSpec,
        config: TrainConfig,
        library: Vec<CourseSpec>,
    ) -> Result<Self, TrainError> {
        let parts = build_parts(&robot, &config)?;
        let init = parts.mlp.init_params(seeds::init_seed(config.seed));
        let es = OpenAiEs::new(init, EsConfig::from(&config), seeds::es_seed(config.seed));
        let curriculum = Curriculum::new(&config.terrain);
        Ok(Self::assemble(
            run_id.to_string(),
            robot,
            config,
            library,
            parts,
            es,
            curriculum,
            0,
            0.0,
        ))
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
            elapsed_secs,
            ..
        } = checkpoint;
        let parts = build_parts(&robot, &config)?;
        let es = match OpenAiEs::restore(optimizer) {
            Ok(es) => es,
            Err(e) => return bad(e.to_string()),
        };
        if es.dim() != parts.mlp.param_count() {
            return bad(format!(
                "optimiser has {} parameters, the brain needs {}",
                es.dim(),
                parts.mlp.param_count()
            ));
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
        Ok(Self::assemble(
            run_id,
            robot,
            config,
            library,
            parts,
            es,
            curriculum,
            generation,
            elapsed_secs,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        run_id: String,
        robot: RobotSpec,
        config: TrainConfig,
        library: Vec<CourseSpec>,
        parts: Parts,
        es: OpenAiEs,
        curriculum: Curriculum,
        generation: u32,
        elapsed: f64,
    ) -> Self {
        Self {
            run_id,
            robot,
            config,
            layout: parts.layout,
            robot_bp: parts.robot_bp,
            mlp: parts.mlp,
            es,
            curriculum,
            generation,
            elapsed,
            library,
            lib_cache: HashMap::new(),
            validation: parts.validation,
        }
    }

    /// Replaces the course library (courses may be edited while a run
    /// exists). Takes effect from the next `step` / `evaluate`.
    pub fn set_library(&mut self, library: Vec<CourseSpec>) {
        self.library = library;
        let ids: std::collections::HashSet<&str> =
            self.library.iter().map(|c| c.id.as_str()).collect();
        self.lib_cache.retain(|id, _| ids.contains(id.as_str()));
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

    /// Current perturbation σ.
    pub fn sigma(&self) -> f32 {
        self.es.sigma()
    }

    /// Training time accumulated in `step` and `evaluate`, seconds.
    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed as f32
    }

    /// The current champion: the optimiser's mean.
    pub fn champion(&self) -> BrainSnapshot {
        tobor_brain::snapshot(&self.config.brain, &self.layout, self.es.mean())
    }

    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            format: CHECKPOINT_FORMAT,
            run_id: self.run_id.clone(),
            robot: self.robot.clone(),
            config: self.config.clone(),
            generation: self.generation,
            curriculum: self.curriculum.clone(),
            optimizer: self.es.save(),
            elapsed_secs: self.elapsed,
        }
    }

    /// Generator params of the fresh courses the *next* generation will run.
    pub fn generation_course_params(&self) -> Vec<GenParams> {
        let scale = self.robot.scale();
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

    /// Library courses (role `train`, valid) the *next* generation will run.
    /// Never contains a course whose id is also used by a `test` course.
    pub fn generation_library_courses(&self) -> Vec<&CourseSpec> {
        if !self.config.use_library_courses {
            return Vec::new();
        }
        let test_ids: std::collections::HashSet<&str> = self
            .library
            .iter()
            .filter(|c| c.role == CourseRole::Test)
            .map(|c| c.id.as_str())
            .collect();
        let mut train: Vec<&CourseSpec> = self
            .library
            .iter()
            .filter(|c| c.role == CourseRole::Train && !test_ids.contains(c.id.as_str()))
            .filter(|c| !has_errors(&validate_course(c)))
            .collect();
        train.sort_by(|a, b| a.id.cmp(&b.id)); // stable: duplicates keep library order
        let n = train.len();
        if n <= LIBRARY_COURSES_PER_GEN {
            return train;
        }
        let start = (self.generation as usize * LIBRARY_COURSES_PER_GEN) % n;
        (0..LIBRARY_COURSES_PER_GEN)
            .map(|j| train[(start + j) % n])
            .collect()
    }

    /// Valid library courses with role `test`, in library order.
    fn test_courses(&mut self) -> Vec<(CourseSpec, CourseBlueprint)> {
        let specs: Vec<CourseSpec> = self
            .library
            .iter()
            .filter(|c| c.role == CourseRole::Test)
            .cloned()
            .collect();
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
        let lib: Vec<CourseSpec> = self
            .generation_library_courses()
            .into_iter()
            .cloned()
            .collect();
        for (j, spec) in lib.iter().enumerate() {
            if let Some(bp) = self.lib_blueprint(spec) {
                courses.push(((k + j) as u32, bp));
            }
        }
        let scale = self.robot.scale();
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
        let p = self.es.population();
        let n_ind = p + 1;
        let c = courses.len();
        let es = &self.es;
        let robot = &self.robot_bp;
        let mlp = &self.mlp;
        let courses_ref = &courses;
        let opts_ref = &opts;
        let outcomes: Vec<Option<Rollout>> = (0..n_ind * c)
            .into_par_iter()
            .map_init(
                || Worker::new(mlp),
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

        // Commit: nothing above has modified `self` observably.
        self.es.tell(pop_fit);
        let completion_frontier = if n_frontier > 0 {
            champ_reached_frontier as f32 / n_frontier as f32
        } else {
            0.0
        };
        self.curriculum.update(completion_frontier);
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

    /// Held-out evaluation of the current champion (blocking, parallel): the
    /// fixed validation set and every valid library course with role `test`.
    /// No randomization.
    pub fn evaluate(&mut self) -> EvalStats {
        let t0 = Instant::now();
        let tests = self.test_courses();
        let mean = self.es.mean().to_vec();
        let mlp = &self.mlp;
        let robot = &self.robot_bp;
        let scale = self.robot.scale();
        let config = &self.config;
        let opts = |bp: &CourseBlueprint| EpisodeOptions {
            seed: 0,
            randomization: Randomization::NONE,
            max_secs: config.episode_secs(scale, bp.spec()),
            terminate: true,
        };
        let blueprints: Vec<&CourseBlueprint> = self
            .validation
            .iter()
            .map(|(_, bp)| bp)
            .chain(tests.iter().map(|(_, bp)| bp))
            .collect();
        let results: Vec<EpisodeResult> = blueprints
            .par_iter()
            .map_init(
                || {
                    let mut w = Worker::new(mlp);
                    w.params.copy_from_slice(&mean);
                    w.load(0);
                    w
                },
                |w, bp| {
                    w.run(robot, bp, &opts(bp), None)
                        .expect("uncancellable rollout always finishes")
                        .result
                },
            )
            .collect();
        let (val, test) = results.split_at(self.validation.len());
        let score = |rs: &[&EpisodeResult]| {
            let n = rs.len();
            SetScore {
                n: n as u32,
                completion: if n > 0 {
                    rs.iter().filter(|r| r.reached).count() as f32 / n as f32
                } else {
                    0.0
                },
                progress: if n > 0 {
                    (rs.iter().map(|r| r.progress as f64).sum::<f64>() / n as f64) as f32
                } else {
                    0.0
                },
            }
        };
        let all: Vec<&EpisodeResult> = val.iter().collect();
        let difficulties: Vec<f32> = self.validation.iter().map(|(d, _)| *d).collect();
        let trained: Vec<&EpisodeResult> = trained_validation_indices(&difficulties, self.curriculum.level)
            .into_iter()
            .map(|i| &val[i])
            .collect();
        let max_d = self.config.terrain.max_difficulty;
        let mut bins: Vec<Vec<&EpisodeResult>> = vec![Vec::new(); VALIDATION_BINS];
        for (d, r) in difficulties.iter().zip(val) {
            bins[difficulty_bin(*d, max_d)].push(r);
        }
        let test_refs: Vec<&EpisodeResult> = test.iter().collect();
        let stats = EvalStats {
            run_id: self.run_id.clone(),
            generation: self.generation,
            validation: score(&all),
            validation_trained: score(&trained),
            validation_bins: bins.iter().map(|b| score(b)).collect(),
            test: if test.is_empty() { None } else { Some(score(&test_refs)) },
            test_courses: tests
                .iter()
                .zip(test)
                .map(|((spec, _), r)| CourseScore {
                    course_id: Some(spec.id.clone()),
                    name: spec.name.clone(),
                    difficulty: None,
                    result: *r,
                })
                .collect(),
        };
        self.elapsed += t0.elapsed().as_secs_f64();
        stats
    }

    /// Per-course validation results of the current champion (difficulty,
    /// result), for diagnostics. Not counted in `elapsed_secs`.
    pub fn validation_detail(&self) -> Vec<(f32, EpisodeResult)> {
        let mlp = &self.mlp;
        let robot = &self.robot_bp;
        let mean = self.es.mean();
        let scale = self.robot.scale();
        let config = &self.config;
        self.validation
            .par_iter()
            .map(|(d, bp)| {
                let mut w = Worker::new(mlp);
                w.params.copy_from_slice(mean);
                w.load(0);
                let opts = EpisodeOptions {
                    seed: 0,
                    randomization: Randomization::NONE,
                    max_secs: config.episode_secs(scale, bp.spec()),
                    terminate: true,
                };
                (*d, w.run(robot, bp, &opts, None).expect("finishes").result)
            })
            .collect()
    }
}
