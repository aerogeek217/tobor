//! A body search (evolving bodies, stage 2): several bodies, each with its
//! own brain and its own ordinary [`Trainer`], trained, compared, retired
//! and bred in rounds. The contract is the module documentation of
//! `tobor_model::search`; this module fixes what it leaves open.
//!
//! # A round ([`Search::round`])
//!
//! 1. **Train.** Every living body, in id order, trains
//!    `stage_generations` generations with the run's `TrainConfig`. Bodies
//!    train one after another; each generation uses the whole thread pool
//!    as an ordinary run does, so the result does not depend on the number
//!    of threads.
//! 2. **Compare.** Each living body's champion is scored on the whole
//!    validation set with `tries` tries per course
//!    ([`Trainer::validation_score`]). Ranks: higher
//!    `SetScore::completion`, then higher `SetScore::progress`, then lower
//!    id.
//! 3. **Retire.** Every body ranked below the best `ceil(variants / 2)` is
//!    retired, except body 0 (the design) and a body that has had `grace`
//!    comparisons or fewer (this one included). So at most
//!    `ceil(variants / 2)` live, plus any protected bodies ranked below
//!    that line; a body ranked within it is never retired, even when
//!    protected bodies below it keep more alive (retiring "upward" past
//!    them would retire a better body to spare a worse one).
//! 4. **Breed.** The places up to `variants` are filled in order. For place
//!    `p`, attempt `a` (from 0): a parent is drawn among the bodies living
//!    after step 3 (the design included; bodies bred in this same round are
//!    not parents), weighted by rank: with `n` candidates the best has weight
//!    `n`, the next `n − 1`, … the worst 1 (before the first comparison,
//!    by id). The draw and the change use seeds derived from the run's seed,
//!    the round, `p` and `a` ([`breed_seed`], [`mutate_seed`]). If the
//!    change function returns `None`, or the changed body cannot be trained
//!    (its trainer refuses it), the next attempt draws again, up to
//!    [`BREED_ATTEMPTS`] attempts per place; a place that still has no body
//!    stays empty until the next round.
//!
//! Before the first round, body 0 is the design and the other places are
//! bred from it the same way ("round 0").
//!
//! # Starting from a brain
//!
//! [`Search::new`] trains the design from nothing. [`Search::from_brain`]
//! starts from a saved trainer state instead: body 0 is that trainer,
//! restored exactly (same run id, generation, curriculum and pinned scale,
//! if any), and the first changed bodies are bred from it. Rounds count from
//! its generation ([`BodySearchSummary::start_generation`]): round `r` ends
//! at `start_generation + r × stage_generations`.
//!
//! # A new body
//!
//! [`Trainer::inherit`]: the parent's brain matched by id (new inputs and
//! outputs start at zero weight), the learner's state, the parent's
//! curriculum and generation count. Every body runs pinned to body 0's
//! scale ([`Trainer::new_pinned`]). A new search pins body 0 to the design's
//! own scale, so body 0 is exactly an ordinary run of the design; a search
//! from a brain keeps the brain's run as it was (unpinned, its scale is the
//! design's own).
//!
//! # Saving and resuming
//!
//! [`Search::checkpoint`] is the whole search at a round boundary: the
//! summary, every body's robot, and every living body's [`Checkpoint`].
//! [`Search::restore`] continues exactly as an uninterrupted search.

use crate::{Checkpoint, TrainError, Trainer};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use tobor_brain::rng::derive_key;
use tobor_model::{
    BodySearchConfig, BodySearchSummary, BodyVariant, BodyVariantRobot, CourseSpec, GenStats, Issue, IssueTarget,
    RobotSpec, SetScore, Severity, TrainConfig, VariantScore, has_errors, validate_body_search,
};
use tobor_morph::structure::Mutation;

/// The function that makes a changed body: `(design, body, config, seed)`,
/// with the guarantees of `tobor_morph::structure::mutate` (the default).
pub type MutateFn = fn(&RobotSpec, &RobotSpec, &BodySearchConfig, u64) -> Option<Mutation>;

/// Attempts per place in a breed step (see the module docs).
pub const BREED_ATTEMPTS: u32 = 12;

/// Search checkpoint format version.
const SEARCH_FORMAT: u32 = 1;

const BREED: u64 = 0x6272_6564; // "bred"
const MUTATE: u64 = 0x6D75_7461; // "muta"

/// Seed of the parent draw for place `place`, attempt `attempt` of round
/// `round`'s breed step.
pub fn breed_seed(run_seed: u32, round: u32, place: u32, attempt: u32) -> u64 {
    derive_key(&[BREED, run_seed as u64, round as u64, place as u64, attempt as u64])
}

/// Seed handed to the change function for the same place and attempt.
pub fn mutate_seed(run_seed: u32, round: u32, place: u32, attempt: u32) -> u64 {
    derive_key(&[MUTATE, run_seed as u64, round as u64, place as u64, attempt as u64])
}

/// Everything needed to resume a search exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchCheckpoint {
    format: u32,
    run_id: String,
    design: RobotSpec,
    train: TrainConfig,
    summary: BodySearchSummary,
    /// Every body ever made, retired ones included.
    robots: Vec<BodyVariantRobot>,
    /// Every living body's trainer.
    bodies: Vec<(u32, Checkpoint)>,
}

impl SearchCheckpoint {
    pub fn summary(&self) -> &BodySearchSummary {
        &self.summary
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    pub fn design(&self) -> &RobotSpec {
        &self.design
    }

    pub fn train_config(&self) -> &TrainConfig {
        &self.train
    }

    /// Every body ever made, retired ones included.
    pub fn robots(&self) -> &[BodyVariantRobot] {
        &self.robots
    }

    /// The saved trainer of living body `id`.
    pub fn body(&self, id: u32) -> Option<&Checkpoint> {
        self.bodies.iter().find(|(b, _)| *b == id).map(|(_, c)| c)
    }

    /// The living bodies' ids, ascending.
    pub fn living(&self) -> Vec<u32> {
        self.bodies.iter().map(|(id, _)| *id).collect()
    }
}

/// `tobor_morph::structure::mutate`, the change function real searches use.
pub const DEFAULT_MUTATE: MutateFn = tobor_morph::structure::mutate;

/// What one round did, for printing.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundReport {
    pub round: u32,
    /// The compared bodies, best first.
    pub ranked: Vec<(u32, VariantScore)>,
    pub retired: Vec<u32>,
    pub born: Vec<u32>,
}

/// A body search in memory. See the module docs.
pub struct Search {
    run_id: String,
    design: RobotSpec,
    train: TrainConfig,
    summary: BodySearchSummary,
    robots: BTreeMap<u32, RobotSpec>,
    trainers: BTreeMap<u32, Trainer>,
    library: Vec<CourseSpec>,
    mutate: MutateFn,
}

fn config_error(m: String) -> TrainError {
    TrainError::InvalidConfig(vec![Issue {
        severity: Severity::Error,
        target: IssueTarget::Config,
        message: m,
    }])
}

fn variant_of(id: u32, parent: Option<u32>, born: u32, robot: &RobotSpec, generations: u32) -> BodyVariant {
    let mut stats = tobor_morph::robot_stats(robot);
    stats.change = 0.0;
    BodyVariant {
        id,
        parent,
        born,
        changes: Vec::new(),
        retired: None,
        generations,
        stats,
        parts: robot.parts.len() as u32,
        joints: robot.joints.len() as u32,
        sensors: robot.sensors.len() as u32,
        scores: Vec::new(),
    }
}

/// `a` ranks before `b` (contract order).
fn better(a: &(u32, SetScore), b: &(u32, SetScore)) -> std::cmp::Ordering {
    b.1.completion
        .total_cmp(&a.1.completion)
        .then(b.1.progress.total_cmp(&a.1.progress))
        .then(a.0.cmp(&b.0))
}

impl Search {
    /// A new search of `design` with the run settings `train` and the search
    /// settings `config`, bodies bred by `mutate`. Body 0 is the design;
    /// the other places are bred from it before the first round.
    pub fn new(
        run_id: &str,
        design: RobotSpec,
        train: TrainConfig,
        config: BodySearchConfig,
        library: Vec<CourseSpec>,
        mutate: MutateFn,
    ) -> Result<Search, TrainError> {
        let issues = validate_body_search(&config, &train);
        if has_errors(&issues) {
            return Err(TrainError::InvalidConfig(issues));
        }
        let scale = design.scale();
        let body0 = Trainer::new_pinned(&body_run_id(run_id, 0), design.clone(), train.clone(), library.clone(), Some(scale))?;
        Ok(Search::with_design(run_id, design, train, config, body0, library, mutate))
    }

    /// A search whose body 0 continues the saved trainer `brain` (a robot's
    /// brain): the design is the brain's robot, the run settings are the
    /// brain's, and body 0 keeps the brain's run id, generation and pinned
    /// scale. Rounds count from the brain's generation (see the module
    /// docs). Refused for a brain that tunes its body.
    pub fn from_brain(
        run_id: &str,
        brain: Checkpoint,
        config: BodySearchConfig,
        library: Vec<CourseSpec>,
        mutate: MutateFn,
    ) -> Result<Search, TrainError> {
        let train = brain.config().clone();
        if train.body.is_some() {
            return Err(config_error(
                "This brain was trained while tuning its body, so a body search cannot start from it. Reset the brain first to start a body search."
                    .into(),
            ));
        }
        let issues = validate_body_search(&config, &train);
        if has_errors(&issues) {
            return Err(TrainError::InvalidConfig(issues));
        }
        let design = brain.robot().clone();
        let body0 = Trainer::restore(brain, library.clone())?;
        Ok(Search::with_design(run_id, design, train, config, body0, library, mutate))
    }

    /// Body 0 is `body0`, at whatever generation it stands; the other places
    /// are bred from it.
    fn with_design(
        run_id: &str,
        design: RobotSpec,
        train: TrainConfig,
        config: BodySearchConfig,
        body0: Trainer,
        library: Vec<CourseSpec>,
        mutate: MutateFn,
    ) -> Search {
        let start = body0.generation();
        let mut s = Search {
            run_id: run_id.to_string(),
            summary: BodySearchSummary {
                config,
                round: 0,
                variants: vec![variant_of(0, None, 0, &design, start)],
                best: 0,
                start_generation: start,
            },
            robots: BTreeMap::from([(0, design.clone())]),
            trainers: BTreeMap::from([(0, body0)]),
            design,
            train,
            library,
            mutate,
        };
        s.breed(0, &[0]);
        s
    }

    pub fn summary(&self) -> &BodySearchSummary {
        &self.summary
    }

    pub fn design(&self) -> &RobotSpec {
        &self.design
    }

    pub fn train_config(&self) -> &TrainConfig {
        &self.train
    }

    /// The robot of body `id` (retired ones too).
    pub fn robot(&self, id: u32) -> Option<&RobotSpec> {
        self.robots.get(&id)
    }

    /// The trainer of living body `id`.
    pub fn trainer(&self, id: u32) -> Option<&Trainer> {
        self.trainers.get(&id)
    }

    /// Living bodies' ids, ascending.
    pub fn living(&self) -> Vec<u32> {
        self.trainers.keys().copied().collect()
    }

    /// One round (see the module docs). `on_generation(id, trainer, stats)`
    /// is called after every generation of every body (to evaluate, save or
    /// print; evaluations do not affect training). Returns `None` if
    /// `cancel` was raised; the search is then part-way through the round
    /// and should be dropped (resume from the last [`Search::checkpoint`]).
    pub fn round(
        &mut self,
        cancel: &AtomicBool,
        on_generation: &mut dyn FnMut(u32, &mut Trainer, &GenStats),
    ) -> Option<RoundReport> {
        // 1. Train, body by body, through the step-by-step interface.
        while let Some((id, target)) = self.next_training() {
            let t = self.trainers.get_mut(&id).expect("a living body");
            while t.generation() < target {
                let s = t.step(cancel)?;
                on_generation(id, t, &s);
            }
        }
        Some(self.finish_round())
    }

    /// The generation every living body trains to in the current round:
    /// `start_generation + (rounds completed + 1) × stage_generations`.
    /// Every living body has the same training age at a round boundary (a
    /// new body inherits its parent's), so this is where each one stops.
    pub fn round_target(&self) -> u32 {
        self.summary.start_generation + (self.summary.round + 1) * self.summary.config.stage_generations
    }

    /// Step-by-step driving (for the server): the body that trains next in
    /// the current round and the generation it trains to, or `None` when
    /// the round's training is done (then call [`Search::finish_round`]).
    /// Bodies train in id order, each to the round's target, exactly as
    /// [`Search::round`] does; train one by calling `step` on
    /// [`Search::trainer_mut`] until its generation reaches the target.
    pub fn next_training(&self) -> Option<(u32, u32)> {
        let target = self.round_target();
        self.trainers
            .iter()
            .find(|(_, t)| t.generation() < target)
            .map(|(&id, _)| (id, target))
    }

    /// The trainer of living body `id`, to step it (see
    /// [`Search::next_training`]). Stepping a body past the round's target,
    /// or out of order, makes the search differ from [`Search::round`].
    pub fn trainer_mut(&mut self, id: u32) -> Option<&mut Trainer> {
        self.trainers.get_mut(&id)
    }

    /// Replaces the course library of the search and of every living body
    /// (see [`Trainer::set_library`]); new bodies get it too.
    pub fn set_library(&mut self, library: Vec<CourseSpec>) {
        for t in self.trainers.values_mut() {
            t.set_library(library.clone());
        }
        self.library = library;
    }

    /// Steps 2 to 4 of a round (compare, retire, breed), once every living
    /// body has trained to [`Search::round_target`].
    ///
    /// # Panics
    /// If a living body has not finished the round's training.
    pub fn finish_round(&mut self) -> RoundReport {
        assert!(self.next_training().is_none(), "the round's training is not done");
        let round = self.summary.round + 1;
        let cfg = self.summary.config.clone();
        for (&id, t) in &self.trainers {
            self.summary.variants[id as usize].generations = t.generation();
        }
        // 2. Compare.
        let mut scored: Vec<(u32, SetScore)> = self
            .trainers
            .iter()
            .map(|(&id, t)| (id, t.validation_score(cfg.tries)))
            .collect();
        scored.sort_by(better);
        let mut ranked = Vec::with_capacity(scored.len());
        for (rank, (id, score)) in scored.iter().enumerate() {
            let v = &mut self.summary.variants[*id as usize];
            let vs = VariantScore {
                round,
                generations: v.generations,
                score: *score,
                rank: rank as u32 + 1,
            };
            v.scores.push(vs);
            ranked.push((*id, vs));
        }
        self.summary.best = ranked.first().map_or(0, |r| r.0);
        // 3. Retire: every body ranked below the best ceil(variants / 2)
        // that is not protected.
        let keep = cfg.variants.div_ceil(2) as usize;
        let mut retired = Vec::new();
        for (id, _) in ranked.iter().skip(keep).rev() {
            let v = &self.summary.variants[*id as usize];
            if *id == 0 || v.scores.len() as u32 <= cfg.grace {
                continue;
            }
            self.summary.variants[*id as usize].retired = Some(round);
            self.trainers.remove(id);
            retired.push(*id);
        }
        // 4. Breed from the survivors, best first.
        let parents: Vec<u32> = ranked
            .iter()
            .map(|r| r.0)
            .filter(|id| self.trainers.contains_key(id))
            .collect();
        let born = self.breed(round, &parents);
        self.summary.round = round;
        RoundReport {
            round,
            ranked,
            retired,
            born,
        }
    }

    /// Fills the places up to `variants` with children of `parents` (best
    /// first). Returns the new bodies' ids.
    fn breed(&mut self, round: u32, parents: &[u32]) -> Vec<u32> {
        let cfg = self.summary.config.clone();
        let seed = self.train.seed;
        let places = (cfg.variants as usize).saturating_sub(self.trainers.len());
        let mut born = Vec::new();
        if parents.is_empty() {
            return born;
        }
        let n = parents.len() as u64;
        let total = n * (n + 1) / 2;
        for place in 0..places as u32 {
            for attempt in 0..BREED_ATTEMPTS {
                // Rank-weighted draw: weight n for the best, … 1 for the worst.
                let mut pick = derive_key(&[breed_seed(seed, round, place, attempt)]) % total;
                let mut parent = parents[0];
                for (i, &p) in parents.iter().enumerate() {
                    let w = n - i as u64;
                    if pick < w {
                        parent = p;
                        break;
                    }
                    pick -= w;
                }
                let Some(m) = (self.mutate)(&self.design, &self.robots[&parent], &cfg, mutate_seed(seed, round, place, attempt))
                else {
                    continue;
                };
                let id = self.summary.variants.len() as u32;
                let Ok(t) = Trainer::inherit(&body_run_id(&self.run_id, id), m.robot.clone(), &self.trainers[&parent], self.library.clone())
                else {
                    continue;
                };
                let mut v = variant_of(id, Some(parent), round, &m.robot, t.generation());
                v.changes = m.changes;
                self.summary.variants.push(v);
                self.robots.insert(id, m.robot);
                self.trainers.insert(id, t);
                born.push(id);
                break;
            }
        }
        born
    }

    /// The whole search, for saving at a round boundary.
    pub fn checkpoint(&self) -> SearchCheckpoint {
        SearchCheckpoint {
            format: SEARCH_FORMAT,
            run_id: self.run_id.clone(),
            design: self.design.clone(),
            train: self.train.clone(),
            summary: self.summary.clone(),
            robots: self
                .robots
                .iter()
                .map(|(&variant, robot)| BodyVariantRobot {
                    variant,
                    robot: robot.clone(),
                })
                .collect(),
            bodies: self.trainers.iter().map(|(&id, t)| (id, t.checkpoint())).collect(),
        }
    }

    /// Continues a saved search exactly.
    pub fn restore(cp: SearchCheckpoint, library: Vec<CourseSpec>, mutate: MutateFn) -> Result<Search, TrainError> {
        if cp.format != SEARCH_FORMAT {
            return Err(TrainError::BadCheckpoint(format!("unknown search format {}", cp.format)));
        }
        let mut trainers = BTreeMap::new();
        for (id, c) in cp.bodies {
            if cp.summary.variants.get(id as usize).is_none_or(|v| v.retired.is_some()) {
                return Err(TrainError::BadCheckpoint(format!("body {id} is not a living body")));
            }
            trainers.insert(id, Trainer::restore(c, library.clone())?);
        }
        if !trainers.contains_key(&0) {
            return Err(TrainError::BadCheckpoint("the design is missing".into()));
        }
        let robots: BTreeMap<u32, RobotSpec> = cp.robots.into_iter().map(|r| (r.variant, r.robot)).collect();
        if robots.len() != cp.summary.variants.len() {
            return Err(config_error("the search's bodies and robots do not match".into()));
        }
        Ok(Search {
            run_id: cp.run_id,
            design: cp.design,
            train: cp.train,
            summary: cp.summary,
            robots,
            trainers,
            library,
            mutate,
        })
    }
}

impl Search {
    /// Every body's robot, by id (retired ones too).
    pub fn robots(&self) -> &BTreeMap<u32, RobotSpec> {
        &self.robots
    }
}

/// An experimental change function for measuring selection alone: every
/// child is an unchanged copy of its parent's body (no changes listed). The
/// child still inherits its parent's brain and trains on, competes and is
/// retired like any body, so a search with it measures what choosing among
/// brains gives without any change of body. Not for real searches.
pub fn copy_mutate(_design: &RobotSpec, body: &RobotSpec, _config: &BodySearchConfig, _seed: u64) -> Option<Mutation> {
    Some(Mutation {
        robot: body.clone(),
        changes: Vec::new(),
    })
}

/// A stand-in change function for trying the search before
/// `tobor_morph::structure::mutate` exists: by the seed, one of a new
/// rangefinder on the core (`sensors`), a new bone on a new servo standing
/// up from the middle of a capsule core (`grow`, within `max_new_parts`), or
/// the first circle part (a wheel) or the first capsule that is not the core
/// made 5 % thicker (`resize`). Keeps surviving ids and order; new ids are
/// larger than every id of their kind. Ignores locks, mirroring and
/// budgets: it is for smoke tests, not for real searches.
pub fn demo_mutate(design: &RobotSpec, body: &RobotSpec, config: &BodySearchConfig, seed: u64) -> Option<Mutation> {
    use tobor_model::{AngleLimits, BodyChange, JointSpec, MotorSpec, PartShape, PartSpec, SensorSpec, Vec2};
    let core = body.parts.iter().find(|p| p.id == body.core)?.clone();
    let mut r = body.clone();
    let changes = match seed % 3 {
        0 if config.changes.sensors => {
            let id = r.sensors.iter().map(SensorSpec::id).max().unwrap_or(0) + 1;
            let origin = core.shape.center();
            let angle = -0.2 - 0.1 * (seed / 3 % 8) as f32;
            r.sensors.push(SensorSpec::Rangefinder {
                id,
                part: core.id,
                origin,
                angle,
                range: 3.0,
            });
            vec![BodyChange::AddSensor { sensor: id, part: core.id }]
        }
        1 if config.changes.grow && body.parts.len() < design.parts.len() + config.max_new_parts as usize => {
            let PartShape::Capsule { a, b, .. } = core.shape else { return None };
            let part = r.parts.iter().map(|p| p.id).max()? + 1;
            let joint = r.joints.iter().map(|j| j.id).max().unwrap_or(0) + 1;
            let t = 0.25 + 0.5 * ((seed / 3 % 5) as f32 / 4.0);
            let at = Vec2::new(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y));
            let len = 0.3 * body.scale();
            r.parts.push(PartSpec {
                id: part,
                shape: PartShape::Capsule {
                    a: at,
                    b: Vec2::new(at.x, at.y + len),
                    radius: 0.03 * body.scale(),
                },
                density: 30.0,
                friction: 0.6,
                fragile: false,
            });
            r.joints.push(JointSpec {
                id: joint,
                a: core.id,
                b: part,
                anchor: at,
                limits: Some(AngleLimits { min: -0.6, max: 0.6 }),
                motor: MotorSpec::Servo {
                    max_torque: 10.0,
                    max_speed: 8.0,
                },
            });
            vec![BodyChange::Grow {
                part,
                onto: core.id,
                joint,
            }]
        }
        2 if config.changes.resize => {
            let i = r
                .parts
                .iter()
                .position(|p| matches!(p.shape, PartShape::Circle { .. }))
                .or_else(|| r.parts.iter().position(|p| p.id != r.core))?;
            let part = r.parts[i].id;
            match &mut r.parts[i].shape {
                PartShape::Circle { radius, .. } | PartShape::Capsule { radius, .. } => *radius *= 1.05,
            }
            vec![BodyChange::Resize {
                part,
                length: 1.0,
                radius: 1.05,
            }]
        }
        _ => return None,
    };
    (r != *body && !has_errors(&tobor_model::validate_robot(&r))).then_some(Mutation { robot: r, changes })
}

/// Run id of body `id` of search `run_id`.
pub fn body_run_id(run_id: &str, id: u32) -> String {
    format!("{run_id}-body{id:03}")
}
