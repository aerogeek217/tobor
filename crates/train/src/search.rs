//! A body search (evolving bodies, stage 2): several bodies, each with its
//! own brain and its own ordinary [`Trainer`], trained, compared, retired
//! and bred in rounds. The contract is the module documentation of
//! `tobor_model::search`; this module fixes what it leaves open.
//!
//! # A round ([`Search::round`])
//!
//! 1. **Train.** Every living body, in id order, trains to the round's end
//!    ([`BodySearchSummary::round_end`], [`Search::round_target`]) with the
//!    run's `TrainConfig`: `stage_generations` generations past the end of
//!    the round before, the length that held when that round ended. Bodies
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
//!    comparisons or fewer (this one included; for a body the search was
//!    reverted to, only its comparisons of rounds after
//!    [`BodyVariant::restored`] count). So at most
//!    `ceil(variants / 2)` live, plus any protected bodies ranked below
//!    that line; a body ranked within it is never retired, even when
//!    protected bodies below it keep more alive (retiring "upward" past
//!    them would retire a better body to spare a worse one).
//! 4. **Breed.** The places up to `variants` are filled in order. For place
//!    `p`, attempt `a` (from 0): a parent is drawn among the bodies living
//!    after step 3 (the design included; bodies bred in this same round are
//!    not parents), weighted by rank: with `n` candidates the best has weight
//!    `n`, the next `n − 1`, … the worst 1 (before the first comparison,
//!    by id). In the first breed step after a revert (round `r` where a
//!    living body has `restored == Some(r - 1)`), the candidates are those
//!    `k` bodies only, in rank order, and the step fills
//!    `max(free places, k)` places: place `p < k` has parent `reverted[p]`
//!    for every attempt (no draw), later places are drawn among them as
//!    usual. So the living bodies can be more than `variants` until the
//!    retire step brings them back. The draw and the change use seeds derived from the run's seed,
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
//! its generation ([`BodySearchSummary::start_generation`]): the first
//! round ends at `start_generation + stage_generations`.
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
//! # Keeping the bodies ([`Search::set_evolving`])
//!
//! With [`BodySearchSummary::evolving`] false, [`Search::finish_round`]
//! stops after step 2: generations recorded, every living body scored and
//! ranked, `best` set and the round counted, but nobody retired and nobody
//! made, the place of its own owed to a body reverted to included (it is
//! not made later: the next round is no longer the first after the revert).
//! The value read is the one the summary holds when `finish_round` runs, so
//! a caller that changes it mid-round changes that round. It is part of the
//! summary, so it is saved and restored with the search. With it true a
//! round is exactly as described above.
//!
//! # Reverting to a body ([`Search::revert`])
//!
//! The contract's rules, with these details: the bodies made from X are
//! found by following `parent` links (bodies already removed are skipped);
//! a removed body loses its trainer and keeps its entry and its robot, so
//! ids stay places. A retired X needs the saved state of its own run at the
//! generation it was retired at (the caller reads it from wherever it keeps
//! it); X then trains like any living body whose generation is below the
//! round's target, so it makes up the generations it missed with no special
//! case. `restored` is the round count at the revert, and
//! [`BodySearchSummary::best`] is recomputed among the living bodies that
//! have a score of the latest round. Nothing else changes: a search can be
//! reverted in the middle of a round, and the bodies already part-way
//! through it go on from where they are. The breed step that follows gives
//! each body reverted to a place of its own (step 4 above); if a body's
//! [`BREED_ATTEMPTS`] attempts all fail, its place stays empty as any
//! place does.
//!
//! # Changing the settings ([`Search::set_settings`])
//!
//! New training settings and search settings ([`SearchSettings`]) are
//! checked at once (`tobor_model::validate_train_config_change` against the
//! settings in force, `validate_body_search`). The round in progress has
//! begun at `round_end − stage_generations` (with the `stage_generations` in
//! force): when no living body is past that, they hold at once, for every
//! living body, and the round in progress ends `stage_generations` (the new
//! value) after its beginning. Otherwise they wait
//! ([`Search::pending_settings`], saved in the checkpoint; a later request
//! replaces them, and one equal to the settings in force clears them) until
//! [`Search::finish_round`]: the comparison is made as before (the
//! `tries` and validation sets in force), then the new search settings hold
//! for the retire and breed steps, every body still living after the retire
//! step takes the new training settings before the breed step (so new bodies
//! inherit them), and the next round ends the new `stage_generations` after
//! this one. With `evolving` false the settings take hold the same way after
//! the comparison. Should a body refuse the new training settings when they
//! are due (a course they practise was deleted from the library since), no
//! settings change and they go on waiting ([`RoundReport::settings_refused`]).
//! A body that is retired keeps its settings; a body revived by a revert
//! takes the training settings in force.
//!
//! # Saving and resuming
//!
//! [`Search::checkpoint`] is the whole search at any point between
//! generations: the summary, every body's robot, every living body's
//! [`Checkpoint`] and any settings that wait. [`Search::restore`] continues
//! exactly as an uninterrupted search; a search that was reverted saves and
//! resumes the same way (`removed` and `restored` are part of the summary).
//! Data saved before [`BodySearchSummary::round_end`] existed restores with
//! `start_generation + (round + 1) × stage_generations`, where its round in
//! progress ended then ([`round_end_of`]).

use crate::{Checkpoint, TrainError, Trainer};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use tobor_brain::rng::derive_key;
use tobor_model::{
    BodySearchConfig, BodySearchSummary, BodyVariant, BodyVariantRobot, CourseSpec, GenStats, Issue, IssueTarget,
    RobotSpec, SearchSettings, SetScore, Severity, TrainConfig, VariantScore, has_errors, validate_body_search,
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
    /// Settings that wait for the end of the round in progress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending: Option<SearchSettings>,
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

    /// Records whether the saved search retires and makes bodies (see
    /// [`Search::set_evolving`]), without restoring it.
    pub fn set_evolving(&mut self, on: bool) {
        self.summary.evolving = on;
    }

    /// The saved trainer of living body `id`.
    pub fn body(&self, id: u32) -> Option<&Checkpoint> {
        self.bodies.iter().find(|(b, _)| *b == id).map(|(_, c)| c)
    }

    /// The living bodies' ids, ascending.
    pub fn living(&self) -> Vec<u32> {
        self.bodies.iter().map(|(id, _)| *id).collect()
    }

    /// Settings that wait for the end of the round in progress (see
    /// [`Search::set_settings`]).
    pub fn pending_settings(&self) -> Option<&SearchSettings> {
        self.pending.as_ref()
    }
}

/// Where the round in progress of `summary` ends:
/// [`BodySearchSummary::round_end`], or for data saved before that field
/// (0) `start_generation + (round + 1) × stage_generations`.
pub fn round_end_of(summary: &BodySearchSummary) -> u32 {
    if summary.round_end > 0 {
        summary.round_end
    } else {
        summary.start_generation + (summary.round + 1) * summary.config.stage_generations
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
    /// True when settings that waited took hold at the end of this round
    /// (see [`Search::set_settings`]).
    pub settings_changed: bool,
    /// Why settings that were due at the end of this round did not take
    /// hold (they go on waiting).
    pub settings_refused: Option<String>,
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
    /// Settings that wait for the end of the round in progress.
    pending: Option<SearchSettings>,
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
        removed: false,
        restored: None,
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
                config: config.clone(),
                round: 0,
                variants: vec![variant_of(0, None, 0, &design, start)],
                best: 0,
                start_generation: start,
                round_end: start + config.stage_generations,
                evolving: true,
            },
            robots: BTreeMap::from([(0, design.clone())]),
            trainers: BTreeMap::from([(0, body0)]),
            design,
            train,
            library,
            mutate,
            pending: None,
        };
        s.breed(0, &[0], 0);
        s
    }

    /// The family tree and the round. Its `config` is the search settings
    /// in force; [`Search::settings`] has any that wait.
    pub fn summary(&self) -> &BodySearchSummary {
        &self.summary
    }

    pub fn design(&self) -> &RobotSpec {
        &self.design
    }

    /// The training settings in force (every living body's).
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

    /// True while rounds retire and make bodies (see the module docs).
    pub fn evolving(&self) -> bool {
        self.summary.evolving
    }

    /// Says whether rounds retire and make bodies. It takes effect at the
    /// next [`Search::finish_round`], so set mid-round it decides the round
    /// in progress.
    pub fn set_evolving(&mut self, on: bool) {
        self.summary.evolving = on;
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
    /// [`BodySearchSummary::round_end`]. Every living body has the same
    /// training age at a round boundary (a new body inherits its parent's),
    /// so this is where each one stops.
    pub fn round_target(&self) -> u32 {
        self.summary.round_end
    }

    /// The training age at which the round in progress began.
    fn round_start(&self) -> u32 {
        self.summary.round_end.saturating_sub(self.summary.config.stage_generations)
    }

    /// The settings the search goes on with: those that wait, else those in
    /// force.
    pub fn settings(&self) -> SearchSettings {
        self.pending.clone().unwrap_or_else(|| SearchSettings {
            train: self.train.clone(),
            search: self.summary.config.clone(),
        })
    }

    /// Settings that wait for the end of the round in progress.
    pub fn pending_settings(&self) -> Option<&SearchSettings> {
        self.pending.as_ref()
    }

    /// New settings for the search and the training of its bodies (see
    /// "Changing the settings" in the module docs). Returns true when they
    /// hold at once, false when they wait for the end of the round in
    /// progress. Refused, with nothing changed, when they are invalid,
    /// change a fixed training setting, or (holding at once) a living body
    /// refuses them ([`Trainer::set_config`]).
    pub fn set_settings(&mut self, new: SearchSettings) -> Result<bool, TrainError> {
        crate::check_config_change(&self.train, &new.train)?;
        let issues = validate_body_search(&new.search, &new.train);
        if has_errors(&issues) {
            return Err(TrainError::InvalidConfig(issues));
        }
        let start = self.round_start();
        if self.trainers.values().any(|t| t.generation() > start) {
            let in_force = new.train == self.train && new.search == self.summary.config;
            self.pending = (!in_force).then_some(new);
            return Ok(false);
        }
        let prepared = self.prepare_all(&new.train)?;
        for (id, p) in prepared {
            self.trainers.get_mut(&id).expect("a living body").commit_config(p);
        }
        self.summary.round_end = start + new.search.stage_generations;
        self.summary.config = new.search;
        self.train = new.train;
        self.pending = None;
        Ok(true)
    }

    /// Every living body's trainer prepared for `train`; the first refusal
    /// otherwise.
    fn prepare_all(&self, train: &TrainConfig) -> Result<Vec<(u32, crate::PreparedConfig)>, TrainError> {
        self.trainers
            .iter()
            .map(|(&id, t)| t.prepare_config(train.clone()).map(|p| (id, p)))
            .collect()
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
        let scored = self.compare(None).expect("an uncancelled comparison always finishes");
        self.close_round(scored)
    }

    /// [`Search::finish_round`], given up when `cancel` is raised during
    /// the comparison: `None` then, with the search exactly as it was, so a
    /// later call gives the report an uncancelled one would have.
    ///
    /// # Panics
    /// If a living body has not finished the round's training.
    pub fn finish_round_until(&mut self, cancel: &AtomicBool) -> Option<RoundReport> {
        let scored = self.compare(Some(cancel))?;
        Some(self.close_round(scored))
    }

    /// Step 2 of a round: every living body's score, changing nothing.
    fn compare(&self, cancel: Option<&AtomicBool>) -> Option<Vec<(u32, SetScore)>> {
        assert!(self.next_training().is_none(), "the round's training is not done");
        let tries = self.summary.config.tries;
        self.trainers
            .iter()
            .map(|(&id, t)| {
                let score = match cancel {
                    None => t.validation_score(tries),
                    Some(c) => t.validation_score_until(tries, c)?,
                };
                Some((id, score))
            })
            .collect()
    }

    /// Steps 2 (the ranking) to 4 of a round, from the comparison's scores.
    fn close_round(&mut self, mut scored: Vec<(u32, SetScore)>) -> RoundReport {
        let round = self.summary.round + 1;
        for (&id, t) in &self.trainers {
            self.summary.variants[id as usize].generations = t.generation();
        }
        // 2. Compare.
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
        // Settings that waited for this round's end take hold, for every
        // body that lives on, or wait on if a body refuses them.
        let mut prepared = Vec::new();
        let mut settings_changed = false;
        let mut settings_refused = None;
        if let Some(p) = self.pending.take() {
            match self.prepare_all(&p.train) {
                Ok(v) => {
                    prepared = v;
                    self.summary.config = p.search;
                    self.train = p.train;
                    settings_changed = true;
                }
                Err(e) => {
                    settings_refused = Some(e.to_string());
                    self.pending = Some(p);
                }
            }
        }
        let cfg = self.summary.config.clone();
        if !self.summary.evolving {
            // Keeping the bodies: no retire step, no breed step.
            self.commit_prepared(prepared);
            self.summary.round = round;
            self.summary.round_end += cfg.stage_generations;
            return RoundReport {
                round,
                ranked,
                retired: Vec::new(),
                born: Vec::new(),
                settings_changed,
                settings_refused,
            };
        }
        // 3. Retire: every body ranked below the best ceil(variants / 2)
        // that is not protected. A body reverted to counts only its
        // comparisons since, and gets through the first of them whatever
        // `grace` is, so it is living when its child is made.
        let keep = cfg.variants.div_ceil(2) as usize;
        let mut retired = Vec::new();
        for (id, _) in ranked.iter().skip(keep).rev() {
            let v = &self.summary.variants[*id as usize];
            let since = v.restored.unwrap_or(0);
            let counted = v.scores.iter().filter(|s| s.round > since).count() as u32;
            let grace = if v.restored.is_some() { cfg.grace.max(1) } else { cfg.grace };
            if *id == 0 || counted <= grace {
                continue;
            }
            self.summary.variants[*id as usize].retired = Some(round);
            self.trainers.remove(id);
            retired.push(*id);
        }
        // The survivors take the new training settings before any body is
        // made from them.
        self.commit_prepared(prepared);
        // 4. Breed from the survivors, best first; right after a revert,
        // from the bodies reverted to only.
        let survivors: Vec<u32> = ranked
            .iter()
            .map(|r| r.0)
            .filter(|id| self.trainers.contains_key(id))
            .collect();
        let reverted: Vec<u32> = survivors
            .iter()
            .copied()
            .filter(|id| self.summary.variants[*id as usize].restored == Some(round - 1))
            .collect();
        let born = if reverted.is_empty() {
            self.breed(round, &survivors, 0)
        } else {
            // Each body reverted to gets a child of its own, place or not.
            let k = reverted.len();
            self.breed(round, &reverted, k)
        };
        self.summary.round = round;
        self.summary.round_end += cfg.stage_generations;
        RoundReport {
            round,
            ranked,
            retired,
            born,
            settings_changed,
            settings_refused,
        }
    }

    /// Puts prepared settings in place for the bodies of `prepared` that
    /// still live.
    fn commit_prepared(&mut self, prepared: Vec<(u32, crate::PreparedConfig)>) {
        for (id, p) in prepared {
            if let Some(t) = self.trainers.get_mut(&id) {
                t.commit_config(p);
            }
        }
    }

    /// Fills the places up to `variants` with children of `parents` (best
    /// first), and at least `own` places: place `p < own` has parent
    /// `parents[p]` for every attempt (the first breed step after a revert,
    /// see the module docs); other places draw a parent by rank. Returns
    /// the new bodies' ids.
    fn breed(&mut self, round: u32, parents: &[u32], own: usize) -> Vec<u32> {
        let cfg = self.summary.config.clone();
        let seed = self.train.seed;
        let places = (cfg.variants as usize).saturating_sub(self.trainers.len()).max(own);
        let mut born = Vec::new();
        if parents.is_empty() {
            return born;
        }
        let n = parents.len() as u64;
        let total = n * (n + 1) / 2;
        for place in 0..places as u32 {
            for attempt in 0..BREED_ATTEMPTS {
                // A place of its own, else a rank-weighted draw: weight n for
                // the best, … 1 for the worst.
                let mut parent = parents[0];
                if (place as usize) < own {
                    parent = parents[place as usize];
                } else {
                    let mut pick = derive_key(&[breed_seed(seed, round, place, attempt)]) % total;
                    for (i, &p) in parents.iter().enumerate() {
                        let w = n - i as u64;
                        if pick < w {
                            parent = p;
                            break;
                        }
                        pick -= w;
                    }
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

    /// Takes the search back to body `id` (see the module docs and the
    /// contract): every body made from it is removed, and it lives again if
    /// it was retired. `revived` is the saved state of a retired body's own
    /// run at the generation it was retired at, and must be `None` for a
    /// living body. Returns the removed bodies' ids, ascending. Refused,
    /// with nothing changed, for an unknown or removed body, for a living
    /// body with nothing made from it, and when `revived` is missing, not
    /// wanted or not that body's state.
    pub fn revert(&mut self, id: u32, revived: Option<Checkpoint>) -> Result<Vec<u32>, TrainError> {
        let Some(x) = self.summary.variants.get(id as usize) else {
            return Err(config_error(format!("The search has no body {id}.")));
        };
        if x.removed {
            return Err(config_error(format!(
                "Body {id} was removed from the search, so the search cannot go back to it."
            )));
        }
        let was_retired = x.retired.is_some();
        let generations = x.generations;
        let removed = self.made_from(id);
        if !was_retired && removed.is_empty() {
            return Err(config_error(format!(
                "Body {id} is living and nothing was made from it, so there is nothing to take back."
            )));
        }
        let trainer = match (was_retired, revived) {
            (false, None) => None,
            (false, Some(_)) => {
                return Err(config_error(format!(
                    "Body {id} is living, so it needs no saved brain to come back."
                )));
            }
            (true, None) => {
                return Err(config_error(format!(
                    "Body {id} was retired, so its saved brain is needed to bring it back."
                )));
            }
            (true, Some(cp)) => {
                if cp.run_id() != body_run_id(&self.run_id, id) || cp.generation() != generations {
                    return Err(config_error(format!(
                        "That saved brain is not body {id}'s brain from when it was retired."
                    )));
                }
                // A body revived takes the training settings in force.
                let mut t = Trainer::restore(cp, self.library.clone())?;
                if *t.config() != self.train {
                    t.set_config(self.train.clone())?;
                }
                Some(t)
            }
        };
        let round = self.summary.round;
        for &r in &removed {
            let v = &mut self.summary.variants[r as usize];
            v.removed = true;
            if v.retired.is_none() {
                v.retired = Some(round);
            }
            self.trainers.remove(&r);
        }
        if let Some(t) = trainer {
            self.trainers.insert(id, t);
            self.summary.variants[id as usize].retired = None;
        }
        self.summary.variants[id as usize].restored = Some(round);
        self.summary.best = self
            .summary
            .variants
            .iter()
            .filter(|v| !v.removed && v.retired.is_none())
            .filter_map(|v| v.scores.iter().find(|s| s.round == round).map(|s| (s.rank, v.id)))
            .min()
            .map_or(0, |(_, v)| v);
        Ok(removed)
    }

    /// Every body made from `id`, directly or through other bodies, that is
    /// not removed yet, ascending. A body's parent always has a smaller id.
    fn made_from(&self, id: u32) -> Vec<u32> {
        let mut inside = vec![false; self.summary.variants.len()];
        inside[id as usize] = true;
        let mut out = Vec::new();
        for v in &self.summary.variants[id as usize + 1..] {
            if !v.removed && v.parent.is_some_and(|p| inside[p as usize]) {
                inside[v.id as usize] = true;
                out.push(v.id);
            }
        }
        out
    }

    /// The whole search, for saving between any two generations.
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
            pending: self.pending.clone(),
        }
    }

    /// Continues a saved search exactly.
    pub fn restore(cp: SearchCheckpoint, library: Vec<CourseSpec>, mutate: MutateFn) -> Result<Search, TrainError> {
        if cp.format != SEARCH_FORMAT {
            return Err(TrainError::BadCheckpoint(format!("unknown search format {}", cp.format)));
        }
        let mut trainers = BTreeMap::new();
        for (id, c) in cp.bodies {
            if cp.summary.variants.get(id as usize).is_none_or(|v| v.retired.is_some() || v.removed) {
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
        let mut summary = cp.summary;
        summary.round_end = round_end_of(&summary);
        Ok(Search {
            run_id: cp.run_id,
            design: cp.design,
            train: cp.train,
            summary,
            robots,
            trainers,
            library,
            mutate,
            pending: cp.pending,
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
