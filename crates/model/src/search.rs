//! Evolving bodies, stage 2: a search over body structures.
//!
//! Stage 1 (`BodyTuning`) changes a body's proportions and keeps its parts.
//! A body search changes the parts themselves. It keeps a few bodies alive at
//! once, each with a brain of its own, and repeats one *round*:
//!
//! 1. **Train.** Every living body trains `stage_generations` more
//!    generations with the run's `TrainConfig` (either learner), exactly as
//!    an ordinary run of that body would.
//! 2. **Compare.** Every living body is scored on the same test: the run's
//!    validation set over its whole difficulty range, each course tried
//!    `tries` times (see `TrainConfig::eval_tries` for what a try is). Bodies
//!    are ranked by `SetScore::completion`, then `SetScore::progress`, then
//!    lower id.
//! 3. **Retire.** Bodies ranked below the best `ceil(variants / 2)` are
//!    retired, except the design itself (body 0) and a body during its first
//!    `grace` comparisons. A body ranked in the best half is never retired,
//!    so protected bodies below the line can leave more than half alive.
//! 4. **Breed.** New bodies fill the places up to `variants`. Each is one
//!    change ([`BodyChange`]; two when a mirror pair changes together) of a
//!    better-ranked living body. It inherits its parent's brain, matched by
//!    joint and sensor id: inputs and outputs that are new start with zero
//!    weights, so the new body first moves as its parent did with any new
//!    motor at rest. It also inherits its parent's training age and
//!    difficulty level.
//!
//! A search is part of a robot's training, not a thing beside it. **Body 0
//! is the robot itself, and its brain is the robot's brain.** A search
//! started on a robot that has a brain continues that brain as body 0: the
//! first changed bodies are bred from it and inherit it. A search started on
//! a robot without a brain makes the brain. Rounds count from the brain's
//! training age at that moment ([`BodySearchSummary::start_generation`]):
//! round `r` ends when every living body has trained to
//! `start_generation + r × stage_generations` (as long as the length of a
//! round has not been changed; [`BodySearchSummary::round_end`] is where
//! the round in progress ends). While a robot has a search,
//! its brain trains only as part of it.
//!
//! # Reverting to a body
//!
//! The user can take a stopped search back to one of its bodies, X: any
//! body that is not removed and that is retired or has bodies made from it
//! (for a living body with nothing made from it there is nothing to take
//! back). Then:
//!
//! - **Every body made from X, directly or through other bodies, is
//!   removed** ([`BodyVariant::removed`]). It leaves the search for good,
//!   with its brain and its run. It keeps its place in
//!   [`BodySearchSummary::variants`], because a body's id is its place, and
//!   is otherwise left out: it is not living, not counted, not drawn.
//! - **X lives again** if it was retired, with the brain, the learner's
//!   state and the training age it had when it was retired. It then trains
//!   to the end of the round like every living body, so it first makes up
//!   the generations it missed.
//! - **X is protected from retirement as a new body is**: only its
//!   comparisons after this moment count toward `grace`
//!   ([`BodyVariant::restored`]). And it is never retired at the first of
//!   them, even when `grace` is 0: it must still be living when its changed
//!   copy is made.
//! - **The next new bodies are made from X.** In the breed step of the
//!   first round completed after the revert, the parents are the living
//!   bodies reverted to since the round before and no others. **Each of
//!   them gets at least one changed copy, even when no place is free**: the
//!   step fills as many places as there are free ones or bodies reverted
//!   to, whichever is more; the first places go to those bodies one each
//!   (best-ranked first), and any further ones are drawn among them by rank
//!   as usual. So the living bodies can be more than `variants` for a
//!   while; retirement brings them back. Later breed steps are as always.
//!   (Without the place of its own, a body reverted to would often be
//!   retired again before a place came free, and the revert would do
//!   nothing.)
//! - [`BodySearchSummary::best`] becomes the best-ranked body of the latest
//!   comparison that is still part of the search and living; 0 when there
//!   is none.
//!
//! The round count, the other bodies and their brains are untouched.
//!
//! # Keeping the bodies as they are
//!
//! A search can go on without changing its bodies:
//! [`BodySearchSummary::evolving`] is then false (set with
//! `ClientMsg::SearchEvolve`). A round is then steps 1 and 2 only. Every
//! living body trains and all are compared, with scores, ranks and `best`
//! recorded as always, but no body is retired and none is made, a changed
//! copy owed to a body reverted to included. Comparisons made meanwhile
//! count toward `grace` like any others. The value that holds when a
//! round's comparison is done decides that round's retire and breed steps,
//! so a change made while a round is in progress applies to that round.
//! Nothing else differs: the design stays the control, a round is as long,
//! and the search saves and resumes exactly.
//!
//! # Changing the settings
//!
//! A search's settings ([`BodySearchConfig`]) and the training settings of
//! its bodies (`TrainConfig`) can be changed after it has started
//! (`PUT /searches/{id}/config` with [`SearchSettings`]). They take hold at
//! the end of the round in progress, for every living body at once, or at
//! once when no living body has trained in that round: see "Changing the
//! settings" in [`crate::protocol`] for the rules. A smaller `variants`
//! makes no body retire by itself: the retire step keeps the best
//! `ceil(variants / 2)` as always and the breed step fills no place beyond
//! `variants`, so the number comes down over the next rounds. A tighter
//! budget or fewer kinds of change bind the bodies made from then on;
//! bodies already made stay.
//!
//! Rules that keep the comparison honest:
//!
//! - **Terrain is pinned to the design.** Obstacle sizes, time limits and
//!   observation scales use the design's scale for every body, and every
//!   body gets the same courses (in training, generation for generation, and
//!   in the test). A longer leg can therefore pay off.
//! - **Budgets** ([`BodySearchConfig::budget`]) are multiples of the
//!   design's size, mass and motor power, as in stage 1. A change that would
//!   break one is not made.
//! - **The design is the control.** Body 0 is the design, trained like every
//!   other body and never retired, so "the best body against the design at
//!   the same training since the search began" can be read off at every
//!   round.
//! - Every body passes the same validation and limits as a hand-built robot.
//!
//! Everything is a function of the run's seed: the same search gives the
//! same bodies and scores whatever the number of threads.

use crate::robot::{JointId, PartId, RobotSpec, SensorId};
use crate::train::{BodyBudget, BodyStats, LearnerKind, RunStatus, RunSummary, SetScore, TrainConfig};
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Most bodies a search keeps alive at once.
pub const MAX_SEARCH_VARIANTS: u32 = 16;
/// Largest [`BodySearchConfig::stage_generations`].
pub const MAX_STAGE_GENERATIONS: u32 = 10_000;
/// Largest [`BodySearchConfig::grace`].
pub const MAX_SEARCH_GRACE: u32 = 20;

/// The kinds of change a body search may make. Each kind can be switched
/// off. With [`BodySearchConfig::mirror`], a change to one half of a mirror
/// pair is made to the other half too, reflected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct StructureChanges {
    /// Add a bone on a new motorised hinge (a servo) to an existing part.
    pub grow: bool,
    /// Remove a part that hangs from the rest of the body by a single hinge,
    /// with that hinge and the sensors on the part. Never the core.
    pub remove: bool,
    /// Cut a bone in two with a new motorised hinge between the halves.
    pub split: bool,
    /// Copy a limb (a part and everything that hangs beyond its hinge) to
    /// another place on the part it hangs from.
    pub copy_limb: bool,
    /// Add a wheel: a circle on a new spinning motor.
    pub wheels: bool,
    /// Add or remove a sensor (never the last rangefinder). A new
    /// rangefinder goes on one side only, even with mirroring: a robot
    /// looks the way it travels.
    pub sensors: bool,
    /// Change one part's length or thickness.
    pub resize: bool,
}

impl Default for StructureChanges {
    /// Everything but wheels: adding wheels to a legged design changes what
    /// kind of robot it is, so that is the user's choice.
    fn default() -> Self {
        Self {
            grow: true,
            remove: true,
            split: true,
            copy_limb: true,
            wheels: false,
            sensors: true,
            resize: true,
        }
    }
}

impl StructureChanges {
    /// True if at least one kind is switched on.
    pub fn any(&self) -> bool {
        self.grow || self.remove || self.split || self.copy_limb || self.wheels || self.sensors || self.resize
    }
}

/// Settings of a body search (see the module documentation for the rounds).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodySearchConfig {
    /// Bodies kept alive at once, the design included,
    /// `2..=MAX_SEARCH_VARIANTS`.
    pub variants: u32,
    /// Generations every living body trains in a round,
    /// `1..=MAX_STAGE_GENERATIONS`.
    pub stage_generations: u32,
    /// Comparisons during which a new body cannot be retired,
    /// `0..=MAX_SEARCH_GRACE`: time for its brain to adapt.
    pub grace: u32,
    /// Tries per test course when bodies are compared, `1..=MAX_EVAL_TRIES`.
    pub tries: u32,
    /// Which kinds of change may be made.
    pub changes: StructureChanges,
    /// Keep mirror-image pairs identical: a change to one half is made to
    /// the other half too. Pairs are found as in `BodyTuning::mirror`.
    pub mirror: bool,
    /// Parts that are never changed, removed, split or copied, and that
    /// nothing is added to. Unknown ids are ignored.
    pub locked_parts: Vec<PartId>,
    /// Limits on every body, as multiples of the design's size, mass and
    /// motor power. See [`BodyBudget`].
    pub budget: BodyBudget,
    /// How many more parts than the design a body may have (the limit
    /// `MAX_PARTS` applies as well). 0 = bodies never have more parts than
    /// the design.
    pub max_new_parts: u32,
}

impl Default for BodySearchConfig {
    fn default() -> Self {
        Self {
            variants: 6,
            stage_generations: 50,
            grace: 2,
            tries: 9,
            changes: StructureChanges::default(),
            mirror: true,
            locked_parts: Vec::new(),
            budget: BodyBudget {
                size: 1.2,
                mass: 1.2,
                power: 1.0,
            },
            max_new_parts: 4,
        }
    }
}

/// One change that made a body from its parent. Ids refer to the new body
/// unless they name something that was removed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum BodyChange {
    /// New bone `part`, hinged to `onto` by the new servo `joint`.
    Grow { part: PartId, onto: PartId, joint: JointId },
    /// `part` was removed, with its hinge and its sensors.
    Remove { part: PartId },
    /// Bone `part` was cut in two: `part` is the half nearer the core,
    /// `new_part` the other, with the new servo `joint` between them.
    Split {
        part: PartId,
        new_part: PartId,
        joint: JointId,
    },
    /// The limb whose first part is `from` was copied; the copy's first
    /// part is `part`.
    CopyLimb { from: PartId, part: PartId },
    /// New wheel `part`, on `onto` by the new spinning `joint`.
    Wheel { part: PartId, onto: PartId, joint: JointId },
    /// New sensor `sensor` on `part`.
    AddSensor { sensor: SensorId, part: PartId },
    /// Sensor `sensor` was removed.
    RemoveSensor { sensor: SensorId },
    /// `part` was resized: its length and its thickness were multiplied by
    /// these (1 = unchanged).
    Resize { part: PartId, length: f32, radius: f32 },
}

/// One comparison of a body (step 2 of a round).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct VariantScore {
    /// The round (the first is 1).
    pub round: u32,
    /// The body's training age at the comparison, generations.
    pub generations: u32,
    /// The whole validation set, `BodySearchConfig::tries` tries per course.
    pub score: SetScore,
    /// Place among the bodies compared in that round, 1 = best.
    pub rank: u32,
}

/// One body of a search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodyVariant {
    /// 0 is the design; others are numbered in the order they were made.
    pub id: u32,
    /// The body this one was made from; `None` for the design.
    pub parent: Option<u32>,
    /// The round whose breeding made it (0 = made before the first round).
    pub born: u32,
    /// What made it from its parent: one change, or two when a mirror pair
    /// changed together. Empty for the design.
    pub changes: Vec<BodyChange>,
    /// The round at whose comparison it was retired; `None` while it lives.
    /// A removed body that was living is retired at the round count of its
    /// removal.
    pub retired: Option<u32>,
    /// Removed when the search was reverted to a body it was made from (see
    /// the module docs). It keeps its place in the list and is otherwise no
    /// longer part of the search: it has no run, and counts, pictures and
    /// charts leave it out.
    #[serde(default)]
    pub removed: bool,
    /// The number of rounds completed when the search was last reverted to
    /// this body; `None` for a body never reverted to. Only its comparisons
    /// of later rounds count toward `grace` (which counts as at least 1 for
    /// it), and the breed step of the next round completed breeds from it.
    #[serde(default)]
    pub restored: Option<u32>,
    /// Training age in generations, its ancestors' training included.
    pub generations: u32,
    /// Its size (`BodyStats::change` is 0: it measures tuning, not
    /// structure).
    pub stats: BodyStats,
    pub parts: u32,
    pub joints: u32,
    pub sensors: u32,
    /// Its comparisons, oldest first.
    pub scores: Vec<VariantScore>,
}

/// Where a body search stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodySearchSummary {
    pub config: BodySearchConfig,
    /// Rounds completed.
    pub round: u32,
    /// Every body ever made, by id: `variants[i].id == i`. Removed bodies
    /// stay in their places ([`BodyVariant::removed`]).
    pub variants: Vec<BodyVariant>,
    /// The best-ranked body of the latest comparison (0 before the first).
    /// After a revert: the best-ranked of that comparison that is still
    /// part of the search and living, 0 when there is none.
    pub best: u32,
    /// The design's training age (generations) when the search began: 0
    /// when the search made the robot's brain, the brain's generation when
    /// it started from one. Round `r` ends at
    /// `start_generation + r × config.stage_generations` as long as
    /// `stage_generations` has never been changed.
    #[serde(default)]
    pub start_generation: u32,
    /// The training age at which the round in progress ends: every living
    /// body trains to it, then they are compared. It is fixed while a
    /// living body has trained in that round; when a round ends it moves
    /// on by the `config.stage_generations` that holds then, so a changed
    /// length applies to the rounds after the one in progress. 0 only in
    /// data saved before this field: it is then
    /// `start_generation + (round + 1) × config.stage_generations`, and
    /// the server reports that value.
    #[serde(default)]
    pub round_end: u32,
    /// False while the search keeps its bodies as they are: rounds train
    /// and compare the living bodies, and none is retired or made (see the
    /// module docs). True for a new search and for one saved before this.
    #[serde(default = "yes")]
    pub evolving: bool,
}

fn yes() -> bool {
    true
}

/// A body with the robot it is, for tools that list a search's bodies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct BodyVariantRobot {
    pub variant: u32,
    pub robot: RobotSpec,
}

// ---------------------------------------------------------------------------
// A search on the server
// ---------------------------------------------------------------------------
//
// On the server every body of a search is an ordinary run: its own
// `RunSummary` (with `RunSummary::search` set), `RunDetail`, history,
// checkpoints and replays. The search itself adds the record below. While a
// search trains a body, that body's run is the active run: the usual
// `RunUpdate`, `Gen` and `Eval` messages are broadcast for it, and
// `SearchUpdate` says where the search stands. One thing trains at a time:
// a search and an ordinary run exclude each other.
//
// Body 0's run is the robot's brain. If the robot had a brain when the
// search started, it is that same run (same id, history and checkpoints),
// now with `RunSummary::search` naming body 0; otherwise the search made
// it. When the search is deleted (`DELETE /searches/{id}`, "Discard") that
// run stays and is an ordinary run again (`search` is `None`); the other
// bodies' runs are deleted.
//
// A body's run cannot be trained, paused or stopped on its own
// (`TrainResume`, `TrainPause`, `TrainUnpause` and `TrainStop` are refused
// for it, body 0 included): the search does that. `DELETE /runs/{id}` is
// refused for a changed body's run; for body 0's run it is "Reset brain"
// and deletes the whole search with it. Adopting a changed body
// (`POST /searches/{id}/bodies/{body}/adopt`) makes an independent copy
// that is an ordinary run of a new robot.

/// A run's place in a body search (`RunSummary::search`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SearchRef {
    /// The search's id.
    pub search: String,
    /// The body this run trains (`BodyVariant::id`). 0 = the design: that
    /// run is the robot's brain.
    pub body: u32,
}

/// One body search, as listed by `GET /api/searches` and sent in
/// `ServerMsg::SearchUpdate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SearchInfo {
    pub id: String,
    /// The library robot the search started from (the design).
    pub robot_id: String,
    pub robot_name: String,
    /// `Running` while it trains or compares, `Paused`, or `Stopped` (it
    /// can be resumed).
    pub status: RunStatus,
    /// Unix time the search was created, seconds.
    pub created_at: f64,
    /// How its bodies' brains are trained.
    pub learner: LearnerKind,
    /// Rounds completed.
    pub round: u32,
    /// The body whose brain is training right now; `None` while it is
    /// stopped or between bodies.
    pub training: Option<u32>,
    /// Bodies made so far, the design included.
    pub bodies: u32,
    /// Bodies living now.
    pub living: u32,
    /// The best-ranked body of the latest comparison; `None` before the
    /// first.
    pub best: Option<u32>,
    /// That body's score at the latest comparison (`SetScore::completion`
    /// over the whole validation set), and the design's at the same
    /// comparison. `None` before the first.
    pub best_completion: Option<f32>,
    pub design_completion: Option<f32>,
    /// Courses in the test every comparison uses (`SetScore::n` of the
    /// scores above), so a lead can be stated in courses:
    /// `(best_completion − design_completion) × courses`.
    #[serde(default)]
    pub courses: u32,
    /// The round after which the search stops by itself (the `rounds` of
    /// `SearchStart` or `SearchResume`, as a round number); `None` = it runs
    /// until stopped.
    #[serde(default)]
    pub stop_at_round: Option<u32>,
    /// True while the library still holds the design unchanged (as
    /// `RunSummary::robot_current`). Computed each time it is reported.
    #[serde(default)]
    pub robot_current: bool,
    /// [`BodySearchSummary::evolving`]: false while the search keeps its
    /// bodies as they are. For a running or paused search this is the value
    /// the round in progress will end with.
    #[serde(default = "yes")]
    pub evolving: bool,
}

/// One body of a search with its run and its robot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SearchBody {
    /// `BodyVariant::id`.
    pub variant: u32,
    /// The run that holds this body's brain, history and checkpoints. For
    /// body 0 this is the robot's brain.
    pub run_id: String,
    /// The body. Same `id` and `name` as the design; parts, joints and
    /// sensors differ.
    pub robot: RobotSpec,
}

/// Everything about a search, as returned by `GET /api/searches/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SearchDetail {
    pub info: SearchInfo,
    /// The run settings every body trains with: the brain's.
    pub config: TrainConfig,
    /// The design, exactly as it was when the search started.
    pub design: RobotSpec,
    /// The family tree and every comparison.
    pub summary: BodySearchSummary,
    /// Every body ever made, by id (retired ones included: their runs are
    /// kept until the search is deleted).
    pub bodies: Vec<SearchBody>,
}

/// `PUT /api/searches/{id}/config`: the settings a search goes on with.
/// Both parts are given whole, also when only one changed (send the other
/// as it is in `SearchDetail`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SearchSettings {
    /// The training settings of every body. Checked with
    /// `validate_train_config_change` against `SearchDetail::config`.
    pub train: TrainConfig,
    /// The search's own settings. Checked with `validate_body_search`.
    pub search: BodySearchConfig,
}

/// `POST /api/searches/{id}/bodies/{body}/adopt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct AdoptRequest {
    /// Name of the new library robot.
    pub name: String,
}

/// What adopting a changed body made ("Save as"): a new library robot with
/// that body (a fresh id, the requested name) and an ordinary run of it
/// holding a copy of the body's brain, history and checkpoints, so the
/// robot arrives trained. Body 0 is refused: it is the robot itself, and
/// its brain is the robot's brain already.
///
/// The copied run stays pinned to the design's scale (as the body was
/// trained and tested), so its brain keeps working exactly as in the search
/// and can be trained further. A new brain trained for the adopted robot is
/// an ordinary run at the robot's own scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct AdoptResponse {
    pub robot: RobotSpec,
    pub run: RunSummary,
}
