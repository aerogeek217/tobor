//! Wire protocol between the server and the web front end.
//!
//! # REST (JSON), all under `/api`
//!
//! | Method & path | Body → Response |
//! |---|---|
//! | `GET /robots` | → `RobotSpec[]` |
//! | `GET /robots/{id}` | → `RobotSpec` |
//! | `PUT /robots/{id}` | `RobotSpec` → `RobotSpec` (create or replace; validated). Changing the body (anything but the name) of a robot that has a brain or a body search is refused with 409 unless the query has `reset=true`, which deletes that brain and that search first. Refused with 409 while that brain trains or that search runs. |
//! | `DELETE /robots/{id}` | → 204. Deletes the robot's brain and its body search too; refused with 409 while either is active. |
//! | `GET /courses`, `GET/PUT/DELETE /courses/{id}` | same shape with `CourseSpec` |
//! | `POST /generate-course` | `GenParams` → `CourseSpec` (not saved) |
//! | `GET /train-defaults` | → `TrainConfig` |
//! | `GET /body-defaults` | → `BodyTuning` (the starting values for `TrainConfig::body`) |
//! | `POST /body-plan` | `BodyPlanRequest` → `BodyPlan` (what a tuning would change; nothing is saved) |
//! | `GET /reinforcement-defaults` | → `ReinforcementConfig` (the starting values for `Learner::Reinforcement`) |
//! | `GET /runs` | → `RunSummary[]`. A robot's brain is its run whose `search` is `None` or names body 0; it has at most one (see "One robot, one training" below). |
//! | `GET /runs/{id}` | → `RunDetail` |
//! | `DELETE /runs/{id}` | → 204. This is "Reset brain". For the brain of a robot that has a body search (body 0's run) it deletes the search and every body's run with it; refused while that search is active. Refused for a changed body's run. |
//! | `POST /runs/{id}/benchmark` | → `RunSummary` with `benchmark` set: scores the run's newest saved brain on the standard test and keeps the result in its summary (its history is not changed). 409 while the run trains: its next evaluation measures it |
//! | `PUT /runs/{id}/config` | `TrainConfig` → `RunDetail` as it now is: changes the settings a brain trains with (see "Changing the settings" below). 404 unknown run, 409 for a run that is a body of a search (change the search's settings), 400 with the issues when the settings are invalid or change a fixed one |
//! | `GET /search-defaults` | → `BodySearchConfig` |
//! | `GET /searches` | → `SearchInfo[]`. A robot has at most one. |
//! | `GET /searches/{id}` | → `SearchDetail` |
//! | `DELETE /searches/{id}` | → 204. This is "Discard": the search and the runs of its changed bodies are deleted; body 0's run stays as the robot's brain, an ordinary run again. Adopted copies stay. Refused while the search is active. |
//! | `POST /searches/{id}/bodies/{body}/adopt` | `AdoptRequest` → `AdoptResponse` (a changed body only; body 0 is refused) |
//! | `POST /searches/{id}/bodies/{body}/revert` | no body → `SearchDetail` as it now is (a stopped search only; see "Reverting to a body" in [`crate::search`]). 404 unknown search or body, 409 while it runs or is paused, 400 for a body that cannot be reverted to |
//! | `PUT /searches/{id}/config` | [`SearchSettings`](crate::search::SearchSettings) → `SearchDetail` as it now is: changes the settings of a search and of the training of its bodies (see "Changing the settings" below). 404 unknown search, 409 while it is being discarded, 400 with the issues when the settings are invalid or change a fixed one |
//!
//! Errors are a non-2xx status with an [`ApiError`] body.
//!
//! # One robot, one training
//!
//! A library robot has at most one brain and at most one body search, both
//! for the robot's current body, and the search is part of the brain's
//! training: body 0 of the search is the robot, and body 0's run is the
//! robot's brain (see `search.rs`). So a robot's brain is its run whose
//! `RunSummary::search` is `None` or names body 0. The server keeps this:
//! [`ClientMsg::TrainStart`] is refused for a robot that has a brain,
//! [`ClientMsg::SearchStart`] for a robot that has a search, a brain that is
//! body 0 of a search trains only through that search, and a robot's body
//! cannot be changed under them (see `PUT /robots/{id}`). Data saved before
//! these rules is moved under them when the server starts: every extra
//! brain gets a robot of its own with the body it was trained on, and so
//! does a search whose robot has another brain; nothing trained is deleted.
//!
//! # Changing the settings
//!
//! The settings a training was started with can be changed afterwards, in
//! every state (stopped, running, paused), without losing anything
//! trained: `PUT /runs/{id}/config` for a brain without a search,
//! `PUT /searches/{id}/config` for a search (its own settings and the
//! training settings of all its bodies together).
//!
//! **What can change.** Every setting except those that say what the brain
//! or its learner *is* ([`validate_train_config_change`](crate::validate::validate_train_config_change)
//! lists and checks them): the seed, the brain's layers and clock, body
//! tuning, the kind of learner, and for the step-by-step learner its second
//! network's layers and its two starting values (step size and nudge size,
//! which adjust by themselves once training has begun). Every setting of a
//! search ([`BodySearchConfig`]) can change.
//!
//! **When it applies.**
//!
//! - A brain without a search: the new settings hold from the next
//!   generation trained. For a stopped run that is the first generation of
//!   its next resume.
//! - A search: **at the end of the round in progress.** That round's
//!   comparison is made exactly as it would have been: on the test of the
//!   old training settings, with the old `tries`. Right after it the new
//!   settings hold: that round's retire and breed steps use the new search
//!   settings, later comparisons the new `tries`, and the next round
//!   trains every living body with the new training settings and has the
//!   new length. So all bodies always train
//!   the same generations with the same settings (the comparison stays
//!   honest), and a round in progress keeps its length
//!   ([`BodySearchSummary::round_end`](crate::search::BodySearchSummary::round_end)).
//!   When no living body has trained in the round in progress (a new
//!   search, or one stopped right after a comparison), the new settings
//!   hold at once, that round's length included.
//!
//! **What a change does to the state of training.** Nothing is reset. The
//! difficulty level stays where it is, moved only as far as needed to lie
//! within the new `start_difficulty..=max_difficulty` (when that moves it,
//! its average and its count of generations at the level start again, as
//! after any change of level). The tests are rebuilt from the new settings,
//! so when the terrain or the time limits changed, later evaluations are
//! on other courses than earlier ones:
//! [`RunDetail::config_changes`](crate::train::RunDetail::config_changes)
//! says where. A body that is retired keeps the settings it had and takes
//! the search's when it is revived (a revert).
//!
//! **What is reported.** `RunDetail::config`, `SearchDetail::config` and
//! `BodySearchSummary::config` are the newest settings asked for from the
//! moment the request is answered, also while a search still finishes its
//! round with the old ones. The server keeps them with the run or the
//! search, so they survive a stop and a restart. After a change the server
//! sends [`ServerMsg::RunUpdate`] for a run and [`ServerMsg::SearchUpdate`]
//! for a search. The summary in it can be the same as the one before
//! (settings are not part of a summary): a client that shows settings
//! reads the detail again whenever one arrives that changes nothing it
//! holds. When new settings take hold in a run (at once, at its next
//! generation, or for a search's bodies at the end of their round), its
//! [`RunSummary::settings_changes`](crate::train::RunSummary::settings_changes)
//! goes up, in an update that can carry other news as well: a client reads
//! the run's detail again when that number differs from the one it holds.
//!
//! # WebSocket `/ws`
//!
//! Text messages are JSON: [`ClientMsg`] from the browser, [`ServerMsg`] from
//! the server. Binary messages carry trajectories (below).
//!
//! On connect the server sends [`ServerMsg::Hello`]. Training statistics for
//! the active run are broadcast to every connected client. One run trains at a
//! time; a body search counts as that one thing, and while it trains a body,
//! that body's run is the active run (see `search.rs`). A connection has at
//! most one playground.
//!
//! # Binary trajectory message
//!
//! Little-endian. A 40-byte header followed by `f32` data (format 2; format
//! 1 had a 32-byte header and no moving parts):
//!
//! | offset | type | field |
//! |---|---|---|
//! | 0 | u32 | magic = [`TRAJ_MAGIC`] |
//! | 4 | u32 | id — `replay_id` for replays, 0 for playground frames |
//! | 8 | u32 | n_robots |
//! | 12 | u32 | n_parts |
//! | 16 | u32 | n_frames |
//! | 20 | u32 | extra — extra `f32`s per robot-frame after the transforms |
//! | 24 | f32 | fps |
//! | 28 | u32 | kind — [`TRAJ_KIND_REPLAY`] or [`TRAJ_KIND_PLAYGROUND`] |
//! | 32 | u32 | n_movers — moving parts of the course (`CourseSpec::movers`) |
//! | 36 | u32 | reserved, 0 |
//! | 40 | f32[] | data |
//!
//! Data is robot-major: `data[((r · n_frames + f) · stride) + k]` with
//! `stride = 3 · n_parts + 3 · n_movers + extra`. Each robot-frame is:
//!
//! 1. `x, y, angle` for every part in `RobotSpec::parts` order — the part's
//!    design-space origin transformed into the world, so a design-space
//!    point `p` of that part is drawn at `(x, y) + rotate(p, angle)`.
//!    "Design space" is that of the robot's own body: in a replay of a run
//!    that tunes its body, robot `r` is drawn with `ReplayHeader::bodies[r]`.
//! 2. `x, y, angle` for every moving part in `CourseSpec::movers` order, in
//!    the same way: a point `p` of the part as drawn in the course is at
//!    `(x, y) + rotate(p, angle)`, so a part that has not moved reads
//!    `0, 0, 0`. Every robot has its own copy of the moving parts (it is
//!    alone in its world): in a swarm, robot `r`'s moving parts are where
//!    *that* robot left them.
//! 3. `extra` further floats.
//!
//! All coordinates are in the simulator's canonical frame. When the header's
//! `mirrored` flag is set the renderer must draw the robot layer reflected
//! across x = 0 (the static terrain is always drawn as authored). Moving
//! parts belong to that layer: their transforms apply to the part as drawn
//! *reflected across x = 0* (`MovingPart::mirrored_x`), and the layer's
//! reflection then puts them where they are in the authored course.
//!
//! - **Replay** (`kind` 0): preceded by [`ServerMsg::Replay`] with the same
//!   id. Robots whose episode ended before `n_frames` are padded by repeating
//!   their last frame; [`ReplayRobotInfo::frames`] is the valid count. For
//!   [`ReplayWho::Champion`], `extra` = every neuron's activation in layer
//!   order (inputs, each hidden layer, outputs). For swarms `extra` = 0.
//! - **Playground** (`kind` 1): one robot, one frame, sent at 60 Hz after
//!   [`ServerMsg::PlaygroundStarted`]. `extra` = the observation vector then
//!   the action vector actually applied (`n_inputs + n_outputs`). Moving
//!   parts are included like in a replay.

use crate::course::CourseSpec;
use crate::layout::IoLayout;
use crate::robot::RobotSpec;
use crate::search::{BodySearchConfig, SearchInfo};
use crate::train::{
    BrainSnapshot, EpisodeResult, EvalStats, GenParams, GenStats, RunSummary, TrainConfig,
};
use crate::validate::Issue;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Protocol version, bumped on any breaking change. 2: trajectory format 2
/// (moving parts). Box-shaped moving parts were added without a bump: they
/// only add a `MoverShape` variant.
pub const PROTOCOL_VERSION: u32 = 2;

/// "TRJ2" read as a little-endian u32.
pub const TRAJ_MAGIC: u32 = 0x324A_5254;
pub const TRAJ_HEADER_BYTES: usize = 40;
pub const TRAJ_KIND_REPLAY: u32 = 0;
pub const TRAJ_KIND_PLAYGROUND: u32 = 1;
/// Frames per second of replays and of the playground stream.
pub const TRAJ_FPS: f32 = 60.0;

/// Default HTTP port of the server. The web dev server (port 7718) proxies to
/// it; keep `web/vite.config.ts` and `web/src/api/types.ts` in sync.
pub const DEFAULT_PORT: u16 = 7717;

/// The 40-byte header of a binary trajectory message. See the module docs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrajHeader {
    pub id: u32,
    pub n_robots: u32,
    pub n_parts: u32,
    pub n_frames: u32,
    pub extra: u32,
    pub fps: f32,
    pub kind: u32,
    /// Moving parts of the course, each with a transform per robot-frame.
    pub n_movers: u32,
}

impl TrajHeader {
    /// `f32`s per robot-frame: part transforms, moving-part transforms,
    /// then the extras.
    pub fn stride(&self) -> usize {
        3 * self.n_parts as usize + 3 * self.n_movers as usize + self.extra as usize
    }

    /// Offset of the first moving-part transform within a robot-frame.
    pub fn movers_offset(&self) -> usize {
        3 * self.n_parts as usize
    }

    /// Offset of the first extra float within a robot-frame.
    pub fn extra_offset(&self) -> usize {
        3 * self.n_parts as usize + 3 * self.n_movers as usize
    }

    /// Total number of `f32`s in the data block.
    pub fn data_len(&self) -> usize {
        self.n_robots as usize * self.n_frames as usize * self.stride()
    }

    pub fn to_bytes(&self) -> [u8; TRAJ_HEADER_BYTES] {
        let mut out = [0u8; TRAJ_HEADER_BYTES];
        let words = [
            TRAJ_MAGIC,
            self.id,
            self.n_robots,
            self.n_parts,
            self.n_frames,
            self.extra,
            self.fps.to_bits(),
            self.kind,
            self.n_movers,
            0,
        ];
        for (i, w) in words.into_iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Parses a header; `None` if the buffer is too short or the magic is wrong.
    pub fn from_bytes(bytes: &[u8]) -> Option<TrajHeader> {
        if bytes.len() < TRAJ_HEADER_BYTES {
            return None;
        }
        let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        if word(0) != TRAJ_MAGIC {
            return None;
        }
        Some(TrajHeader {
            id: word(1),
            n_robots: word(2),
            n_parts: word(3),
            n_frames: word(4),
            extra: word(5),
            fps: f32::from_bits(word(6)),
            kind: word(7),
            n_movers: word(8),
        })
    }
}

/// Encodes a complete binary trajectory message: header then `data` as
/// little-endian `f32`s. Panics if `data.len() != header.data_len()`.
pub fn encode_trajectory(header: &TrajHeader, data: &[f32]) -> Vec<u8> {
    assert_eq!(
        data.len(),
        header.data_len(),
        "trajectory data length does not match its header"
    );
    let mut out = Vec::with_capacity(TRAJ_HEADER_BYTES + 4 * data.len());
    out.extend_from_slice(&header.to_bytes());
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct ApiError {
    pub message: String,
    /// Validation problems, when the request was rejected for them.
    pub issues: Vec<Issue>,
}

/// Which course to run a replay on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum CourseRef {
    /// A saved library course.
    Library { id: String },
    /// A procedurally generated course.
    Generated { params: GenParams },
    /// A course generated exactly the way the run named in the same request
    /// generates its training courses — that run's robot scale, course length
    /// and terrain features — with this seed and difficulty. Prefer this over
    /// `Generated` for "show me terrain like it trains on": the server owns
    /// the arithmetic, so client and trainer cannot drift apart.
    RunGenerated { seed: u32, difficulty: f32 },
    /// A course sent inline (for example one being edited, not yet saved).
    Inline { course: CourseSpec },
}

/// Whose run to replay.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum ReplayWho {
    /// The champion alone, with neuron activations.
    Champion,
    /// `count` robots, positions only; the champion is always robot 0. For
    /// evolution the others are individuals sampled from the population
    /// around the champion; for reinforcement they are the champion's brain
    /// with its random nudges.
    Swarm { count: u32 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum ClientMsg {
    /// Start (or restart) this connection's live simulation. No termination
    /// conditions apply; motors hold their rest pose until driven.
    PlaygroundStart {
        robot: RobotSpec,
        course: CourseSpec,
    },
    /// Set the motor commands, one per driven joint in layout order, each in
    /// [−1, 1]. They persist until changed.
    PlaygroundInput { actions: Vec<f32> },
    /// Put the robot back at the start.
    PlaygroundReset,
    PlaygroundStop,

    /// Start training a library robot that has no brain yet: this makes its
    /// brain. Refused for a robot that has one (continue it with
    /// `TrainResume`, or delete it first).
    TrainStart {
        robot_id: String,
        config: TrainConfig,
    },
    /// Continue a stopped run. Refused for a body's run of a search, body 0
    /// (the brain of a robot that has a search) included: resume the search
    /// instead; the same holds for `TrainPause`, `TrainUnpause` and
    /// `TrainStop`. `TrainStop` and a graceful server shutdown
    /// checkpoint the exact current state first, so a resumed run carries on
    /// with the next generation and its history is unchanged. Only after a
    /// crash is a run rolled back (history truncated) to its last periodic
    /// checkpoint, and that happens at server start-up, before any client
    /// can see it.
    TrainResume { run_id: String },
    TrainPause { run_id: String },
    TrainUnpause { run_id: String },
    /// Stop training; the run keeps its checkpoints and can be resumed.
    TrainStop { run_id: String },

    /// Start a body search from a library robot (the design). Refused for
    /// a robot that already has a search (delete it first).
    ///
    /// `config` is the run settings every body trains with. For a robot
    /// that has a brain it must be absent: the search starts from that
    /// brain (its newest saved state) and uses its settings. It is refused
    /// if the brain tunes its body or has no saved state yet. For a robot
    /// without a brain it is required (`config.body` must be `None`): the
    /// search makes the robot's brain. `search` is the search's own
    /// settings. `rounds`: stop by itself after this many rounds; `None` =
    /// until stopped.
    SearchStart {
        robot_id: String,
        #[serde(default)]
        config: Option<TrainConfig>,
        search: BodySearchConfig,
        #[serde(default)]
        rounds: Option<u32>,
    },
    /// Continue a stopped search exactly where it was. `rounds`: stop by
    /// itself after this many more completed rounds; `None` = until stopped.
    SearchResume {
        search_id: String,
        #[serde(default)]
        rounds: Option<u32>,
    },
    SearchPause { search_id: String },
    SearchUnpause { search_id: String },
    /// Stop the search. The exact state is kept, mid-round included, so a
    /// resumed search carries on as if it had never stopped.
    SearchStop { search_id: String },
    /// Say whether a search goes on changing its bodies
    /// (`BodySearchSummary::evolving`; a new search starts with it true).
    /// Allowed in every state: for a stopped search it is recorded at once,
    /// for a running or paused one it applies from the end of the round in
    /// progress. Answered by a [`ServerMsg::SearchUpdate`] carrying the new
    /// value, also when nothing changed; an unknown search by
    /// [`ServerMsg::Error`].
    SearchEvolve { search_id: String, on: bool },

    /// Ask for a replay. Answered by [`ServerMsg::Replay`] plus one binary
    /// message, or by [`ServerMsg::Error`] carrying the same `request_id`.
    ReplayRequest {
        request_id: u32,
        run_id: String,
        /// Checkpointed generation to use. `None` = the newest brain: the
        /// live champion if the run is training or paused, otherwise the
        /// last checkpoint. `ReplayHeader::generation` says which was used.
        generation: Option<u32>,
        course: CourseRef,
        who: ReplayWho,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum ServerMsg {
    Hello {
        protocol_version: u32,
        /// Worker threads the trainer uses.
        threads: u32,
        /// The run currently training or paused, if any.
        active_run: Option<RunSummary>,
        /// The body search currently running or paused, if any (then
        /// `active_run` is the body it is training, if it is training one).
        #[serde(default)]
        active_search: Option<SearchInfo>,
    },
    Error {
        message: String,
        /// Set when this answers a specific request.
        request_id: Option<u32>,
        issues: Vec<Issue>,
    },

    PlaygroundStarted {
        layout: IoLayout,
        n_parts: u32,
        /// Moving parts of the course (`CourseSpec::movers.len()`).
        #[serde(default)]
        n_movers: u32,
        mirrored: bool,
    },
    PlaygroundStopped,

    /// Sent when a run is created, when its status changes, and after every
    /// checkpoint and every held-out evaluation.
    RunUpdate { run: RunSummary },
    Gen { stats: GenStats },
    Eval { stats: EvalStats },

    /// Sent when a search is created, when its status changes, when it
    /// moves on to another body, and after every comparison (a round
    /// completed: `GET /searches/{id}` then has the new family tree).
    SearchUpdate { search: SearchInfo },

    /// Header for the binary trajectory message that follows.
    Replay {
        request_id: u32,
        header: ReplayHeader,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct ReplayHeader {
    /// Matches the `id` field of the binary message.
    pub replay_id: u32,
    pub run_id: String,
    /// The checkpoint generation the brain(s) came from.
    pub generation: u32,
    /// The course as authored (not mirrored).
    pub course: CourseSpec,
    /// True if the simulation ran on the mirrored course; see the module docs.
    pub mirrored: bool,
    pub fps: f32,
    pub n_parts: u32,
    /// Moving parts of the course (`course.movers.len()`), as in the binary
    /// message's header.
    #[serde(default)]
    pub n_movers: u32,
    pub n_frames: u32,
    pub extra: u32,
    /// One entry per robot in the binary message, in order.
    pub robots: Vec<ReplayRobotInfo>,
    /// The champion's brain, for [`ReplayWho::Champion`].
    pub brain: Option<BrainSnapshot>,
    /// The body of each robot in the binary message, in order, when the run
    /// tunes its body (`TrainConfig::body`): every robot of a swarm has its
    /// own proportions, and the champion's are those of the replayed
    /// generation. Each has the ids, parts, joints and sensors of
    /// `RunDetail::robot`. Empty for a fixed body: every robot is
    /// `RunDetail::robot`.
    #[serde(default)]
    pub bodies: Vec<RobotSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct ReplayRobotInfo {
    /// Number of valid frames for this robot (the rest repeat the last one).
    pub frames: u32,
    pub result: EpisodeResult,
    pub fitness: f32,
}
