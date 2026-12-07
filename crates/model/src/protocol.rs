//! Wire protocol between the server and the web front end.
//!
//! # REST (JSON), all under `/api`
//!
//! | Method & path | Body → Response |
//! |---|---|
//! | `GET /robots` | → `RobotSpec[]` |
//! | `GET /robots/{id}` | → `RobotSpec` |
//! | `PUT /robots/{id}` | `RobotSpec` → `RobotSpec` (create or replace; validated) |
//! | `DELETE /robots/{id}` | → 204 |
//! | `GET /courses`, `GET/PUT/DELETE /courses/{id}` | same shape with `CourseSpec` |
//! | `POST /generate-course` | `GenParams` → `CourseSpec` (not saved) |
//! | `GET /train-defaults` | → `TrainConfig` |
//! | `GET /body-defaults` | → `BodyTuning` (the starting values for `TrainConfig::body`) |
//! | `POST /body-plan` | `BodyPlanRequest` → `BodyPlan` (what a tuning would change; nothing is saved) |
//! | `GET /runs` | → `RunSummary[]` |
//! | `GET /runs/{id}` | → `RunDetail` |
//! | `DELETE /runs/{id}` | → 204 |
//!
//! Errors are a non-2xx status with an [`ApiError`] body.
//!
//! # WebSocket `/ws`
//!
//! Text messages are JSON: [`ClientMsg`] from the browser, [`ServerMsg`] from
//! the server. Binary messages carry trajectories (below).
//!
//! On connect the server sends [`ServerMsg::Hello`]. Training statistics for
//! the active run are broadcast to every connected client. One run trains at a
//! time. A connection has at most one playground.
//!
//! # Binary trajectory message
//!
//! Little-endian. A 32-byte header followed by `f32` data:
//!
//! | offset | type | field |
//! |---|---|---|
//! | 0 | u32 | magic = [`TRAJ_MAGIC`] |
//! | 4 | u32 | id — `replay_id` for replays, 0 for playground frames |
//! | 8 | u32 | n_robots |
//! | 12 | u32 | n_parts |
//! | 16 | u32 | n_frames |
//! | 20 | u32 | extra — extra `f32`s per robot-frame after the part transforms |
//! | 24 | f32 | fps |
//! | 28 | u32 | kind — [`TRAJ_KIND_REPLAY`] or [`TRAJ_KIND_PLAYGROUND`] |
//! | 32 | f32[] | data |
//!
//! Data is robot-major: `data[((r · n_frames + f) · stride) + k]` with
//! `stride = 3 · n_parts + extra`. Each robot-frame is `x, y, angle` for every
//! part in `RobotSpec::parts` order — the part's design-space origin
//! transformed into the world, so a design-space point `p` of that part is
//! drawn at `(x, y) + rotate(p, angle)` — then `extra` further floats.
//! "Design space" is that of the robot's own body: in a replay of a run that
//! tunes its body, robot `r` is drawn with `ReplayHeader::bodies[r]`.
//!
//! All coordinates are in the simulator's canonical frame. When the header's
//! `mirrored` flag is set the renderer must draw the robot layer reflected
//! across x = 0 (the course itself is always drawn as authored).
//!
//! - **Replay** (`kind` 0): preceded by [`ServerMsg::Replay`] with the same
//!   id. Robots whose episode ended before `n_frames` are padded by repeating
//!   their last frame; [`ReplayRobotInfo::frames`] is the valid count. For
//!   [`ReplayWho::Champion`], `extra` = every neuron's activation in layer
//!   order (inputs, each hidden layer, outputs). For swarms `extra` = 0.
//! - **Playground** (`kind` 1): one robot, one frame, sent at 60 Hz after
//!   [`ServerMsg::PlaygroundStarted`]. `extra` = the observation vector then
//!   the action vector actually applied (`n_inputs + n_outputs`).

use crate::course::CourseSpec;
use crate::layout::IoLayout;
use crate::robot::RobotSpec;
use crate::train::{
    BrainSnapshot, EpisodeResult, EvalStats, GenParams, GenStats, RunSummary, TrainConfig,
};
use crate::validate::Issue;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Protocol version, bumped on any breaking change.
pub const PROTOCOL_VERSION: u32 = 1;

/// "TRJ1" read as a little-endian u32.
pub const TRAJ_MAGIC: u32 = 0x314A_5254;
pub const TRAJ_HEADER_BYTES: usize = 32;
pub const TRAJ_KIND_REPLAY: u32 = 0;
pub const TRAJ_KIND_PLAYGROUND: u32 = 1;
/// Frames per second of replays and of the playground stream.
pub const TRAJ_FPS: f32 = 60.0;

/// Default HTTP port of the server. The web dev server (port 7718) proxies to
/// it; keep `web/vite.config.ts` and `web/src/api/types.ts` in sync.
pub const DEFAULT_PORT: u16 = 7717;

/// The 32-byte header of a binary trajectory message. See the module docs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrajHeader {
    pub id: u32,
    pub n_robots: u32,
    pub n_parts: u32,
    pub n_frames: u32,
    pub extra: u32,
    pub fps: f32,
    pub kind: u32,
}

impl TrajHeader {
    /// `f32`s per robot-frame.
    pub fn stride(&self) -> usize {
        3 * self.n_parts as usize + self.extra as usize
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
    /// `count` individuals sampled from the population around the champion
    /// (the champion is always robot 0), positions only.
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

    /// Start a new run for a library robot.
    TrainStart {
        robot_id: String,
        config: TrainConfig,
    },
    /// Continue a stopped run. `TrainStop` and a graceful server shutdown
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
        mirrored: bool,
    },
    PlaygroundStopped,

    /// Sent when a run is created, when its status changes, and after every
    /// checkpoint and every held-out evaluation.
    RunUpdate { run: RunSummary },
    Gen { stats: GenStats },
    Eval { stats: EvalStats },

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
