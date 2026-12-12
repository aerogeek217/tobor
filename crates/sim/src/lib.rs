//! Tobor's physics simulation: worlds, motors, sensors, episode stepping and
//! termination. Knows nothing about fitness or learning.
//!
//! # Model
//!
//! - One physics world per robot per episode ([`Episode`]). Robot parts
//!   collide with terrain and with the course's moving parts, never with
//!   each other.
//! - Moving parts (`CourseSpec::movers`) start every episode as drawn, at
//!   time 0; each episode has its own copy. To a robot they are terrain:
//!   contact sensors and the touching flags include them, rangefinders see
//!   them, a fragile part touching one is a fall, and slip is measured
//!   against their surface. Sliding and turning parts follow their schedule
//!   on the episode clock (`ticks / TICK_HZ`) exactly; hinged and loose
//!   ones are simulated. The out-of-bounds box holds everywhere they can
//!   reach (`CourseSpec::bounds_with_movers`). Their transforms per tick:
//!   [`Episode::write_mover_transforms`]. Only `backend-physics` simulates
//!   them; `backend-rapier` refuses courses that have any.
//! - [`RobotBlueprint`] and [`CourseBlueprint`] are built once and shared
//!   across threads: the robot's physics prototype is cloned into each
//!   episode, the course's terrain geometry sits behind an `Arc`.
//! - Leftward courses run mirrored, so the robot always travels toward +x.
//!   Everything reported (observations, transforms, `EpisodeResult`
//!   positions) is in this canonical frame.
//!
//! # Backends
//!
//! The physics engine is selected by cargo feature; exactly one must be
//! enabled (`default` in this crate's `Cargo.toml` picks it):
//! - `backend-rapier`: Rapier2D, the reference implementation.
//! - `backend-physics`: `tobor-physics`, the purpose-built engine (about 10×
//!   the throughput).
//!
//! Everything that defines an episode's *semantics* lives in one shared
//! layer used by both: validation, observation layout and scaling, action →
//! motor target mapping, sensor noise, randomisation draws, spawn placement,
//! the goal test, progress, termination, effort, transforms, playground mode
//! and fault handling. A backend only builds worlds, steps them one control
//! tick for given motor targets, and answers pose / velocity / contact /
//! ray queries ([`BACKEND`] names the active one).
//!
//! # Physics settings (shared)
//!
//! - One control tick is `1 / TICK_HZ` s, simulated as
//!   [`PHYSICS_STEPS_PER_TICK`] physics steps.
//! - Terrain: every polyline segment is a capsule of radius
//!   [`TERRAIN_RADIUS`]: solid from both sides, rounded at vertices, and thick
//!   enough that a part cannot cross its centre line in one step. Linear
//!   speed is capped at [`MAX_LINEAR_SPEED`]. Rangefinders hit the same
//!   thickened surface the robot stands on.
//! - Motors are implicit velocity motors with an exact torque cap:
//!   - `spin`: tracks `action × max_speed`, plus a position term on the
//!     integrated target speed (within [`SPIN_HOLD_WINDOW`]) that removes slip
//!     under load and holds a wheel still at zero command.
//!   - Every command first passes through a first-order lag of
//!     [`MOTOR_RESPONSE_SECS`] (per tick), so motors cannot reverse
//!     instantly.
//!   - `servo`: velocity target recomputed every physics (sub-)step as
//!     `clamp(SERVO_GAIN · (target_angle − angle), ±max_speed)`. The target
//!     angle is `AngleLimits::target(action)` (piecewise linear, action 0 =
//!     rest pose). Before the first action, servos hold the rest pose.
//!   - `passive`: implicit spring to the rest angle (`stiffness`) plus damper
//!     (`damping`), force-based (absolute N·m units).
//! - Joint limits spanning a full turn or more are left free (Rapier measures
//!   angles modulo a full turn; the physics backend follows the same rule so
//!   the backends agree). The observed joint angle is unwrapped, except for
//!   such a joint with nothing to tie it to its rest angle (a spin motor, or
//!   no spring): it can turn any number of times, so its angle is observed
//!   less whole turns, within its limits.
//! - A part touches terrain when a contact is closer than
//!   [`TOUCH_DISTANCE`] after a physics step.
//! - Randomization: one uniform draw per part (friction) and per driven
//!   joint (motor torque), plus stateless per-(tick, input) sensor noise.
//! - Non-finite state ends the episode as `OutOfBounds`; in playground mode
//!   it freezes the episode instead (see [`Episode::faulted`]). Reported
//!   transforms are always the last finite ones.
//!
//! ## `backend-rapier`
//!
//! [`PHYSICS_STEPS_PER_TICK`] = 2 Rapier steps of `dt = 1/120` s, each with
//! [`SOLVER_ITERATIONS`] TGS-soft solver iterations. Chosen by measurement:
//! Rapier's per-step fixed cost dominates for robot-sized islands, so a few
//! steps with more iterations buy more stability per microsecond than many
//! cheap steps (2 × 6 keeps joint separation under ~2 cm during violent
//! flailing; 1 × 8 lets joints separate by 3–4 cm). Joints are impulse
//! joints with softened locked axes ([`JOINT_SOFTNESS_HZ`]). Friction is
//! also applied in the penetration-correction pass and contact recycling is
//! off (contact distances always current). Rapier's CCD is on as a second
//! line of defence. Velocity motors have damping `max_torque / (MOTOR_SLIP
//! · max_speed)`.
//!
//! ## `backend-physics`
//!
//! A physics step is one `tobor_physics::World::step` of a whole tick
//! (1/60 s): one collision pass plus [`PHYSICS_SUBSTEPS`] soft-step
//! sub-steps, so [`PHYSICS_STEPS_PER_TICK`] = 1 and [`Episode::physics_steps`]
//! equals [`Episode::ticks`] (compare throughput across backends in ticks,
//! not steps). Contact, servo and spin semantics are evaluated per sub-step;
//! see `tobor_physics` for the solver. Spawn clearance and terrain thickness
//! are the same as with Rapier.
//!
//! # Effort
//!
//! `EpisodeResult::effort` is estimated without reading solver impulses:
//! every tick, for each driven joint, `P_max · drive · min(1, |ω| /
//! max_speed)`, where `P_max = max_torque · max_speed`, `drive` is the
//! commanded motor speed as a fraction of `max_speed` during the last physics
//! (sub-)step (spin: `|action|`; servo: the position controller's speed
//! command) and `ω` the joint's actual angular speed. The sum is divided by
//! `Σ P_max` and averaged over ticks, so 0 = motors idle and 1 = every motor
//! driven flat out at full speed for the whole episode.
//!
//! # Determinism
//!
//! An episode is a pure function of (robot, course, options, actions): every
//! world is self-contained (no shared mutable state, no global RNG),
//! insertion order is fixed by the specs, and randomization and sensor noise
//! come from counter-based hashes of `opts.seed`. (Rapier is built without
//! its `parallel` feature and its hash maps use fixed seeds.) Results are
//! bit-identical alone, repeated, or concurrently on a rayon pool. They are
//! not guaranteed identical across different builds, CPUs or backends: the
//! workspace compiles with `target-cpu=native`.

// Backend selection: `backend-physics` (tobor-physics) is the default.
// `backend-rapier` is the reference engine and **overrides** the default when
// enabled, so any build can be switched to it from the command line without
// editing a manifest, e.g.
//   cargo test -p tobor-sim --features backend-rapier
//   cargo run --release -p tobor-train --features tobor-sim/backend-rapier -- …
#[cfg(not(any(feature = "backend-rapier", feature = "backend-physics")))]
compile_error!("tobor-sim: enable a backend feature: `backend-physics` (default) or `backend-rapier`");

mod backend;
mod blueprint;
mod episode;
mod rng;

pub use blueprint::{CourseBlueprint, RobotBlueprint};
pub use episode::{Episode, RunningSums};
#[cfg(feature = "backend-rapier")]
pub use rapier2d;
#[cfg(all(feature = "backend-physics", not(feature = "backend-rapier")))]
pub use tobor_physics;

use tobor_model::{EpisodeResult, Issue, Randomization};

/// Name of the active physics backend: `"rapier"` or `"physics"`.
#[cfg(feature = "backend-rapier")]
pub const BACKEND: &str = "rapier";
/// Name of the active physics backend: `"rapier"` or `"physics"`.
#[cfg(all(feature = "backend-physics", not(feature = "backend-rapier")))]
pub const BACKEND: &str = "physics";

/// Tuning constants. All re-exported at the crate root.
pub mod consts {
    /// One control tick = 1/60 s of simulated time (= `tobor_model::TRAJ_FPS`).
    pub const TICK_HZ: f32 = 60.0;
    /// Half-thickness of terrain segments, metres.
    pub const TERRAIN_RADIUS: f32 = tobor_model::TERRAIN_HALF_THICKNESS;
    /// Gap between the bottom of the robot's bounding box and `start.y` at
    /// spawn, metres (exceeds `TERRAIN_RADIUS`, so the robot spawns just
    /// above the terrain surface and drops a few millimetres).
    pub const SPAWN_CLEARANCE: f32 = TERRAIN_RADIUS + 0.01;
    /// Linear speed cap, m/s.
    pub const MAX_LINEAR_SPEED: f32 = 100.0;
    /// Servo position gain, 1/s: commanded speed per radian of error.
    pub const SERVO_GAIN: f32 = 20.0;
    /// Motor response time, seconds: every motor command (servo target
    /// angle, spin target speed) follows the brain's output through a
    /// first-order lag with this time constant, updated once per tick. Real
    /// actuators cannot reverse instantly; without it a brain can flip a
    /// joint at full torque every tick and buzz along the ground at 30 Hz
    /// (the soft-contact frequency), which evolution finds and exploits.
    pub const MOTOR_RESPONSE_SECS: f32 = 0.05;
    /// Spin motors track the integral of their target speed within this
    /// window (rad), so a zero command holds a wheel still instead of
    /// letting it creep.
    pub const SPIN_HOLD_WINDOW: f32 = 0.2;
    /// A part "touches" terrain when a contact point is closer than this, m.
    pub const TOUCH_DISTANCE: f32 = 0.005;
    /// No stall termination before this many seconds.
    pub const STALL_GRACE_SECS: f32 = 2.0;
    /// Stalled = no new best progress for this long (counted from the end of
    /// the grace period at the earliest).
    pub const STALL_SECS: f32 = 3.0;
    /// "New best progress" for the stall check means the closest
    /// core-to-goal distance shrank by at least this many robot scales.
    pub const STALL_MIN_GAIN_SCALES: f32 = 0.05;
    /// Out of bounds below the course's lowest point by more than
    /// `OOB_MARGIN_BELOW + OOB_MARGIN_BELOW_SCALES × scale` metres.
    pub const OOB_MARGIN_BELOW: f32 = 2.0;
    pub const OOB_MARGIN_BELOW_SCALES: f32 = 2.0;
    /// Out of bounds above the course's highest point by more than this.
    pub const OOB_MARGIN_ABOVE: f32 = 20.0;
    pub const OOB_MARGIN_ABOVE_SCALES: f32 = 20.0;
    /// Out of bounds beyond the course's horizontal extent by more than this.
    pub const OOB_MARGIN_X: f32 = 5.0;
    pub const OOB_MARGIN_X_SCALES: f32 = 5.0;

    #[cfg(feature = "backend-rapier")]
    pub use super::backend::rapier_consts::*;
    #[cfg(all(feature = "backend-physics", not(feature = "backend-rapier")))]
    pub use super::backend::physics_consts::*;
}
pub use consts::*;

/// Why a robot or course cannot be simulated.
#[derive(Debug, Clone, PartialEq)]
pub enum SimError {
    /// The robot has validation errors (`tobor_model::validate_robot`).
    InvalidRobot(Vec<Issue>),
    /// The course has validation errors (`tobor_model::validate_course`).
    InvalidCourse(Vec<Issue>),
    /// The brain settings are unusable (e.g. a non-finite clock frequency).
    InvalidBrain(String),
}

impl std::fmt::Display for SimError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |f: &mut std::fmt::Formatter<'_>, what: &str, issues: &[Issue]| {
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
            SimError::InvalidRobot(i) => list(f, "robot", i),
            SimError::InvalidCourse(i) => list(f, "course", i),
            SimError::InvalidBrain(m) => write!(f, "invalid brain: {m}"),
        }
    }
}

impl std::error::Error for SimError {}

/// Per-episode settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpisodeOptions {
    /// Drives per-episode randomization and sensor noise. Irrelevant when
    /// `randomization` is `Randomization::NONE`.
    pub seed: u64,
    pub randomization: Randomization,
    /// Time limit, seconds (only applies when `terminate`).
    pub max_secs: f32,
    /// False = playground mode: the episode never ends (no termination
    /// condition is checked; progress and `reached` are still tracked).
    pub terminate: bool,
}

impl Default for EpisodeOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            randomization: Randomization::NONE,
            max_secs: 40.0,
            terminate: true,
        }
    }
}

/// Something that maps observations to actions.
pub trait Policy {
    /// Called once at the start of every episode.
    fn reset(&mut self) {}
    /// `obs` has `layout.n_inputs()` values; write `layout.n_outputs()`
    /// values in [−1, 1] into `actions` (out-of-range values are clamped).
    fn act(&mut self, obs: &[f32], actions: &mut [f32]);
}

impl<F: FnMut(&[f32], &mut [f32])> Policy for F {
    fn act(&mut self, obs: &[f32], actions: &mut [f32]) {
        self(obs, actions)
    }
}

/// Per-tick callback of [`run_episode_with`]: `(episode, obs, actions)`.
pub type TickCallback<'a> = dyn FnMut(&Episode, &[f32], &[f32]) + 'a;

/// Runs one episode to the end: observe → act → step, until it ends.
///
/// With `opts.terminate == false` (playground mode) the episode never ends
/// by itself, so this stops after `max_secs` of simulated time instead.
pub fn run_episode<P: Policy>(
    robot: &RobotBlueprint,
    course: &CourseBlueprint,
    opts: &EpisodeOptions,
    policy: &mut P,
) -> EpisodeResult {
    run_episode_with(robot, course, opts, policy, &mut |_, _, _| {})
}

/// Same as [`run_episode`], calling `on_tick(&episode, obs, actions)` after
/// every tick with the observation the policy saw and the (clamped) actions
/// that were applied. Used to record replays.
pub fn run_episode_with<P: Policy>(
    robot: &RobotBlueprint,
    course: &CourseBlueprint,
    opts: &EpisodeOptions,
    policy: &mut P,
    on_tick: &mut TickCallback<'_>,
) -> EpisodeResult {
    let mut ep = Episode::new(robot, course, opts);
    let mut obs = vec![0.0f32; ep.n_inputs()];
    let mut actions = vec![0.0f32; ep.n_outputs()];
    policy.reset();
    let max_ticks = if opts.terminate {
        u64::MAX
    } else if opts.max_secs.is_finite() && opts.max_secs > 0.0 {
        (opts.max_secs as f64 * TICK_HZ as f64).ceil() as u64
    } else {
        0
    };
    while ep.ticks() < max_ticks {
        ep.observe(&mut obs);
        actions.fill(0.0);
        policy.act(&obs, &mut actions);
        for a in actions.iter_mut() {
            *a = if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 };
        }
        let end = ep.step(&actions);
        on_tick(&ep, &obs, &actions);
        if end.is_some() || ep.faulted() {
            break;
        }
    }
    ep.result()
}
