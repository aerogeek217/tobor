//! Purpose-built 2D physics for Tobor: one articulated robot (≤ 32 capsule
//! and circle bodies, ≤ 48 revolute joints, kinematic loops allowed) against
//! static two-sided thick polyline terrain and, optionally, up to 16 moving
//! course parts ([`movers`]). Robot bodies never collide with each other.
//! Tuned for millions of tiny, independent, deterministic worlds.
//!
//! # Moving parts
//! [`World::with_movers`] adds a course's [`MoverSet`]: scheduled parts
//! (slide, turn) with infinite mass whose pose is a pure function of time
//! (snapped exactly onto the schedule at the end of every step, with the
//! step's average velocity in between, which contact rows see, so whatever
//! stands on them is carried), hinged parts (point constraint to a fixed
//! pivot, implicit damper, the two limit rows) and loose parts. Contacts
//! between bodies (robot–mover, mover–mover, hinged/loose mover–terrain)
//! use the terrain contact rows with two bodies: candidates pair each core
//! endpoint with the other core (≤ 2 points for a capsule lying along
//! another), speculative margins from the relative speed, warm starting by
//! (bodies, feature). They are solved after the terrain contacts in each
//! pass. Loose balls have a small rolling resistance
//! ([`ROLLING_RESISTANCE`]). Without movers none of this code runs: the
//! robot-only path is exactly what it was.
//!
//! Movers may also be solid rounded boxes ([`MoverShape::Box`]): a core
//! rectangle thickened by the corner radius, collided through its core with
//! a separating-axis test and edge clipping (Box2D v3's polygon manifold),
//! against terrain corner by corner and cap by cap, and seen by rays. Bars
//! whose cores cross go through the same polygon test, so a deep crossing
//! still pushes them apart the short way.
//!
//! **Wedging.** A scheduled mover cannot be stopped, so it cannot be
//! allowed to push a body into terrain: a contact through which it pushes
//! a body held by terrain on the opposite side (directly or through other
//! bodies) applies at most [`WEDGE_WEIGHTS`] × the weight of the lightest
//! body group in that chain; past that the mover passes through the body,
//! which is pushed out of it at the bounded push-out speed.
//!
//! # Usage
//! ```
//! use std::sync::Arc;
//! use tobor_physics::*;
//! let terrain = Arc::new(Terrain::new(&[vec![Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)]], 0.02).unwrap());
//! let model = Arc::new(RobotModel::new(
//!     &[BodyDef { shape: Shape::Circle { center: Vec2::new(0.0, 0.5), radius: 0.25 }, density: 50.0, friction: 1.0, fixed: false }],
//!     &[],
//!     Settings::default(),
//! ).unwrap());
//! let mut world = World::new(&model, &terrain, Vec2::ZERO);
//! for _ in 0..60 { world.step(1.0 / 60.0); }
//! assert!(world.touching(0));
//! ```
//!
//! # Solver
//! Box2D v3's "soft step" ([`World::step`]): per step one collision pass
//! (on the step's final positions, so contact flags are always current),
//! then `substeps` × { integrate velocities (gravity, speed caps) → warm
//! start contacts → update motor targets from the current joint angles →
//! warm start joints → solve with soft position bias → integrate positions
//! → relax (solve again without bias) }. One Gauss-Seidel pass of each
//! kind per sub-step; every constraint is a sequential-impulse row block:
//! - **joints**, per joint in this order: passive spring-damper (implicit,
//!   from absolute stiffness and damping: Catto's soft constraint), motor
//!   (rigid velocity row, impulse capped at `max_torque · h`, so the torque
//!   cap is exact and stacked caps are respected), the 2×2 point constraint
//!   (softened only in its position bias, rigid in relax), then the two
//!   one-sided limit rows (speculative while apart, stiff-soft when
//!   violated). Limits come last so a motor cannot push through them within
//!   a pass, and use their own, stiffer softness: a soft row's stiffness
//!   scales with the joint's effective inertia, so on a light limb a strong
//!   motor would otherwise compress a 60 Hz limit by most of a radian.
//! - **contacts**, per body: non-penetration rows (speculative while apart:
//!   `v·n ≥ −sep/h`; soft when overlapping with the push-out speed capped
//!   at `contact_push_speed`; no bias in relax, so overlap correction never
//!   turns into bounce), then Coulomb friction rows bounded by `μ ×` the
//!   normal impulse, `μ = part friction × terrain friction` (Rapier's
//!   `Multiply` rule). Restitution is zero.
//!
//! Rows that provably stay inactive (a speculative contact or limit with
//! zero impulse whose velocity keeps the gap open) are skipped exactly.
//! Joints are visited in an order where consecutive joints share no body
//! when possible, so the CPU can overlap their dependency chains; the point
//! constraint's effective mass is factored once per step from the
//! step-start anchors. The exception is a hinge far from the centre of
//! mass of a body with little rotational inertia of its own (a small
//! weight on a long rod, in a robot or as a hinged course part): that
//! constraint is much stiffer across the rod than along it, in a direction
//! that turns with the rod, so its effective mass is factored again every
//! sub-step; and the body's inertia is taken to be at least 1/10 000 of
//! that of its mass about the hinge, which keeps the factoring within
//! single precision.
//!
//! Positions advance as deltas from the step start; constraint anchors are
//! rotated by the delta rotation, contact separations are updated from the
//! delta motion of the contact anchor along the fixed normal. Rotations are
//! unit complex numbers advanced without trigonometry. Joint angles are
//! integrated per sub-step from relative angular velocity and re-anchored on
//! the exact relative rotation at the end of every step, so they are
//! unwrapped (count full turns) and limits with spans ≥ 2π work. Speed caps
//! are applied before every position integration and at the end of a step.
//!
//! # Tuning (see [`Settings`])
//! 8 sub-steps per 1/60 s tick, contacts 30 Hz / ζ 10 / 3 m/s push-out
//! (Box2D's), joints 40 Hz / ζ 2, limits 240 Hz / ζ 4. Chosen by
//! measurement: 4 sub-steps let the dog creep at rest and robots dropped
//! from 30 m bounce metres high; 6 are usable but let joints stretch past
//! 2 cm under violent flailing. Joint stiffness trades separation against
//! "pop": the joint's position bias pushing a limb into the ground becomes
//! real momentum through the contact reaction, so stiffer joints make hard
//! landings bounce (30 m drop, hopper: 0.04 m at 30 Hz, 0.18 m at 40 Hz,
//! 0.75 m at 60 Hz, 2.6 m at 120 Hz); 40 Hz matches Rapier's rebound while
//! keeping flailing separation under ~1.5 cm.
//!
//! # Contacts
//! See [`terrain`] for the feature decomposition (faces + convex vertex
//! caps, no ghost normals between collinear segments) and the column index,
//! and [`collide`] for candidate generation (≤ 2 points per capsule–face,
//! one per cap). Contacts are generated within a speculative margin of
//! `speculative_distance + 1.25 × (|v| + |ω|·extent) · dt` (+ ½ g dt²), so a
//! body cannot reach a surface during a step without a contact for it:
//! nothing tunnels at any speed up to the cap. Contacts persist between
//! steps by (body, feature key) and are warm-started. Up to
//! [`MAX_CONTACTS_PER_BODY`] per body (deepest kept), [`MAX_CONTACTS`] per
//! world.
//!
//! # Memory and determinism
//! A [`World`] is a fixed-capacity, self-contained value (no heap after
//! construction, none per step); the [`RobotModel`] and [`Terrain`] are
//! immutable and shared through `Arc`. All arithmetic is `f32` without
//! fused multiply-add, no global state, no hashing, no threads: a world's
//! evolution is a pure function of its initial state and inputs,
//! bit-identical however many other worlds run concurrently (for a given
//! binary; the workspace builds with `target-cpu=native`).

// NaN-rejecting comparisons (`!(x <= y)`) are deliberate throughout.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod collide;
mod math;
mod model;
pub mod movers;
mod poly;
pub mod spec;
pub mod terrain;
mod world;

pub use math::{Rot, Vec2, cross_sv, point_segment, wrap_angle};
pub use model::{BodyDef, JointDef, ModelError, RobotModel, Settings, Shape};
pub use movers::{MAX_MOVERS, MAX_PAIR_CONTACTS, MoverDef, MoverMotion, MoverSet, MoverShape, ROLLING_RESISTANCE};
pub use terrain::{Terrain, TerrainError};
pub use world::{BodyRef, ContactInfo, MAX_COMMAND, MAX_DT, Motor, PairContactInfo, WEDGE_COS, WEDGE_WEIGHTS, World};

/// Most bodies per robot (`tobor_model::MAX_PARTS`).
pub const MAX_BODIES: usize = 32;
/// Most joints per robot (`tobor_model::MAX_JOINTS`).
pub const MAX_JOINTS: usize = 48;
/// Most contact points per world.
pub const MAX_CONTACTS: usize = 128;
/// Most contact points per body.
pub const MAX_CONTACTS_PER_BODY: usize = 8;
