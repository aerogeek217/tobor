//! The physics backend seam. Each backend provides, with the same
//! signatures:
//!
//! - `RobotProto::new(spec, parts, joints)`: the physics prototype of a robot
//!   (built once per blueprint);
//! - `CourseProto::new(canonical_course) -> Option<CourseProto>` (`None`
//!   if the terrain has no segment of non-zero length) and
//!   `CourseProto::cast_ray(origin, dir, range) -> Option<f32>` against the
//!   thick terrain (solid: 0 when the origin is inside);
//! - `World::new(robot, course, offset, friction, torque_scale, target)`: a
//!   world in the rest pose translated by `offset`, with per-part friction
//!   overrides and per-joint torque multipliers already drawn by the shared
//!   layer;
//! - `World::step(robot, target, torque_scale) -> Tick`: one control tick
//!   with servo target angles / spin target speeds per joint;
//! - queries: `sin_cos(i)`, `angvel(i)`, `linvel(i)` (centre of mass),
//!   `transform_point(i, p)`, `rotate_vector(i, v)`, `transform(i) -> (x, y,
//!   angle)`, `joint_angles()` (unwrapped), `touching()`, `drive()` (|motor
//!   speed command| / max_speed during the last physics (sub-)step) and
//!   `is_finite()`.
//!
//! Everything else (and all semantics) lives in `blueprint` and `episode`.

/// Result of one control tick.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tick {
    /// Physics steps actually taken.
    pub steps: u64,
    /// A fragile part touched terrain after some physics step of the tick.
    pub fell: bool,
    /// The backend detected a non-finite or quarantined body.
    pub nonfinite: bool,
}

#[cfg(feature = "backend-rapier")]
mod rapier;
#[cfg(feature = "backend-rapier")]
pub(crate) use rapier::{CourseProto, RobotProto, World};
#[cfg(feature = "backend-rapier")]
pub use rapier::consts as rapier_consts;

#[cfg(all(feature = "backend-physics", not(feature = "backend-rapier")))]
mod physics;
#[cfg(all(feature = "backend-physics", not(feature = "backend-rapier")))]
pub(crate) use physics::{CourseProto, RobotProto, World};
#[cfg(all(feature = "backend-physics", not(feature = "backend-rapier")))]
pub use physics::consts as physics_consts;
