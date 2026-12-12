//! Robot prototypes: bodies, joints and solver settings, validated and
//! pre-processed once, shared (`Arc`) by every world built from them.

use crate::math::Vec2;
use crate::{MAX_BODIES, MAX_JOINTS};

/// Shape of a body, in the body's local frame (= design space: the body
/// origin is the design-space origin and its rest rotation is 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// The segment `a`→`b` thickened by `radius` (rounded ends).
    Capsule { a: Vec2, b: Vec2, radius: f32 },
    Circle { center: Vec2, radius: f32 },
}

impl Shape {
    pub fn radius(&self) -> f32 {
        match *self {
            Shape::Capsule { radius, .. } | Shape::Circle { radius, .. } => radius,
        }
    }

    /// Centre of mass (uniform density), local frame.
    pub fn center(&self) -> Vec2 {
        match *self {
            Shape::Capsule { a, b, .. } => (a + b) * 0.5,
            Shape::Circle { center, .. } => center,
        }
    }

    pub fn area(&self) -> f32 {
        match *self {
            Shape::Capsule { a, b, radius } => a.distance(b) * 2.0 * radius + std::f32::consts::PI * radius * radius,
            Shape::Circle { radius, .. } => std::f32::consts::PI * radius * radius,
        }
    }

    /// `(mass, rotational inertia about the centre of mass)` for an areal
    /// density in kg/m².
    pub fn mass_properties(&self, density: f32) -> (f32, f32) {
        use std::f32::consts::PI;
        match *self {
            Shape::Circle { radius: r, .. } => {
                let m = density * PI * r * r;
                (m, 0.5 * m * r * r)
            }
            Shape::Capsule { a, b, radius: r } => {
                // Box2D's capsule formula: a box plus two half discs shifted
                // by half the length (parallel-axis theorem applied twice).
                let len = a.distance(b);
                let circle_mass = density * PI * r * r;
                let box_mass = density * 2.0 * r * len;
                let lc = 4.0 * r / (3.0 * PI);
                let h = 0.5 * len;
                let circle_i = circle_mass * (0.5 * r * r + h * h + 2.0 * h * lc);
                let box_i = box_mass * (4.0 * r * r + len * len) / 12.0;
                (circle_mass + box_mass, circle_i + box_i)
            }
        }
    }
}

/// A rigid body of a robot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyDef {
    pub shape: Shape,
    /// Areal density, kg/m².
    pub density: f32,
    /// Coulomb friction coefficient against terrain (combined with the
    /// terrain's by multiplication).
    pub friction: f32,
    /// A fixed body never moves (infinite mass). Robots have none; tests and
    /// rigs (pendulum pivots, linkage frames) use them.
    pub fixed: bool,
}

/// A revolute joint between bodies `a` and `b` at a shared design-space
/// anchor. The joint angle is the rotation of `b` relative to `a`, 0 at
/// rest, counter-clockwise positive, unwrapped (it counts full turns).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointDef {
    pub a: usize,
    pub b: usize,
    pub anchor: Vec2,
    /// `(min, max)` angle limits in radians, on the unwrapped angle (so
    /// spans of a full turn or more are enforced too).
    pub limits: Option<(f32, f32)>,
    /// Passive spring towards angle 0, N·m/rad (implicit, uncapped).
    pub stiffness: f32,
    /// Passive damper, N·m·s/rad (implicit, uncapped).
    pub damping: f32,
}

/// Solver settings. The defaults are the ones the tests and benchmarks were
/// tuned with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// m/s².
    pub gravity: Vec2,
    /// Solver sub-steps per [`crate::World::step`]. Each sub-step is one
    /// velocity integration, one biased solve, one position integration
    /// and one relax solve (Box2D v3's "soft step").
    pub substeps: u32,
    /// Contact softness: stiffness (Hz, capped at a quarter of the sub-step
    /// rate), damping ratio, and the maximum speed at which overlap is
    /// pushed apart (m/s).
    pub contact_hertz: f32,
    pub contact_damping_ratio: f32,
    pub contact_push_speed: f32,
    /// Softness of joint position correction (stiffness in Hz, capped at
    /// half the sub-step rate, and damping ratio).
    pub joint_hertz: f32,
    pub joint_damping_ratio: f32,
    /// Softness of joint limit correction (same caps).
    pub limit_hertz: f32,
    pub limit_damping_ratio: f32,
    /// Linear speed cap (m/s) applied to every body each sub-step.
    pub max_linear_speed: f32,
    /// Angular speed cap (rad/s) applied to every body each sub-step.
    pub max_angular_speed: f32,
    /// A body touches terrain when one of its contacts is closer than this.
    pub touch_distance: f32,
    /// Base speculative margin, metres. Contacts are generated within this
    /// plus the distance the body could travel in one step at its current
    /// speed (×1.25), so nothing tunnels up to the speed cap.
    pub speculative_distance: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            gravity: Vec2::new(0.0, -9.81),
            substeps: 8,
            contact_hertz: 30.0,
            contact_damping_ratio: 10.0,
            contact_push_speed: 3.0,
            joint_hertz: 40.0,
            joint_damping_ratio: 2.0,
            limit_hertz: 240.0,
            limit_damping_ratio: 4.0,
            max_linear_speed: 100.0,
            max_angular_speed: 200.0,
            touch_distance: 0.005,
            speculative_distance: 0.01,
        }
    }
}

/// Why a model cannot be built.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelError {
    NoBodies,
    TooManyBodies(usize),
    TooManyJoints(usize),
    /// A body has a non-finite or non-positive radius, density, or a
    /// negative/non-finite friction or coordinate.
    BadBody(usize),
    /// A joint references a missing body, joins a body to itself, or has a
    /// non-finite anchor, limit, stiffness or damping.
    BadJoint(usize),
    BadSettings(&'static str),
    /// More than [`crate::MAX_MOVERS`] moving parts.
    TooManyMovers(usize),
    /// A moving part has a non-finite or non-positive radius, density or
    /// slide period, or a negative/non-finite friction, damping or
    /// coordinate, or bad limits.
    BadMover(usize),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::NoBodies => write!(f, "a robot needs at least one body"),
            ModelError::TooManyBodies(n) => write!(f, "{n} bodies (max {MAX_BODIES})"),
            ModelError::TooManyJoints(n) => write!(f, "{n} joints (max {MAX_JOINTS})"),
            ModelError::BadBody(i) => write!(f, "body {i} is invalid"),
            ModelError::BadJoint(i) => write!(f, "joint {i} is invalid"),
            ModelError::BadSettings(s) => write!(f, "invalid settings: {s}"),
            ModelError::TooManyMovers(n) => write!(f, "{n} moving parts (max {})", crate::MAX_MOVERS),
            ModelError::BadMover(i) => write!(f, "moving part {i} is invalid"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Pre-processed body data.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BodyStatic {
    pub def: BodyDef,
    pub mass: f32,
    pub inertia: f32,
    pub inv_mass: f32,
    pub inv_inertia: f32,
    pub gravity_scale: f32,
    /// Centre of mass in the body frame.
    pub local_com: Vec2,
    /// Core segment endpoints relative to the centre of mass, body frame
    /// (equal for circles).
    pub p0: Vec2,
    pub p1: Vec2,
    pub radius: f32,
    pub is_circle: bool,
    /// Largest distance from the centre of mass to the surface.
    pub extent: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct JointStatic {
    pub def: JointDef,
    pub a: usize,
    pub b: usize,
    /// Anchor relative to each body's centre of mass, body frames.
    pub la: Vec2,
    pub lb: Vec2,
    pub lo: f32,
    pub hi: f32,
    pub has_limit: bool,
    pub k: f32,
    pub c: f32,
    pub has_spring: bool,
    /// Largest distance a surface point of body `a` (resp. `b`) can be from
    /// the anchor, as far as rotation about the anchor moves it (a circle
    /// centred on the anchor does not move at all).
    pub reach_a: f32,
    pub reach_b: f32,
    /// See [`far_anchor`].
    pub far_anchor: bool,
}

/// How many times larger a point constraint's effective mass may be across
/// its anchors than along them before the solver stops treating it as
/// constant over a step (see [`far_anchor`]). A limb hinged at its end is
/// at about 3, a ball hinged on its rim at 2.
pub(crate) const FAR_ANCHOR: f32 = 8.0;

/// True if a hinge is far from the centre of mass of a body with little
/// rotational inertia of its own (a small weight on a long rod): `la`, `lb`
/// are the anchor relative to each body's centre of mass, the rest inverse
/// masses and inertias (zero for a fixed body or the world).
///
/// Such a point constraint is much stiffer across the rod than along it,
/// by `1 + (ia·|la|² + ib·|lb|²) / (ma + mb)` at most, and that direction
/// turns with the rod. An effective mass taken at the start of a step is
/// then wrong within it by about the angle turned × that ratio, and the
/// solver, which corrects the velocity error by it every sub-step, feeds
/// the error instead of removing it. For these hinges it is recomputed
/// every sub-step; for all others the step-start one is kept.
pub(crate) fn far_anchor(ma: f32, ia: f32, mb: f32, ib: f32, la: Vec2, lb: Vec2) -> bool {
    ia * la.length_squared() + ib * lb.length_squared() > FAR_ANCHOR * (ma + mb)
}

/// The largest that ratio is allowed to get: a body's rotational inertia
/// is taken to be at least its mass × (distance to each of its hinges)² /
/// this. Past about 10⁶ single precision cannot hold both directions of
/// the effective mass; at 10⁴ the floor changes the body's inertia about
/// that hinge by at most a hundredth of a percent. A ball reaches it with
/// a hinge 70 radii away.
pub(crate) const MAX_ANCHOR_RATIO: f32 = 1.0e4;

/// The rotational inertia to use for a body of `mass` and `inertia` with a
/// hinge `l` from its centre of mass (see [`MAX_ANCHOR_RATIO`]).
pub(crate) fn hinged_inertia(mass: f32, inertia: f32, l: Vec2) -> f32 {
    inertia.max(mass * l.length_squared() / MAX_ANCHOR_RATIO)
}

/// An immutable robot prototype. Build once, share behind an `Arc`, and
/// create any number of [`crate::World`]s from it.
#[derive(Clone, Debug)]
pub struct RobotModel {
    pub(crate) bodies: Vec<BodyStatic>,
    /// Joints in public (definition) order.
    pub(crate) joints: Vec<JointStatic>,
    /// The same joints in the order the solver visits them: consecutive
    /// joints share no body where possible, so the CPU can overlap their
    /// (otherwise serial) dependency chains. Worlds keep joint state in this
    /// order; `slot[j]` is the position of public joint `j`.
    pub(crate) hot: Vec<JointStatic>,
    pub(crate) slot: Vec<usize>,
    pub(crate) settings: Settings,
}

fn finite(v: Vec2) -> bool {
    v.is_finite()
}

/// Greedy ordering: repeatedly take the first unvisited joint that shares
/// no body with the previously chosen one (else the first unvisited).
fn solve_order(js: &[JointStatic]) -> Vec<usize> {
    let mut used = vec![false; js.len()];
    let mut order = Vec::with_capacity(js.len());
    let mut prev: Option<(usize, usize)> = None;
    for _ in 0..js.len() {
        let pick = (0..js.len())
            .find(|&k| {
                !used[k] && prev.is_none_or(|(a, b)| js[k].a != a && js[k].a != b && js[k].b != a && js[k].b != b)
            })
            .or_else(|| (0..js.len()).find(|&k| !used[k]))
            .unwrap();
        used[pick] = true;
        order.push(pick);
        prev = Some((js[pick].a, js[pick].b));
    }
    order
}

impl RobotModel {
    pub fn new(bodies: &[BodyDef], joints: &[JointDef], settings: Settings) -> Result<RobotModel, ModelError> {
        if bodies.is_empty() {
            return Err(ModelError::NoBodies);
        }
        if bodies.len() > MAX_BODIES {
            return Err(ModelError::TooManyBodies(bodies.len()));
        }
        if joints.len() > MAX_JOINTS {
            return Err(ModelError::TooManyJoints(joints.len()));
        }
        let s = &settings;
        if !(s.substeps >= 1 && s.substeps <= 64) {
            return Err(ModelError::BadSettings("substeps must be in 1..=64"));
        }
        let all_finite = s.gravity.is_finite()
            && [
                s.contact_hertz,
                s.contact_damping_ratio,
                s.contact_push_speed,
                s.joint_hertz,
                s.joint_damping_ratio,
                s.limit_hertz,
                s.limit_damping_ratio,
                s.max_linear_speed,
                s.max_angular_speed,
                s.touch_distance,
                s.speculative_distance,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0);
        if !all_finite || s.max_linear_speed <= 0.0 || s.max_angular_speed <= 0.0 {
            return Err(ModelError::BadSettings("non-finite, negative or zero value"));
        }

        let mut out = Vec::with_capacity(bodies.len());
        for (i, d) in bodies.iter().enumerate() {
            let r = d.shape.radius();
            let pts_ok = match d.shape {
                Shape::Capsule { a, b, .. } => finite(a) && finite(b),
                Shape::Circle { center, .. } => finite(center),
            };
            if !(pts_ok && r.is_finite() && r > 0.0 && d.density.is_finite() && d.density > 0.0)
                || !(d.friction.is_finite() && d.friction >= 0.0)
            {
                return Err(ModelError::BadBody(i));
            }
            let (mass, inertia) = d.shape.mass_properties(d.density);
            let com = d.shape.center();
            let (p0, p1, is_circle) = match d.shape {
                Shape::Capsule { a, b, .. } if a.distance(b) > 1e-6 => (a - com, b - com, false),
                _ => (Vec2::ZERO, Vec2::ZERO, true),
            };
            let extent = p0.length().max(p1.length()) + r;
            let (inv_mass, inv_inertia, gravity_scale) = if d.fixed {
                (0.0, 0.0, 0.0)
            } else {
                (1.0 / mass, if inertia > 0.0 { 1.0 / inertia } else { 0.0 }, 1.0)
            };
            out.push(BodyStatic {
                def: *d,
                mass,
                inertia,
                inv_mass,
                inv_inertia,
                gravity_scale,
                local_com: com,
                p0,
                p1,
                radius: r,
                is_circle,
                extent,
            });
        }

        for j in joints {
            if j.a < out.len() && j.b < out.len() && finite(j.anchor) {
                for i in [j.a, j.b] {
                    let b = &mut out[i];
                    if b.inv_inertia > 0.0 {
                        b.inertia = hinged_inertia(b.mass, b.inertia, j.anchor - b.local_com);
                        b.inv_inertia = 1.0 / b.inertia;
                    }
                }
            }
        }

        let mut js = Vec::with_capacity(joints.len());
        for (i, j) in joints.iter().enumerate() {
            let ok = j.a < bodies.len()
                && j.b < bodies.len()
                && j.a != j.b
                && finite(j.anchor)
                && j.stiffness.is_finite()
                && j.stiffness >= 0.0
                && j.damping.is_finite()
                && j.damping >= 0.0
                && j.limits.is_none_or(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi);
            if !ok {
                return Err(ModelError::BadJoint(i));
            }
            let (lo, hi) = j.limits.unwrap_or((0.0, 0.0));
            let (ba, bb) = (&out[j.a], &out[j.b]);
            let (la, lb) = (j.anchor - ba.local_com, j.anchor - bb.local_com);
            js.push(JointStatic {
                def: *j,
                a: j.a,
                b: j.b,
                la,
                lb,
                lo,
                hi,
                has_limit: j.limits.is_some(),
                k: j.stiffness,
                c: j.damping,
                has_spring: j.stiffness > 0.0 || j.damping > 0.0,
                reach_a: reach(ba, la),
                reach_b: reach(bb, lb),
                far_anchor: far_anchor(ba.inv_mass, ba.inv_inertia, bb.inv_mass, bb.inv_inertia, la, lb),
            });
        }
        let order = solve_order(&js);
        let hot: Vec<JointStatic> = order.iter().map(|&j| js[j]).collect();
        let mut slot = vec![0usize; js.len()];
        for (k, &j) in order.iter().enumerate() {
            slot[j] = k;
        }
        Ok(RobotModel {
            bodies: out,
            joints: js,
            hot,
            slot,
            settings,
        })
    }

    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn body_def(&self, i: usize) -> &BodyDef {
        &self.bodies[i].def
    }

    pub fn joint_def(&self, j: usize) -> &JointDef {
        &self.joints[j].def
    }

    /// Mass of body `i`, kg.
    pub fn body_mass(&self, i: usize) -> f32 {
        self.bodies[i].mass
    }

    /// Rotational inertia of body `i` about its centre of mass, kg·m².
    pub fn body_inertia(&self, i: usize) -> f32 {
        self.bodies[i].inertia
    }

    /// Centre of mass of body `i` in its local (design-space) frame.
    pub fn body_local_center(&self, i: usize) -> Vec2 {
        self.bodies[i].local_com
    }

    /// Total mass of the non-fixed bodies, kg.
    pub fn total_mass(&self) -> f32 {
        self.bodies.iter().filter(|b| !b.def.fixed).map(|b| b.mass).sum()
    }
}

/// See `JointStatic::reach_a`: `l` is the anchor relative to the body's
/// centre of mass.
fn reach(b: &BodyStatic, l: Vec2) -> f32 {
    if b.is_circle {
        l.length()
    } else {
        (b.p0 - l).length().max((b.p1 - l).length()) + b.radius
    }
}
