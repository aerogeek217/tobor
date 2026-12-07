//! Moving course parts: definitions, the immutable per-course set, and the
//! narrow phase between two bodies.
//!
//! A mover is a capsule or circle drawn in course space (its *origin* is
//! the course origin and its rest rotation 0, so its transform has the same
//! meaning as a robot part's). Four motions:
//! - [`MoverMotion::Slide`] and [`MoverMotion::Turn`] are *scheduled*: their
//!   pose is a pure function of time, they have infinite mass, and the
//!   solver sees their velocity, so whatever rests on them is carried.
//! - [`MoverMotion::Hinge`] swings about a pivot fixed in the world, with
//!   optional angle limits and a damper.
//! - [`MoverMotion::Loose`] is a free body.
//!
//! Hinged and loose movers collide with terrain and with other movers;
//! every mover collides with every robot body. Scheduled movers ignore
//! terrain and each other.

use crate::math::{Vec2, point_segment};
use crate::model::{ModelError, Shape};

/// Most moving parts per world (`tobor_model::MAX_MOVING_PARTS`).
pub const MAX_MOVERS: usize = 16;
/// Most contact points between bodies (robot–mover, mover–mover and
/// mover–terrain) per world.
pub const MAX_PAIR_CONTACTS: usize = 128;
/// Rolling resistance of loose balls, as a fraction of the ball's radius:
/// the torque that resists rolling on terrain or on another mover is at
/// most this × radius × normal force (Box2D's rolling resistance). Without
/// it a nudged ball rolls on level ground for ever.
pub const ROLLING_RESISTANCE: f32 = 0.02;

/// How a mover moves. Mirrors `tobor_model::Motion`; limits are `(min, max)`
/// radians from the rest angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoverMotion {
    /// Displacement `travel × (1 − cos(2π t / period)) / 2`, no rotation.
    Slide { travel: Vec2, period: f32 },
    /// Steady rotation about `pivot` at `speed` rad/s.
    Turn { pivot: Vec2, speed: f32 },
    /// Free rotation about `pivot` (fixed in the world).
    Hinge {
        pivot: Vec2,
        density: f32,
        limits: Option<(f32, f32)>,
        damping: f32,
    },
    /// A free body.
    Loose { density: f32 },
}

impl MoverMotion {
    /// True for `Slide` and `Turn`.
    pub fn is_scheduled(&self) -> bool {
        matches!(self, MoverMotion::Slide { .. } | MoverMotion::Turn { .. })
    }

    /// For `Slide` and `Turn`: the transform `(x, y, angle)` at time `t`,
    /// computed exactly as `tobor_model::MovingPart::scheduled_transform`
    /// (same operations in the same order, so the results are identical).
    pub fn scheduled_transform(&self, t: f32) -> Option<(f32, f32, f32)> {
        match *self {
            MoverMotion::Slide { travel, period } => {
                let s = 0.5 * (1.0 - (std::f32::consts::TAU * t / period).cos());
                Some((travel.x * s, travel.y * s, 0.0))
            }
            MoverMotion::Turn { pivot, speed } => {
                let angle = speed * t;
                let (sin, cos) = angle.sin_cos();
                Some((
                    pivot.x - (pivot.x * cos - pivot.y * sin),
                    pivot.y - (pivot.x * sin + pivot.y * cos),
                    angle,
                ))
            }
            MoverMotion::Hinge { .. } | MoverMotion::Loose { .. } => None,
        }
    }
}

/// A moving course part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoverDef {
    /// Where it is at time 0, in course space.
    pub shape: Shape,
    /// Coulomb friction coefficient (combined by multiplication).
    pub friction: f32,
    pub motion: MoverMotion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Scheduled,
    Hinge,
    Loose,
}

/// Pre-processed mover data.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoverStatic {
    pub def: MoverDef,
    pub kind: Kind,
    pub inv_mass: f32,
    pub inv_inertia: f32,
    /// Centre of mass in course space (= its body frame at rest).
    pub local_com: Vec2,
    /// Core segment endpoints relative to the centre of mass, body frame.
    pub p0: Vec2,
    pub p1: Vec2,
    pub radius: f32,
    pub is_circle: bool,
    /// Largest distance from the centre of mass to the surface.
    pub extent: f32,
    /// Hinge: pivot relative to the centre of mass, body frame.
    pub pin: Vec2,
    pub lo: f32,
    pub hi: f32,
    pub has_limit: bool,
    pub damping: f32,
    /// Loose ball: rolling resistance length (`ROLLING_RESISTANCE × r`).
    pub roll: f32,
}

/// The moving parts of one course, validated and pre-processed once and
/// shared (`Arc`) by every world on that course.
#[derive(Clone, Debug)]
pub struct MoverSet {
    pub(crate) movers: Vec<MoverStatic>,
}

impl MoverSet {
    /// Validates and pre-processes `defs` (at most [`MAX_MOVERS`]).
    pub fn new(defs: &[MoverDef]) -> Result<MoverSet, ModelError> {
        if defs.len() > MAX_MOVERS {
            return Err(ModelError::TooManyMovers(defs.len()));
        }
        let mut movers = Vec::with_capacity(defs.len());
        for (k, d) in defs.iter().enumerate() {
            let r = d.shape.radius();
            let pts_ok = match d.shape {
                Shape::Capsule { a, b, .. } => a.is_finite() && b.is_finite(),
                Shape::Circle { center, .. } => center.is_finite(),
            };
            let motion_ok = match d.motion {
                MoverMotion::Slide { travel, period } => travel.is_finite() && period.is_finite() && period > 0.0,
                MoverMotion::Turn { pivot, speed } => pivot.is_finite() && speed.is_finite(),
                MoverMotion::Hinge {
                    pivot,
                    density,
                    limits,
                    damping,
                } => {
                    pivot.is_finite()
                        && density.is_finite()
                        && density > 0.0
                        && damping.is_finite()
                        && damping >= 0.0
                        && limits.is_none_or(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
                }
                MoverMotion::Loose { density } => density.is_finite() && density > 0.0,
            };
            if !(pts_ok && motion_ok && r.is_finite() && r > 0.0 && d.friction.is_finite() && d.friction >= 0.0) {
                return Err(ModelError::BadMover(k));
            }
            let com = d.shape.center();
            let (p0, p1, is_circle) = match d.shape {
                Shape::Capsule { a, b, .. } if a.distance(b) > 1e-6 => (a - com, b - com, false),
                _ => (Vec2::ZERO, Vec2::ZERO, true),
            };
            let extent = p0.length().max(p1.length()) + r;
            let (kind, density, pin, limits, damping) = match d.motion {
                MoverMotion::Slide { .. } | MoverMotion::Turn { .. } => (Kind::Scheduled, 0.0, Vec2::ZERO, None, 0.0),
                MoverMotion::Hinge {
                    pivot,
                    density,
                    limits,
                    damping,
                } => (Kind::Hinge, density, pivot - com, limits, damping),
                MoverMotion::Loose { density } => (Kind::Loose, density, Vec2::ZERO, None, 0.0),
            };
            let (inv_mass, inv_inertia) = if kind == Kind::Scheduled {
                (0.0, 0.0)
            } else {
                let (mass, inertia) = d.shape.mass_properties(density);
                (1.0 / mass, if inertia > 0.0 { 1.0 / inertia } else { 0.0 })
            };
            let (lo, hi) = limits.unwrap_or((0.0, 0.0));
            movers.push(MoverStatic {
                def: *d,
                kind,
                inv_mass,
                inv_inertia,
                local_com: com,
                p0,
                p1,
                radius: r,
                is_circle,
                extent,
                pin,
                lo,
                hi,
                has_limit: limits.is_some(),
                damping,
                roll: if kind == Kind::Loose && is_circle { ROLLING_RESISTANCE * r } else { 0.0 },
            });
        }
        Ok(MoverSet { movers })
    }

    pub fn len(&self) -> usize {
        self.movers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.movers.is_empty()
    }

    pub fn def(&self, k: usize) -> &MoverDef {
        &self.movers[k].def
    }
}

/// A contact candidate between bodies `a` and `b`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PairCand {
    /// Anchor on `a`'s core (endpoint, centre or closest interior point).
    pub pa: Vec2,
    /// Anchor on `b`'s core.
    pub pb: Vec2,
    /// Unit normal from `b` towards `a`.
    pub n: Vec2,
    /// Surface separation (negative = overlap).
    pub sep: f32,
    /// Feature code, stable between steps for warm starting.
    pub key: u32,
}

/// Up to 4 candidates between two rounded segments.
pub(crate) struct PairBuf {
    pub items: [PairCand; 4],
    pub len: usize,
}

impl PairBuf {
    #[inline]
    pub fn new() -> Self {
        PairBuf {
            items: [PairCand::default(); 4],
            len: 0,
        }
    }

    #[inline]
    fn point(&mut self, pa: Vec2, pb: Vec2, rr: f32, margin: f32, key: u32, fallback: Vec2) {
        let u = pa - pb;
        let d2 = u.length_squared();
        let lim = rr + margin;
        if !(d2 <= lim * lim) {
            return;
        }
        let (n, d) = if d2 > 1e-14 {
            let d = d2.sqrt();
            (u * (1.0 / d), d)
        } else {
            // Cores touch: no direction from the closest points.
            (fallback, 0.0)
        };
        self.items[self.len] = PairCand {
            pa,
            pb,
            n,
            sep: d - rr,
            key,
        };
        self.len += 1;
    }
}

/// A body's world core: `q0`–`q1` (equal for circles) thickened by `r`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Core {
    pub q0: Vec2,
    pub q1: Vec2,
    pub r: f32,
    pub circle: bool,
}

/// Closest point of segment `q0q1` to `p` and its parameter in [0, 1].
#[inline]
fn closest(p: Vec2, q0: Vec2, q1: Vec2) -> (Vec2, f32) {
    let (_, s) = point_segment(p, q0, q1);
    (q0 + (q1 - q0) * s, s)
}

/// Contact candidates between `a` and `b` whose separation is at most
/// `margin`. Between two rounded segments the closest points always pair a
/// segment endpoint with the other segment, so the candidates are: each
/// endpoint of `a` against `b`'s core, and each endpoint of `b` against the
/// interior of `a`'s core (an endpoint of `b` whose closest point on `a` is
/// an endpoint of `a` is already covered by that endpoint's candidate). A
/// capsule lying along another therefore gets two points, one per end of the
/// overlap. Keys: 0, 1 = `a`'s endpoints (or centre), 2, 3 = `b`'s.
pub(crate) fn collide_cores(a: &Core, b: &Core, margin: f32, out: &mut PairBuf) {
    out.len = 0;
    let rr = a.r + b.r;
    // Fallback normal when cores touch: between the centres, else up.
    let ca = (a.q0 + a.q1) * 0.5;
    let cb = (b.q0 + b.q1) * 0.5;
    let fb = {
        let f = (ca - cb).normalize_or_zero();
        if f == Vec2::ZERO { Vec2::new(0.0, 1.0) } else { f }
    };
    match (a.circle, b.circle) {
        (true, true) => out.point(a.q0, b.q0, rr, margin, 0, fb),
        (true, false) => {
            let (q, _) = closest(a.q0, b.q0, b.q1);
            out.point(a.q0, q, rr, margin, 0, fb);
        }
        (false, true) => {
            let (q, _) = closest(b.q0, a.q0, a.q1);
            out.point(q, b.q0, rr, margin, 2, fb);
        }
        (false, false) => {
            for (k, p) in [a.q0, a.q1].into_iter().enumerate() {
                let (q, _) = closest(p, b.q0, b.q1);
                out.point(p, q, rr, margin, k as u32, fb);
            }
            for (k, p) in [b.q0, b.q1].into_iter().enumerate() {
                let (q, s) = closest(p, a.q0, a.q1);
                if s > 0.0 && s < 1.0 {
                    out.point(q, p, rr, margin, 2 + k as u32, fb);
                }
            }
        }
    }
}

/// Ray (unit `d`) against the core `c`: first hit in `[0, tmax]`, 0 if the
/// origin is inside.
#[inline]
pub(crate) fn ray_core(o: Vec2, d: Vec2, c: &Core, tmax: f32) -> Option<f32> {
    crate::terrain::ray_capsule(o, d, c.q0, c.q1, c.r, tmax)
}
