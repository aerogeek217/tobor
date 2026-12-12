//! Moving course parts: definitions, the immutable per-course set, and the
//! narrow phase between two bodies.
//!
//! A mover is a capsule, circle or rounded box ([`MoverShape`]) drawn in
//! course space (its *origin* is the course origin and its rest rotation 0,
//! so its transform has the same meaning as a robot part's). Four motions:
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
//!
//! A box is solid: a core rectangle (its size less the corner rounding)
//! thickened by the rounding radius, collided through its core like a
//! capsule through its segment (see [`crate::poly`]). Its mass and moment of
//! inertia are those of the exact rounded outline. A box whose rounding
//! equals its half height (or half width) is a capsule, and one rounded to
//! both is a ball; such boxes are simulated as those shapes.

use crate::math::{Vec2, point_segment};
use crate::model::{ModelError, Shape, far_anchor, hinged_inertia};
use crate::poly::{Poly, collide_ball_box, collide_polys, ray_box};

/// The shape of a moving part, in course space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoverShape {
    /// The segment `a`→`b` thickened by `radius` (rounded ends).
    Capsule { a: Vec2, b: Vec2, radius: f32 },
    Circle { center: Vec2, radius: f32 },
    /// A solid box `2 · half.x` × `2 · half.y` about `center`, turned by
    /// `angle` (counter-clockwise), its corners rounded with `radius`
    /// (inside the stated size; `radius ≤ min(half.x, half.y)`).
    Box {
        center: Vec2,
        half: Vec2,
        angle: f32,
        radius: f32,
    },
}

impl From<Shape> for MoverShape {
    fn from(s: Shape) -> MoverShape {
        match s {
            Shape::Capsule { a, b, radius } => MoverShape::Capsule { a, b, radius },
            Shape::Circle { center, radius } => MoverShape::Circle { center, radius },
        }
    }
}

/// Core half extents below this (metres) count as zero: such a box is a
/// capsule or a ball.
const FLAT_CORE: f32 = 1e-5;

impl MoverShape {
    pub fn radius(&self) -> f32 {
        match *self {
            MoverShape::Capsule { radius, .. } | MoverShape::Circle { radius, .. } | MoverShape::Box { radius, .. } => {
                radius
            }
        }
    }

    /// Centre of mass (uniform density).
    pub fn center(&self) -> Vec2 {
        match *self {
            MoverShape::Capsule { a, b, .. } => (a + b) * 0.5,
            MoverShape::Circle { center, .. } | MoverShape::Box { center, .. } => center,
        }
    }

    /// Area, m² (a box's corners rounded).
    pub fn area(&self) -> f32 {
        match *self {
            MoverShape::Capsule { a, b, radius } => Shape::Capsule { a, b, radius }.area(),
            MoverShape::Circle { center, radius } => Shape::Circle { center, radius }.area(),
            MoverShape::Box { half, radius, .. } => {
                4.0 * half.x * half.y - (4.0 - std::f32::consts::PI) * radius * radius
            }
        }
    }

    /// `(mass, rotational inertia about the centre of mass)` for an areal
    /// density in kg/m². A box's are those of its exact rounded outline: a
    /// cross of two rectangles plus four quarter discs.
    pub fn mass_properties(&self, density: f32) -> (f32, f32) {
        match *self {
            MoverShape::Capsule { a, b, radius } => Shape::Capsule { a, b, radius }.mass_properties(density),
            MoverShape::Circle { center, radius } => Shape::Circle { center, radius }.mass_properties(density),
            MoverShape::Box { half, radius: r, .. } => {
                use std::f32::consts::PI;
                let (hx, hy) = (half.x, half.y);
                let (cx, cy) = ((hx - r).max(0.0), (hy - r).max(0.0));
                // Full-width middle band: 2hx × 2cy.
                let a1 = 4.0 * hx * cy;
                let j1 = a1 * (4.0 * hx * hx + 4.0 * cy * cy) / 12.0;
                // Top and bottom bands between the corners: 2cx × r each,
                // centred at ±(cy + r/2).
                let a2 = 2.0 * cx * r;
                let off = cy + 0.5 * r;
                let j2 = 2.0 * (a2 * (4.0 * cx * cx + r * r) / 12.0 + a2 * off * off);
                // Four quarter discs about the core corners (±cx, ±cy):
                // each has J = πr⁴/8 about its corner; its centroid is
                // 4r/3π from the corner along both axes.
                let aq = 0.25 * PI * r * r;
                let k = 4.0 * r / (3.0 * PI);
                let jc = PI * r * r * r * r / 8.0 - aq * 2.0 * k * k;
                let (gx, gy) = (cx + k, cy + k);
                let j3 = 4.0 * (jc + aq * (gx * gx + gy * gy));
                let area = a1 + 2.0 * a2 + 4.0 * aq;
                (density * area, density * (j1 + j2 + j3))
            }
        }
    }

    fn is_finite(&self) -> bool {
        match *self {
            MoverShape::Capsule { a, b, .. } => a.is_finite() && b.is_finite(),
            MoverShape::Circle { center, .. } => center.is_finite(),
            MoverShape::Box { center, half, angle, .. } => center.is_finite() && half.is_finite() && angle.is_finite(),
        }
    }
}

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
    pub shape: MoverShape,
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
    /// Core segment endpoints relative to the centre of mass, body frame
    /// (bars and balls).
    pub p0: Vec2,
    pub p1: Vec2,
    pub radius: f32,
    pub is_circle: bool,
    /// A box: its core rectangle's half extents and its x axis in the body
    /// frame (the centre of mass is its centre).
    pub is_box: bool,
    pub he: Vec2,
    pub ax: Vec2,
    /// Largest distance from the centre of mass to the surface.
    pub extent: f32,
    /// Hinge: pivot relative to the centre of mass, body frame.
    pub pin: Vec2,
    /// Hinge: see [`crate::model::far_anchor`].
    pub far_pin: bool,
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
            let pts_ok = d.shape.is_finite()
                && match d.shape {
                    MoverShape::Box { half, radius, .. } => half.x >= radius && half.y >= radius,
                    _ => true,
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
            let (mut p0, mut p1, mut is_circle) = (Vec2::ZERO, Vec2::ZERO, true);
            let (mut is_box, mut he, mut ax) = (false, Vec2::ZERO, Vec2::new(1.0, 0.0));
            match d.shape {
                MoverShape::Capsule { a, b, .. } if a.distance(b) > 1e-6 => {
                    (p0, p1, is_circle) = (a - com, b - com, false);
                }
                MoverShape::Box { half, angle, .. } => {
                    let core = Vec2::new(half.x - r, half.y - r);
                    let (sin, cos) = angle.sin_cos();
                    let u = Vec2::new(cos, sin);
                    if core.x > FLAT_CORE && core.y > FLAT_CORE {
                        (is_box, he, ax, is_circle) = (true, core, u, false);
                    } else if core.x > FLAT_CORE {
                        (p0, p1, is_circle) = (u * -core.x, u * core.x, false);
                    } else if core.y > FLAT_CORE {
                        (p0, p1, is_circle) = (u.perp() * -core.y, u.perp() * core.y, false);
                    }
                }
                _ => {}
            }
            let extent = if is_box { he.length() } else { p0.length().max(p1.length()) } + r;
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
                let inertia = hinged_inertia(mass, inertia, pin);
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
                is_box,
                he,
                ax,
                extent,
                pin,
                far_pin: kind == Kind::Hinge && far_anchor(0.0, 0.0, inv_mass, inv_inertia, Vec2::ZERO, pin),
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
    pub fn push(&mut self, c: PairCand) {
        if self.len < self.items.len() {
            self.items[self.len] = c;
            self.len += 1;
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

/// A body's world core: `q0`–`q1` (equal for circles) thickened by `r`;
/// or, when `boxed`, the rectangle about `c` with unit x axis `ax` and half
/// extents `he` thickened by `r` (then `q0`, `q1` are the corners of its
/// axis-aligned bounding box, for the broad phase only).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Core {
    pub q0: Vec2,
    pub q1: Vec2,
    pub r: f32,
    pub circle: bool,
    pub boxed: bool,
    pub c: Vec2,
    pub ax: Vec2,
    pub he: Vec2,
}

impl Core {
    /// A bar or ball core.
    #[inline]
    pub fn segment(q0: Vec2, q1: Vec2, r: f32, circle: bool) -> Core {
        Core {
            q0,
            q1,
            r,
            circle,
            boxed: false,
            c: q0,
            ax: Vec2::new(1.0, 0.0),
            he: Vec2::ZERO,
        }
    }

    /// A box core.
    #[inline]
    pub fn rect(c: Vec2, ax: Vec2, he: Vec2, r: f32) -> Core {
        let ext = Vec2::new(ax.x.abs() * he.x + ax.y.abs() * he.y, ax.y.abs() * he.x + ax.x.abs() * he.y);
        Core {
            q0: c - ext,
            q1: c + ext,
            r,
            circle: false,
            boxed: true,
            c,
            ax,
            he,
        }
    }
}

/// True if segments `a0a1` and `b0b1` properly cross.
#[inline]
fn segments_cross(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> bool {
    let da = a1 - a0;
    let db = b1 - b0;
    let s0 = da.cross(b0 - a0);
    let s1 = da.cross(b1 - a0);
    let t0 = db.cross(a0 - b0);
    let t1 = db.cross(a1 - b0);
    ((s0 > 0.0 && s1 < 0.0) || (s0 < 0.0 && s1 > 0.0)) && ((t0 > 0.0 && t1 < 0.0) || (t0 < 0.0 && t1 > 0.0))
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
///
/// Boxes, and bars whose cores cross (where every endpoint can be far from
/// the other bar however deep the overlap), go through the polygon narrow
/// phase in [`crate::poly`].
pub(crate) fn collide_cores(a: &Core, b: &Core, margin: f32, out: &mut PairBuf) {
    out.len = 0;
    if a.boxed || b.boxed {
        if a.circle {
            collide_ball_box(a, b, true, margin, out);
        } else if b.circle {
            collide_ball_box(b, a, false, margin, out);
        } else {
            collide_polys(&Poly::of(a), &Poly::of(b), margin, out);
        }
        return;
    }
    if !a.circle && !b.circle && segments_cross(a.q0, a.q1, b.q0, b.q1) {
        collide_polys(&Poly::of(a), &Poly::of(b), margin, out);
        return;
    }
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
    if c.boxed {
        return ray_box(o, d, c, tmax);
    }
    crate::terrain::ray_capsule(o, d, c.q0, c.q1, c.r, tmax)
}
