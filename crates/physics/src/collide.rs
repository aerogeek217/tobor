//! Narrow phase: contact candidates between one body (a capsule or circle,
//! i.e. a core segment or point thickened by a radius) and the terrain
//! features near it.
//!
//! Between two rounded segments the closest points always pair a segment
//! endpoint with the other segment. With the terrain split into faces and
//! convex vertex caps (see [`crate::terrain`]) that gives, per body:
//! - each core endpoint (capsule) or the centre (circle) against each
//!   face whose region contains it: normal perpendicular to the face;
//! - each vertex cap against the closest point of the body's core segment,
//!   if the direction lies in the cap's wedge.
//!
//! The *anchor* of a contact is that point on the body's core (endpoint,
//! centre or closest interior point); the contact point on the body's
//! surface is `anchor − normal · radius`. Each candidate carries a feature
//! key that persists between steps for warm starting.

use crate::MAX_CONTACTS_PER_BODY;
use crate::math::Vec2;
use crate::terrain::{Face, Terrain, VERTEX_BIT, Vertex};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cand {
    pub anchor: Vec2,
    /// Unit normal from the terrain towards the body.
    pub n: Vec2,
    /// Surface separation (negative = overlap).
    pub sep: f32,
    pub key: u32,
}

/// Up to `MAX_CONTACTS_PER_BODY` candidates; when full, the shallowest is
/// replaced by a deeper one.
pub(crate) struct CandBuf {
    pub items: [Cand; MAX_CONTACTS_PER_BODY],
    pub len: usize,
}

impl CandBuf {
    #[inline]
    pub fn new() -> Self {
        CandBuf {
            items: [Cand::default(); MAX_CONTACTS_PER_BODY],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, c: Cand) {
        if self.len < MAX_CONTACTS_PER_BODY {
            self.items[self.len] = c;
            self.len += 1;
        } else {
            let mut worst = 0;
            for k in 1..MAX_CONTACTS_PER_BODY {
                if self.items[k].sep > self.items[worst].sep {
                    worst = k;
                }
            }
            if c.sep < self.items[worst].sep {
                self.items[worst] = c;
            }
        }
    }
}

#[inline]
fn face_key(f: u32, pf: u32) -> u32 {
    (f << 3) | pf
}

#[inline]
fn vert_key(v: u32, pf: u32) -> u32 {
    (v << 3) | 4 | pf
}

/// Collects contact candidates for a body whose world core is `q0`–`q1`
/// (equal for circles) with radius `r`, keeping those whose separation is
/// at most `margin`.
#[inline]
pub(crate) fn collide_body(t: &Terrain, q0: Vec2, q1: Vec2, r: f32, circle: bool, margin: f32, out: &mut CandBuf) {
    let tr = t.radius;
    let reach = r + margin;
    let ext = Vec2::new(reach, reach);
    let lo = q0.min(q1) - ext;
    let hi = q0.max(q1) + ext;
    let rr = r + tr;
    t.for_each_in_box(lo, hi, |feat| {
        if feat & VERTEX_BIT == 0 {
            let f = &t.faces[feat as usize];
            if circle {
                face_point(f, feat, q0, 0, rr, margin, None, out);
            } else {
                capsule_face(f, feat, q0, q1, rr, margin, out);
            }
        } else {
            let vi = feat & !VERTEX_BIT;
            let v = &t.verts[vi as usize];
            let (p, pf) = if circle { (q0, 0) } else { closest_on_core(v.p, q0, q1) };
            vertex_point(v, vi, p, pf, rr, margin, out);
        }
    });
}

/// Point `q` against a face. `side` forces the normal's side (used when a
/// capsule straddles the face's centre line).
#[inline]
#[allow(clippy::too_many_arguments)]
fn face_point(f: &Face, fi: u32, q: Vec2, pf: u32, rr: f32, margin: f32, side: Option<f32>, out: &mut CandBuf) {
    let rel = q - f.a;
    let t = rel.dot(f.d);
    if t < f.t_lo || t > f.t_hi {
        return;
    }
    let h = rel.dot(f.n);
    let sgn = side.unwrap_or(if h >= 0.0 { 1.0 } else { -1.0 });
    let sep = h * sgn - rr;
    if sep > margin {
        return;
    }
    out.push(Cand {
        anchor: q,
        n: f.n * sgn,
        sep,
        key: face_key(fi, pf),
    });
}

#[inline]
fn capsule_face(f: &Face, fi: u32, q0: Vec2, q1: Vec2, rr: f32, margin: f32, out: &mut CandBuf) {
    let r0 = q0 - f.a;
    let r1 = q1 - f.a;
    let t0 = r0.dot(f.d);
    let t1 = r1.dot(f.d);
    let in0 = t0 >= f.t_lo && t0 <= f.t_hi;
    let in1 = t1 >= f.t_lo && t1 <= f.t_hi;
    if !in0 && !in1 {
        return;
    }
    let h0 = r0.dot(f.n);
    let h1 = r1.dot(f.n);
    // If the core crosses the face's centre line (only after deep overlap),
    // push both ends out on the side of the end that is further out.
    let side = if in0 && in1 && (h0 >= 0.0) != (h1 >= 0.0) {
        Some(if h0.abs() >= h1.abs() { h0.signum() } else { h1.signum() })
    } else {
        None
    };
    if in0 {
        face_point(f, fi, q0, 0, rr, margin, side, out);
    }
    if in1 {
        face_point(f, fi, q1, 1, rr, margin, side, out);
    }
}

/// Closest point on the core segment `q0q1` to `p`, with the part-feature
/// code: 0 = `q0`, 1 = `q1`, 2 = interior.
#[inline]
fn closest_on_core(p: Vec2, q0: Vec2, q1: Vec2) -> (Vec2, u32) {
    let e = q1 - q0;
    let l2 = e.length_squared();
    let s = if l2 > 0.0 { (p - q0).dot(e) / l2 } else { 0.0 };
    if s <= 0.0 {
        (q0, 0)
    } else if s >= 1.0 {
        (q1, 1)
    } else {
        (q0 + e * s, 2)
    }
}

#[inline]
fn vertex_point(v: &Vertex, vi: u32, p: Vec2, pf: u32, rr: f32, margin: f32, out: &mut CandBuf) {
    let u = p - v.p;
    let d2 = u.length_squared();
    let lim = rr + margin;
    if d2 > lim * lim || d2 < 1e-14 {
        return;
    }
    let d = d2.sqrt();
    if !v.owns(u, d) {
        return;
    }
    out.push(Cand {
        anchor: p,
        n: u * (1.0 / d),
        sep: d - rr,
        key: vert_key(vi, pf),
    });
}

/// Collects contact candidates for a box whose core rectangle has centre
/// `c`, unit x axis `ax` and half extents `he`, rounded by `r`: each core
/// corner against each face whose region holds it (if the core straddles
/// the face's centre line, all corners are pushed out on the side of the
/// box's centre), and each vertex cap against the closest point of the core
/// rectangle (or, if the cap's vertex is inside the core, out through the
/// nearest side), when that direction lies in the cap's wedge.
#[inline]
pub(crate) fn collide_box(t: &Terrain, c: Vec2, ax: Vec2, he: Vec2, r: f32, margin: f32, out: &mut CandBuf) {
    let ay = ax.perp();
    let ex = ax * he.x;
    let ey = ay * he.y;
    let v = [c + ex + ey, c - ex + ey, c - ex - ey, c + ex - ey];
    let reach = r + margin;
    let ext = Vec2::new(reach, reach);
    let lo = v[0].min(v[1]).min(v[2]).min(v[3]) - ext;
    let hi = v[0].max(v[1]).max(v[2]).max(v[3]) + ext;
    let rr = r + t.radius;
    t.for_each_in_box(lo, hi, |feat| {
        if feat & VERTEX_BIT == 0 {
            let f = &t.faces[feat as usize];
            let (mut pos, mut neg) = (false, false);
            for p in v {
                let h = (p - f.a).dot(f.n);
                pos |= h >= 0.0;
                neg |= h < 0.0;
            }
            let side = if pos && neg {
                Some(if (c - f.a).dot(f.n) >= 0.0 { 1.0 } else { -1.0 })
            } else {
                None
            };
            for (k, p) in v.into_iter().enumerate() {
                face_point(f, feat, p, k as u32, rr, margin, side, out);
            }
        } else {
            let vi = feat & !VERTEX_BIT;
            let vx = &t.verts[vi as usize];
            let (q, n, d, _) = crate::poly::point_box(vx.p, c, ax, he);
            let sep = d - rr;
            // From the terrain towards the body.
            let n = -n;
            if sep > margin || !vx.owns(n, 1.0) {
                return;
            }
            out.push(Cand {
                anchor: q,
                n,
                sep,
                key: vert_key(vi, 0),
            });
        }
    });
}
