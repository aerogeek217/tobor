//! Narrow phase for boxes and for crossing bars: rounded convex polygons.
//!
//! A rounded box is the Minkowski sum of its *core* rectangle (its size less
//! the corner rounding on every side) and a disc of the rounding radius, just
//! as a capsule is a segment plus a disc. Two such shapes collide through
//! their cores, as in Box2D v3: the separating-axis test on the core edges
//! (a bar is a two-sided polygon of two vertices) picks a reference edge;
//! while the cores are apart and the closest features are two corners, one
//! point between the corners; otherwise the incident edge is clipped to the
//! reference edge's side planes, giving up to two points. Because the
//! separation comes from the axis test, it stays correct however deep the
//! overlap (a bar driven right through a box or across another bar still
//! gets a contact that pushes it out the shortest way).
//!
//! A ball against a box is a point against the core rectangle: outside, the
//! closest point; inside, out through the nearest side.

use crate::math::Vec2;
use crate::movers::{Core, PairBuf, PairCand};

/// Box2D's linear slop: separations below `0.1 ×` this count as overlap
/// (so a corner-to-corner normal is always well defined).
const LINEAR_SLOP: f32 = 0.005;

/// Warm-start key ranges (disjoint from `collide_cores`' 0..=3).
const KEY_CLIP: u32 = 8;
const KEY_CORNERS: u32 = 8 + 128;
const KEY_BALL: u32 = 8 + 256;

/// A convex core polygon (2 vertices for a bar, 4 for a box,
/// counter-clockwise) with outward edge normals: edge `i` runs from `v[i]`
/// to `v[i + 1]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Poly {
    pub v: [Vec2; 4],
    pub n: [Vec2; 4],
    pub count: usize,
    pub r: f32,
}

impl Poly {
    /// From a bar or box core (not a circle).
    #[inline]
    pub fn of(c: &Core) -> Poly {
        if c.boxed {
            let ay = c.ax.perp();
            let ex = c.ax * c.he.x;
            let ey = ay * c.he.y;
            Poly {
                v: [c.c + ex + ey, c.c - ex + ey, c.c - ex - ey, c.c + ex - ey],
                n: [ay, -c.ax, -ay, c.ax],
                count: 4,
                r: c.r,
            }
        } else {
            let u = (c.q1 - c.q0).normalize_or_zero();
            let n = u.right_perp();
            Poly {
                v: [c.q0, c.q1, c.q1, c.q1],
                n: [n, -n, n, n],
                count: 2,
                r: c.r,
            }
        }
    }
}

#[inline]
fn next(i: usize, count: usize) -> usize {
    if i + 1 < count { i + 1 } else { 0 }
}

/// The edge of `p1` along whose normal `p2`'s vertices are farthest out,
/// and that separation (negative = the cores overlap along every axis).
#[inline]
fn max_separation(p1: &Poly, p2: &Poly) -> (usize, f32) {
    let mut best = 0;
    let mut best_sep = f32::NEG_INFINITY;
    for i in 0..p1.count {
        let n = p1.n[i];
        let v1 = p1.v[i];
        let mut si = f32::INFINITY;
        for j in 0..p2.count {
            si = si.min(n.dot(p2.v[j] - v1));
        }
        if si > best_sep {
            best_sep = si;
            best = i;
        }
    }
    (best, best_sep)
}

/// Closest points of segments `p1q1` and `p2q2`: `(c1, c2, f1, f2, d²)`
/// with `c1 = p1 + f1 (q1 − p1)` (Box2D's `b2SegmentDistance`).
#[inline]
fn segment_distance(p1: Vec2, q1: Vec2, p2: Vec2, q2: Vec2) -> (Vec2, Vec2, f32, f32, f32) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let dd1 = d1.dot(d1);
    let dd2 = d2.dot(d2);
    let rd1 = r.dot(d1);
    let rd2 = r.dot(d2);
    let eps2 = 1e-12;
    let (f1, f2);
    if dd1 < eps2 || dd2 < eps2 {
        if dd1 >= eps2 {
            f1 = (-rd1 / dd1).clamp(0.0, 1.0);
            f2 = 0.0;
        } else if dd2 >= eps2 {
            f1 = 0.0;
            f2 = (rd2 / dd2).clamp(0.0, 1.0);
        } else {
            f1 = 0.0;
            f2 = 0.0;
        }
    } else {
        let d12 = d1.dot(d2);
        let denom = dd1 * dd2 - d12 * d12;
        let mut a = 0.0;
        if denom != 0.0 {
            a = ((d12 * rd2 - rd1 * dd2) / denom).clamp(0.0, 1.0);
        }
        let mut b = (d12 * a + rd2) / dd2;
        if b < 0.0 {
            b = 0.0;
            a = (-rd1 / dd1).clamp(0.0, 1.0);
        } else if b > 1.0 {
            b = 1.0;
            a = ((d12 - rd1) / dd1).clamp(0.0, 1.0);
        }
        f1 = a;
        f2 = b;
    }
    let c1 = p1 + d1 * f1;
    let c2 = p2 + d2 * f2;
    (c1, c2, f1, f2, (c1 - c2).length_squared())
}

/// Contact candidates between two rounded core polygons (bars or boxes)
/// whose separation is at most `margin`; normals point from `b` to `a`.
pub(crate) fn collide_polys(a: &Poly, b: &Poly, margin: f32, out: &mut PairBuf) {
    out.len = 0;
    let rr = a.r + b.r;
    let (ea, sa) = max_separation(a, b);
    let (eb, sb) = max_separation(b, a);
    if !(sa <= margin + rr && sb <= margin + rr) {
        return;
    }
    // Reference edge on `b` when its axis separates clearly more.
    let flip = sb > sa + 0.1 * LINEAR_SLOP;
    let (mut ia, mut ib) = (ea, eb);
    if flip {
        let dir = b.n[eb];
        let mut lo = f32::INFINITY;
        for i in 0..a.count {
            let d = dir.dot(a.n[i]);
            if d < lo {
                lo = d;
                ia = i;
            }
        }
    } else {
        let dir = a.n[ea];
        let mut lo = f32::INFINITY;
        for i in 0..b.count {
            let d = dir.dot(b.n[i]);
            if d < lo {
                lo = d;
                ib = i;
            }
        }
    }
    if sa.max(sb) > 0.1 * LINEAR_SLOP {
        // Cores apart: corner against corner, or an edge region.
        let (a1, a2) = (a.v[ia], a.v[next(ia, a.count)]);
        let (b1, b2) = (b.v[ib], b.v[next(ib, b.count)]);
        let (c1, c2, f1, f2, d2) = segment_distance(a1, a2, b1, b2);
        let end1 = f1 == 0.0 || f1 == 1.0;
        let end2 = f2 == 0.0 || f2 == 1.0;
        if end1 && end2 {
            let d = d2.sqrt();
            if !(d - rr <= margin) || !(d > 0.0) {
                return;
            }
            let va = if f1 == 0.0 { ia } else { next(ia, a.count) };
            let vb = if f2 == 0.0 { ib } else { next(ib, b.count) };
            out.push(PairCand {
                pa: c1,
                pb: c2,
                n: (c1 - c2) * (1.0 / d),
                sep: d - rr,
                key: KEY_CORNERS + ((va as u32) << 3) + vb as u32,
            });
            return;
        }
    }
    clip(a, b, ia, ib, flip, rr, margin, out);
}

/// Clips the incident edge to the reference edge (Box2D's
/// `b2ClipPolygons`), keeping points within `margin`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn clip(a: &Poly, b: &Poly, ia: usize, ib: usize, flip: bool, rr: f32, margin: f32, out: &mut PairBuf) {
    let (rp, ip, ir, ii) = if flip { (b, a, ib, ia) } else { (a, b, ia, ib) };
    let ir2 = next(ir, rp.count);
    let ii2 = next(ii, ip.count);
    let n = rp.n[ir];
    let v11 = rp.v[ir];
    let v12 = rp.v[ir2];
    let v21 = ip.v[ii];
    let v22 = ip.v[ii2];
    let t = n.perp();
    let upper1 = (v12 - v11).dot(t);
    // The incident edge runs against the tangent (counter-clockwise
    // winding), so v22 is its lower end.
    let upper2 = (v21 - v11).dot(t);
    let lower2 = (v22 - v11).dot(t);
    let span = upper2 - lower2;
    let lerp = |s: f32| v22 + (v21 - v22) * s.clamp(0.0, 1.0);
    let v_lower = if lower2 < 0.0 && span > 1e-9 { lerp(-lower2 / span) } else { v22 };
    let v_upper = if upper2 > upper1 && span > 1e-9 { lerp((upper1 - lower2) / span) } else { v21 };
    let fbit = (flip as u32) << 6;
    for (vi, key) in [
        (v_lower, KEY_CLIP + fbit + ((ir as u32) << 3) + ii2 as u32),
        (v_upper, KEY_CLIP + fbit + ((ir2 as u32) << 3) + ii as u32),
    ] {
        let s = (vi - v11).dot(n);
        let sep = s - rr;
        if !(sep <= margin) {
            continue;
        }
        let vr = vi - n * s;
        let c = if flip {
            // Reference on `b`: its normal already points towards `a`.
            PairCand {
                pa: vi,
                pb: vr,
                n,
                sep,
                key,
            }
        } else {
            PairCand {
                pa: vr,
                pb: vi,
                n: -n,
                sep,
                key,
            }
        };
        out.push(c);
    }
}

/// Point `p` against a box core (centre `c`, unit axis `ax`, half extents
/// `he`): `(closest point on the core, unit normal from the core towards
/// p, signed distance (negative inside), feature code)`. Inside, the point
/// leaves through the nearest side.
#[inline]
pub(crate) fn point_box(p: Vec2, c: Vec2, ax: Vec2, he: Vec2) -> (Vec2, Vec2, f32, u32) {
    let ay = ax.perp();
    let rel = p - c;
    let lx = rel.dot(ax);
    let ly = rel.dot(ay);
    let cx = lx.clamp(-he.x, he.x);
    let cy = ly.clamp(-he.y, he.y);
    let code = |x: f32, y: f32| -> u32 {
        let kx = if x >= he.x { 2 } else if x <= -he.x { 0 } else { 1 };
        let ky = if y >= he.y { 2 } else if y <= -he.y { 0 } else { 1 };
        kx * 3 + ky
    };
    if !(cx == lx && cy == ly) {
        let q = c + ax * cx + ay * cy;
        let u = p - q;
        let d2 = u.length_squared();
        if d2 > 1e-14 {
            let d = d2.sqrt();
            return (q, u * (1.0 / d), d, code(cx, cy));
        }
    }
    // Inside (or on the outline): out through the nearest side.
    let dx = he.x - lx.abs();
    let dy = he.y - ly.abs();
    if dx <= dy {
        let s = if lx >= 0.0 { 1.0 } else { -1.0 };
        let q = c + ax * (s * he.x) + ay * cy;
        (q, ax * s, -dx.max(0.0), code(s * he.x, 0.0))
    } else {
        let s = if ly >= 0.0 { 1.0 } else { -1.0 };
        let q = c + ax * cx + ay * (s * he.y);
        (q, ay * s, -dy.max(0.0), code(0.0, s * he.y))
    }
}

/// A ball (`ball` is a circle core) against a box core; `ball_is_a` says
/// which side of the pair the ball is.
#[inline]
pub(crate) fn collide_ball_box(ball: &Core, bx: &Core, ball_is_a: bool, margin: f32, out: &mut PairBuf) {
    out.len = 0;
    let rr = ball.r + bx.r;
    let p = ball.q0;
    let (q, n, d, code) = point_box(p, bx.c, bx.ax, bx.he);
    let sep = d - rr;
    if !(sep <= margin) {
        return;
    }
    let key = KEY_BALL + code;
    out.push(if ball_is_a {
        PairCand {
            pa: p,
            pb: q,
            n,
            sep,
            key,
        }
    } else {
        PairCand {
            pa: q,
            pb: p,
            n: -n,
            sep,
            key,
        }
    });
}

/// Ray (unit `d`) against a rounded box core: first hit in `[0, tmax]`, 0
/// if the origin is inside.
#[inline]
pub(crate) fn ray_box(o: Vec2, d: Vec2, c: &Core, tmax: f32) -> Option<f32> {
    let (_, _, dist, _) = point_box(o, c.c, c.ax, c.he);
    if dist <= c.r {
        return Some(0.0);
    }
    let ay = c.ax.perp();
    let rel = o - c.c;
    let lo = Vec2::new(rel.dot(c.ax), rel.dot(ay));
    let ld = Vec2::new(d.dot(c.ax), d.dot(ay));
    let (hx, hy, r) = (c.he.x, c.he.y, c.r);
    let mut best = f32::INFINITY;
    for (ex, ey) in [(hx + r, hy), (hx, hy + r)] {
        if let Some(t) = ray_rect(lo, ld, ex, ey) {
            best = best.min(t);
        }
    }
    for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let m = lo - Vec2::new(sx * hx, sy * hy);
        let b = m.dot(ld);
        let cq = m.dot(m) - r * r;
        if b > 0.0 {
            continue;
        }
        let disc = b * b - cq;
        if disc < 0.0 {
            continue;
        }
        let t = (-b - disc.sqrt()).max(0.0);
        best = best.min(t);
    }
    if best <= tmax { Some(best) } else { None }
}

/// Entry distance of a ray from outside into the centred rectangle
/// `[−ex, ex] × [−ey, ey]`.
#[inline]
fn ray_rect(o: Vec2, d: Vec2, ex: f32, ey: f32) -> Option<f32> {
    let mut t0 = 0.0f32;
    let mut t1 = f32::INFINITY;
    for (oc, dc, e) in [(o.x, d.x, ex), (o.y, d.y, ey)] {
        if dc.abs() < 1e-12 {
            if oc < -e || oc > e {
                return None;
            }
        } else {
            let inv = 1.0 / dc;
            let (mut a, mut b) = ((-e - oc) * inv, (e - oc) * inv);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some(t0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(c: Vec2, angle: f32, he: Vec2, r: f32) -> Core {
        Core {
            q0: c,
            q1: c,
            r,
            circle: false,
            boxed: true,
            c,
            ax: Vec2::new(angle.cos(), angle.sin()),
            he,
        }
    }

    fn bar(a: Vec2, b: Vec2, r: f32) -> Core {
        Core {
            q0: a,
            q1: b,
            r,
            circle: false,
            boxed: false,
            c: (a + b) * 0.5,
            ax: Vec2::new(1.0, 0.0),
            he: Vec2::ZERO,
        }
    }

    #[test]
    fn box_on_box_has_two_points() {
        let lower = bx(Vec2::new(0.0, 0.0), 0.0, Vec2::new(0.9, 0.4), 0.1);
        let upper = bx(Vec2::new(0.2, 1.0), 0.0, Vec2::new(0.4, 0.4), 0.1);
        let mut out = PairBuf::new();
        collide_polys(&Poly::of(&upper), &Poly::of(&lower), 0.01, &mut out);
        assert_eq!(out.len, 2);
        for c in &out.items[..2] {
            assert!((c.n - Vec2::new(0.0, 1.0)).length() < 1e-6, "{:?}", c.n);
            assert!(c.sep.abs() < 1e-5, "{}", c.sep);
        }
    }

    #[test]
    fn crossed_bars_push_apart_the_short_way() {
        let a = bar(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0), 0.05);
        let b = bar(Vec2::new(-0.5, -0.3), Vec2::new(0.5, 0.7), 0.05);
        let mut out = PairBuf::new();
        collide_polys(&Poly::of(&b), &Poly::of(&a), 0.01, &mut out);
        assert!(out.len >= 1);
        let deep = out.items[..out.len].iter().fold(f32::INFINITY, |m, c| m.min(c.sep));
        assert!((deep + 0.4).abs() < 1e-4, "{deep}");
    }

    #[test]
    fn rays_hit_rounded_boxes() {
        let c = bx(Vec2::new(0.0, 0.0), 0.0, Vec2::new(1.0, 0.5), 0.1);
        let t = ray_box(Vec2::new(-3.0, 0.0), Vec2::new(1.0, 0.0), &c, 10.0).unwrap();
        assert!((t - 1.9).abs() < 1e-5, "{t}");
        let s = std::f32::consts::FRAC_1_SQRT_2;
        // Towards the rounded corner along the diagonal.
        let o = Vec2::new(3.0, 2.5);
        let t = ray_box(o, Vec2::new(-s, -s), &c, 10.0).unwrap();
        let want = (o - Vec2::new(1.0, 0.5)).length() - 0.1;
        assert!((t - want).abs() < 1e-4, "{t} vs {want}");
        assert_eq!(ray_box(Vec2::new(0.5, 0.2), Vec2::new(1.0, 0.0), &c, 1.0), Some(0.0));
        assert_eq!(ray_box(Vec2::new(-3.0, 2.0), Vec2::new(1.0, 0.0), &c, 10.0), None);
    }
}
