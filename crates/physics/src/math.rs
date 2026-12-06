//! Minimal 2D math: vectors and unit-complex rotations, `f32` throughout.
//!
//! Nothing here uses fused multiply-add or any platform intrinsic whose
//! result could depend on evaluation order, so results are bit-identical for
//! a given binary.

use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 2D point or vector (metres, +y up).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn dot(self, o: Vec2) -> f32 {
        self.x * o.x + self.y * o.y
    }

    /// z component of the 3D cross product.
    #[inline]
    pub fn cross(self, o: Vec2) -> f32 {
        self.x * o.y - self.y * o.x
    }

    /// Counter-clockwise perpendicular `(-y, x)`.
    #[inline]
    pub fn perp(self) -> Vec2 {
        Vec2::new(-self.y, self.x)
    }

    /// Clockwise perpendicular `(y, -x)`.
    #[inline]
    pub fn right_perp(self) -> Vec2 {
        Vec2::new(self.y, -self.x)
    }

    #[inline]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    #[inline]
    pub fn distance(self, o: Vec2) -> f32 {
        (self - o).length()
    }

    /// Unit vector in the same direction, or zero for (near-)zero or
    /// non-finite input.
    #[inline]
    pub fn normalize_or_zero(self) -> Vec2 {
        let l = self.length();
        if l > 1e-20 && l.is_finite() {
            self * (1.0 / l)
        } else {
            Vec2::ZERO
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    #[inline]
    pub fn min(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x.min(o.x), self.y.min(o.y))
    }

    #[inline]
    pub fn max(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x.max(o.x), self.y.max(o.y))
    }
}

/// `s × v` for a scalar (z-axis) `s`: `(-s·v.y, s·v.x)`.
#[inline]
pub fn cross_sv(s: f32, v: Vec2) -> Vec2 {
    Vec2::new(-s * v.y, s * v.x)
}

impl Add for Vec2 {
    type Output = Vec2;
    #[inline]
    fn add(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x + o.x, self.y + o.y)
    }
}

impl Sub for Vec2 {
    type Output = Vec2;
    #[inline]
    fn sub(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x - o.x, self.y - o.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, s: f32) -> Vec2 {
        Vec2::new(self.x * s, self.y * s)
    }
}

impl Neg for Vec2 {
    type Output = Vec2;
    #[inline]
    fn neg(self) -> Vec2 {
        Vec2::new(-self.x, -self.y)
    }
}

impl AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, o: Vec2) {
        self.x += o.x;
        self.y += o.y;
    }
}

impl SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, o: Vec2) {
        self.x -= o.x;
        self.y -= o.y;
    }
}

impl MulAssign<f32> for Vec2 {
    #[inline]
    fn mul_assign(&mut self, s: f32) {
        self.x *= s;
        self.y *= s;
    }
}

/// A rotation as a unit complex number `(cos θ, sin θ)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rot {
    pub c: f32,
    pub s: f32,
}

impl Default for Rot {
    fn default() -> Self {
        Rot::IDENTITY
    }
}

impl Rot {
    pub const IDENTITY: Rot = Rot { c: 1.0, s: 0.0 };

    #[inline]
    pub fn from_angle(a: f32) -> Rot {
        let (s, c) = a.sin_cos();
        Rot { c, s }
    }

    /// The angle in (−π, π].
    #[inline]
    pub fn angle(self) -> f32 {
        self.s.atan2(self.c)
    }

    #[inline]
    pub fn rotate(self, v: Vec2) -> Vec2 {
        Vec2::new(self.c * v.x - self.s * v.y, self.s * v.x + self.c * v.y)
    }

    #[inline]
    pub fn inv_rotate(self, v: Vec2) -> Vec2 {
        Vec2::new(self.c * v.x + self.s * v.y, -self.s * v.x + self.c * v.y)
    }

    /// Composition: `self ∘ o` (apply `o`, then `self`).
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn mul(self, o: Rot) -> Rot {
        Rot {
            c: self.c * o.c - self.s * o.s,
            s: self.s * o.c + self.c * o.s,
        }
    }

    /// `self⁻¹ ∘ o`: the rotation of `o` relative to `self`.
    #[inline]
    pub fn inv_mul(self, o: Rot) -> Rot {
        Rot {
            c: self.c * o.c + self.s * o.s,
            s: self.c * o.s - self.s * o.c,
        }
    }

    /// Exact renormalisation (identity for degenerate input).
    #[inline]
    pub fn normalize(self) -> Rot {
        let l2 = self.c * self.c + self.s * self.s;
        if l2 > 1e-30 && l2.is_finite() {
            let inv = 1.0 / l2.sqrt();
            Rot {
                c: self.c * inv,
                s: self.s * inv,
            }
        } else {
            Rot::IDENTITY
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.c.is_finite() && self.s.is_finite()
    }

    /// Rotates by the small angle `da` without trigonometry: third-order
    /// accurate (`tan` of the rotation matches `tan(da)` to O(da³)), followed
    /// by one Newton step towards unit length (exact to O(da⁸)). Used for
    /// sub-step integration where `|da|` ≲ 0.5.
    #[inline]
    pub(crate) fn integrate(self, da: f32) -> Rot {
        if !(da.abs() <= 0.5) {
            // Rare (huge ω·h or garbage): exact and always unit length.
            let da = if da.is_finite() { da } else { 0.0 };
            return Rot::from_angle(da).mul(self).normalize();
        }
        let x2 = da * da;
        let c = 1.0 - 0.5 * x2;
        let s = da * (1.0 - x2 * (1.0 / 6.0));
        let r = Rot {
            c: self.c * c - self.s * s,
            s: self.s * c + self.c * s,
        };
        let k = 1.5 - 0.5 * (r.c * r.c + r.s * r.s);
        Rot {
            c: r.c * k,
            s: r.s * k,
        }
    }
}

/// `x` limited to `[lo, hi]`. Unlike `f32::clamp` it never panics (NaN
/// bounds are ignored), so solver code stays panic-free on garbage.
#[inline]
pub(crate) fn clampf(x: f32, lo: f32, hi: f32) -> f32 {
    // Comparisons compile to single maxss/minss (std's NaN-aware min/max
    // need ~6 instructions each). NaN input passes through; nothing panics.
    let y = if x < lo { lo } else { x };
    if y > hi { hi } else { y }
}

/// `max(x, 0)` as a single instruction (NaN → 0, never panics).
#[inline]
pub(crate) fn max0(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

/// Wraps an angle to (−π, π].
#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    if a > PI || a <= -PI {
        let r = a - TAU * (a / TAU).round();
        if r <= -PI {
            r + TAU
        } else if r > PI {
            r - TAU
        } else {
            r
        }
    } else {
        a
    }
}

/// Distance from `p` to the segment `ab`, and the parameter of the closest
/// point in [0, 1].
#[inline]
pub fn point_segment(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 > 0.0 {
        ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((a + ab * t).distance(p), t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integrate_tracks_exact_rotation() {
        for &da in &[0.0f32, 0.01, 0.05, 0.2, -0.3, 0.5] {
            let r = Rot::IDENTITY.integrate(da);
            assert!((r.angle() - da).abs() < 3e-3 * da.abs().max(1e-6) + 1e-6, "{da} {}", r.angle());
            assert!((r.c * r.c + r.s * r.s - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn wrap() {
        use std::f32::consts::PI;
        assert_eq!(wrap_angle(0.5), 0.5);
        assert!((wrap_angle(3.0 * PI + 0.1) - (-PI + 0.1)).abs() < 1e-5);
        assert!((wrap_angle(-7.0) - (-7.0 + 2.0 * PI)).abs() < 1e-5);
        let w = wrap_angle(1.0e4);
        assert!(w > -PI && w <= PI);
    }
}
