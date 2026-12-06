//! Small, dependency-free, deterministic random number generation.
//!
//! Two pieces:
//! - [`SplitMix64`], a sequential generator used for things like parameter
//!   initialisation.
//! - [`fill_normal`], a *counter-based* Gaussian source: element `j` of the
//!   stream for key `k` is a pure function of `(k, j)`. This is what lets the
//!   evolution strategy regenerate any candidate's noise on demand, from any
//!   thread, in any order, without storing a population × dim matrix.
//!
//! Everything here is integer hashing plus `ln`, `sqrt`, `sin` and `cos` from
//! the platform's libm, so results are bit-identical across runs on one
//! platform/toolchain. (libm transcendental functions are not guaranteed to be
//! correctly rounded, so a different OS or C runtime could differ in the last
//! bit; checkpoints are still loadable, they just would not continue
//! bit-identically.)

/// The SplitMix64 finaliser: a high-quality 64-bit bijective mixer.
#[inline(always)]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// Derives a stream key from a tuple of integers (order-sensitive).
#[inline]
pub fn derive_key(parts: &[u64]) -> u64 {
    let mut h = 0x243f_6a88_85a3_08d3u64; // pi digits
    for &p in parts {
        h = mix64(h ^ mix64(p.wrapping_add(GOLDEN)));
    }
    h
}

/// Sequential SplitMix64 generator (Steele, Lea & Flood 2014).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN);
        mix64(self.state)
    }

    /// Uniform in `[0, 1)` with 24 bits of resolution.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform in `[0, n)`. `n` must be > 0. (Multiply-shift; the bias is
    /// below 2⁻³² for any realistic `n`.)
    #[inline]
    pub fn next_below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 32) * n as u64) >> 32) as usize
    }

    /// Standard normal sample (Box–Muller, one of the pair discarded).
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        box_muller(self.next_u64()).0
    }
}

/// Turns 64 random bits into two independent standard normals.
///
/// Uses 24 bits for each uniform. `u1 ∈ (0, 1]` so `ln` is finite; the largest
/// possible magnitude is √(2·ln 2²⁴) ≈ 5.77.
#[inline(always)]
fn box_muller(bits: u64) -> (f32, f32) {
    const INV_2_24: f32 = 1.0 / 16_777_216.0;
    let u1 = ((bits >> 40) as u32 + 1) as f32 * INV_2_24; // (0, 1]
    let u2 = ((bits & 0x00ff_ffff) as u32) as f32 * INV_2_24; // [0, 1)
    let r = (-2.0 * u1.ln()).sqrt();
    let (s, c) = (std::f32::consts::TAU * u2).sin_cos();
    (r * c, r * s)
}

/// One pair of normals for counter `pair` of stream `key`.
#[inline(always)]
fn normal_pair(key: u64, pair: u64) -> (f32, f32) {
    box_muller(mix64(key ^ pair.wrapping_mul(GOLDEN)))
}

/// Writes elements `start .. start + out.len()` of the standard-normal stream
/// identified by `key` into `out`. Element `j` depends only on `(key, j)`, so
/// any sub-range can be generated independently and gives the same values as
/// generating the whole stream.
pub fn fill_normal(key: u64, start: usize, out: &mut [f32]) {
    if out.is_empty() {
        return;
    }
    let mut i = 0;
    let mut j = start;
    if j % 2 == 1 {
        out[0] = normal_pair(key, (j / 2) as u64).1;
        i = 1;
        j += 1;
    }
    while i + 1 < out.len() {
        let (a, b) = normal_pair(key, (j / 2) as u64);
        out[i] = a;
        out[i + 1] = b;
        i += 2;
        j += 2;
    }
    if i < out.len() {
        out[i] = normal_pair(key, (j / 2) as u64).0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_normal_is_counter_based() {
        let key = derive_key(&[1, 2, 3]);
        let mut full = vec![0.0; 101];
        fill_normal(key, 0, &mut full);
        for start in [0usize, 1, 2, 7, 50, 99] {
            for len in [0usize, 1, 2, 3, 10] {
                if start + len > full.len() {
                    continue;
                }
                let mut part = vec![0.0; len];
                fill_normal(key, start, &mut part);
                assert_eq!(&part[..], &full[start..start + len]);
            }
        }
    }

    #[test]
    fn normals_have_unit_moments() {
        let mut v = vec![0.0f32; 200_000];
        fill_normal(derive_key(&[42]), 0, &mut v);
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
        let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
        let kurt = v.iter().map(|&x| (x as f64 - mean).powi(4)).sum::<f64>() / n / (var * var);
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.01, "var {var}");
        assert!((kurt - 3.0).abs() < 0.05, "kurtosis {kurt}");
        assert!(v.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn keys_differ() {
        assert_ne!(derive_key(&[1, 2]), derive_key(&[2, 1]));
        assert_ne!(derive_key(&[0]), derive_key(&[0, 0]));
        let mut a = SplitMix64::new(1);
        let mut b = SplitMix64::new(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }
}
