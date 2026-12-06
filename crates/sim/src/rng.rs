//! Tiny deterministic random numbers. No dependency, no global state: every
//! value is a pure function of the seed (and, for [`hash3`], its inputs).

/// SplitMix64 finaliser: a high-quality 64-bit mix.
#[inline]
pub(crate) fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Hash of three words, used for stateless per-(tick, input) sensor noise.
#[inline]
pub(crate) fn hash3(a: u64, b: u64, c: u64) -> u64 {
    mix64(mix64(mix64(a ^ 0x9E37_79B9_7F4A_7C15) ^ b) ^ c)
}

/// Maps 64 random bits to a uniform `f32` in [-1, 1).
#[inline]
pub(crate) fn unit_signed(bits: u64) -> f32 {
    // 24 high bits -> [0, 1) exactly representable in f32.
    let u = (bits >> 40) as f32 * (1.0 / (1u64 << 24) as f32);
    2.0 * u - 1.0
}

/// SplitMix64 stream.
#[derive(Clone, Debug)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    /// Uniform in [-1, 1).
    #[inline]
    pub(crate) fn signed(&mut self) -> f32 {
        unit_signed(self.next_u64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_is_in_range_and_spread() {
        let mut r = SplitMix64::new(42);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for _ in 0..10_000 {
            let v = r.signed();
            assert!((-1.0..1.0).contains(&v));
            lo = lo.min(v);
            hi = hi.max(v);
        }
        assert!(lo < -0.99 && hi > 0.99);
    }
}
