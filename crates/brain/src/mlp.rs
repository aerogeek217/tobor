//! The policy network: a fully connected MLP over a flat `f32` parameter
//! vector.
//!
//! Parameter layout (fixed by [`BrainSnapshot::params`]): for each layer, input
//! side first, the weight matrix row-major `[out][in]`, then the bias vector
//! `[out]`. Every layer, including the last, computes `tanh(W · x + b)`.
//!
//! Performance notes (see `examples/brain_bench.rs`): each output is a dot product
//! of a contiguous weight row with the input, accumulated in eight independent
//! lanes so LLVM emits packed SIMD without needing fast-math; `tanh` is a
//! branch-free rational approximation applied over the whole layer, which also
//! vectorises. Both are plain IEEE arithmetic (Rust never contracts `a*b+c`
//! into FMA on its own), so results are deterministic and identical between
//! [`Mlp::forward`] and [`Mlp::forward_trace`], which share the same kernel.

use crate::BrainError;
use crate::rng::SplitMix64;
use tobor_model::{BrainSnapshot, BrainSpec, IoLayout};

/// Network shape and parameter offsets. Holds no parameters itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mlp {
    sizes: Vec<usize>,
    /// `offsets[l]` = index of layer `l`'s first weight; `offsets[n_layers]` =
    /// total parameter count.
    offsets: Vec<usize>,
    /// Widest hidden layer (0 if none).
    max_hidden: usize,
}

/// Reusable buffers for [`Mlp::forward`]. Create with [`Mlp::scratch`].
#[derive(Debug, Clone)]
pub struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Mlp {
    /// Shape from a brain spec and the robot's I/O sizes
    /// (`IoLayout::n_inputs` / `n_outputs`).
    pub fn new(spec: &BrainSpec, n_inputs: usize, n_outputs: usize) -> Self {
        Self::from_layer_sizes(&spec.layer_sizes(n_inputs, n_outputs))
    }

    /// Shape from explicit layer widths, input first, output last.
    ///
    /// # Panics
    /// If fewer than two sizes are given.
    pub fn from_layer_sizes(sizes: &[usize]) -> Self {
        assert!(sizes.len() >= 2, "an MLP needs at least an input and an output layer");
        let mut offsets = Vec::with_capacity(sizes.len());
        let mut off = 0;
        offsets.push(0);
        for w in sizes.windows(2) {
            off += w[0] * w[1] + w[1];
            offsets.push(off);
        }
        let max_hidden = sizes[1..sizes.len() - 1].iter().copied().max().unwrap_or(0);
        Self {
            sizes: sizes.to_vec(),
            offsets,
            max_hidden,
        }
    }

    /// Widths of every layer including input and output.
    pub fn layer_sizes(&self) -> &[usize] {
        &self.sizes
    }

    pub fn n_inputs(&self) -> usize {
        self.sizes[0]
    }

    pub fn n_outputs(&self) -> usize {
        *self.sizes.last().unwrap()
    }

    /// Number of weight layers (hidden layers + 1).
    pub fn n_layers(&self) -> usize {
        self.sizes.len() - 1
    }

    /// Length of the flat parameter vector; equals `BrainSpec::param_count`.
    pub fn param_count(&self) -> usize {
        *self.offsets.last().unwrap()
    }

    /// Total number of neurons including the inputs: the length of
    /// [`Mlp::forward_trace`]'s output.
    pub fn activation_count(&self) -> usize {
        self.sizes.iter().sum()
    }

    /// Weights (`[out][in]` row-major) and biases of weight layer `l`.
    pub fn layer_params<'p>(&self, params: &'p [f32], l: usize) -> (&'p [f32], &'p [f32]) {
        let (n_in, n_out) = (self.sizes[l], self.sizes[l + 1]);
        let start = self.offsets[l];
        let w_end = start + n_in * n_out;
        (&params[start..w_end], &params[w_end..w_end + n_out])
    }

    pub fn scratch(&self) -> Scratch {
        Scratch {
            a: vec![0.0; self.max_hidden],
            b: vec![0.0; self.max_hidden],
        }
    }

    /// Evaluates the network. Does not allocate.
    ///
    /// Outputs are always in `[-1, 1]` (a NaN pre-activation maps to −1, so a
    /// NaN observation can never produce a NaN action).
    ///
    /// # Panics
    /// If a slice length does not match the shape, or `scratch` came from a
    /// different shape.
    pub fn forward(&self, params: &[f32], input: &[f32], output: &mut [f32], scratch: &mut Scratch) {
        self.check(params, input);
        assert_eq!(output.len(), self.n_outputs(), "output length");
        let n = self.n_layers();
        if n == 1 {
            let (w, b) = self.layer_params(params, 0);
            layer(w, b, input, output);
            return;
        }
        assert!(scratch.a.len() >= self.max_hidden, "scratch from a different network");
        let Scratch { a, b } = scratch;
        let (mut src, mut dst) = (a, b);
        {
            let (w, bias) = self.layer_params(params, 0);
            layer(w, bias, input, &mut src[..self.sizes[1]]);
        }
        for l in 1..n - 1 {
            let (w, bias) = self.layer_params(params, l);
            layer(w, bias, &src[..self.sizes[l]], &mut dst[..self.sizes[l + 1]]);
            std::mem::swap(&mut src, &mut dst);
        }
        let (w, bias) = self.layer_params(params, n - 1);
        layer(w, bias, &src[..self.sizes[n - 1]], output);
    }

    /// Like [`Mlp::forward`], but writes every activation in layer order: a
    /// copy of the input, then each hidden layer, then the outputs.
    /// `activations.len() == activation_count()`; the output block is
    /// bit-identical to what `forward` produces.
    pub fn forward_trace(&self, params: &[f32], input: &[f32], activations: &mut [f32]) {
        self.check(params, input);
        assert_eq!(activations.len(), self.activation_count(), "activations length");
        activations[..self.sizes[0]].copy_from_slice(input);
        let mut start = 0;
        for l in 0..self.n_layers() {
            let (n_in, n_out) = (self.sizes[l], self.sizes[l + 1]);
            let (done, rest) = activations.split_at_mut(start + n_in);
            let (w, b) = self.layer_params(params, l);
            layer(w, b, &done[start..], &mut rest[..n_out]);
            start += n_in;
        }
    }

    /// Like [`Mlp::forward_trace`], but the last layer is linear (`W · x + b`,
    /// no tanh): the shape of a value estimator. Hidden layers are exactly
    /// those of `forward_trace`.
    pub fn forward_trace_linear(&self, params: &[f32], input: &[f32], activations: &mut [f32]) {
        self.check(params, input);
        assert_eq!(activations.len(), self.activation_count(), "activations length");
        activations[..self.sizes[0]].copy_from_slice(input);
        let mut start = 0;
        let last = self.n_layers() - 1;
        for l in 0..self.n_layers() {
            let (n_in, n_out) = (self.sizes[l], self.sizes[l + 1]);
            let (done, rest) = activations.split_at_mut(start + n_in);
            let (w, b) = self.layer_params(params, l);
            if l == last {
                affine(w, b, &done[start..], &mut rest[..n_out]);
            } else {
                layer(w, b, &done[start..], &mut rest[..n_out]);
            }
            start += n_in;
        }
    }

    /// Index of weight layer `l`'s first parameter in the flat vector.
    pub fn layer_offset(&self, l: usize) -> usize {
        self.offsets[l]
    }

    /// Like [`Mlp::init_params`], with the output layer's weights scaled by
    /// `out_scale` instead of 0.5 (and a different stream for `seed`).
    pub fn init_params_scaled(&self, seed: u64, out_scale: f32) -> Vec<f32> {
        let mut rng = SplitMix64::new(crate::rng::derive_key(&[seed, 0x5CA1]));
        let mut p = vec![0.0; self.param_count()];
        for l in 0..self.n_layers() {
            let (n_in, n_out) = (self.sizes[l], self.sizes[l + 1]);
            let mut std = 1.0 / (n_in.max(1) as f32).sqrt();
            if l + 1 == self.n_layers() {
                std *= out_scale;
            }
            let start = self.offsets[l];
            for w in &mut p[start..start + n_in * n_out] {
                *w = rng.next_normal() * std;
            }
        }
        p
    }

    /// Small random parameters suitable as an ES starting mean, deterministic
    /// in `seed`.
    ///
    /// Weights are `N(0, 1/fan_in)` (LeCun/Xavier-style, keeps tanh units out
    /// of saturation); the output layer is scaled by a further 0.5 so the
    /// initial policy produces moderate actions rather than bang-bang ones.
    /// Biases start at 0.
    pub fn init_params(&self, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(crate::rng::derive_key(&[seed, 0x1417]));
        let mut p = vec![0.0; self.param_count()];
        for l in 0..self.n_layers() {
            let (n_in, n_out) = (self.sizes[l], self.sizes[l + 1]);
            let mut std = 1.0 / (n_in.max(1) as f32).sqrt();
            if l + 1 == self.n_layers() {
                std *= 0.5;
            }
            let start = self.offsets[l];
            for w in &mut p[start..start + n_in * n_out] {
                *w = rng.next_normal() * std;
            }
        }
        p
    }

    fn check(&self, params: &[f32], input: &[f32]) {
        assert_eq!(params.len(), self.param_count(), "parameter count");
        assert_eq!(input.len(), self.n_inputs(), "input length");
    }

    /// Shape and parameters from a snapshot.
    pub fn from_snapshot(snap: &BrainSnapshot) -> Result<(Mlp, Vec<f32>), BrainError> {
        let mlp = Mlp::new(&snap.spec, snap.layout.n_inputs(), snap.layout.n_outputs());
        if snap.params.len() != mlp.param_count() {
            return Err(BrainError::ParamCount {
                expected: mlp.param_count(),
                got: snap.params.len(),
            });
        }
        Ok((mlp, snap.params.clone()))
    }
}

/// Packages a parameter vector as a [`BrainSnapshot`].
///
/// # Panics
/// If `params.len()` does not match `spec.param_count(layout.n_inputs(),
/// layout.n_outputs())`.
pub fn snapshot(spec: &BrainSpec, layout: &IoLayout, params: &[f32]) -> BrainSnapshot {
    let expected = spec.param_count(layout.n_inputs(), layout.n_outputs());
    assert_eq!(params.len(), expected, "parameter count does not match the brain spec");
    BrainSnapshot {
        spec: spec.clone(),
        layout: layout.clone(),
        params: params.to_vec(),
    }
}

/// A policy that owns its shape, parameters and scratch space.
///
/// `act` has the same shape as the simulator's `Policy` trait; the trainer
/// adapts it.
#[derive(Debug, Clone)]
pub struct MlpPolicy {
    mlp: Mlp,
    params: Vec<f32>,
    scratch: Scratch,
}

impl MlpPolicy {
    /// # Panics
    /// If `params.len() != mlp.param_count()`.
    pub fn new(mlp: &Mlp, params: Vec<f32>) -> Self {
        assert_eq!(params.len(), mlp.param_count(), "parameter count");
        Self {
            mlp: mlp.clone(),
            params,
            scratch: mlp.scratch(),
        }
    }

    pub fn from_snapshot(snap: &BrainSnapshot) -> Result<Self, BrainError> {
        let (mlp, params) = Mlp::from_snapshot(snap)?;
        Ok(Self::new(&mlp, params))
    }

    /// `actions = forward(obs)`. Does not allocate.
    #[inline]
    pub fn act(&mut self, obs: &[f32], actions: &mut [f32]) {
        self.mlp.forward(&self.params, obs, actions, &mut self.scratch);
    }

    /// Writes every activation (see [`Mlp::forward_trace`]).
    pub fn trace(&self, obs: &[f32], activations: &mut [f32]) {
        self.mlp.forward_trace(&self.params, obs, activations);
    }

    /// Replaces the parameters in place (no allocation).
    pub fn set_params(&mut self, params: &[f32]) {
        self.params.copy_from_slice(params);
    }

    pub fn params(&self) -> &[f32] {
        &self.params
    }

    pub fn mlp(&self) -> &Mlp {
        &self.mlp
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

/// `y = tanh(W·x + b)` for one layer; `w` is `[y.len()][x.len()]` row-major.
#[inline(always)]
fn layer(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]) {
    let n_in = x.len();
    debug_assert_eq!(w.len(), n_in * y.len());
    debug_assert_eq!(b.len(), y.len());
    if n_in == 0 {
        y.copy_from_slice(b);
    } else {
        // The zero-padded tail of `x` is built once per layer.
        let (xc, xr) = x.as_chunks::<8>();
        let nt = xr.len();
        let xt: [f32; 8] = std::array::from_fn(|k| if k < nt { xr[k] } else { 0.0 });
        for ((yo, row), &bo) in y.iter_mut().zip(w.chunks_exact(n_in)).zip(b) {
            *yo = dot_rows([row], xc, &xt, nt)[0] + bo;
        }
    }
    tanh_slice(y);
}

/// `y = W·x + b` (no activation), the same dot products as [`layer`].
#[inline(always)]
fn affine(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]) {
    let n_in = x.len();
    debug_assert_eq!(w.len(), n_in * y.len());
    if n_in == 0 {
        y.copy_from_slice(b);
        return;
    }
    let (xc, xr) = x.as_chunks::<8>();
    let nt = xr.len();
    let xt: [f32; 8] = std::array::from_fn(|k| if k < nt { xr[k] } else { 0.0 });
    for ((yo, row), &bo) in y.iter_mut().zip(w.chunks_exact(n_in)).zip(b) {
        *yo = dot_rows([row], xc, &xt, nt)[0] + bo;
    }
}

/// Applies [`tanh`] in place, eight lanes at a time.
#[inline(always)]
fn tanh_slice(y: &mut [f32]) {
    let (blocks, rest) = y.as_chunks_mut::<8>();
    for blk in blocks {
        *blk = tanh8(*blk);
    }
    if !rest.is_empty() {
        let n = rest.len();
        let t = tanh8(std::array::from_fn(|k| if k < n { rest[k] } else { 0.0 }));
        #[allow(clippy::manual_memcpy)] // a memcpy call would cost more than the loop
        for k in 0..n {
            rest[k] = t[k];
        }
    }
}

#[inline(always)]
pub(crate) fn tanh8(x: [f32; 8]) -> [f32; 8] {
    let mut r = [0.0f32; 8];
    for k in 0..8 {
        r[k] = tanh(x[k]);
    }
    r
}

/// `R` dot products of weight rows with `x` (given as full 8-blocks `xc`
/// plus the zero-padded tail `xt` holding `nt` real values). Each row is
/// accumulated in eight independent lanes and reduced in a fixed order, so the
/// result is deterministic, independent of `R`, and vectorisable without
/// reassociation.
#[inline(always)]
fn dot_rows<const R: usize>(rows: [&[f32]; R], xc: &[[f32; 8]], xt: &[f32; 8], nt: usize) -> [f32; R] {
    let mut acc = [[0.0f32; 8]; R];
    let n_full = xc.len() * 8;
    for r in 0..R {
        let (wc, _) = rows[r][..n_full].as_chunks::<8>();
        for (a, xb) in wc.iter().zip(xc) {
            for k in 0..8 {
                acc[r][k] += a[k] * xb[k];
            }
        }
        if nt > 0 {
            // Zero-padded final block, built lane by lane: `copy_from_slice`
            // would compile to a `memcpy` call per row.
            let wt = &rows[r][n_full..n_full + nt];
            let a: [f32; 8] = std::array::from_fn(|k| if k < nt { wt[k] } else { 0.0 });
            for k in 0..8 {
                acc[r][k] += a[k] * xt[k];
            }
        }
    }
    std::array::from_fn(|r| {
        let a = &acc[r];
        let s: [f32; 4] = std::array::from_fn(|k| a[k] + a[k + 4]);
        (s[0] + s[2]) + (s[1] + s[3])
    })
}

/// Single dot product, same arithmetic as one row of [`dot_rows`].
#[cfg(test)]
fn dot(w: &[f32], x: &[f32]) -> f32 {
    let (xc, xr) = x.as_chunks::<8>();
    let nt = xr.len();
    let xt: [f32; 8] = std::array::from_fn(|k| if k < nt { xr[k] } else { 0.0 });
    dot_rows([&w[..x.len()]], xc, &xt, nt)[0]
}

/// Fast `tanh`: the rational minimax approximation used by Eigen
/// (degree 13 / 6), max absolute error < 5e-7 over the reals (verified in
/// tests against `f32::tanh`). Branch-free, so it vectorises. Result is
/// clamped to `[-1, 1]`; NaN maps to −1.
#[inline(always)]
#[allow(clippy::manual_clamp)] // `clamp` would propagate NaN; `max`/`min` map it to a bound
pub fn tanh(x: f32) -> f32 {
    const CLAMP: f32 = 7.905_311;
    const A1: f32 = 4.893_524_6e-3;
    const A3: f32 = 6.372_619_3e-4;
    const A5: f32 = 1.485_722_4e-5;
    const A7: f32 = 5.122_297e-8;
    const A9: f32 = -8.604_672e-11;
    const A11: f32 = 2.000_188e-13;
    const A13: f32 = -2.760_768_5e-16;
    const B0: f32 = 4.893_525e-3;
    const B2: f32 = 2.268_434_6e-3;
    const B4: f32 = 1.185_347_1e-4;
    const B6: f32 = 1.198_258_4e-6;
    // `max` returns the non-NaN operand, so NaN becomes -CLAMP here.
    let x = x.max(-CLAMP).min(CLAMP);
    let x2 = x * x;
    let mut p = A13;
    p = p * x2 + A11;
    p = p * x2 + A9;
    p = p * x2 + A7;
    p = p * x2 + A5;
    p = p * x2 + A3;
    p = p * x2 + A1;
    p *= x;
    let mut q = B6;
    q = q * x2 + B4;
    q = q * x2 + B2;
    q = q * x2 + B0;
    (p / q).max(-1.0).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_matches_std() {
        let mut max_err = 0.0f32;
        let mut x = -12.0f32;
        while x <= 12.0 {
            let e = (tanh(x) - x.tanh()).abs();
            max_err = max_err.max(e);
            x += 1.0e-4;
        }
        assert!(max_err < 5.0e-7, "max abs error {max_err}");
        assert_eq!(tanh(0.0), 0.0);
        assert_eq!(tanh(f32::INFINITY), 1.0);
        assert_eq!(tanh(f32::NEG_INFINITY), -1.0);
        assert_eq!(tanh(f32::NAN), -1.0);
        assert_eq!(tanh(1e30), 1.0);
        // Odd symmetry is exact.
        for &v in &[0.1f32, 0.5, 1.0, 2.5, 7.0] {
            assert_eq!(tanh(-v), -tanh(v));
        }
    }

    #[test]
    fn tanh_is_monotonic() {
        let mut prev = tanh(-10.0);
        let mut x = -10.0f32;
        while x <= 10.0 {
            let t = tanh(x);
            // Monotonic up to the approximation error (it wiggles by ~2e-7 near saturation).
            assert!(t >= prev - 5.0e-7, "not monotonic at {x}");
            prev = t;
            x += 1.0e-3;
        }
    }

    #[test]
    fn dot_matches_naive() {
        for n in 0..40 {
            let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos()).collect();
            let naive: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
            assert!((dot(&w, &x) as f64 - naive).abs() < 1e-5, "n = {n}");
        }
    }
}
