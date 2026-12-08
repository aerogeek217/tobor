//! What gradient learning needs for the brain's network: the backward pass,
//! an Adam optimiser and a Gaussian policy over the network's outputs.
//!
//! The network is the same [`Mlp`] the evolution strategy trains, with the
//! same flat parameter layout ([`tobor_model::BrainSnapshot::params`]), so a
//! brain trained by gradients is an ordinary brain. A value estimator is an
//! `Mlp` whose last layer is linear ([`Mlp::forward_trace_linear`]).
//!
//! # Backward pass
//!
//! [`Mlp::backward`] takes the activations of one forward pass (the layout of
//! [`Mlp::forward_trace`]) and `∂L/∂y` for the outputs, and *adds* `∂L/∂θ`
//! to a gradient vector laid out like the parameters. For a tanh unit
//! `y = tanh(z)`, `∂y/∂z = 1 − y²` (exact for `f32::tanh`; the fast
//! [`crate::mlp::tanh`] differs from it by under 5·10⁻⁷).

use crate::mlp::Mlp;
use serde::{Deserialize, Serialize};

/// The last layer of a network: tanh (a policy) or linear (a value
/// estimator).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    Tanh,
    Linear,
}

/// Reusable buffers for [`Mlp::backward`].
#[derive(Debug, Clone)]
pub struct GradScratch {
    delta: Vec<f32>,
    prev: Vec<f32>,
}

impl Mlp {
    pub fn grad_scratch(&self) -> GradScratch {
        let w = self.layer_sizes().iter().copied().max().unwrap_or(0);
        GradScratch {
            delta: vec![0.0; w],
            prev: vec![0.0; w],
        }
    }

    /// Forward pass recording every activation, with the given last layer.
    pub fn forward_trace_kind(&self, params: &[f32], input: &[f32], activations: &mut [f32], kind: OutputKind) {
        match kind {
            OutputKind::Tanh => self.forward_trace(params, input, activations),
            OutputKind::Linear => self.forward_trace_linear(params, input, activations),
        }
    }

    /// Backward pass: adds `∂L/∂θ` into `grad` (length `param_count()`),
    /// given the activations of the forward pass that produced the outputs
    /// (`activations`, as written by [`Mlp::forward_trace_kind`] with the
    /// same `kind`) and `d_out = ∂L/∂y` for each output. Does not allocate.
    pub fn backward(
        &self,
        params: &[f32],
        activations: &[f32],
        d_out: &[f32],
        kind: OutputKind,
        grad: &mut [f32],
        scratch: &mut GradScratch,
    ) {
        let sizes = self.layer_sizes();
        let nl = self.n_layers();
        assert_eq!(params.len(), self.param_count(), "parameter count");
        assert_eq!(grad.len(), self.param_count(), "gradient length");
        assert_eq!(activations.len(), self.activation_count(), "activations length");
        let n_out = self.n_outputs();
        assert_eq!(d_out.len(), n_out, "output gradient length");
        let GradScratch { delta, prev } = scratch;
        let out_off = activations.len() - n_out;
        for o in 0..n_out {
            let y = activations[out_off + o];
            delta[o] = match kind {
                OutputKind::Tanh => d_out[o] * (1.0 - y * y),
                OutputKind::Linear => d_out[o],
            };
        }
        let mut x_off = out_off;
        for l in (0..nl).rev() {
            let (n_in, n_o) = (sizes[l], sizes[l + 1]);
            x_off -= n_in;
            let x = &activations[x_off..x_off + n_in];
            let start = self.layer_offset(l);
            let (w, _) = self.layer_params(params, l);
            let (gw, gb) = grad[start..start + n_in * n_o + n_o].split_at_mut(n_in * n_o);
            for o in 0..n_o {
                let d = delta[o];
                gb[o] += d;
                for (g, &xi) in gw[o * n_in..(o + 1) * n_in].iter_mut().zip(x) {
                    *g += d * xi;
                }
            }
            if l > 0 {
                let p = &mut prev[..n_in];
                p.fill(0.0);
                for o in 0..n_o {
                    let d = delta[o];
                    for (pi, &wi) in p.iter_mut().zip(&w[o * n_in..(o + 1) * n_in]) {
                        *pi += d * wi;
                    }
                }
                for (pi, &xi) in p.iter_mut().zip(x) {
                    *pi *= 1.0 - xi * xi;
                }
                std::mem::swap(delta, prev);
            }
        }
    }
}

/// Samples processed together by a [`BlockNet`].
pub const BLOCK: usize = 8;

#[inline(always)]
fn pad8(n: usize) -> usize {
    n.div_ceil(8) * 8
}

/// A copy of an [`Mlp`]'s parameters laid out for gradient computation on
/// [`BLOCK`] samples at once: every weight row is zero-padded to a multiple
/// of 8, so the inner loops run over full 8-lane blocks and each weight is
/// loaded once per block of samples instead of once per sample. Computes
/// the same functions as [`Mlp::forward_trace_kind`] and [`Mlp::backward`]
/// (up to floating-point summation order), several times faster.
#[derive(Debug, Clone)]
pub struct BlockNet {
    sizes: Vec<usize>,
    pads: Vec<usize>,
    kind: OutputKind,
    /// Per layer: `n_out × pad(n_in)` weights and `n_out` biases.
    w: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    /// Per layer: the weights transposed, `pad(n_in) × pad(n_out)`, and the
    /// biases padded to `pad(n_out)` (for the forward pass).
    wt: Vec<Vec<f32>>,
    bp: Vec<Vec<f32>>,
    gw: Vec<Vec<f32>>,
    gb: Vec<Vec<f32>>,
    /// Per layer (input first): `BLOCK × pad(n)` activations.
    acts: Vec<Vec<f32>>,
    delta: Vec<f32>,
    prev: Vec<f32>,
}

impl BlockNet {
    pub fn new(mlp: &Mlp, kind: OutputKind) -> BlockNet {
        let sizes = mlp.layer_sizes().to_vec();
        let pads: Vec<usize> = sizes.iter().map(|&n| pad8(n)).collect();
        let nl = sizes.len() - 1;
        let maxp = pads.iter().copied().max().unwrap_or(8);
        BlockNet {
            w: (0..nl).map(|l| vec![0.0; sizes[l + 1] * pads[l]]).collect(),
            b: (0..nl).map(|l| vec![0.0; sizes[l + 1]]).collect(),
            wt: (0..nl).map(|l| vec![0.0; pads[l] * pads[l + 1]]).collect(),
            bp: (0..nl).map(|l| vec![0.0; pads[l + 1]]).collect(),
            gw: (0..nl).map(|l| vec![0.0; pads[l] * pads[l + 1]]).collect(),
            gb: (0..nl).map(|l| vec![0.0; sizes[l + 1]]).collect(),
            acts: pads.iter().map(|&p| vec![0.0; BLOCK * p]).collect(),
            delta: vec![0.0; BLOCK * maxp],
            prev: vec![0.0; BLOCK * maxp],
            sizes,
            pads,
            kind,
        }
    }

    /// Loads `params` (an `Mlp` parameter vector of this shape) and zeroes
    /// the accumulated gradient.
    pub fn load(&mut self, mlp: &Mlp, params: &[f32]) {
        assert_eq!(mlp.layer_sizes(), &self.sizes[..], "network shape");
        for l in 0..self.sizes.len() - 1 {
            let (n_in, p_in) = (self.sizes[l], self.pads[l]);
            let (w, b) = mlp.layer_params(params, l);
            let (n_out, p_out) = (self.sizes[l + 1], self.pads[l + 1]);
            for o in 0..n_out {
                self.w[l][o * p_in..o * p_in + n_in].copy_from_slice(&w[o * n_in..(o + 1) * n_in]);
                for i in 0..n_in {
                    self.wt[l][i * p_out + o] = w[o * n_in + i];
                }
            }
            self.b[l].copy_from_slice(b);
            self.bp[l][..n_out].copy_from_slice(b);
            self.gw[l].fill(0.0);
            self.gb[l].fill(0.0);
        }
    }

    /// Forward pass on up to [`BLOCK`] inputs (missing ones count as 0).
    pub fn forward(&mut self, inputs: &[&[f32]]) {
        assert!(inputs.len() <= BLOCK);
        let n0 = self.sizes[0];
        let p0 = self.pads[0];
        let a0 = &mut self.acts[0];
        a0.fill(0.0);
        for (bi, x) in inputs.iter().enumerate() {
            a0[bi * p0..bi * p0 + n0].copy_from_slice(x);
        }
        let nl = self.sizes.len() - 1;
        for l in 0..nl {
            let (n_in, n_out, p_in, p_out) = (self.sizes[l], self.sizes[l + 1], self.pads[l], self.pads[l + 1]);
            let (lo, hi) = self.acts.split_at_mut(l + 1);
            let x = &lo[l];
            let y = &mut hi[0];
            // `wt` is `pad(n_in) × pad(n_out)`: lanes are outputs.
            let wt = &self.wt[l];
            let bias = &self.bp[l];
            let linear = l + 1 == nl && self.kind == OutputKind::Linear;
            for o0 in (0..p_out).step_by(8) {
                let b8: [f32; 8] = bias[o0..o0 + 8].try_into().unwrap();
                let mut acc = [b8; BLOCK];
                for i in 0..n_in {
                    let w8: [f32; 8] = wt[i * p_out + o0..i * p_out + o0 + 8].try_into().unwrap();
                    for (bi, a) in acc.iter_mut().enumerate() {
                        let xv = x[bi * p_in + i];
                        for k in 0..8 {
                            a[k] += xv * w8[k];
                        }
                    }
                }
                for (bi, a) in acc.iter().enumerate() {
                    let v = if linear { *a } else { crate::mlp::tanh8(*a) };
                    // Padding lanes stay 0 so they never feed the next layer.
                    let real = (n_out - o0).min(8);
                    y[bi * p_out + o0..bi * p_out + o0 + real].copy_from_slice(&v[..real]);
                }
            }
        }
    }

    /// Output `b` of the block after [`Self::forward`].
    pub fn output(&self, b: usize) -> &[f32] {
        let nl = self.sizes.len() - 1;
        let p = self.pads[nl];
        &self.acts[nl][b * p..b * p + self.sizes[nl]]
    }

    /// Backward pass after [`Self::forward`]: `d_out` holds `∂L/∂y` for each
    /// sample of the block, `BLOCK × n_outputs` (zero rows for samples that
    /// contribute nothing). Accumulates the gradient.
    pub fn backward(&mut self, d_out: &[f32]) {
        let nl = self.sizes.len() - 1;
        let n_out = self.sizes[nl];
        assert_eq!(d_out.len(), BLOCK * n_out, "output gradient length");
        let mut p_o = self.pads[nl];
        {
            let y = &self.acts[nl];
            for bi in 0..BLOCK {
                for o in 0..n_out {
                    let g = d_out[bi * n_out + o];
                    let yv = y[bi * p_o + o];
                    self.delta[bi * p_o + o] = match self.kind {
                        OutputKind::Tanh => g * (1.0 - yv * yv),
                        OutputKind::Linear => g,
                    };
                }
            }
        }
        for l in (0..nl).rev() {
            let (n_in, p_in, n_o) = (self.sizes[l], self.pads[l], self.sizes[l + 1]);
            let x = &self.acts[l];
            // Transposed gradient: `pad(n_in) × p_o`, lanes are outputs.
            let gwt = &mut self.gw[l];
            let gb = &mut self.gb[l];
            let delta = &self.delta;
            for o0 in (0..p_o).step_by(8) {
                let d8: [[f32; 8]; BLOCK] =
                    std::array::from_fn(|bi| delta[bi * p_o + o0..bi * p_o + o0 + 8].try_into().unwrap());
                for k in 0..8 {
                    if o0 + k < n_o {
                        gb[o0 + k] += d8.iter().map(|d| d[k]).sum::<f32>();
                    }
                }
                for i in 0..n_in {
                    let g = &mut gwt[i * p_o + o0..i * p_o + o0 + 8];
                    let mut g8: [f32; 8] = (&*g).try_into().unwrap();
                    for (bi, db) in d8.iter().enumerate() {
                        let xv = x[bi * p_in + i];
                        for k in 0..8 {
                            g8[k] += xv * db[k];
                        }
                    }
                    g.copy_from_slice(&g8);
                }
            }
            if l > 0 {
                let w = &self.w[l];
                let prev = &mut self.prev;
                for i0 in (0..p_in).step_by(8) {
                    let mut acc = [[0.0f32; 8]; BLOCK];
                    for o in 0..n_o {
                        let w8: [f32; 8] = w[o * p_in + i0..o * p_in + i0 + 8].try_into().unwrap();
                        for (bi, a) in acc.iter_mut().enumerate() {
                            let db = delta[bi * p_o + o];
                            for k in 0..8 {
                                a[k] += db * w8[k];
                            }
                        }
                    }
                    for (bi, a) in acc.iter().enumerate() {
                        for k in 0..8 {
                            let xv = x[bi * p_in + i0 + k];
                            prev[bi * p_in + i0 + k] = a[k] * (1.0 - xv * xv);
                        }
                    }
                }
                std::mem::swap(&mut self.delta, &mut self.prev);
                p_o = p_in;
            }
        }
    }

    /// Adds the accumulated gradient into `grad` (an `Mlp` parameter
    /// layout).
    pub fn add_grad_to(&self, mlp: &Mlp, grad: &mut [f32]) {
        for l in 0..self.sizes.len() - 1 {
            let (n_in, n_out, p_out) = (self.sizes[l], self.sizes[l + 1], self.pads[l + 1]);
            let start = mlp.layer_offset(l);
            for o in 0..n_out {
                for i in 0..n_in {
                    grad[start + o * n_in + i] += self.gw[l][i * p_out + o];
                }
            }
            let bstart = start + n_in * n_out;
            for o in 0..n_out {
                grad[bstart + o] += self.gb[l][o];
            }
        }
    }
}

/// Adam (Kingma & Ba 2015) minimising a loss, with the bias correction
/// folded into the step size exactly like [`crate::OpenAiEs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Adam {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// Steps taken.
    pub t: u32,
}

/// Adam's usual constants.
pub const ADAM_BETA1: f32 = 0.9;
pub const ADAM_BETA2: f32 = 0.999;
pub const ADAM_EPSILON: f32 = 1e-8;

impl Adam {
    pub fn new(dim: usize) -> Adam {
        Adam {
            m: vec![0.0; dim],
            v: vec![0.0; dim],
            t: 0,
        }
    }

    pub fn dim(&self) -> usize {
        self.m.len()
    }

    /// One step downhill: `params −= lr · m̂ / (√v̂ + ε)`.
    pub fn step(&mut self, params: &mut [f32], grad: &[f32], lr: f32) {
        assert_eq!(params.len(), self.m.len(), "parameter count");
        assert_eq!(grad.len(), self.m.len(), "gradient length");
        let (b1, b2, eps) = (ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON);
        self.t += 1;
        let t = self.t as i32;
        let step = (lr as f64 * (1.0 - (b2 as f64).powi(t)).sqrt() / (1.0 - (b1 as f64).powi(t))) as f32;
        for j in 0..params.len() {
            let d = grad[j];
            let m = b1 * self.m[j] + (1.0 - b1) * d;
            let v = b2 * self.v[j] + (1.0 - b2) * d * d;
            self.m[j] = m;
            self.v[j] = v;
            params[j] -= step * m / (v.sqrt() + eps);
        }
    }

    /// True if every value is finite and the lengths agree with `dim`.
    pub fn is_valid(&self, dim: usize) -> bool {
        self.m.len() == dim && self.v.len() == dim && self.m.iter().chain(&self.v).all(|x| x.is_finite())
    }
}

/// `½ ln 2π`.
pub const HALF_LN_2PI: f32 = 0.918_938_5;

/// A diagonal Gaussian policy over the network's outputs: action
/// `a = μ + σ ⊙ ε`, `ε ~ N(0, I)`, where `μ` is the network's output and
/// `σ = exp(log_std)` is one learned spread per output, independent of the
/// observation.
pub mod gaussian {
    use super::HALF_LN_2PI;

    /// `a = μ + exp(log_std) ⊙ noise`.
    pub fn sample(mean: &[f32], log_std: &[f32], noise: &[f32], action: &mut [f32]) {
        for j in 0..mean.len() {
            action[j] = mean[j] + log_std[j].exp() * noise[j];
        }
    }

    /// `ln p(a) = Σ_j −½ z_j² − log_std_j − ½ ln 2π`, `z = (a − μ) / σ`.
    pub fn log_prob(mean: &[f32], log_std: &[f32], action: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for j in 0..mean.len() {
            let z = (action[j] - mean[j]) * (-log_std[j]).exp();
            s += -0.5 * z * z - log_std[j] - HALF_LN_2PI;
        }
        s
    }

    /// [`log_prob`], also writing `∂ ln p / ∂μ_j = z_j / σ_j` and
    /// `∂ ln p / ∂log_std_j = z_j² − 1`.
    pub fn log_prob_grad(
        mean: &[f32],
        log_std: &[f32],
        action: &[f32],
        d_mean: &mut [f32],
        d_log_std: &mut [f32],
    ) -> f32 {
        let mut s = 0.0f32;
        for j in 0..mean.len() {
            let inv = (-log_std[j]).exp();
            let z = (action[j] - mean[j]) * inv;
            s += -0.5 * z * z - log_std[j] - HALF_LN_2PI;
            d_mean[j] = z * inv;
            d_log_std[j] = z * z - 1.0;
        }
        s
    }

    /// Entropy `Σ_j log_std_j + ½ (1 + ln 2π)`, nats.
    pub fn entropy(log_std: &[f32]) -> f32 {
        log_std.iter().map(|s| s + 0.5 + HALF_LN_2PI).sum()
    }
}
