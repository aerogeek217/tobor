//! Proximal policy optimisation (Schulman, Wolski, Dhariwal, Radford &
//! Klimov 2017) for the brain's network: the update step, given a batch of
//! ticks with their advantages and returns. Collecting the batch (running
//! the robot, the feedback, the advantage estimates) is the trainer's job.
//!
//! # State
//!
//! [`PpoState`] is everything that changes: the policy network's parameters
//! (an ordinary brain, see [`crate::Mlp`]), one log-spread per output (the
//! Gaussian policy of [`crate::grad::gaussian`]), the value network's
//! parameters (an `Mlp` with a linear output), and an [`Adam`] state for
//! each network (the policy's covers its parameters followed by the
//! log-spreads).
//!
//! # One update ([`Ppo::update`])
//!
//! For each of `epochs` passes, the batch is shuffled (a permutation keyed by
//! the state's seed, the update count and the pass, so it is reproducible)
//! and cut into `round(n / minibatch)` minibatches of nearly equal size. For
//! each minibatch:
//!
//! 1. Advantages are normalised to mean 0 and standard deviation 1 within
//!    the minibatch.
//! 2. Policy loss per tick: `−min(ρ·A, clip(ρ, 1 − ε, 1 + ε)·A)` with
//!    `ρ = exp(ln π(a) − ln π_old(a))`, minus `entropy_coef ×` the policy's
//!    entropy. Value loss per tick: `½ (V(s) − R)²`. Both are averaged over
//!    the minibatch.
//! 3. Each network's gradient is scaled down to a norm of at most
//!    `max_grad_norm` and Adam takes one step; log-spreads are then clamped
//!    to `[min_log_std, max_log_std]`.
//!
//! With `target_kl`, the update stops early (after the minibatch that
//! crossed it) once the mean approximate KL divergence of a minibatch
//! (`E[(ρ − 1) − ln ρ]`) exceeds `1.5 × target_kl`.
//!
//! # Determinism
//!
//! A minibatch's gradient is the sum of the gradients of fixed chunks of
//! [`CHUNK`] ticks, computed in parallel and added in chunk order, so the
//! result does not depend on the number of threads.

use crate::grad::{Adam, BLOCK, BlockNet, OutputKind, gaussian};
use crate::mlp::Mlp;
use crate::rng::{SplitMix64, derive_key};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

/// Ticks per parallel gradient chunk.
pub const CHUNK: usize = 256;

/// Settings of an update. See the module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct PpoConfig {
    pub learning_rate: f32,
    pub clip: f32,
    pub epochs: usize,
    pub minibatch: usize,
    pub max_grad_norm: f32,
    pub entropy_coef: f32,
    pub min_log_std: f32,
    pub max_log_std: f32,
    pub target_kl: Option<f32>,
    /// With `Some(d)`, the step size adapts after every minibatch: divided
    /// by 1.5 when its approximate KL divergence exceeds `2d`, multiplied by
    /// 1.5 when it is below `d / 2`, within `[1e-5, 1e-2]`, starting from
    /// `learning_rate` (kept in [`PpoState::learning_rate`]).
    pub desired_kl: Option<f32>,
}

/// Everything an update changes. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PpoState {
    pub policy: Vec<f32>,
    pub log_std: Vec<f32>,
    pub value: Vec<f32>,
    pub policy_adam: Adam,
    pub value_adam: Adam,
    /// Keys the minibatch shuffles.
    pub seed: u64,
    /// Updates completed.
    pub updates: u32,
    /// The adapted step size, with `PpoConfig::desired_kl`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate: Option<f32>,
}

impl PpoState {
    /// Checks lengths against the two networks and that every value is
    /// finite.
    pub fn validate(&self, policy: &Mlp, value: &Mlp) -> Result<(), String> {
        if self.policy.len() != policy.param_count() {
            return Err(format!(
                "policy has {} parameters, the brain needs {}",
                self.policy.len(),
                policy.param_count()
            ));
        }
        if self.log_std.len() != policy.n_outputs() {
            return Err("one spread per output is needed".into());
        }
        if self.value.len() != value.param_count() {
            return Err(format!(
                "value network has {} parameters, its shape needs {}",
                self.value.len(),
                value.param_count()
            ));
        }
        if value.n_inputs() != policy.n_inputs() || value.n_outputs() != 1 {
            return Err("value network shape does not fit".into());
        }
        if !self.policy_adam.is_valid(self.policy.len() + self.log_std.len())
            || !self.value_adam.is_valid(self.value.len())
        {
            return Err("optimiser state does not fit".into());
        }
        if self.policy.iter().chain(&self.log_std).chain(&self.value).any(|v| !v.is_finite()) {
            return Err("non-finite parameter".into());
        }
        Ok(())
    }
}

/// A batch of ticks, `n` of them; per-tick slices are tick-major.
#[derive(Debug, Clone, Copy)]
pub struct Batch<'a> {
    /// `n × n_inputs` observations.
    pub obs: &'a [f32],
    /// `n × n_outputs` actions as sampled (before any clamping).
    pub actions: &'a [f32],
    /// `ln π_old(a | s)` when the action was taken.
    pub log_probs: &'a [f32],
    pub advantages: &'a [f32],
    /// Value targets.
    pub returns: &'a [f32],
}

impl Batch<'_> {
    pub fn len(&self) -> usize {
        self.log_probs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.log_probs.is_empty()
    }
}

/// Diagnostics of one update, averaged over its minibatches.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UpdateStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    /// Mean approximate KL divergence between the old and the new policy.
    pub approx_kl: f32,
    /// Fraction of ticks whose ratio left `[1 − ε, 1 + ε]`.
    pub clip_frac: f32,
    /// Entropy of the policy after the update, nats.
    pub entropy: f32,
    pub grad_steps: u32,
    /// True if `target_kl` stopped the update early.
    pub stopped_early: bool,
}

/// The two networks' shapes and the update settings.
#[derive(Debug, Clone)]
pub struct Ppo {
    pub policy: Mlp,
    pub value: Mlp,
    pub config: PpoConfig,
}

struct ChunkOut {
    gp: Vec<f32>,
    gv: Vec<f32>,
    policy_loss: f64,
    value_loss: f64,
    kl: f64,
    clipped: u32,
}

struct Buffers {
    pnet: BlockNet,
    vnet: BlockNet,
    d_mean: Vec<f32>,
    d_ls: Vec<f32>,
    /// `BLOCK × n_outputs` and `BLOCK × 1` output gradients.
    dmu: Vec<f32>,
    dv: Vec<f32>,
}

impl Ppo {
    /// A fresh state: `policy` and `value` parameters as given, every
    /// log-spread `ln(initial_std)`.
    pub fn init_state(&self, policy: Vec<f32>, value: Vec<f32>, initial_std: f32, seed: u64) -> PpoState {
        let n_out = self.policy.n_outputs();
        let ls = initial_std
            .ln()
            .clamp(self.config.min_log_std, self.config.max_log_std);
        PpoState {
            policy_adam: Adam::new(policy.len() + n_out),
            value_adam: Adam::new(value.len()),
            policy,
            log_std: vec![ls; n_out],
            value,
            seed,
            updates: 0,
            learning_rate: None,
        }
    }

    /// Buffers for [`Self::value_of`].
    pub fn value_scratch(&self) -> Vec<f32> {
        vec![0.0; self.value.activation_count()]
    }

    /// `V(obs)` with the value parameters `params`.
    pub fn value_of(&self, params: &[f32], obs: &[f32], scratch: &mut [f32]) -> f32 {
        self.value.forward_trace_linear(params, obs, scratch);
        scratch[scratch.len() - 1]
    }

    fn buffers(&self) -> Buffers {
        let n_out = self.policy.n_outputs();
        Buffers {
            pnet: BlockNet::new(&self.policy, OutputKind::Tanh),
            vnet: BlockNet::new(&self.value, OutputKind::Linear),
            d_mean: vec![0.0; n_out],
            d_ls: vec![0.0; n_out],
            dmu: vec![0.0; BLOCK * n_out],
            dv: vec![0.0; BLOCK],
        }
    }

    /// Gradient of the minibatch losses over the ticks `idx` (sums, not
    /// means), `adv_mean` / `adv_inv_std` normalising the advantages.
    fn chunk_grad(
        &self,
        state: &PpoState,
        batch: &Batch,
        idx: &[usize],
        adv_mean: f32,
        adv_inv_std: f32,
        b: &mut Buffers,
    ) -> ChunkOut {
        let n_in = self.policy.n_inputs();
        let n_out = self.policy.n_outputs();
        let np = state.policy.len();
        let mut gp = vec![0.0f32; np + n_out];
        let mut gv = vec![0.0f32; state.value.len()];
        let clip = self.config.clip;
        let (mut pl, mut vl, mut kl) = (0.0f64, 0.0f64, 0.0f64);
        let mut clipped = 0u32;
        b.pnet.load(&self.policy, &state.policy);
        b.vnet.load(&self.value, &state.value);
        let lo = 1.0 - clip;
        let hi = 1.0 + clip;
        for blk in idx.chunks(BLOCK) {
            let mut inputs: [&[f32]; BLOCK] = [&[]; BLOCK];
            for (slot, &i) in inputs.iter_mut().zip(blk) {
                *slot = &batch.obs[i * n_in..(i + 1) * n_in];
            }
            b.pnet.forward(&inputs[..blk.len()]);
            b.vnet.forward(&inputs[..blk.len()]);
            b.dmu.fill(0.0);
            b.dv.fill(0.0);
            for (bi, &i) in blk.iter().enumerate() {
                let act = &batch.actions[i * n_out..(i + 1) * n_out];
                // Policy.
                let mean = b.pnet.output(bi);
                let logp = gaussian::log_prob_grad(mean, &state.log_std, act, &mut b.d_mean, &mut b.d_ls);
                let log_ratio = logp - batch.log_probs[i];
                let ratio = log_ratio.exp();
                let a = (batch.advantages[i] - adv_mean) * adv_inv_std;
                let surr = (ratio * a).min(ratio.clamp(lo, hi) * a);
                pl -= surr as f64;
                if !(lo..=hi).contains(&ratio) {
                    clipped += 1;
                }
                kl += ((ratio - 1.0) - log_ratio) as f64;
                let active = if a >= 0.0 { ratio < hi } else { ratio > lo };
                if active {
                    // ∂L/∂ln π = −ρ·A.
                    let g = -ratio * a;
                    for j in 0..n_out {
                        b.dmu[bi * n_out + j] = g * b.d_mean[j];
                        gp[np + j] += g * b.d_ls[j];
                    }
                }
                // Value.
                let v = b.vnet.output(bi)[0];
                let err = v - batch.returns[i];
                vl += 0.5 * (err as f64) * (err as f64);
                b.dv[bi] = err;
            }
            b.pnet.backward(&b.dmu);
            b.vnet.backward(&b.dv);
        }
        b.pnet.add_grad_to(&self.policy, &mut gp[..np]);
        b.vnet.add_grad_to(&self.value, &mut gv);
        ChunkOut {
            gp,
            gv,
            policy_loss: pl,
            value_loss: vl,
            kl,
            clipped,
        }
    }

    /// One update from `batch` (see the module docs). Returns `None`, with
    /// `state` unchanged, if `cancel` is raised before it finishes.
    pub fn update(&self, state: &mut PpoState, batch: &Batch, cancel: &AtomicBool) -> Option<UpdateStats> {
        let n = batch.len();
        let c = &self.config;
        if n == 0 {
            let mut s = state.clone();
            s.updates += 1;
            *state = s;
            return Some(UpdateStats {
                entropy: gaussian::entropy(&state.log_std),
                ..UpdateStats::default()
            });
        }
        let mut s = state.clone();
        let n_mb = ((n + c.minibatch / 2) / c.minibatch.max(1)).max(1);
        let np = s.policy.len();
        let mut stats = UpdateStats::default();
        let (mut pl_sum, mut vl_sum, mut kl_sum, mut clip_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut perm: Vec<usize> = (0..n).collect();
        let pool: Vec<std::sync::Mutex<Buffers>> = (0..rayon::current_num_threads().max(1))
            .map(|_| std::sync::Mutex::new(self.buffers()))
            .collect();
        'epochs: for epoch in 0..c.epochs {
            let mut rng = SplitMix64::new(derive_key(&[s.seed, 0x990, s.updates as u64, epoch as u64]));
            for i in (1..n).rev() {
                let j = rng.next_below(i + 1);
                perm.swap(i, j);
            }
            for k in 0..n_mb {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let idx = &perm[k * n / n_mb..(k + 1) * n / n_mb];
                let m = idx.len();
                if m == 0 {
                    continue;
                }
                let (mut sum, mut sq) = (0.0f64, 0.0f64);
                for &i in idx {
                    let a = batch.advantages[i] as f64;
                    sum += a;
                    sq += a * a;
                }
                let mean = sum / m as f64;
                let var = (sq / m as f64 - mean * mean).max(0.0);
                let inv_std = (1.0 / (var.sqrt() + 1e-8)) as f32;
                let state_ref = &s;
                let pool_ref = &pool;
                let outs: Vec<ChunkOut> = idx
                    .par_chunks(CHUNK)
                    .map(|ch| {
                        // Scratch only: every chunk reloads the parameters
                        // and zeroes the gradient, so which buffer a chunk
                        // gets does not change its result.
                        let slot = rayon::current_thread_index().unwrap_or(0) % pool_ref.len();
                        let mut b = pool_ref[slot].lock().unwrap_or_else(|e| e.into_inner());
                        self.chunk_grad(state_ref, batch, ch, mean as f32, inv_std, &mut b)
                    })
                    .collect();
                let mut gp = vec![0.0f32; np + s.log_std.len()];
                let mut gv = vec![0.0f32; s.value.len()];
                let (mut pl, mut vl, mut kl, mut clipped) = (0.0f64, 0.0f64, 0.0f64, 0u64);
                for o in &outs {
                    for (g, x) in gp.iter_mut().zip(&o.gp) {
                        *g += x;
                    }
                    for (g, x) in gv.iter_mut().zip(&o.gv) {
                        *g += x;
                    }
                    pl += o.policy_loss;
                    vl += o.value_loss;
                    kl += o.kl;
                    clipped += o.clipped as u64;
                }
                let inv_m = 1.0 / m as f32;
                for g in gp.iter_mut().chain(gv.iter_mut()) {
                    *g *= inv_m;
                }
                // Entropy bonus: ∂(−c·H)/∂log_std_j = −c.
                for g in &mut gp[np..] {
                    *g -= c.entropy_coef;
                }
                clip_norm(&mut gp, c.max_grad_norm);
                clip_norm(&mut gv, c.max_grad_norm);
                let lr = s.learning_rate.unwrap_or(c.learning_rate);
                let mut theta: Vec<f32> = s.policy.iter().chain(&s.log_std).copied().collect();
                s.policy_adam.step(&mut theta, &gp, lr);
                s.policy.copy_from_slice(&theta[..np]);
                for (l, t) in s.log_std.iter_mut().zip(&theta[np..]) {
                    *l = t.clamp(c.min_log_std, c.max_log_std);
                }
                s.value_adam.step(&mut s.value, &gv, lr);
                let mb_kl = kl / m as f64;
                if let Some(d) = c.desired_kl {
                    let next = if mb_kl > 2.0 * d as f64 {
                        lr / 1.5
                    } else if mb_kl < 0.5 * d as f64 {
                        lr * 1.5
                    } else {
                        lr
                    };
                    s.learning_rate = Some(next.clamp(1e-5, 1e-2));
                }
                pl_sum += pl / m as f64;
                vl_sum += vl / m as f64;
                kl_sum += mb_kl;
                clip_sum += clipped as f64 / m as f64;
                stats.grad_steps += 1;
                if let Some(t) = c.target_kl
                    && mb_kl > 1.5 * t as f64
                {
                    stats.stopped_early = true;
                    break 'epochs;
                }
            }
        }
        let steps = stats.grad_steps.max(1) as f64;
        stats.policy_loss = (pl_sum / steps) as f32;
        stats.value_loss = (vl_sum / steps) as f32;
        stats.approx_kl = (kl_sum / steps) as f32;
        stats.clip_frac = (clip_sum / steps) as f32;
        stats.entropy = gaussian::entropy(&s.log_std);
        s.updates += 1;
        *state = s;
        Some(stats)
    }
}

/// Scales `g` down to a Euclidean norm of at most `max` (no scaling for a
/// non-positive or non-finite `max`). A non-finite gradient becomes 0, so
/// it can never reach the parameters.
fn clip_norm(g: &mut [f32], max: f32) {
    let n = g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if !n.is_finite() {
        g.fill(0.0);
        return;
    }
    if !(max > 0.0 && max.is_finite()) {
        return;
    }
    if n > max as f64 {
        let s = (max as f64 / n) as f32;
        for x in g {
            *x *= s;
        }
    }
}
