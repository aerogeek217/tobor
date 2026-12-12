//! OpenAI-style evolution strategy (Salimans, Ho, Chen, Sidor & Sutskever
//! 2017, "Evolution Strategies as a Scalable Alternative to Reinforcement
//! Learning").
//!
//! # Algorithm, one generation
//!
//! 1. **Antithetic sampling.** For pair `k` draw `ε_k ~ N(0, I)`. Candidate
//!    `2k` is `θ + σ·ε_k`, candidate `2k+1` is `θ − σ·ε_k`. Mirroring cancels
//!    the even-order terms of the fitness's Taylor expansion and halves the
//!    variance of the gradient estimate for free.
//! 2. **Reproducible noise.** `ε_k` is a counter-based stream keyed by
//!    `(seed, generation, k)` (see [`crate::rng`]), so [`Optimizer::candidate`]
//!    regenerates it on demand with no shared mutable state, and
//!    [`Optimizer::tell`] regenerates it again to form the gradient.
//! 3. **Centred-rank fitness shaping.** Fitnesses are replaced by their ranks
//!    scaled to `[-0.5, 0.5]`. This makes the update invariant to any strictly
//!    increasing transform of fitness, and immune to outliers. **Ties** (very
//!    common early in training, when many candidates fall over identically)
//!    get the *average* rank of their group, so identical fitnesses carry
//!    identical utility and contribute exactly zero gradient between them —
//!    an arbitrary tie-break would inject pure noise. **Non-finite**
//!    fitnesses (NaN, ±∞) are all ranked worst, tied with each other; they can
//!    never reach the mean because only ranks are used.
//! 4. **Gradient estimate.** `g = (1/P) Σ_k (u_{2k} − u_{2k+1}) ε_k`, the same
//!    normalisation as the reference implementation (no `1/σ` factor: Adam is
//!    invariant to the gradient's scale, and keeping the reference scale keeps
//!    the meaning of the reference L2 coefficient). Pairs whose two utilities
//!    are equal contribute nothing and are skipped.
//! 5. **Adam** on the mean, maximising fitness: the loss gradient is
//!    `−g + λθ` with [`WeightDecay::Coupled`] (the reference implementation's
//!    L2 penalty, default), or `−g` plus a separate `θ ← θ(1 − lr·λ)` with
//!    [`WeightDecay::Decoupled`] (AdamW-style). Weight decay keeps weights
//!    small, which keeps tanh units responsive and the policy smooth.
//! 6. Optional per-generation multiplicative **annealing** of σ and of the
//!    learning rate, each with a floor. Defaults are *no annealing*: in this
//!    application the task keeps changing (curriculum, fresh courses every
//!    generation), so shrinking the search distribution tends to stall
//!    learning; Adam already adapts the effective step size. Annealing σ can
//!    help to polish a fixed task.
//!
//! The champion is the mean `θ` itself, not the best sampled candidate:
//! the mean is the quantity being optimised and is far less overfitted to the
//! generation's particular courses.

use crate::BrainError;
use crate::rng::{derive_key, fill_normal};
use crate::{Optimizer, OptimizerState};
use serde::{Deserialize, Serialize};
use tobor_model::TrainConfig;

/// How weight decay is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WeightDecay {
    /// L2 penalty added to the loss gradient fed to Adam, `−g + λθ`
    /// (Salimans et al.'s reference implementation).
    #[default]
    Coupled,
    /// `θ ← θ·(1 − lr·λ)` applied directly each generation, independent of
    /// Adam's normalisation (Loshchilov & Hutter's AdamW).
    Decoupled,
}

/// Hyper-parameters of [`OpenAiEs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EsConfig {
    /// Candidates per generation; must be even and ≥ 2.
    pub population: usize,
    /// Initial standard deviation of parameter perturbations.
    pub sigma: f32,
    /// Initial Adam step size.
    pub learning_rate: f32,
    /// Weight-decay coefficient λ (see [`WeightDecay`]).
    pub weight_decay: f32,
    pub weight_decay_mode: WeightDecay,
    /// σ is multiplied by this after every generation (1 = constant).
    pub sigma_decay: f32,
    /// Floor for annealed σ.
    pub sigma_min: f32,
    /// The learning rate is multiplied by this after every generation.
    pub learning_rate_decay: f32,
    /// Floor for the annealed learning rate.
    pub learning_rate_min: f32,
    pub adam_beta1: f32,
    pub adam_beta2: f32,
    pub adam_epsilon: f32,
}

impl Default for EsConfig {
    /// Population, σ, learning rate and weight decay match
    /// `TrainConfig::default()`; Adam constants are the usual ones; no
    /// annealing.
    fn default() -> Self {
        Self {
            population: 512,
            sigma: 0.08,
            learning_rate: 0.02,
            weight_decay: 0.002,
            weight_decay_mode: WeightDecay::Coupled,
            sigma_decay: 1.0,
            sigma_min: 0.0,
            learning_rate_decay: 1.0,
            learning_rate_min: 0.0,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_epsilon: 1e-8,
        }
    }
}

impl From<&TrainConfig> for EsConfig {
    fn from(c: &TrainConfig) -> Self {
        Self {
            population: c.population as usize,
            sigma: c.sigma,
            learning_rate: c.learning_rate,
            weight_decay: c.weight_decay,
            ..Self::default()
        }
    }
}

impl EsConfig {
    pub fn validate(&self) -> Result<(), BrainError> {
        let bad = |m: &str| Err(BrainError::InvalidConfig(m.to_string()));
        if self.population < 2 || !self.population.is_multiple_of(2) {
            return bad("population must be even and at least 2");
        }
        if !(self.sigma.is_finite() && self.sigma > 0.0) {
            return bad("sigma must be positive");
        }
        if !(self.learning_rate.is_finite() && self.learning_rate >= 0.0) {
            return bad("learning_rate must be non-negative");
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return bad("weight_decay must be non-negative");
        }
        if !(self.sigma_decay > 0.0 && self.sigma_decay <= 1.0) {
            return bad("sigma_decay must be in (0, 1]");
        }
        if !(self.learning_rate_decay > 0.0 && self.learning_rate_decay <= 1.0) {
            return bad("learning_rate_decay must be in (0, 1]");
        }
        if !(self.sigma_min >= 0.0 && self.learning_rate_min >= 0.0) {
            return bad("sigma_min and learning_rate_min must be non-negative");
        }
        if !((0.0..1.0).contains(&self.adam_beta1) && (0.0..1.0).contains(&self.adam_beta2)) {
            return bad("Adam betas must be in [0, 1)");
        }
        if self.adam_epsilon.is_nan() || self.adam_epsilon <= 0.0 {
            return bad("adam_epsilon must be positive");
        }
        Ok(())
    }
}

/// Complete serialisable state of an [`OpenAiEs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiEsState {
    pub config: EsConfig,
    pub seed: u64,
    pub generation: u32,
    /// Current (possibly annealed) σ.
    pub sigma: f32,
    /// Current (possibly annealed) learning rate.
    pub learning_rate: f32,
    pub mean: Vec<f32>,
    pub adam_m: Vec<f32>,
    pub adam_v: Vec<f32>,
    /// Adam step count.
    pub adam_t: u32,
}

/// Diagnostics from the most recent [`Optimizer::tell`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EsStepStats {
    /// ‖g‖₂ of the shaped-fitness gradient estimate (before weight decay).
    pub grad_norm: f32,
    /// ‖Δθ‖₂ of the update applied to the mean.
    pub step_norm: f32,
    /// Number of non-finite fitness values that were ranked worst.
    pub non_finite: usize,
}

/// OpenAI-ES with antithetic sampling, centred-rank shaping, Adam and weight
/// decay. See the module documentation for the details.
#[derive(Debug, Clone)]
pub struct OpenAiEs {
    s: OpenAiEsState,
    grad: Vec<f32>,
    noise: Vec<f32>,
    last: EsStepStats,
}

impl OpenAiEs {
    /// # Panics
    /// If `cfg` is invalid (see [`EsConfig::validate`]).
    pub fn new(initial_mean: Vec<f32>, cfg: EsConfig, seed: u64) -> Self {
        if let Err(e) = cfg.validate() {
            panic!("invalid EsConfig: {e}");
        }
        let dim = initial_mean.len();
        Self::from_state(OpenAiEsState {
            sigma: cfg.sigma,
            learning_rate: cfg.learning_rate,
            config: cfg,
            seed,
            generation: 0,
            mean: initial_mean,
            adam_m: vec![0.0; dim],
            adam_v: vec![0.0; dim],
            adam_t: 0,
        })
    }

    /// Rebuilds an optimiser from [`Optimizer::save`]'s output; it continues
    /// bit-identically.
    pub fn restore(state: OptimizerState) -> Result<Self, BrainError> {
        match state {
            OptimizerState::OpenAiEs(s) => Self::restore_state(s),
            other => Err(BrainError::WrongOptimizer {
                expected: "open_ai_es",
                got: other.kind(),
            }),
        }
    }

    pub fn restore_state(s: OpenAiEsState) -> Result<Self, BrainError> {
        s.config.validate()?;
        let dim = s.mean.len();
        if s.adam_m.len() != dim || s.adam_v.len() != dim {
            return Err(BrainError::CorruptState("Adam moment length differs from the mean".into()));
        }
        if !(s.sigma.is_finite() && s.sigma > 0.0 && s.learning_rate.is_finite()) {
            return Err(BrainError::CorruptState("non-finite sigma or learning rate".into()));
        }
        if s.mean.iter().chain(&s.adam_m).chain(&s.adam_v).any(|v| !v.is_finite()) {
            return Err(BrainError::CorruptState("non-finite value in the state".into()));
        }
        Ok(Self::from_state(s))
    }

    fn from_state(s: OpenAiEsState) -> Self {
        let dim = s.mean.len();
        Self {
            s,
            grad: vec![0.0; dim],
            noise: vec![0.0; dim],
            last: EsStepStats::default(),
        }
    }

    pub fn config(&self) -> &EsConfig {
        &self.s.config
    }

    /// New values for the population, σ, the learning rate and weight
    /// decay, from the next generation on; the mean, Adam's moments and
    /// step count and the generation counter stay. A σ or learning rate
    /// that changes starts again from the new value (any annealing then
    /// goes on from there); one that does not change keeps its current,
    /// possibly annealed, value. The other settings stay as they are.
    ///
    /// A changed population is sound because noise is drawn per pair from
    /// `(seed, generation, pair)`: the next generation draws pairs
    /// `0..population / 2` of its own counter, whatever the population of
    /// earlier generations was, and [`Optimizer::tell`] takes one fitness
    /// per candidate of the population in force. Refused, with nothing
    /// changed, if the result is invalid (see [`EsConfig::validate`]).
    pub fn retune(&mut self, population: usize, sigma: f32, learning_rate: f32, weight_decay: f32) -> Result<(), BrainError> {
        let mut c = self.s.config.clone();
        c.population = population;
        c.sigma = sigma;
        c.learning_rate = learning_rate;
        c.weight_decay = weight_decay;
        c.validate()?;
        if c.sigma != self.s.config.sigma {
            self.s.sigma = c.sigma;
        }
        if c.learning_rate != self.s.config.learning_rate {
            self.s.learning_rate = c.learning_rate;
        }
        self.s.config = c;
        Ok(())
    }

    /// Current σ (after any annealing).
    pub fn sigma(&self) -> f32 {
        self.s.sigma
    }

    /// Current learning rate (after any annealing).
    pub fn learning_rate(&self) -> f32 {
        self.s.learning_rate
    }

    pub fn seed(&self) -> u64 {
        self.s.seed
    }

    pub fn last_step(&self) -> EsStepStats {
        self.last
    }

    /// Writes `ε_k` of the current generation into `out`.
    pub fn noise(&self, pair: usize, out: &mut [f32]) {
        fill_normal(self.noise_key(pair), 0, out);
    }

    fn noise_key(&self, pair: usize) -> u64 {
        derive_key(&[self.s.seed, 0xE5, self.s.generation as u64, pair as u64])
    }
}

impl Optimizer for OpenAiEs {
    fn dim(&self) -> usize {
        self.s.mean.len()
    }

    fn population(&self) -> usize {
        self.s.config.population
    }

    fn generation(&self) -> u32 {
        self.s.generation
    }

    fn mean(&self) -> &[f32] {
        &self.s.mean
    }

    fn candidate(&self, i: usize, out: &mut [f32]) {
        assert!(i < self.population(), "candidate index out of range");
        assert_eq!(out.len(), self.dim(), "candidate length");
        self.noise(i / 2, out);
        let step = if i.is_multiple_of(2) { self.s.sigma } else { -self.s.sigma };
        for (o, &m) in out.iter_mut().zip(&self.s.mean) {
            *o = m + step * *o;
        }
    }

    fn tell(&mut self, fitness: &[f32]) {
        let p = self.population();
        assert_eq!(fitness.len(), p, "one fitness per candidate");
        let (util, non_finite) = centred_ranks(fitness);

        // Gradient estimate g = (1/P) Σ_k (u+ − u−) ε_k.
        self.grad.fill(0.0);
        let mut noise = std::mem::take(&mut self.noise);
        for k in 0..p / 2 {
            let w = util[2 * k] - util[2 * k + 1];
            if w == 0.0 {
                continue; // adds exactly zero
            }
            self.noise(k, &mut noise);
            for (g, &e) in self.grad.iter_mut().zip(&noise) {
                *g += w * e;
            }
        }
        self.noise = noise;
        let inv_p = 1.0 / p as f32;
        let mut g2 = 0.0f64;
        for g in &mut self.grad {
            *g *= inv_p;
            g2 += (*g as f64) * (*g as f64);
        }

        // Adam on the loss −F (+ λ/2‖θ‖² when coupled).
        let c = &self.s.config;
        let lr = self.s.learning_rate;
        let (b1, b2, eps) = (c.adam_beta1, c.adam_beta2, c.adam_epsilon);
        let coupled = match c.weight_decay_mode {
            WeightDecay::Coupled => c.weight_decay,
            WeightDecay::Decoupled => 0.0,
        };
        let decoupled_keep = match c.weight_decay_mode {
            WeightDecay::Coupled => 1.0,
            WeightDecay::Decoupled => 1.0 - lr * c.weight_decay,
        };
        self.s.adam_t += 1;
        let t = self.s.adam_t as i32;
        let step_size =
            (lr as f64 * (1.0 - (b2 as f64).powi(t)).sqrt() / (1.0 - (b1 as f64).powi(t))) as f32;
        let mut d2 = 0.0f64;
        let st = &mut self.s;
        for j in 0..st.mean.len() {
            let theta = st.mean[j];
            let d = -self.grad[j] + coupled * theta;
            let m = b1 * st.adam_m[j] + (1.0 - b1) * d;
            let v = b2 * st.adam_v[j] + (1.0 - b2) * d * d;
            st.adam_m[j] = m;
            st.adam_v[j] = v;
            let new = theta * decoupled_keep - step_size * m / (v.sqrt() + eps);
            d2 += ((new - theta) as f64).powi(2);
            st.mean[j] = new;
        }

        st.generation += 1;
        st.sigma = (st.sigma * st.config.sigma_decay).max(st.config.sigma_min);
        st.learning_rate = (st.learning_rate * st.config.learning_rate_decay)
            .max(st.config.learning_rate_min);
        self.last = EsStepStats {
            grad_norm: g2.sqrt() as f32,
            step_norm: d2.sqrt() as f32,
            non_finite,
        };
    }

    fn save(&self) -> OptimizerState {
        OptimizerState::OpenAiEs(self.s.clone())
    }
}

/// Centred-rank utilities in `[-0.5, 0.5]` (best = +0.5), ties sharing their
/// average rank, non-finite values ranked worst. Also returns the number of
/// non-finite inputs.
pub fn centred_ranks(fitness: &[f32]) -> (Vec<f32>, usize) {
    let n = fitness.len();
    let mut non_finite = 0;
    let key: Vec<f32> = fitness
        .iter()
        .map(|&f| {
            if f.is_finite() {
                f
            } else {
                non_finite += 1;
                f32::NEG_INFINITY
            }
        })
        .collect();
    let mut idx: Vec<usize> = (0..n).collect();
    // Normalise -0.0 to 0.0 so it ties with +0.0 under total_cmp.
    let k = |i: usize| key[i] + 0.0;
    idx.sort_by(|&a, &b| k(a).total_cmp(&k(b)).then(a.cmp(&b)));
    let mut util = vec![0.0f32; n];
    if n < 2 {
        return (util, non_finite);
    }
    let scale = 1.0 / (n - 1) as f64;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && k(idx[j]) == k(idx[i]) {
            j += 1;
        }
        // Ranks i..j-1 share their mean.
        let r = (i + j - 1) as f64 * 0.5;
        let u = (r * scale - 0.5) as f32;
        for &id in &idx[i..j] {
            util[id] = u;
        }
        i = j;
    }
    (util, non_finite)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_basic() {
        let (u, nf) = centred_ranks(&[3.0, 1.0, 2.0]);
        assert_eq!(u, vec![0.5, -0.5, 0.0]);
        assert_eq!(nf, 0);
    }

    #[test]
    fn ranks_ties_and_non_finite() {
        let (u, nf) = centred_ranks(&[1.0, f32::NAN, 1.0, f32::INFINITY, 5.0]);
        assert_eq!(nf, 2);
        // NaN and +inf tie at ranks 0,1 → 0.5; the two 1.0s at ranks 2,3 → 2.5.
        assert_eq!(u[1], u[3]);
        assert_eq!(u[1], (0.5 / 4.0 - 0.5) as f32);
        assert_eq!(u[0], u[2]);
        assert_eq!(u[0], (2.5 / 4.0 - 0.5) as f32);
        assert_eq!(u[4], 0.5);
        let (u, _) = centred_ranks(&[-0.0, 0.0]);
        assert_eq!(u, vec![0.0, 0.0]);
        let (u, _) = centred_ranks(&[7.0; 6]);
        assert!(u.iter().all(|&x| x == 0.0));
    }
}
