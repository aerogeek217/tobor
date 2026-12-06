//! A simple elitist genetic algorithm (truncation selection + Gaussian
//! mutation, no crossover), in the style of Such et al. 2017, "Deep
//! Neuroevolution". Exists mainly to show that [`Optimizer`] is not
//! ES-specific; OpenAI-ES is the recommended default.
//!
//! Each generation, candidate 0 is the current champion unchanged (elitism),
//! and every other candidate is a parent drawn uniformly from the elite set
//! plus `σ·ε`, with the parent choice and `ε` both derived from
//! `(seed, generation, i)`. `tell` keeps the top `elites` candidates
//! (ties broken by lower index; non-finite fitness ranked worst) as the next
//! elite set, best first.

use crate::rng::{SplitMix64, derive_key, fill_normal};
use crate::{BrainError, Optimizer, OptimizerState};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GaConfig {
    pub population: usize,
    /// Mutation standard deviation.
    pub sigma: f32,
    /// Number of parents kept each generation.
    pub elites: usize,
}

impl Default for GaConfig {
    fn default() -> Self {
        Self {
            population: 512,
            sigma: 0.02,
            elites: 20,
        }
    }
}

impl GaConfig {
    pub fn validate(&self) -> Result<(), BrainError> {
        if self.population < 2 {
            return Err(BrainError::InvalidConfig("population must be at least 2".into()));
        }
        if self.elites == 0 || self.elites > self.population {
            return Err(BrainError::InvalidConfig("elites must be in 1..=population".into()));
        }
        if !(self.sigma.is_finite() && self.sigma > 0.0) {
            return Err(BrainError::InvalidConfig("sigma must be positive".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaState {
    pub config: GaConfig,
    pub seed: u64,
    pub generation: u32,
    /// Current parents, best first. Non-empty; all the same length.
    pub elites: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct ElitistGa {
    s: GaState,
}

impl ElitistGa {
    /// # Panics
    /// If `cfg` is invalid.
    pub fn new(initial: Vec<f32>, cfg: GaConfig, seed: u64) -> Self {
        if let Err(e) = cfg.validate() {
            panic!("invalid GaConfig: {e}");
        }
        Self {
            s: GaState {
                config: cfg,
                seed,
                generation: 0,
                elites: vec![initial],
            },
        }
    }

    pub fn restore(state: OptimizerState) -> Result<Self, BrainError> {
        match state {
            OptimizerState::ElitistGa(s) => Self::restore_state(s),
            other => Err(BrainError::WrongOptimizer {
                expected: "elitist_ga",
                got: other.kind(),
            }),
        }
    }

    pub fn restore_state(s: GaState) -> Result<Self, BrainError> {
        s.config.validate()?;
        let Some(first) = s.elites.first() else {
            return Err(BrainError::CorruptState("no elites".into()));
        };
        if s.elites.iter().any(|e| e.len() != first.len()) {
            return Err(BrainError::CorruptState("elites differ in length".into()));
        }
        Ok(Self { s })
    }

    fn key(&self, i: usize) -> u64 {
        derive_key(&[self.s.seed, 0x6A, self.s.generation as u64, i as u64])
    }
}

impl Optimizer for ElitistGa {
    fn dim(&self) -> usize {
        self.s.elites[0].len()
    }

    fn population(&self) -> usize {
        self.s.config.population
    }

    fn generation(&self) -> u32 {
        self.s.generation
    }

    fn mean(&self) -> &[f32] {
        &self.s.elites[0]
    }

    fn candidate(&self, i: usize, out: &mut [f32]) {
        assert!(i < self.population(), "candidate index out of range");
        assert_eq!(out.len(), self.dim(), "candidate length");
        if i == 0 {
            out.copy_from_slice(&self.s.elites[0]);
            return;
        }
        let key = self.key(i);
        let parent = &self.s.elites[SplitMix64::new(key).next_below(self.s.elites.len())];
        fill_normal(key, 0, out);
        let sigma = self.s.config.sigma;
        for (o, &p) in out.iter_mut().zip(parent) {
            *o = p + sigma * *o;
        }
    }

    fn tell(&mut self, fitness: &[f32]) {
        let p = self.population();
        assert_eq!(fitness.len(), p, "one fitness per candidate");
        let key = |i: usize| {
            let f = fitness[i];
            if f.is_finite() { f + 0.0 } else { f32::NEG_INFINITY }
        };
        let mut idx: Vec<usize> = (0..p).collect();
        idx.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        let dim = self.dim();
        let elites: Vec<Vec<f32>> = idx[..self.s.config.elites]
            .iter()
            .map(|&i| {
                let mut v = vec![0.0; dim];
                self.candidate(i, &mut v);
                v
            })
            .collect();
        self.s.elites = elites;
        self.s.generation += 1;
    }

    fn save(&self) -> OptimizerState {
        OptimizerState::ElitistGa(self.s.clone())
    }
}
