//! Tobor's brain: the policy network and the optimiser that trains it.
//!
//! Pure numerics, no physics dependency, deterministic.
//!
//! - [`Mlp`] / [`MlpPolicy`]: a fully connected tanh network over a flat `f32`
//!   parameter vector whose layout is fixed by
//!   [`tobor_model::BrainSnapshot::params`].
//! - [`Optimizer`]: an ask/tell interface ([`Optimizer::candidate`] /
//!   [`Optimizer::tell`]) so the trainer evaluates candidates however it likes.
//!   [`OpenAiEs`] is the default implementation; [`ElitistGa`] is a simple
//!   alternative behind the same trait.
//! - [`grad`]: the backward pass of the same network, Adam and a Gaussian
//!   policy over its outputs; [`ppo`]: proximal policy optimisation on top
//!   of them (the reinforcement learner's update step). A brain trained
//!   this way is an ordinary [`tobor_model::BrainSnapshot`].
//! - [`rng`]: the small deterministic PRNG and Gaussian sampler both use.

pub mod es;
pub mod ga;
pub mod grad;
pub mod inherit;
pub mod mlp;
pub mod ppo;
pub mod rng;

pub use es::{EsConfig, EsStepStats, OpenAiEs, OpenAiEsState, WeightDecay};
pub use ga::{ElitistGa, GaConfig, GaState};
pub use grad::{Adam, BLOCK, BlockNet, GradScratch, OutputKind, gaussian};
pub use mlp::{Mlp, MlpPolicy, Scratch, snapshot};
pub use ppo::{Batch, Ppo, PpoConfig, PpoState, UpdateStats};

use serde::{Deserialize, Serialize};
use std::fmt;

/// Ask/tell black-box optimiser over a flat `f32` vector, maximising fitness.
///
/// Usage per generation: evaluate `candidate(i)` for every
/// `i in 0..population()` (in any order, on any threads), then call `tell`
/// with all fitnesses in candidate order.
pub trait Optimizer: Send + Sync {
    fn dim(&self) -> usize;
    fn population(&self) -> usize;
    /// Generations completed (number of `tell` calls so far).
    fn generation(&self) -> u32;
    /// The current best estimate ("champion") parameters.
    fn mean(&self) -> &[f32];
    /// Writes candidate `i` (0..population) of the current generation into
    /// `out` (`out.len() == dim()`). Pure with respect to the optimiser's
    /// state: may be called in any order, from any thread, any number of
    /// times, always giving the same result within a generation.
    fn candidate(&self, i: usize, out: &mut [f32]);
    /// Fitness of every candidate of the current generation, in candidate
    /// order (higher is better; NaN and ±∞ count as worst). Advances one
    /// generation.
    fn tell(&mut self, fitness: &[f32]);
    /// Full state for checkpointing. Restoring it (see [`restore_optimizer`])
    /// continues bit-identically.
    fn save(&self) -> OptimizerState;
}

/// Serialisable optimiser state, tagged by optimiser kind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OptimizerState {
    OpenAiEs(OpenAiEsState),
    ElitistGa(GaState),
}

impl OptimizerState {
    /// The `type` tag used in serialised form.
    pub fn kind(&self) -> &'static str {
        match self {
            OptimizerState::OpenAiEs(_) => "open_ai_es",
            OptimizerState::ElitistGa(_) => "elitist_ga",
        }
    }
}

/// Rebuilds whichever optimiser produced `state`.
pub fn restore_optimizer(state: OptimizerState) -> Result<Box<dyn Optimizer>, BrainError> {
    Ok(match state {
        OptimizerState::OpenAiEs(s) => Box::new(OpenAiEs::restore_state(s)?),
        OptimizerState::ElitistGa(s) => Box::new(ElitistGa::restore_state(s)?),
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum BrainError {
    /// A parameter vector has the wrong length for its network shape.
    ParamCount { expected: usize, got: usize },
    InvalidConfig(String),
    CorruptState(String),
    /// `restore` was given another optimiser's state.
    WrongOptimizer { expected: &'static str, got: &'static str },
}

impl fmt::Display for BrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BrainError::ParamCount { expected, got } => {
                write!(f, "expected {expected} parameters, got {got}")
            }
            BrainError::InvalidConfig(m) => write!(f, "invalid optimiser config: {m}"),
            BrainError::CorruptState(m) => write!(f, "corrupt optimiser state: {m}"),
            BrainError::WrongOptimizer { expected, got } => {
                write!(f, "expected {expected} state, got {got}")
            }
        }
    }
}

impl std::error::Error for BrainError {}
