//! The episode loop shared by training, evaluation and replays, so all three
//! simulate exactly the same thing.

use std::sync::atomic::{AtomicBool, Ordering};
use tobor_brain::{Mlp, MlpPolicy};
use tobor_model::EpisodeResult;
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint};

/// How often (in ticks) a running episode checks the cancel flag.
const CANCEL_POLL_TICKS: u64 = 128;

/// Outcome of one finished episode.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rollout {
    pub result: EpisodeResult,
    pub physics_steps: u64,
}

/// Runs `ep` to its end: observe → `decide` → sanitise → step. `decide`
/// receives the episode (before the step), the observation and a zeroed
/// action buffer. Actions are clamped to [−1, 1] and non-finite ones zeroed,
/// exactly like `tobor_sim::run_episode`. Returns `None` if `cancel` was
/// raised before the episode ended.
pub(crate) fn drive(
    ep: &mut Episode,
    obs: &mut [f32],
    actions: &mut [f32],
    cancel: Option<&AtomicBool>,
    mut decide: impl FnMut(&Episode, &[f32], &mut [f32]),
) -> Option<Rollout> {
    loop {
        if let Some(c) = cancel
            && ep.ticks() % CANCEL_POLL_TICKS == 0
            && c.load(Ordering::Relaxed)
        {
            return None;
        }
        ep.observe(obs);
        actions.fill(0.0);
        decide(ep, obs, actions);
        for a in actions.iter_mut() {
            *a = if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 };
        }
        if ep.step(actions).is_some() || ep.faulted() {
            break;
        }
    }
    Some(Rollout {
        result: ep.result(),
        physics_steps: ep.physics_steps(),
    })
}

/// Per-thread reusable state for training rollouts.
pub(crate) struct Worker {
    pub policy: MlpPolicy,
    /// The individual's whole optimiser vector: the brain parameters, then
    /// any body values (which the policy does not use).
    pub params: Vec<f32>,
    n_brain: usize,
    obs: Vec<f32>,
    actions: Vec<f32>,
    /// Which individual's parameters `policy` currently holds.
    pub loaded: Option<usize>,
}

impl Worker {
    pub fn new(mlp: &Mlp) -> Self {
        Self::with_extra(mlp, 0)
    }

    /// A worker whose `params` also hold `extra` body values after the
    /// brain parameters.
    pub fn with_extra(mlp: &Mlp, extra: usize) -> Self {
        let n = mlp.param_count();
        Self {
            policy: MlpPolicy::new(mlp, vec![0.0; n]),
            params: vec![0.0; n + extra],
            n_brain: n,
            obs: vec![0.0; mlp.n_inputs()],
            actions: vec![0.0; mlp.n_outputs()],
            loaded: None,
        }
    }

    /// Loads `self.params` into the policy, tagged as individual `who`.
    pub fn load(&mut self, who: usize) {
        self.policy.set_params(&self.params[..self.n_brain]);
        self.loaded = Some(who);
    }

    /// One episode with the currently loaded policy.
    pub fn run(
        &mut self,
        robot: &RobotBlueprint,
        course: &CourseBlueprint,
        opts: &EpisodeOptions,
        cancel: Option<&AtomicBool>,
    ) -> Option<Rollout> {
        let mut ep = Episode::new(robot, course, opts);
        let policy = &mut self.policy;
        drive(&mut ep, &mut self.obs, &mut self.actions, cancel, |_, o, a| {
            policy.act(o, a)
        })
    }
}
