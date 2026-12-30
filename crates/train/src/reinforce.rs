//! The reinforcement learner (`Learner::Reinforcement`): one brain learns
//! from feedback at every tick, by proximal policy optimisation with
//! generalised advantage estimates ([`tobor_brain::ppo`]).
//!
//! # One round
//!
//! 1. **Courses**: exactly a generation's (see the crate docs).
//! 2. **Attempts**: `settings.attempts` complete attempts; attempt `i` runs
//!    course `i mod C` (`C` courses this round), with the usual
//!    randomization drawn from [`seeds::attempt_seed`]. At every tick the
//!    brain's output `μ` gets a random nudge: the command sent is
//!    `a = μ + σ ⊙ ε` (then clamped to [−1, 1] by the simulator), with `σ`
//!    the learned spread per output and `ε` from [`seeds::nudge_key`].
//!    The champion (the brain without nudges) also runs every course once,
//!    with the generation's episode seed for that course slot, exactly like
//!    an evolution champion.
//! 3. **Advantages**: per attempt, `δ_t = r_t + γ·V(s_{t+1}) − V(s_t)` and
//!    `A_t = Σ_k (γλ)^k δ_{t+k}`, with `γ = exp(−1 / (horizon_secs ·
//!    TICK_HZ))` and `λ = gae_lambda`. After the last tick `V = 0` if the
//!    attempt reached the goal, fell, left the course or stalled (the attempt
//!    really ended there), and `V(s_T)` of the final observation if time ran
//!    out (it was cut short). Value targets are `A_t + V(s_t)`.
//! 4. **Update**: one [`tobor_brain::Ppo::update`] over every tick of every
//!    attempt (settings `clip`, `epochs`, `minibatch`; constants below). The
//!    step size starts at `learning_rate` and adapts after every gradient
//!    step to keep its approximate KL divergence near [`DESIRED_KL`]; the
//!    adapted value is part of the checkpoint.
//!
//! # Why these defaults (measured on the Walker, see `docs/measurements.md`)
//!
//! - The action change in the feedback is measured on the brain's own
//!   commands, not the nudged ones (see below): measured on the nudged
//!   ones, the nudges' spread fell from 0.5 to 0.05 within 1700 rounds.
//! - Adaptive step size: with a fixed 3·10⁻⁴ the Walker needed 4–7 minutes
//!   to reach 15 of 32 new courses; adapting (it settles near 6·10⁻⁴) got
//!   there in 2–3.
//! - `horizon_secs` 10 rather than 3: discounting makes progress made
//!   sooner worth more, which pushes toward a fast, bouncy run; the longer
//!   horizon weighs speed less against gait quality.
//!
//! # Feedback per tick
//!
//! Built from the ingredients of the attempt score (`FitnessWeights`, see
//! [`crate::episode_fitness`]), all multiplied by [`FEEDBACK_SCALE`]:
//!
//! ```text
//! r_t = FEEDBACK_SCALE · ( Δp_t / g_t
//!                          − effort_penalty · e_t / (max_secs · TICK_HZ)
//!                          + [reached at t] · (finish_bonus + speed_bonus · (1 − secs / max_secs)) / G
//!                          − [fell at t] · fall_penalty )
//! g_t = 1 + posture_penalty · q_t + slip_penalty · s_t + smoothness_penalty · c_t
//! ```
//!
//! - `Δp_t`: the gain in best progress this tick (`EpisodeResult::progress`,
//!   so 0 when not beating the best so far, and the remainder up to 1 on
//!   the tick the goal is reached). Over an attempt these sum to its
//!   progress.
//! - `q_t`, `e_t`: this tick's posture and effort, the per-tick terms whose
//!   means are `EpisodeResult::{posture, effort}` (from
//!   `tobor_sim::Episode::running_sums`).
//! - `c_t = min(1, mean_j |μ_j(t) − μ_j(t−1)| / 2)` (0 on the first tick):
//!   the per-tick term of `EpisodeResult::action_change`, measured on the
//!   brain's own commands `μ` rather than on the nudged ones. The nudges
//!   are the learner's exploration, not the brain's behaviour; measured on
//!   them, the smoothness term mostly penalised the nudges' size (white
//!   noise of spread 0.5 alone makes `c_t` ≈ 0.28) and drove the spread
//!   down until exploration stopped. For the brain without nudges it is
//!   exactly the attempt score's measure.
//! - `s_t = min(1, S_t / F_t)`: slip, as the attempt score measures it
//!   (distance skated ÷ distance progressed), over the last moments instead
//!   of the whole attempt: `S` and `F` are exponential moving averages, with
//!   time constant [`SLIP_WINDOW_SECS`], of the metres skated and the
//!   metres of best progress per tick. It only matters on ticks with
//!   progress, where `F > 0`.
//! - `G`: the attempt's gait divisor (`FitnessWeights::gait_divisor`) at
//!   arrival, which also divides the bonuses in the attempt score.
//! - `max_secs`: the attempt's time limit; `secs`: its time at arrival.
//!
//! So, as in the attempt score, gait quality *divides* what is earned:
//! progress made upright, with planted feet and smooth commands is worth
//! more, but progress is always worth more than standing still, and there
//! is no running cost that would make ending the attempt early (falling)
//! attractive — the only subtracted terms are the small effort cost and
//! the fall penalty itself.

use crate::rollout::{Rollout, Worker};
use crate::{episode_fitness, seeds};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use tobor_brain::rng::fill_normal;
use tobor_brain::{Batch, Mlp, Ppo, PpoConfig, PpoState, UpdateStats, gaussian};
use tobor_model::{EndReason, EpisodeResult, FitnessWeights, Randomization, ReinforcementConfig};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint, RunningSums, TICK_HZ};

/// Every feedback term is multiplied by this, so value targets are of order
/// 1 (a walker earns a few tenths of an attempt score per few seconds).
pub const FEEDBACK_SCALE: f32 = 10.0;
/// Time constant of the moving averages behind the slip term, seconds.
pub const SLIP_WINDOW_SECS: f32 = 0.5;
/// Bounds of the learned spread of the nudges, in command units.
pub const MIN_NUDGE: f32 = 0.05;
pub const MAX_NUDGE: f32 = 1.0;
/// Gradient norm limit of each network per step.
pub const MAX_GRAD_NORM: f32 = 0.5;
/// The step size adapts so that a gradient step's approximate KL divergence
/// stays near this (`settings.learning_rate` is where it starts; see
/// `tobor_brain::PpoConfig::desired_kl`).
pub const DESIRED_KL: f32 = 0.01;
/// Weight of the policy's entropy in its loss.
pub const ENTROPY_COEF: f32 = 0.0;
/// The value network's output layer starts at this fraction of the usual
/// initial weight size.
pub const VALUE_OUT_INIT: f32 = 0.1;

/// How often (in ticks) a running attempt checks the cancel flag.
const CANCEL_POLL_TICKS: u64 = 128;

/// The update settings for `settings`.
pub fn ppo_config(s: &ReinforcementConfig) -> PpoConfig {
    PpoConfig {
        learning_rate: s.learning_rate,
        clip: s.clip,
        epochs: s.epochs as usize,
        minibatch: s.minibatch as usize,
        max_grad_norm: MAX_GRAD_NORM,
        entropy_coef: ENTROPY_COEF,
        min_log_std: MIN_NUDGE.ln(),
        max_log_std: MAX_NUDGE.ln(),
        target_kl: None,
        desired_kl: Some(DESIRED_KL),
    }
}

/// The two networks for a brain of shape `policy`.
pub fn ppo_for(policy: &Mlp, s: &ReinforcementConfig) -> Ppo {
    let mut sizes = vec![policy.n_inputs()];
    sizes.extend(s.value_hidden.iter().map(|&h| h as usize));
    sizes.push(1);
    Ppo {
        policy: policy.clone(),
        value: Mlp::from_layer_sizes(&sizes),
        config: ppo_config(s),
    }
}

/// Feedback of one attempt, summed over its ticks (before
/// [`FEEDBACK_SCALE`]), by term.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FeedbackTerms {
    /// `Σ Δp_t / g_t`.
    pub progress: f64,
    /// `Σ Δp_t · (1 − 1 / g_t)`: what gait quality took off the progress.
    pub gait_loss: f64,
    pub effort: f64,
    pub finish: f64,
    pub fall: f64,
    /// Diagnostics only (not part of [`Self::total`]): `gait_loss` split by
    /// term, each tick's loss shared in proportion to the term's part of
    /// `g_t − 1` (posture, slip, smoothness; they sum to `gait_loss`).
    pub gait_split: [f64; 3],
    /// Diagnostics only: the finish bonus before the attempt's gait divisor
    /// `G` divides it (`finish` is this ÷ `G`).
    pub finish_raw: f64,
    /// Diagnostics only: `Σ Δp_t` over ticks with progress, and
    /// `Σ Δp_t · g_t` (so their ratio is the progress-weighted mean divisor).
    pub raw_progress: f64,
    pub weighted_divisor: f64,
    /// [`RewardExperiment::flight_penalty`] × seconds with nothing touching
    /// (0 with the experiment off).
    pub flight: f64,
    /// [`RewardExperiment::excess_cost`] × progress beyond the speed cap
    /// (0 with the experiment off).
    pub excess: f64,
}

/// Experimental reward terms for the reinforcement learner (not part of
/// the contract; for measuring whether the reward can stop paying for
/// speed). All off by default, and with all off a run is bit-identical to
/// one without them. Kept in the checkpoint (only when on), so a resumed
/// run continues with the same reward.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RewardExperiment {
    /// Progress is paid per tick only up to this fraction of the speed
    /// reference: `Δp_t` counts at most `speed_cap · speed_ref(scale) /
    /// TICK_HZ / D` (`D` the start–goal distance). `None`: no cap.
    pub speed_cap: Option<f32>,
    /// The finish bonus has no time dependence: `finish_bonus` alone,
    /// without `speed_bonus · (1 − secs / max_secs)`.
    pub flat_finish: bool,
    /// The slip term measured on how fast the contact points slide while
    /// they touch: `s_t = min(1, S_t / (contact_slip · speed_ref))`, with
    /// `S_t` the summed sliding speed of the touching parts this tick
    /// (m/s), instead of metres skated per metre progressed. `None`: the
    /// standard slip term.
    pub contact_slip: Option<f32>,
    /// Subtracted for every second in which no part touches the ground
    /// (before [`FEEDBACK_SCALE`]). 0: off.
    pub flight_penalty: f32,
    /// With `speed_cap`: progress beyond the cap is not merely unpaid but
    /// costs `excess_cost` per unit (`Δp_t − cap`, not divided by the gait
    /// divisor), so at 1 the per-tick reward peaks at the cap speed. 0: off.
    pub excess_cost: f32,
    /// Ceiling of the contact-speed slip term `s_t` (with `contact_slip`).
    /// `None`: 1, as before; a large value keeps the slope while skating.
    pub contact_slip_max: Option<f32>,
}

impl RewardExperiment {
    /// True when every term is off.
    pub fn is_off(&self) -> bool {
        *self == RewardExperiment::default()
    }
}

impl FeedbackTerms {
    fn add(&mut self, o: &FeedbackTerms) {
        self.progress += o.progress;
        self.gait_loss += o.gait_loss;
        self.effort += o.effort;
        self.finish += o.finish;
        self.fall += o.fall;
        for (a, b) in self.gait_split.iter_mut().zip(&o.gait_split) {
            *a += b;
        }
        self.finish_raw += o.finish_raw;
        self.raw_progress += o.raw_progress;
        self.weighted_divisor += o.weighted_divisor;
        self.flight += o.flight;
        self.excess += o.excess;
    }

    /// The total (before [`FEEDBACK_SCALE`]).
    pub fn total(&self) -> f64 {
        let t = self.progress - self.effort + self.finish - self.fall;
        let t = if self.flight != 0.0 { t - self.flight } else { t };
        if self.excess != 0.0 { t - self.excess } else { t }
    }
}

/// Computes the feedback of each tick of one attempt (see the module docs).
pub struct Feedback {
    w: FitnessWeights,
    max_secs: f32,
    dist: f32,
    alpha: f64,
    sums: RunningSums,
    progress: f32,
    skated: f64,
    forward: f64,
    /// The brain's own commands of the previous tick (empty before the
    /// first).
    prev_commands: Vec<f32>,
    pub terms: FeedbackTerms,
    exp: RewardExperiment,
    /// `speed_ref` of the robot's reference scale (for the experiment).
    vref: f32,
}

impl Feedback {
    /// Starts tracking `ep` (before its first step).
    pub fn new(ep: &Episode, w: FitnessWeights, max_secs: f32) -> Feedback {
        Self::with_experiment(ep, w, max_secs, RewardExperiment::default(), 1.0)
    }

    /// [`Self::new`] with experimental terms; `scale` is the robot's
    /// reference scale (for `speed_ref`).
    pub fn with_experiment(ep: &Episode, w: FitnessWeights, max_secs: f32, exp: RewardExperiment, scale: f32) -> Feedback {
        Feedback {
            exp,
            vref: tobor_model::speed_ref(scale),
            w,
            max_secs,
            dist: ep.start_goal_distance(),
            alpha: 1.0 - (-1.0 / (SLIP_WINDOW_SECS as f64 * TICK_HZ as f64)).exp(),
            sums: ep.running_sums(),
            progress: ep.progress(),
            skated: 0.0,
            forward: 0.0,
            prev_commands: Vec::new(),
            terms: FeedbackTerms::default(),
        }
    }

    /// Feedback of the tick just stepped; `end` is what that step returned
    /// and `commands` the brain's own commands for it (its outputs before
    /// any nudge), from which the action change `c_t` is measured.
    pub fn tick(&mut self, ep: &Episode, end: Option<EndReason>, commands: &[f32]) -> f32 {
        let w = &self.w;
        let sums = ep.running_sums();
        let p = ep.progress();
        let dp = (p - self.progress).max(0.0) as f64;
        let posture = sums.posture - self.sums.posture;
        let change = if self.prev_commands.len() == commands.len() && !commands.is_empty() {
            let clamp = |a: f32| if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 };
            let d: f32 = commands.iter().zip(&self.prev_commands).map(|(a, b)| (clamp(*a) - clamp(*b)).abs()).sum();
            (0.5 * d / commands.len() as f32).clamp(0.0, 1.0) as f64
        } else {
            0.0
        };
        self.prev_commands.clear();
        self.prev_commands.extend_from_slice(commands);
        let effort = sums.effort - self.sums.effort;
        let skated = sums.skated - self.sums.skated;
        self.sums = sums;
        self.progress = p;
        self.skated += self.alpha * (skated - self.skated);
        self.forward += self.alpha * (dp * self.dist as f64 - self.forward);
        let mut t = FeedbackTerms::default();
        // Experimental: progress paid only up to the speed cap.
        let dp = match self.exp.speed_cap {
            Some(cap) => {
                let c = dp.min(cap as f64 * self.vref as f64 / TICK_HZ as f64 / self.dist.max(1e-3) as f64);
                if self.exp.excess_cost > 0.0 {
                    t.excess = self.exp.excess_cost as f64 * (dp - c);
                }
                c
            }
            None => dp,
        };
        if self.exp.flight_penalty > 0.0 && !ep.part_contacts().iter().any(|&c| c) {
            t.flight = self.exp.flight_penalty as f64 / TICK_HZ as f64;
        }
        if dp > 0.0 {
            let slip = match self.exp.contact_slip {
                Some(k) => (skated * TICK_HZ as f64 / (k as f64 * self.vref as f64))
                    .min(self.exp.contact_slip_max.map_or(1.0, f64::from)),
                None => {
                    if self.forward > 0.0 { (self.skated / self.forward).min(1.0) } else { 1.0 }
                }
            };
            let parts = [
                w.posture_penalty as f64 * posture,
                w.slip_penalty as f64 * slip,
                w.smoothness_penalty as f64 * change,
            ];
            let g = 1.0 + parts[0] + parts[1] + parts[2];
            t.progress = dp / g;
            t.gait_loss = dp - t.progress;
            if g > 1.0 {
                for (s, p) in t.gait_split.iter_mut().zip(parts) {
                    *s = t.gait_loss * p / (g - 1.0);
                }
            }
            t.raw_progress = dp;
            t.weighted_divisor = dp * g;
        }
        let limit_ticks = if self.max_secs.is_finite() && self.max_secs > 0.0 {
            self.max_secs as f64 * TICK_HZ as f64
        } else {
            1.0
        };
        t.effort = w.effort_penalty as f64 * effort / limit_ticks;
        match end {
            Some(EndReason::Reached) => {
                let r = ep.result();
                let frac = if self.max_secs.is_finite() && self.max_secs > 0.0 {
                    (r.secs / self.max_secs).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let bonus = if self.exp.flat_finish {
                    w.finish_bonus
                } else {
                    w.finish_bonus + w.speed_bonus * (1.0 - frac)
                };
                t.finish = (bonus / w.gait_divisor(&r)) as f64;
                t.finish_raw = bonus as f64;
            }
            Some(EndReason::Fell) => t.fall = w.fall_penalty as f64,
            _ => {}
        }
        self.terms.add(&t);
        (t.total() * FEEDBACK_SCALE as f64) as f32
    }
}

/// One finished attempt with nudges.
pub(crate) struct Attempt {
    obs: Vec<f32>,
    actions: Vec<f32>,
    log_probs: Vec<f32>,
    values: Vec<f32>,
    rewards: Vec<f32>,
    /// `V` after the last tick: 0 for a real end, `V(s_T)` when time ran out.
    bootstrap: f32,
    pub result: EpisodeResult,
    pub physics_steps: u64,
    pub terms: FeedbackTerms,
}

/// The policy's per-thread state for attempts.
struct AttemptWorker {
    mean_buf: Vec<f32>,
    scratch: tobor_brain::Scratch,
    value_scratch: Vec<f32>,
    noise: Vec<f32>,
    obs: Vec<f32>,
    action: Vec<f32>,
}

/// Everything an attempt needs besides its index.
pub(crate) struct AttemptCtx<'a> {
    pub ppo: &'a Ppo,
    pub state: &'a PpoState,
    pub robot: &'a RobotBlueprint,
    pub weights: FitnessWeights,
    pub randomization: Randomization,
    pub run_seed: u32,
    pub generation: u32,
    /// Experimental reward terms (off by default).
    pub experiment: RewardExperiment,
}

impl AttemptCtx<'_> {
    fn worker(&self) -> AttemptWorker {
        let n_out = self.ppo.policy.n_outputs();
        AttemptWorker {
            mean_buf: vec![0.0; n_out],
            scratch: self.ppo.policy.scratch(),
            value_scratch: self.ppo.value_scratch(),
            noise: vec![0.0; n_out],
            obs: vec![0.0; self.ppo.policy.n_inputs()],
            action: vec![0.0; n_out],
        }
    }

    /// Attempt `index` on `course` with time limit `max_secs`; `None` if
    /// cancelled.
    fn run(
        &self,
        w: &mut AttemptWorker,
        index: u32,
        course: &CourseBlueprint,
        max_secs: f32,
        cancel: &AtomicBool,
    ) -> Option<Attempt> {
        let opts = EpisodeOptions {
            seed: seeds::attempt_seed(self.run_seed, self.generation, index),
            randomization: self.randomization,
            max_secs,
            terminate: true,
        };
        let key = seeds::nudge_key(self.run_seed, self.generation, index);
        let n_in = self.ppo.policy.n_inputs();
        let n_out = self.ppo.policy.n_outputs();
        let s = self.state;
        let mut ep = Episode::new(self.robot, course, &opts);
        let mut fb = Feedback::with_experiment(&ep, self.weights, max_secs, self.experiment, self.robot.scale());
        let mut a = Attempt {
            obs: Vec::new(),
            actions: Vec::new(),
            log_probs: Vec::new(),
            values: Vec::new(),
            rewards: Vec::new(),
            bootstrap: 0.0,
            result: ep.result(),
            physics_steps: 0,
            terms: FeedbackTerms::default(),
        };
        let end = loop {
            if ep.ticks().is_multiple_of(CANCEL_POLL_TICKS) && cancel.load(Ordering::Relaxed) {
                return None;
            }
            let t = ep.ticks() as usize;
            ep.observe(&mut w.obs);
            self.ppo.policy.forward(&s.policy, &w.obs, &mut w.mean_buf, &mut w.scratch);
            fill_normal(key, t * n_out, &mut w.noise);
            gaussian::sample(&w.mean_buf, &s.log_std, &w.noise, &mut w.action);
            let logp = gaussian::log_prob(&w.mean_buf, &s.log_std, &w.action);
            let v = self.ppo.value_of(&s.value, &w.obs, &mut w.value_scratch);
            a.obs.extend_from_slice(&w.obs);
            a.actions.extend_from_slice(&w.action);
            a.log_probs.push(logp);
            a.values.push(v);
            // What the simulator does to any command (as `rollout::drive`).
            for x in w.action.iter_mut() {
                *x = if x.is_finite() { x.clamp(-1.0, 1.0) } else { 0.0 };
            }
            let end = ep.step(&w.action);
            a.rewards.push(fb.tick(&ep, end, &w.mean_buf));
            if end.is_some() || ep.faulted() {
                break end;
            }
        };
        debug_assert_eq!(a.obs.len(), a.log_probs.len() * n_in);
        if matches!(end, Some(EndReason::TimeUp)) {
            ep.observe(&mut w.obs);
            a.bootstrap = self.ppo.value_of(&s.value, &w.obs, &mut w.value_scratch);
        }
        a.result = ep.result();
        a.physics_steps = ep.physics_steps();
        a.terms = fb.terms;
        Some(a)
    }
}

/// What a round produced, for the trainer to commit.
pub(crate) struct RoundOut {
    pub attempts: Vec<Attempt>,
    /// The champion's episode on each course, in course order.
    pub champion: Vec<Rollout>,
}

/// A round's task: an attempt, or the champion on one course.
enum Task {
    Attempt(Attempt),
    Champion(Rollout),
}

/// Runs a round's attempts and the champion's episodes in parallel.
/// `courses[i]` with time limit `max_secs[i]`; the champion uses `champ_opts`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_round(
    ctx: &AttemptCtx,
    attempts: u32,
    courses: &[&CourseBlueprint],
    max_secs: &[f32],
    champ_opts: &[EpisodeOptions],
    mlp: &Mlp,
    cancel: &AtomicBool,
) -> Option<RoundOut> {
    let c = courses.len();
    let n_att = if c == 0 { 0 } else { attempts as usize };
    let tasks: Vec<Option<Task>> = (0..n_att + c)
        .into_par_iter()
        .map_init(
            || (ctx.worker(), None::<Worker>),
            |(aw, cw), i| {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                if i < n_att {
                    let ci = i % c;
                    ctx.run(aw, i as u32, courses[ci], max_secs[ci], cancel).map(Task::Attempt)
                } else {
                    let ci = i - n_att;
                    let w = cw.get_or_insert_with(|| {
                        let mut w = Worker::new(mlp);
                        w.params.copy_from_slice(&ctx.state.policy);
                        w.load(0);
                        w
                    });
                    w.run(ctx.robot, courses[ci], &champ_opts[ci], Some(cancel)).map(Task::Champion)
                }
            },
        )
        .collect();
    if cancel.load(Ordering::Relaxed) || tasks.iter().any(Option::is_none) {
        return None;
    }
    let mut out = RoundOut {
        attempts: Vec::with_capacity(n_att),
        champion: Vec::with_capacity(c),
    };
    for t in tasks.into_iter().flatten() {
        match t {
            Task::Attempt(a) => out.attempts.push(a),
            Task::Champion(r) => out.champion.push(r),
        }
    }
    Some(out)
}

/// Diagnostics of the last round, for the command line.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoundDiagnostics {
    /// Ticks in the batch.
    pub ticks: u64,
    /// Mean spread of the nudges after the update.
    pub nudge: f32,
    /// How much of the variance of the value targets the value network
    /// explained before the update: `1 − Var(R − V) / Var(R)`.
    pub explained_variance: f32,
    /// Feedback terms per attempt (mean over attempts, before
    /// [`FEEDBACK_SCALE`]).
    pub terms: FeedbackTerms,
    /// Mean |advantage| before normalisation.
    pub mean_abs_advantage: f32,
    pub update: UpdateStats,
    /// The step size after the update.
    pub learning_rate: f32,
    /// Wall-clock seconds spent running attempts and in the update.
    pub rollout_secs: f32,
    pub update_secs: f32,
}

/// Advantages and value targets of `attempts`, as one batch (in attempt
/// order), plus the explained variance.
pub(crate) struct Prepared {
    pub obs: Vec<f32>,
    pub actions: Vec<f32>,
    pub log_probs: Vec<f32>,
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
    pub explained_variance: f32,
}

pub(crate) fn prepare(attempts: &[Attempt], settings: &ReinforcementConfig) -> Prepared {
    let gamma = (-1.0 / (settings.horizon_secs as f64 * TICK_HZ as f64)).exp() as f32;
    let lambda = settings.gae_lambda;
    let n: usize = attempts.iter().map(|a| a.rewards.len()).sum();
    let mut p = Prepared {
        obs: Vec::with_capacity(attempts.iter().map(|a| a.obs.len()).sum()),
        actions: Vec::with_capacity(attempts.iter().map(|a| a.actions.len()).sum()),
        log_probs: Vec::with_capacity(n),
        advantages: Vec::with_capacity(n),
        returns: Vec::with_capacity(n),
        explained_variance: 0.0,
    };
    let mut adv = Vec::new();
    for a in attempts {
        let len = a.rewards.len();
        adv.clear();
        adv.resize(len, 0.0f32);
        let mut last = 0.0f32;
        for t in (0..len).rev() {
            let next = if t + 1 < len { a.values[t + 1] } else { a.bootstrap };
            let delta = a.rewards[t] + gamma * next - a.values[t];
            last = delta + gamma * lambda * last;
            adv[t] = last;
        }
        p.obs.extend_from_slice(&a.obs);
        p.actions.extend_from_slice(&a.actions);
        p.log_probs.extend_from_slice(&a.log_probs);
        p.advantages.extend_from_slice(&adv);
        p.returns.extend(adv.iter().zip(&a.values).map(|(x, v)| x + v));
    }
    // Explained variance of the values on the targets.
    if n > 1 {
        let values = attempts.iter().flat_map(|a| a.values.iter().copied());
        let (mut sr, mut sr2, mut se, mut se2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (r, v) in p.returns.iter().zip(values) {
            let (r, e) = (*r as f64, (*r - v) as f64);
            sr += r;
            sr2 += r * r;
            se += e;
            se2 += e * e;
        }
        let nf = n as f64;
        let var_r = sr2 / nf - (sr / nf).powi(2);
        let var_e = se2 / nf - (se / nf).powi(2);
        p.explained_variance = if var_r > 0.0 { (1.0 - var_e / var_r) as f32 } else { 0.0 };
    }
    p
}

/// Runs one update of `state` from `prepared`; `None` if cancelled.
pub(crate) fn update(ppo: &Ppo, state: &mut PpoState, p: &Prepared, cancel: &AtomicBool) -> Option<UpdateStats> {
    let batch = Batch {
        obs: &p.obs,
        actions: &p.actions,
        log_probs: &p.log_probs,
        advantages: &p.advantages,
        returns: &p.returns,
    };
    ppo.update(state, &batch, cancel)
}

/// Attempt scores of a round's attempts, guarded like evolution's.
pub(crate) fn attempt_scores(attempts: &[Attempt], max_secs_of: impl Fn(usize) -> f32, w: &FitnessWeights, worst: f32) -> Vec<f32> {
    attempts
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let f = episode_fitness(&a.result, w, max_secs_of(i));
            if f.is_finite() { f } else { worst }
        })
        .collect()
}

/// Mean feedback terms per attempt.
pub(crate) fn mean_terms(attempts: &[Attempt]) -> FeedbackTerms {
    let mut t = FeedbackTerms::default();
    for a in attempts {
        t.add(&a.terms);
    }
    let n = attempts.len().max(1) as f64;
    FeedbackTerms {
        progress: t.progress / n,
        gait_loss: t.gait_loss / n,
        effort: t.effort / n,
        finish: t.finish / n,
        fall: t.fall / n,
        gait_split: t.gait_split.map(|x| x / n),
        finish_raw: t.finish_raw / n,
        raw_progress: t.raw_progress / n,
        weighted_divisor: t.weighted_divisor / n,
        flight: t.flight / n,
        excess: t.excess / n,
    }
}
