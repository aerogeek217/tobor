//! Replay recording: a champion with its neuron activations, or a swarm of
//! perturbed individuals, encoded as a binary trajectory message.

use crate::rollout::drive;
use crate::{TrainError, episode_fitness, seeds};
use rayon::prelude::*;
use tobor_brain::Mlp;
use tobor_model::{
    BrainSnapshot, CourseSpec, EpisodeResult, Randomization, ReplayHeader, ReplayRobotInfo,
    ReplayWho, RobotSpec, TRAJ_FPS, TRAJ_KIND_REPLAY, TrainConfig, TrajHeader,
    encode_trajectory, io_layout,
};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint, TICK_HZ};

/// Largest swarm a replay may ask for.
pub const MAX_SWARM: u32 = 256;

/// Swarm replays keep one frame every this many control ticks (30 fps):
/// they are for watching a crowd, and at 60 fps a large swarm on a long
/// course is tens of megabytes. Champion replays keep every tick.
pub const SWARM_FRAME_TICKS: u64 = 2;

// Champion replays: one trajectory frame per control tick.
const _: () = assert!(TRAJ_FPS == TICK_HZ);

/// A finished replay: `header` for `ServerMsg::Replay` and `bytes` = the
/// complete binary trajectory message.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayData {
    pub header: ReplayHeader,
    pub bytes: Vec<u8>,
}

/// The body side of a replay of a run that tunes its body.
#[derive(Debug, Clone, Copy)]
pub struct ReplayBody<'a> {
    /// The champion's body values (`Checkpoint::body_values`).
    pub values: &'a [f32],
    /// `Checkpoint::body_step`: a swarm robot's body value `k` is
    /// `values[k] + s · sigma · step · ε`.
    pub step: f32,
}

/// What to replay.
#[derive(Debug, Clone, Copy)]
pub struct ReplayRequest<'a> {
    pub replay_id: u32,
    pub run_id: &'a str,
    /// Checkpoint generation the brain came from (also keys the swarm noise).
    pub generation: u32,
    pub robot: &'a RobotSpec,
    pub brain: &'a BrainSnapshot,
    /// Fitness weights, time limit (`TrainConfig::episode_secs`) and seed
    /// come from here.
    pub config: &'a TrainConfig,
    /// Perturbation size for swarms of an evolution run.
    pub sigma: f32,
    /// For a reinforcement run (`Checkpoint::nudges`, `Trainer::nudges`):
    /// the spread of the random nudges per output. A swarm is then the
    /// champion's brain with nudges added to its commands instead of
    /// perturbed parameters, and `sigma` is not used.
    pub nudges: Option<&'a [f32]>,
    /// The scale the run is pinned to (`Checkpoint::reference_scale`):
    /// time limits and observation scales use it instead of `robot`'s own.
    pub reference_scale: Option<f32>,
    pub course: &'a CourseSpec,
    pub who: ReplayWho,
    /// `Some` for a run that tunes its body (`config.body` must then be
    /// set): every robot is simulated, and listed in
    /// `ReplayHeader::bodies`, with its own body. `robot` stays the design.
    pub body: Option<ReplayBody<'a>>,
}

struct Recorded {
    /// `frames × stride` floats.
    data: Vec<f32>,
    frames: usize,
    result: EpisodeResult,
    /// The robot's own body, with body tuning.
    body: Option<RobotSpec>,
}

/// Records a replay.
///
/// - [`ReplayWho::Champion`]: one robot; `extra` = every neuron activation
///   per frame in `Mlp::forward_trace` order (inputs, hidden layers, outputs).
/// - [`ReplayWho::Swarm`]: robot 0 is the champion, robot `r ≥ 1` is
///   `mean + s · sigma · ε_⌊(r−1)/2⌋` with `s = +1` for odd `r` and `−1` for
///   even `r` (antithetic pairs; `ε` from [`seeds::swarm_key`], so the same
///   request always gives the same swarm); `extra` = 0; simulated in parallel.
///   With [`ReplayRequest::nudges`] (a reinforcement run) robot `r ≥ 1` is
///   instead the champion with random nudges, as in training: at tick `t`
///   output `j` gets `nudges[j] · ε` added, `ε` element `t · n_outputs + j`
///   of the normal stream keyed by `seeds::swarm_key(seed, generation, r)`.
///
/// With [`ReplayRequest::body`] each robot also has its own body: the
/// champion's from the given values, a swarm robot's from the same
/// antithetic noise vector continued past the brain parameters (scaled by
/// `step`), all with the design's reference scale.
///
/// No randomization. Champion replays run at [`TRAJ_FPS`] (60): frame `f`
/// shows the state at `f / 60` seconds; frame 0 is the spawn pose and each
/// tick adds one frame, so an episode of `n` ticks has `n + 1` valid frames.
/// A champion frame's activations are the brain's response to that frame's
/// observation (the action taken from it). Swarm replays run at
/// `TRAJ_FPS / SWARM_FRAME_TICKS` (30): frame `f` is the state after tick
/// `2f`, and a robot whose episode ends on an odd tick gets its final state
/// as one extra last frame (`⌈n / 2⌉ + 1` valid frames for `n` ticks). The
/// header's `fps` says which. Robots that end early are padded by repeating
/// their last frame.
pub fn replay(req: &ReplayRequest) -> Result<ReplayData, TrainError> {
    let brain = req.brain;
    let expected = io_layout(req.robot, &brain.spec);
    if brain.layout != expected {
        return Err(TrainError::BadBrain(
            "the brain's input/output layout does not match the robot".into(),
        ));
    }
    let (mlp, params) =
        Mlp::from_snapshot(brain).map_err(|e| TrainError::BadBrain(e.to_string()))?;
    if params.iter().any(|v| !v.is_finite()) {
        return Err(TrainError::BadBrain("non-finite parameter".into()));
    }
    if let Some(s) = req.reference_scale
        && !(s.is_finite() && s > 0.0)
    {
        return Err(TrainError::BadRequest("reference scale must be positive".into()));
    }
    let design_scale = req.reference_scale.unwrap_or_else(|| req.robot.scale());
    let max_secs = req.config.episode_secs(design_scale, req.course);
    if !(max_secs.is_finite() && max_secs > 0.0 && max_secs <= 600.0) {
        return Err(TrainError::BadRequest("episode time limit out of range".into()));
    }
    let robot_bp = match req.reference_scale {
        None => RobotBlueprint::new(req.robot, &brain.spec)?,
        Some(s) => RobotBlueprint::with_reference_scale(req.robot, &brain.spec, s)?,
    };
    let course_bp = CourseBlueprint::new(req.course)?;
    let morph = match (&req.body, &req.config.body) {
        (Some(b), Some(t)) => {
            if b.values.iter().any(|v| !v.is_finite()) || !(b.step.is_finite() && b.step > 0.0) {
                return Err(TrainError::BadRequest("non-finite body value".into()));
            }
            Some(tobor_morph::Morph::new(req.robot, t))
        }
        (Some(_), None) => {
            return Err(TrainError::BadRequest("body values for a run that does not tune its body".into()));
        }
        (None, _) => None,
    };
    // The body of robot `r` (0 = the champion) and its blueprint.
    let body_of = |r: u32| -> Option<RobotSpec> {
        let (m, b) = (morph.as_ref()?, req.body?);
        let mut v = b.values.to_vec();
        if r > 0 {
            let pair = (r - 1) / 2;
            let sign = if (r - 1).is_multiple_of(2) { 1.0 } else { -1.0 };
            let n = params.len();
            let mut noise = vec![0.0; n + v.len()];
            tobor_brain::rng::fill_normal(seeds::swarm_key(req.config.seed, req.generation, pair), 0, &mut noise);
            for (x, e) in v.iter_mut().zip(&noise[n..]) {
                *x += sign * req.sigma * b.step * e;
            }
        }
        Some(m.body(&v))
    };
    let blueprint_of = |body: &Option<RobotSpec>| -> Result<RobotBlueprint, TrainError> {
        match body {
            Some(b) => Ok(RobotBlueprint::with_reference_scale(b, &brain.spec, design_scale)?),
            None => Ok(robot_bp.clone()),
        }
    };
    let opts = EpisodeOptions {
        seed: 0,
        randomization: Randomization::NONE,
        max_secs,
        terminate: true,
    };
    let n_parts = robot_bp.n_parts();
    let n_movers = course_bp.n_movers();
    // Positions per robot-frame: the parts, then the moving parts
    // (trajectory format 2). Every robot has its own copy of the moving
    // parts.
    let tf = 3 * n_parts + 3 * n_movers;

    let (recs, extra): (Vec<Recorded>, usize) = match req.who {
        ReplayWho::Champion => {
            let extra = mlp.activation_count();
            let n_out = mlp.n_outputs();
            let stride = tf + extra;
            let mut data = Vec::new();
            let body = body_of(0);
            let bp = blueprint_of(&body)?;
            let mut ep = Episode::new(&bp, &course_bp, &opts);
            let mut obs = vec![0.0; mlp.n_inputs()];
            let mut act = vec![0.0; n_out];
            let push = |ep: &Episode, o: &[f32], data: &mut Vec<f32>| {
                let base = data.len();
                data.resize(base + stride, 0.0);
                ep.write_frame(&mut data[base..base + tf]);
                mlp.forward_trace(&params, o, &mut data[base + tf..base + stride]);
            };
            drive(&mut ep, &mut obs, &mut act, None, |ep, o, a| {
                push(ep, o, &mut data);
                a.copy_from_slice(&data[data.len() - n_out..]);
            })
            .expect("uncancellable rollout always finishes");
            ep.observe(&mut obs);
            push(&ep, &obs, &mut data);
            let frames = data.len() / stride;
            (
                vec![Recorded {
                    data,
                    frames,
                    result: ep.result(),
                    body,
                }],
                extra,
            )
        }
        ReplayWho::Swarm { count } => {
            if count == 0 || count > MAX_SWARM {
                return Err(TrainError::BadRequest(format!(
                    "swarm size must be from 1 to {MAX_SWARM}"
                )));
            }
            if let Some(n) = req.nudges {
                if n.len() != mlp.n_outputs() || n.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
                    return Err(TrainError::BadRequest(
                        "nudges must be one finite spread ≥ 0 per output".into(),
                    ));
                }
                if req.body.is_some() {
                    return Err(TrainError::BadRequest("a reinforcement run has no tuned body".into()));
                }
            } else if !(req.sigma.is_finite() && req.sigma >= 0.0) {
                return Err(TrainError::BadRequest("sigma must be finite and ≥ 0".into()));
            }
            let n_out = mlp.n_outputs();
            let recs = (0..count)
                .into_par_iter()
                .map(|r| -> Result<Recorded, TrainError> {
                    let mut p = params.clone();
                    // Reinforcement: robot r ≥ 1 is the champion with nudges.
                    let nudge = req
                        .nudges
                        .filter(|_| r > 0)
                        .map(|n| (n, seeds::swarm_key(req.config.seed, req.generation, r)));
                    let mut noise = vec![0.0f32; n_out];
                    if r > 0 && nudge.is_none() {
                        let pair = (r - 1) / 2;
                        let sign = if (r - 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                        let mut noise = vec![0.0; p.len()];
                        tobor_brain::rng::fill_normal(
                            seeds::swarm_key(req.config.seed, req.generation, pair),
                            0,
                            &mut noise,
                        );
                        for (v, e) in p.iter_mut().zip(&noise) {
                            *v += sign * req.sigma * e;
                        }
                    }
                    let mut policy = tobor_brain::MlpPolicy::new(&mlp, p);
                    let body = body_of(r);
                    let bp = blueprint_of(&body)?;
                    let mut ep = Episode::new(&bp, &course_bp, &opts);
                    let mut obs = vec![0.0; mlp.n_inputs()];
                    let mut act = vec![0.0; mlp.n_outputs()];
                    let mut data = Vec::new();
                    drive(&mut ep, &mut obs, &mut act, None, |ep, o, a| {
                        if ep.ticks() % SWARM_FRAME_TICKS == 0 {
                            let base = data.len();
                            data.resize(base + tf, 0.0);
                            ep.write_frame(&mut data[base..]);
                        }
                        policy.act(o, a);
                        if let Some((spread, key)) = nudge {
                            tobor_brain::rng::fill_normal(key, ep.ticks() as usize * n_out, &mut noise);
                            for ((x, s), e) in a.iter_mut().zip(spread).zip(&noise) {
                                *x += s * e;
                            }
                        }
                    })
                    .expect("uncancellable rollout always finishes");
                    // The final state: the next sampled frame, or one extra
                    // frame when the episode ended between samples.
                    let base = data.len();
                    data.resize(base + tf, 0.0);
                    ep.write_frame(&mut data[base..]);
                    Ok(Recorded {
                        frames: data.len() / tf,
                        data,
                        result: ep.result(),
                        body,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            (recs, 0)
        }
    };

    let fps = match req.who {
        ReplayWho::Champion => TRAJ_FPS,
        ReplayWho::Swarm { .. } => TRAJ_FPS / SWARM_FRAME_TICKS as f32,
    };
    let stride = tf + extra;
    let n_frames = recs.iter().map(|r| r.frames).max().unwrap_or(1);
    let mut data = Vec::with_capacity(recs.len() * n_frames * stride);
    for r in &recs {
        data.extend_from_slice(&r.data);
        let last = &r.data[r.data.len() - stride..];
        for _ in r.frames..n_frames {
            data.extend_from_slice(last);
        }
    }
    let traj = TrajHeader {
        n_movers: n_movers as u32,
        id: req.replay_id,
        n_robots: recs.len() as u32,
        n_parts: n_parts as u32,
        n_frames: n_frames as u32,
        extra: extra as u32,
        fps,
        kind: TRAJ_KIND_REPLAY,
    };
    let bytes = encode_trajectory(&traj, &data);
    let header = ReplayHeader {
        n_movers: n_movers as u32,
        replay_id: req.replay_id,
        run_id: req.run_id.to_string(),
        generation: req.generation,
        course: req.course.clone(),
        mirrored: course_bp.mirrored(),
        fps,
        n_parts: n_parts as u32,
        n_frames: n_frames as u32,
        extra: extra as u32,
        robots: recs
            .iter()
            .map(|r| ReplayRobotInfo {
                frames: r.frames as u32,
                result: r.result,
                fitness: episode_fitness(&r.result, &req.config.fitness, max_secs),
            })
            .collect(),
        brain: match req.who {
            ReplayWho::Champion => Some(brain.clone()),
            ReplayWho::Swarm { .. } => None,
        },
        bodies: recs.iter().filter_map(|r| r.body.clone()).collect(),
    };
    Ok(ReplayData { header, bytes })
}
