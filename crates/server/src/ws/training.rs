//! Training-run and replay messages.
//!
//! Run control goes through `AppState::runs` (see [`crate::runs`]); the
//! results (`RunUpdate`, `Gen`, `Eval`) reach every socket through the
//! broadcast channel, so a successful command gets no direct reply. Errors
//! are answered on this connection only.
//!
//! Replays are computed off the runtime, at most [`REPLAY_CONCURRENCY`] at a
//! time per connection with at most [`MAX_PENDING_REPLAYS`] accepted, and
//! answered with `ServerMsg::Replay` immediately followed by its binary
//! message (one queue item, so nothing can come in between).

use super::{Outbox, Session};
use crate::runs::{OpError, train_error};
use crate::state::AppState;
use crate::store::check_id;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tobor_model::{
    BrainSnapshot, ClientMsg, CourseRef, CourseSpec, ReplayWho, RobotSpec, ServerMsg, Severity,
    TrainConfig, validate_course,
};
use tobor_train::{MAX_SWARM, ReplayRequest};
use tokio::sync::Semaphore;

/// Replays computed at the same time for one connection.
pub const REPLAY_CONCURRENCY: usize = 2;
/// Replays accepted (queued or computing) per connection; more are refused.
pub const MAX_PENDING_REPLAYS: usize = 8;

/// Per-connection replay bookkeeping.
pub struct Replays {
    next_id: u32,
    pending: Arc<AtomicUsize>,
    slots: Arc<Semaphore>,
}

impl Default for Replays {
    fn default() -> Self {
        Replays {
            next_id: 1,
            pending: Arc::new(AtomicUsize::new(0)),
            slots: Arc::new(Semaphore::new(REPLAY_CONCURRENCY)),
        }
    }
}

fn reply(out: &Outbox, r: Result<(), OpError>, request_id: Option<u32>) {
    if let Err(e) = r {
        out.error(e.message, request_id, e.issues);
    }
}

pub async fn handle(session: &mut Session, msg: ClientMsg) {
    let state = session.state.clone();
    let out = session.out.clone();
    match msg {
        ClientMsg::TrainStart { robot_id, config } => {
            reply(&out, start(&state, robot_id, config).await, None)
        }
        ClientMsg::TrainResume { run_id } => {
            let r = async {
                let library = library(&state).await?;
                state.runs.resume(&run_id, library).await.map(|_| ())
            }
            .await;
            reply(&out, r, None)
        }
        ClientMsg::TrainPause { run_id } => reply(&out, state.runs.set_paused(&run_id, true), None),
        ClientMsg::TrainUnpause { run_id } => {
            reply(&out, state.runs.set_paused(&run_id, false), None)
        }
        ClientMsg::TrainStop { run_id } => reply(&out, state.runs.stop(&run_id).await, None),
        ClientMsg::SearchStart {
            robot_id,
            config,
            search,
            rounds,
        } => {
            let r = async {
                let robot = robot_of(&state, &robot_id).await?;
                let library = library(&state).await?;
                state.searches.start(robot, config, search, rounds, library).await.map(|_| ())
            }
            .await;
            reply(&out, r, None)
        }
        ClientMsg::SearchResume { search_id, rounds } => {
            let r = async {
                let library = library(&state).await?;
                state.searches.resume(&search_id, rounds, library).await.map(|_| ())
            }
            .await;
            reply(&out, r, None)
        }
        ClientMsg::SearchPause { search_id } => reply(&out, state.searches.set_paused(&search_id, true), None),
        ClientMsg::SearchUnpause { search_id } => reply(&out, state.searches.set_paused(&search_id, false), None),
        ClientMsg::SearchStop { search_id } => reply(&out, state.searches.stop(&search_id).await, None),
        ClientMsg::SearchEvolve { search_id, on } => {
            reply(&out, state.searches.set_evolving(&search_id, on).await, None)
        }
        ClientMsg::ReplayRequest {
            request_id,
            run_id,
            generation,
            course,
            who,
        } => replay(session, request_id, run_id, generation, course, who),
        _ => {}
    }
}

async fn library(state: &AppState) -> Result<Vec<CourseSpec>, OpError> {
    let st = state.clone();
    tokio::task::spawn_blocking(move || st.library.courses.list())
        .await
        .map_err(|e| OpError::new(format!("Internal error: {e}")))?
        .map_err(OpError::from)
}

async fn robot_of(state: &AppState, robot_id: &str) -> Result<RobotSpec, OpError> {
    if !check_id(robot_id) {
        return Err(OpError::new(format!("No robot with id \"{robot_id}\".")));
    }
    let st = state.clone();
    let id = robot_id.to_string();
    tokio::task::spawn_blocking(move || st.library.robots.get(&id))
        .await
        .map_err(|e| OpError::new(format!("Internal error: {e}")))??
        .ok_or_else(|| OpError::new(format!("No robot with id \"{robot_id}\".")))
}

async fn start(state: &AppState, robot_id: String, config: TrainConfig) -> Result<(), OpError> {
    let robot = robot_of(state, &robot_id).await?;
    let library = library(state).await?;
    state.runs.start(robot, config, library).await.map(|_| ())
}

fn replay(
    session: &mut Session,
    request_id: u32,
    run_id: String,
    generation: Option<u32>,
    course: CourseRef,
    who: ReplayWho,
) {
    let r = &mut session.replays;
    if r.pending.load(Ordering::SeqCst) >= MAX_PENDING_REPLAYS {
        session.out.error(
            format!("Too many replays in progress (at most {MAX_PENDING_REPLAYS})."),
            Some(request_id),
            Vec::new(),
        );
        return;
    }
    let replay_id = r.next_id;
    r.next_id = r.next_id.wrapping_add(1).max(1);
    r.pending.fetch_add(1, Ordering::SeqCst);
    let pending = r.pending.clone();
    let slots = r.slots.clone();
    let state = session.state.clone();
    let out = session.out.clone();
    tokio::spawn(async move {
        let _permit = slots.acquire_owned().await;
        if !out.is_closed() {
            let job = tokio::task::spawn_blocking(move || {
                compute(&state, replay_id, &run_id, generation, course, who)
            })
            .await
            .unwrap_or_else(|e| Err(OpError::new(format!("Internal error: {e}"))));
            match job {
                Ok(data) => {
                    out.replay(
                        &ServerMsg::Replay {
                            request_id,
                            header: data.header,
                        },
                        data.bytes.into(),
                    );
                }
                Err(e) => {
                    out.error(e.message, Some(request_id), e.issues);
                }
            }
        }
        pending.fetch_sub(1, Ordering::SeqCst);
    });
}

fn resolve_course(
    state: &AppState,
    course: CourseRef,
    robot: &RobotSpec,
    config: &TrainConfig,
    reference_scale: Option<f32>,
) -> Result<CourseSpec, OpError> {
    match course {
        // Same arithmetic as the trainer's own course generation.
        CourseRef::RunGenerated { seed, difficulty } => {
            if !difficulty.is_finite() {
                return Err(OpError::new("Difficulty must be a finite number."));
            }
            let scale = reference_scale.unwrap_or_else(|| robot.scale());
            Ok(tobor_terrain::generate(&tobor_model::GenParams {
                seed,
                difficulty,
                scale,
                length: config.terrain.course_length_scales * scale,
                features: config.terrain.features.clone(),
            }))
        }
        CourseRef::Library { id } => {
            let missing = || OpError::new(format!("No course with id \"{id}\"."));
            if !check_id(&id) {
                return Err(missing());
            }
            state.library.courses.get(&id)?.ok_or_else(missing)
        }
        CourseRef::Generated { params } => {
            if !(params.difficulty.is_finite() && params.scale.is_finite() && params.length.is_finite())
            {
                return Err(OpError::new("Generator parameters must be finite numbers."));
            }
            Ok(tobor_terrain::generate(&params))
        }
        CourseRef::Inline { course } => {
            let issues: Vec<_> = validate_course(&course)
                .into_iter()
                .filter(|i| i.severity == Severity::Error)
                .collect();
            if issues.is_empty() {
                Ok(course)
            } else {
                Err(OpError {
                    message: "The course is not valid.".into(),
                    issues,
                })
            }
        }
    }
}

/// Blocking: resolves brain and course and records the replay.
fn compute(
    state: &AppState,
    replay_id: u32,
    run_id: &str,
    generation: Option<u32>,
    course: CourseRef,
    who: ReplayWho,
) -> Result<tobor_train::ReplayData, OpError> {
    struct Source {
        robot: RobotSpec,
        config: TrainConfig,
        brain: BrainSnapshot,
        sigma: f32,
        generation: u32,
        body_values: Option<Vec<f32>>,
        body_step: f32,
        nudges: Option<Vec<f32>>,
        reference_scale: Option<f32>,
    }
    // `None` on an active run = its live champion; otherwise a checkpoint.
    let live = if generation.is_none() {
        state.runs.live(run_id)
    } else {
        None
    };
    let src = match live {
        Some((shared, Some(champ))) => Source {
            robot: shared.robot.clone(),
            config: shared.config.clone(),
            brain: champ.brain.clone(),
            sigma: champ.sigma,
            generation: champ.generation,
            body_values: champ.body_values.clone(),
            body_step: champ.body_step,
            nudges: champ.nudges.clone(),
            reference_scale: champ.reference_scale,
        },
        _ => {
            let cp = state.runs.checkpoint(run_id, generation)?;
            Source {
                brain: cp.brain(),
                sigma: cp.sigma(),
                generation: cp.generation(),
                body_values: cp.body_values(),
                body_step: cp.body_step(),
                nudges: cp.nudges(),
                reference_scale: cp.reference_scale(),
                robot: cp.robot().clone(),
                config: cp.config().clone(),
            }
        }
    };
    let course = resolve_course(state, course, &src.robot, &src.config, src.reference_scale)?;
    let who = match who {
        ReplayWho::Swarm { count } => ReplayWho::Swarm {
            count: count.min(MAX_SWARM),
        },
        w => w,
    };
    tobor_train::replay(&ReplayRequest {
        replay_id,
        run_id,
        generation: src.generation,
        robot: &src.robot,
        brain: &src.brain,
        config: &src.config,
        sigma: src.sigma,
        nudges: src.nudges.as_deref(),
        reference_scale: src.reference_scale,
        course: &course,
        who,
        body: src.body_values.as_deref().map(|values| tobor_train::ReplayBody {
            values,
            step: src.body_step,
        }),
    })
    .map_err(train_error)
}
