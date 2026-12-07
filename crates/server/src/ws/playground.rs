//! The live playground: one real-time simulation per connection.
//!
//! The simulation runs on its own OS thread (never on the async runtime) at
//! `TICK_HZ` in real time. Commands reach it through a std channel; dropping
//! the [`Playground`] handle closes that channel and the thread exits within
//! one tick. Frames go out through the connection's [`Outbox`], which drops
//! them when the client falls behind.

use super::{Outbox, Session};
use axum::body::Bytes;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tobor_model::{
    BrainSpec, CourseSpec, Issue, IssueTarget, RobotSpec, ServerMsg, Severity, TRAJ_FPS,
    TRAJ_HEADER_BYTES, TRAJ_KIND_PLAYGROUND, TrajHeader, validate_course, validate_robot,
};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint, SimError, TICK_HZ};

/// Handle to a running playground. Dropping it stops the simulation thread.
pub struct Playground {
    cmd: std_mpsc::Sender<Cmd>,
    n_outputs: usize,
}

enum Cmd {
    Input(Vec<f32>),
    Reset,
}

/// Counts live simulation threads; decrements when the thread exits.
struct LiveGuard(Arc<AtomicUsize>);

impl Drop for LiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn errors_only(issues: Vec<Issue>) -> Vec<Issue> {
    issues
        .into_iter()
        .filter(|i| i.severity == Severity::Error)
        .collect()
}

/// Ends the current playground (if any) so none of its frames are sent
/// after this point. Returns true if one was running.
fn end_current(session: &mut Session) -> bool {
    let was = session.playground.take().is_some();
    session.out.generation.fetch_add(1, Ordering::AcqRel);
    was
}

pub async fn start(session: &mut Session, robot: RobotSpec, course: CourseSpec) {
    end_current(session);

    let mut issues = errors_only(validate_robot(&robot));
    let course_issues = errors_only(validate_course(&course));
    let robot_bad = !issues.is_empty();
    let course_bad = !course_issues.is_empty();
    issues.extend(course_issues);
    if robot_bad || course_bad {
        let message = match (robot_bad, course_bad) {
            (true, true) => "The robot and the course are not valid.",
            (true, false) => "The robot is not valid.",
            _ => "The course is not valid.",
        };
        session.out.error(message, None, issues);
        return;
    }

    let built = tokio::task::spawn_blocking(move || {
        let r = RobotBlueprint::new(&robot, &BrainSpec::default())?;
        let c = CourseBlueprint::new(&course)?;
        Ok::<_, SimError>((r, c))
    })
    .await;
    let (robot_bp, course_bp) = match built {
        Ok(Ok(bp)) => bp,
        Ok(Err(e)) => {
            let issues = match &e {
                SimError::InvalidRobot(i) | SimError::InvalidCourse(i) => errors_only(i.clone()),
                SimError::InvalidBrain(m) => vec![Issue {
                    severity: Severity::Error,
                    target: IssueTarget::Robot,
                    message: m.clone(),
                }],
            };
            session
                .out
                .error(format!("Cannot simulate: {e}"), None, issues);
            return;
        }
        Err(e) => {
            session
                .out
                .error(format!("Cannot simulate: {e}"), None, Vec::new());
            return;
        }
    };

    let generation = session.out.generation.fetch_add(1, Ordering::AcqRel) + 1;
    let n_outputs = robot_bp.n_outputs();
    session.out.send(&ServerMsg::PlaygroundStarted {
        layout: robot_bp.layout().clone(),
        n_parts: robot_bp.n_parts() as u32,
        n_movers: course_bp.n_movers() as u32,
        mirrored: course_bp.mirrored(),
    });

    let (cmd_tx, cmd_rx) = std_mpsc::channel();
    let live = session.state.playgrounds.clone();
    live.fetch_add(1, Ordering::SeqCst);
    let guard = LiveGuard(live);
    let out = session.out.clone();
    let spawned = std::thread::Builder::new()
        .name("playground".into())
        .spawn(move || {
            let _guard = guard;
            simulate(robot_bp, course_bp, cmd_rx, out, generation);
        });
    match spawned {
        Ok(_) => {
            session.playground = Some(Playground {
                cmd: cmd_tx,
                n_outputs,
            })
        }
        Err(e) => {
            end_current(session);
            session
                .out
                .error(format!("Cannot start the simulation thread: {e}"), None, Vec::new());
            session.out.send(&ServerMsg::PlaygroundStopped);
        }
    }
}

pub fn input(session: &mut Session, actions: Vec<f32>) {
    let Some(pg) = &session.playground else {
        session
            .out
            .error("No playground is running.", None, Vec::new());
        return;
    };
    if actions.len() != pg.n_outputs {
        session.out.error(
            format!(
                "Expected {} motor command(s), got {}.",
                pg.n_outputs,
                actions.len()
            ),
            None,
            Vec::new(),
        );
        return;
    }
    let actions = actions
        .into_iter()
        .map(|a| if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 })
        .collect();
    if pg.cmd.send(Cmd::Input(actions)).is_err() {
        // The thread already ended (fault); it has told the client.
        session.playground = None;
    }
}

pub fn reset(session: &mut Session) {
    let Some(pg) = &session.playground else {
        session
            .out
            .error("No playground is running.", None, Vec::new());
        return;
    };
    if pg.cmd.send(Cmd::Reset).is_err() {
        session.playground = None;
    }
}

pub fn stop(session: &mut Session) {
    end_current(session);
    session.out.send(&ServerMsg::PlaygroundStopped);
}

/// The simulation thread.
fn simulate(
    robot: RobotBlueprint,
    course: CourseBlueprint,
    cmd: std_mpsc::Receiver<Cmd>,
    out: Outbox,
    generation: u64,
) {
    let opts = EpisodeOptions {
        terminate: false,
        ..EpisodeOptions::default()
    };
    let mut ep = Episode::new(&robot, &course, &opts);
    let n_parts = ep.n_parts();
    let n_movers = ep.n_movers();
    let n_in = ep.n_inputs();
    let n_out = ep.n_outputs();
    let header = TrajHeader {
        n_movers: n_movers as u32,
        id: 0,
        n_robots: 1,
        n_parts: n_parts as u32,
        n_frames: 1,
        extra: (n_in + n_out) as u32,
        fps: TRAJ_FPS,
        kind: TRAJ_KIND_PLAYGROUND,
    };
    let header_bytes = header.to_bytes();
    let mut actions = vec![0.0f32; n_out];
    let mut data = vec![0.0f32; header.data_len()];
    let mut bytes = Vec::with_capacity(TRAJ_HEADER_BYTES + 4 * data.len());

    let period = Duration::from_secs_f64(1.0 / TICK_HZ as f64);
    let mut next = Instant::now();
    loop {
        // Commands.
        loop {
            match cmd.try_recv() {
                Ok(Cmd::Input(a)) => actions = a,
                Ok(Cmd::Reset) => ep = Episode::new(&robot, &course, &opts),
                Err(std_mpsc::TryRecvError::Empty) => break,
                Err(std_mpsc::TryRecvError::Disconnected) => return,
            }
        }
        // A newer playground replaced this one.
        if out.generation.load(Ordering::Acquire) != generation {
            return;
        }

        ep.step(&actions);
        if ep.faulted() {
            if out.generation.load(Ordering::Acquire) == generation {
                // Make sure no later frame of ours goes out, then tell the client.
                out.generation.fetch_add(1, Ordering::AcqRel);
                out.error(
                    "The simulation became unstable and was stopped. Try Reset or start again.",
                    None,
                    Vec::new(),
                );
                out.send(&ServerMsg::PlaygroundStopped);
            }
            return;
        }
        // Drove or fell off the world: put the robot back at the start
        // rather than letting it fall forever.
        if ep.out_of_bounds() {
            ep = Episode::new(&robot, &course, &opts);
        }

        // Part transforms, moving-part transforms, observation, actions.
        let tf = 3 * (n_parts + n_movers);
        ep.write_frame(&mut data[..tf]);
        ep.observe(&mut data[tf..tf + n_in]);
        data[tf + n_in..].copy_from_slice(&actions);
        bytes.clear();
        bytes.extend_from_slice(&header_bytes);
        for v in &data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if !out.frame(generation, Bytes::copy_from_slice(&bytes)) {
            return;
        }

        // Real-time pacing on an absolute schedule; if we fall far behind
        // (machine stalled), resynchronise instead of fast-forwarding.
        next += period;
        let now = Instant::now();
        if now > next + Duration::from_millis(250) {
            next = now;
        }
        if next > now {
            std::thread::sleep(next - now);
        }
    }
}
