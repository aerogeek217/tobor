mod common;

use common::{Client, In, TestServer, preset_course};
use futures_util::StreamExt;
use reqwest::StatusCode;
use std::time::Duration;
use tobor_model::{
    ApiError, ClientMsg, CourseRef, CourseRole, CourseSpec, EvalStats, GenParams, GenStats,
    IssueTarget, ReplayHeader, ReplayWho, RunDetail, RunStatus, RunSummary, ServerMsg,
    TRAJ_HEADER_BYTES, TRAJ_KIND_REPLAY, TerrainFeature, TrainConfig, TrajHeader,
};
use tokio_tungstenite::tungstenite::Message;

const T: Duration = Duration::from_secs(60);

/// A configuration small enough that a generation takes milliseconds.
fn tiny() -> TrainConfig {
    let mut c = TrainConfig::default();
    c.seed = 7;
    c.population = 16;
    c.courses_per_gen = 1;
    c.terrain.course_length_scales = 3.0;
    c.max_episode_secs = 3.0;
    c.eval_every = 2;
    c.checkpoint_every = 3;
    c.use_library_courses = false;
    c.brain.hidden = vec![8];
    c
}

fn start_msg() -> ClientMsg {
    ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    }
}

async fn wait_update(c: &mut Client, f: impl Fn(&RunSummary) -> bool) -> RunSummary {
    c.until(T, |m| match m {
        ServerMsg::RunUpdate { run } if f(run) => Some(run.clone()),
        _ => None,
    })
    .await
}

async fn wait_gen(c: &mut Client, at_least: u32) -> GenStats {
    c.until(T, |m| match m {
        ServerMsg::Gen { stats } if stats.generation >= at_least => Some(stats.clone()),
        _ => None,
    })
    .await
}

async fn wait_error(c: &mut Client) -> (String, Option<u32>, Vec<tobor_model::Issue>) {
    c.until(T, |m| match m {
        ServerMsg::Error {
            message,
            request_id,
            issues,
        } => Some((message.clone(), *request_id, issues.clone())),
        _ => None,
    })
    .await
}

async fn detail(s: &TestServer, id: &str) -> RunDetail {
    let res = reqwest::get(s.url(&format!("/api/runs/{id}"))).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    res.json().await.unwrap()
}

async fn list(s: &TestServer) -> Vec<RunSummary> {
    reqwest::get(s.url("/api/runs"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap()
}

/// Starts a tiny rover run and returns its creation `RunUpdate`.
async fn start_run(c: &mut Client) -> RunSummary {
    c.send(&start_msg()).await;
    wait_update(c, |r| r.status == RunStatus::Running).await
}

/// Saves a copy of rover (same body) as robot `id`: a robot has one brain,
/// so a test that needs two brains of rover's body trains the copy too.
async fn rover_copy(s: &TestServer, id: &str) {
    let mut r = common::preset_robot("rover");
    r.id = id.into();
    r.name = format!("Rover copy {id}");
    put_json(s, &format!("/api/robots/{id}"), &r).await;
}

/// Starts a tiny run of robot `robot_id` and returns its creation `RunUpdate`.
async fn start_run_of(c: &mut Client, robot_id: &str, config: TrainConfig) -> RunSummary {
    c.send(&ClientMsg::TrainStart {
        robot_id: robot_id.into(),
        config,
    })
    .await;
    wait_update(c, |r| r.robot_id == robot_id && r.status == RunStatus::Running).await
}

async fn stop_run(c: &mut Client, id: &str) -> RunSummary {
    c.send(&ClientMsg::TrainStop { run_id: id.into() }).await;
    wait_update(c, |r| r.id == id && r.status == RunStatus::Stopped).await
}

#[tokio::test(flavor = "multi_thread")]
async fn run_lifecycle_broadcasts_and_persistence() {
    let s = TestServer::start().await;
    let mut a = Client::connect(&s).await;
    let mut b = Client::connect(&s).await;

    a.send(&start_msg()).await;
    // Creation: RunUpdate, then the generation-0 evaluation and checkpoint.
    let created = match a.json().await {
        ServerMsg::RunUpdate { run } => run,
        other => panic!("expected run_update first, got {other:?}"),
    };
    assert_eq!(created.status, RunStatus::Running);
    assert_eq!(created.generation, 0);
    assert_eq!(created.robot_id, "rover");
    assert_eq!(created.last_checkpoint, None);
    let id = created.id.clone();
    assert!(tobor_server::store::check_id(&id), "{id}");
    let headline = match a.json().await {
        ServerMsg::Eval { stats } => {
            assert_eq!(stats.generation, 0);
            assert_eq!(stats.run_id, id);
            assert_eq!(stats.validation.n, tobor_train::VALIDATION_COURSES);
            // Generation 0 is at difficulty 0: the trained range is the
            // easiest few courses; the bins cover the whole set.
            assert_eq!(stats.validation_trained.n, tobor_model::VALIDATION_TRAINED_MIN);
            assert_eq!(stats.validation_bins.len(), tobor_train::VALIDATION_BINS);
            assert_eq!(stats.validation_bins.iter().map(|b| b.n).sum::<u32>(), stats.validation.n);
            // Presets: ledges, moving-parts and westward are test courses.
            assert_eq!(stats.test.unwrap().n, 3);
            stats.validation_trained.completion
        }
        other => panic!("expected eval, got {other:?}"),
    };
    match a.json().await {
        ServerMsg::RunUpdate { run } => {
            assert_eq!(run.last_checkpoint, Some(0));
            // The summary carries the trained-range completion.
            assert_eq!(run.validation_completion, Some(headline));
        }
        other => panic!("{other:?}"),
    }

    // The broadcast reaches the other socket too.
    let rb = wait_update(&mut b, |r| r.id == id).await;
    assert_eq!(rb.generation, 0);

    // Gen stream with increasing generations; evals every 2, checkpoints every 3.
    let mut gens = Vec::new();
    let mut evals = vec![0u32];
    let mut cps = vec![0u32];
    while gens.len() < 7 {
        match a.json().await {
            ServerMsg::Gen { stats } => gens.push(stats.generation),
            ServerMsg::Eval { stats } => evals.push(stats.generation),
            ServerMsg::RunUpdate { run } => {
                if let Some(c) = run.last_checkpoint
                    && cps.last() != Some(&c)
                {
                    cps.push(c);
                }
                assert_eq!(run.status, RunStatus::Running);
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(gens, (1..=7).collect::<Vec<_>>());
    assert!(evals.starts_with(&[0, 2, 4, 6]), "{evals:?}");
    assert!(cps.starts_with(&[0, 3, 6]), "{cps:?}");

    // A socket connecting mid-run learns about it from Hello.
    let (mut c, active) = Client::connect_hello(&s).await;
    assert_eq!(active.unwrap().id, id);

    // Only one run at a time; deleting an active run is refused.
    c.send(&start_msg()).await;
    let (msg, rid, _) = wait_error(&mut c).await;
    assert!(msg.contains(&id), "{msg}");
    assert_eq!(rid, None);
    let res = reqwest::Client::new()
        .delete(s.url(&format!("/api/runs/{id}")))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::CONFLICT);
    res.json::<ApiError>().await.unwrap();
    // The list shows the live summary.
    let l = list(&s).await;
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].status, RunStatus::Running);

    // Pause: a Paused update, then no more generations.
    a.send(&ClientMsg::TrainPause { run_id: id.clone() }).await;
    let paused = wait_update(&mut a, |r| r.status == RunStatus::Paused).await;
    // A generation abandoned for the pause is not reported, but one that
    // finished just before it may still be in the socket.
    tokio::time::sleep(Duration::from_millis(50)).await;
    while let Some(m) = a.try_recv(Duration::from_millis(50)).await {
        if let In::Json(ServerMsg::Gen { stats }) = &m {
            assert!(stats.generation <= paused.generation, "{m:?}");
        }
    }
    let quiet = a.try_recv(Duration::from_millis(600)).await;
    assert!(quiet.is_none(), "message while paused: {quiet:?}");
    let (_, active) = Client::connect_hello(&s).await;
    assert_eq!(active.unwrap().status, RunStatus::Paused);
    a.send(&ClientMsg::TrainPause { run_id: id.clone() }).await;
    assert!(wait_error(&mut a).await.0.contains("already paused"));

    // Unpause: Running again and generations resume where they stopped.
    a.send(&ClientMsg::TrainUnpause { run_id: id.clone() }).await;
    wait_update(&mut a, |r| r.status == RunStatus::Running).await;
    let g = wait_gen(&mut a, 0).await;
    assert_eq!(g.generation, paused.generation + 1);

    // Stop: Stopped, final checkpoint of the exact state on disk.
    wait_gen(&mut a, paused.generation + 4).await;
    let stopped = stop_run(&mut a, &id).await;
    assert_eq!(stopped.last_checkpoint, Some(stopped.generation));
    let cp_file = s
        .data_dir
        .join("runs")
        .join(&id)
        .join("checkpoints")
        .join(format!("gen-{:06}.json", stopped.generation));
    assert!(cp_file.is_file(), "{cp_file:?}");
    a.send(&ClientMsg::TrainStop { run_id: id.clone() }).await;
    assert!(wait_error(&mut a).await.0.contains("not training"));
    let (_, active) = Client::connect_hello(&s).await;
    assert!(active.is_none());

    // Detail matches what was broadcast.
    let d = detail(&s, &id).await;
    assert_eq!(d.summary, stopped);
    assert_eq!(d.gens.len() as u32, stopped.generation);
    assert!(
        d.gens
            .iter()
            .enumerate()
            .all(|(i, g)| g.generation == i as u32 + 1)
    );
    assert_eq!(d.evals[0].generation, 0);
    assert!(d.evals.iter().all(|e| e.generation % 2 == 0));
    // The evaluation at the stop's generation may have been given up for
    // the Stop: it is then owed, not recorded.
    let full = stopped.generation / 2 + 1;
    let n = d.evals.len() as u32;
    assert!(n == full || (stopped.generation % 2 == 0 && n + 1 == full), "{n} of {full}");
    let mut want_cps: Vec<u32> = (0..=stopped.generation).step_by(3).collect();
    if *want_cps.last().unwrap() != stopped.generation {
        want_cps.push(stopped.generation);
    }
    assert_eq!(d.checkpoints, want_cps);
    assert_eq!(d.robot.id, "rover");
    assert_eq!(d.config, tiny());
    assert_eq!(d.layout.n_outputs(), 2);

    // Resume continues from the stopped generation.
    a.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    let resumed = wait_update(&mut a, |r| r.status == RunStatus::Running).await;
    assert_eq!(resumed.generation, stopped.generation);
    let g = wait_gen(&mut a, 0).await;
    assert_eq!(g.generation, stopped.generation + 1);
    a.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    assert!(wait_error(&mut a).await.0.contains("already active"));
    stop_run(&mut a, &id).await;

    // Delete after stop.
    let res = reqwest::Client::new()
        .delete(s.url(&format!("/api/runs/{id}")))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NO_CONTENT);
    assert!(!s.data_dir.join("runs").join(&id).exists());
    assert!(list(&s).await.is_empty());
    let res = reqwest::get(s.url(&format!("/api/runs/{id}"))).await.unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

/// Everything but timing.
fn gen_key(g: &GenStats) -> (u32, [u32; 7], u32, u64) {
    (
        g.generation,
        [
            g.fitness_best.to_bits(),
            g.fitness_mean.to_bits(),
            g.fitness_median.to_bits(),
            g.champion_fitness.to_bits(),
            g.champion_completion.to_bits(),
            g.population_completion.to_bits(),
            g.difficulty.to_bits(),
        ],
        g.episodes,
        g.sim_steps.to_bits(),
    )
}

fn eval_key(e: &EvalStats) -> String {
    let mut e = e.clone();
    e.run_id.clear();
    serde_json::to_string(&e).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_and_resume_matches_an_uninterrupted_run() {
    const N: u32 = 12;
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;

    // Two brains of the same body: rover's and its copy's.
    rover_copy(&s, "rover-a").await;
    let a = start_run_of(&mut c, "rover-a", tiny()).await;
    wait_gen(&mut c, N).await;
    stop_run(&mut c, &a.id).await;

    let b = start_run(&mut c).await;
    wait_gen(&mut c, 4).await;
    let mid = stop_run(&mut c, &b.id).await;
    assert!(mid.generation < N);
    c.send(&ClientMsg::TrainResume {
        run_id: b.id.clone(),
    })
    .await;
    wait_gen(&mut c, N).await;
    stop_run(&mut c, &b.id).await;

    let da = detail(&s, &a.id).await;
    let db = detail(&s, &b.id).await;
    let ka: Vec<_> = da.gens.iter().take(N as usize).map(gen_key).collect();
    let kb: Vec<_> = db.gens.iter().take(N as usize).map(gen_key).collect();
    assert_eq!(ka.len(), N as usize);
    assert_eq!(ka, kb, "resumed run diverged (stopped at {})", mid.generation);
    let ea: Vec<_> = da.evals.iter().filter(|e| e.generation <= N).map(eval_key).collect();
    let eb: Vec<_> = db.evals.iter().filter(|e| e.generation <= N).map(eval_key).collect();
    assert_eq!(ea, eb);
    // Newest first.
    let l = list(&s).await;
    assert_eq!(l.len(), 2);
    assert!(l[0].created_at >= l[1].created_at);
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_training_requests_are_errors() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;

    c.send(&ClientMsg::TrainStart {
        robot_id: "nope".into(),
        config: tiny(),
    })
    .await;
    assert!(wait_error(&mut c).await.0.contains("nope"));
    c.send(&ClientMsg::TrainStart {
        robot_id: "../rover".into(),
        config: tiny(),
    })
    .await;
    wait_error(&mut c).await;

    let mut bad = tiny();
    bad.population = 7;
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: bad,
    })
    .await;
    let (_, rid, issues) = wait_error(&mut c).await;
    assert_eq!(rid, None);
    assert!(
        issues.iter().any(|i| i.target == IssueTarget::Config),
        "{issues:?}"
    );

    // A robot with no motors saves (warning) but cannot be trained.
    let mut robot = common::preset_robot("rover");
    robot.id = "lazy".into();
    for j in &mut robot.joints {
        j.motor = tobor_model::MotorSpec::Passive {
            stiffness: 0.0,
            damping: 0.0,
        };
    }
    let res = reqwest::Client::new()
        .put(s.url("/api/robots/lazy"))
        .json(&robot)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    c.send(&ClientMsg::TrainStart {
        robot_id: "lazy".into(),
        config: tiny(),
    })
    .await;
    let (msg, _, issues) = wait_error(&mut c).await;
    assert!(!issues.is_empty() || msg.contains("robot"), "{msg} {issues:?}");

    for msg in [
        ClientMsg::TrainPause { run_id: "x".into() },
        ClientMsg::TrainUnpause { run_id: "x".into() },
        ClientMsg::TrainStop { run_id: "x".into() },
        ClientMsg::TrainResume { run_id: "x".into() },
    ] {
        c.send(&msg).await;
        assert!(wait_error(&mut c).await.0.contains("No run"));
    }
    assert!(list(&s).await.is_empty());
    assert!(s.state.runs.active_summary().is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_and_restart_leave_a_resumable_run() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");

    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let run = start_run(&mut c).await;
    let id = run.id.clone();
    wait_gen(&mut c, 5).await;
    // Graceful shutdown while training: final checkpoint, status Stopped.
    s.shutdown().await;

    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let l = list(&s).await;
    assert_eq!(l.len(), 1);
    let r = &l[0];
    assert_eq!(r.id, id);
    assert_eq!(r.status, RunStatus::Stopped);
    assert!(r.generation >= 5);
    assert_eq!(r.last_checkpoint, Some(r.generation));
    let d = detail(&s, &id).await;
    assert_eq!(d.gens.len() as u32, r.generation);
    let generation = r.generation;
    s.shutdown().await;

    // Simulate a crash: run.json still says Running and the history has
    // work beyond the last checkpoint.
    let run_dir = data.join("runs").join(&id);
    let meta_path = run_dir.join("run.json");
    let mut meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    meta["summary"]["status"] = "running".into();
    meta["summary"]["generation"] = (generation + 2).into();
    std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
    let mut extra = d.gens.last().unwrap().clone();
    extra.generation = generation + 1;
    let mut line = serde_json::to_value(&extra).unwrap();
    line["type"] = "gen".into();
    let mut hist = std::fs::read_to_string(run_dir.join("history.jsonl")).unwrap();
    hist.push_str(&serde_json::to_string(&line).unwrap());
    hist.push_str("\n{\"type\":\"gen\",\"trunc");
    std::fs::write(run_dir.join("history.jsonl"), hist).unwrap();

    let s = TestServer::start_with(data, web).await;
    let r = list(&s).await.remove(0);
    assert_eq!(r.status, RunStatus::Stopped);
    assert_eq!(r.generation, generation);
    let d2 = detail(&s, &id).await;
    assert_eq!(d2.gens, d.gens);
    assert_eq!(d2.evals, d.evals);

    // Resumable.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    let g = wait_gen(&mut c, 0).await;
    assert_eq!(g.generation, generation + 1);
    stop_run(&mut c, &id).await;
}

/// Sends a replay request; returns the header and the binary that must
/// follow it immediately.
async fn replay(c: &mut Client, req: ClientMsg) -> (ReplayHeader, TrajHeader, Vec<u8>) {
    let ClientMsg::ReplayRequest { request_id, .. } = &req else {
        unreachable!()
    };
    let rid = *request_id;
    c.send(&req).await;
    let header = c
        .until(T, |m| match m {
            ServerMsg::Replay { request_id, header } => {
                assert_eq!(*request_id, rid);
                Some(header.clone())
            }
            ServerMsg::Error {
                request_id: Some(r),
                message,
                ..
            } if *r == rid => panic!("replay {rid} failed: {message}"),
            _ => None,
        })
        .await;
    // The very next WebSocket message is the binary.
    let next = tokio::time::timeout(T, c.ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let Message::Binary(bytes) = next else {
        panic!("expected the binary right after the replay header, got {next:?}")
    };
    let h = TrajHeader::from_bytes(&bytes).unwrap();
    assert_eq!(bytes.len(), TRAJ_HEADER_BYTES + 4 * h.data_len());
    assert_eq!(h.id, header.replay_id);
    assert_eq!(h.kind, TRAJ_KIND_REPLAY);
    assert_eq!(h.n_parts, header.n_parts);
    assert_eq!(h.n_frames, header.n_frames);
    assert_eq!(h.extra, header.extra);
    assert_eq!(h.n_robots as usize, header.robots.len());
    assert_eq!(h.fps, header.fps);
    (header, h, bytes.to_vec())
}

fn req(request_id: u32, run_id: &str, generation: Option<u32>, course: CourseRef, who: ReplayWho) -> ClientMsg {
    ClientMsg::ReplayRequest {
        request_id,
        run_id: run_id.into(),
        generation,
        course,
        who,
    }
}

fn lib(id: &str) -> CourseRef {
    CourseRef::Library { id: id.into() }
}

#[tokio::test(flavor = "multi_thread")]
async fn replays() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let run = start_run(&mut c).await;
    let id = run.id.clone();
    wait_gen(&mut c, 4).await;

    // Live champion on a library course.
    let (h, _, _) = replay(&mut c, req(1, &id, None, lib("flat-run"), ReplayWho::Champion)).await;
    assert_eq!(h.run_id, id);
    assert!(h.generation >= 4);
    assert_eq!(h.course, preset_course("flat-run"));
    assert!(!h.mirrored);
    assert_eq!(h.n_parts, 3);
    assert_eq!(h.robots.len(), 1);
    let brain = h.brain.clone().unwrap();
    let neurons: usize = brain.layout.n_inputs() + 8 + brain.layout.n_outputs();
    assert_eq!(h.extra as usize, neurons);
    assert!(h.robots[0].frames >= 1 && h.robots[0].frames <= h.n_frames);
    let first_id = h.replay_id;

    // Swarm at a checkpoint, on a generated course.
    let params = GenParams {
        seed: 3,
        difficulty: 0.3,
        scale: 0.6,
        length: 4.0,
        features: TerrainFeature::STATIC.to_vec(),
    };
    let (h, th, _) = replay(
        &mut c,
        req(2, &id, Some(3), CourseRef::Generated { params: params.clone() }, ReplayWho::Swarm { count: 5 }),
    )
    .await;
    assert_eq!(h.generation, 3);
    assert_eq!(h.robots.len(), 5);
    assert_eq!(th.n_robots, 5);
    assert_eq!(h.extra, 0);
    assert!(h.brain.is_none());
    assert_eq!(h.course, tobor_terrain::generate(&params));
    assert_ne!(h.replay_id, first_id);

    // Inline mirrored course; oversized swarm is capped.
    let (h, _, _) = replay(
        &mut c,
        req(
            3,
            &id,
            Some(0),
            CourseRef::Inline { course: preset_course("westward") },
            ReplayWho::Swarm { count: 100_000 },
        ),
    )
    .await;
    assert!(h.mirrored);
    assert_eq!(h.generation, 0);
    assert_eq!(h.robots.len() as u32, tobor_train::MAX_SWARM);

    // Errors carry the request id.
    let mut bad_course = preset_course("flat-run");
    bad_course.terrain.clear();
    for (rid, r) in [
        (10, req(10, "no-such-run", None, lib("flat-run"), ReplayWho::Champion)),
        (11, req(11, &id, Some(999), lib("flat-run"), ReplayWho::Champion)),
        (12, req(12, &id, None, lib("missing"), ReplayWho::Champion)),
        (13, req(13, &id, None, CourseRef::Inline { course: bad_course.clone() }, ReplayWho::Champion)),
    ] {
        c.send(&r).await;
        let issues = c
            .until(T, |m| match m {
                ServerMsg::Error {
                    request_id: Some(x),
                    issues,
                    ..
                } if *x == rid => Some(issues.clone()),
                ServerMsg::Replay { request_id, .. } if *request_id == rid => {
                    panic!("request {rid} should have failed")
                }
                _ => None,
            })
            .await;
        if rid == 13 {
            assert!(issues.iter().any(|i| i.target == IssueTarget::Course));
        }
    }

    // After stop: `None` = the last checkpoint.
    let stopped = stop_run(&mut c, &id).await;
    let (h, _, _) = replay(&mut c, req(20, &id, None, lib("ledges"), ReplayWho::Champion)).await;
    assert_eq!(h.generation, stopped.generation);
    let (h, _, _) = replay(&mut c, req(21, &id, None, lib("ledges"), ReplayWho::Swarm { count: 3 })).await;
    assert_eq!(h.robots.len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn replay_requests_are_bounded_per_connection() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let run = start_run(&mut c).await;
    wait_gen(&mut c, 1).await;
    let id = run.id;
    let n = 40u32;
    for i in 0..n {
        c.send(&req(100 + i, &id, Some(0), lib("ledges"), ReplayWho::Swarm { count: 64 }))
            .await;
    }
    let mut answered = 0;
    let mut refused = 0;
    while answered + refused < n {
        match c.recv().await {
            In::Json(ServerMsg::Replay { .. }) => answered += 1,
            In::Json(ServerMsg::Error { request_id: Some(_), message, .. }) => {
                assert!(message.contains("Too many"), "{message}");
                refused += 1;
            }
            _ => {}
        }
    }
    assert!(refused > 0, "no request was refused");
    assert!(answered >= 2);
    stop_run(&mut c, &id).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn library_edits_reach_the_trainer() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let run = start_run(&mut c).await;
    wait_gen(&mut c, 2).await;

    let mut course: CourseSpec = preset_course("flat-run");
    course.id = "extra-test".into();
    course.name = "Extra test".into();
    course.role = CourseRole::Test;
    let res = reqwest::Client::new()
        .put(s.url("/api/courses/extra-test"))
        .json(&course)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let e = c
        .until(T, |m| match m {
            ServerMsg::Eval { stats }
                if stats
                    .test_courses
                    .iter()
                    .any(|t| t.course_id.as_deref() == Some("extra-test")) =>
            {
                Some(stats.clone())
            }
            _ => None,
        })
        .await;
    assert_eq!(e.test.unwrap().n, 4);

    // And deleting it removes it again.
    let res = reqwest::Client::new()
        .delete(s.url("/api/courses/extra-test"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NO_CONTENT);
    c.until(T, |m| match m {
        ServerMsg::Eval { stats } if stats.test.map(|t| t.n) == Some(3) => Some(()),
        _ => None,
    })
    .await;
    stop_run(&mut c, &run.id).await;
}

// ---------------------------------------------------------------------------
// Practice courses and the summary's status fields
// ---------------------------------------------------------------------------

async fn put_json<T: serde::Serialize>(s: &TestServer, path: &str, v: &T) {
    let res = reqwest::Client::new().put(s.url(path)).json(v).send().await.unwrap();
    assert_eq!(res.status(), StatusCode::OK, "PUT {path}");
}

async fn delete(s: &TestServer, path: &str) {
    let res = reqwest::Client::new().delete(s.url(path)).send().await.unwrap();
    assert_eq!(res.status(), StatusCode::NO_CONTENT, "DELETE {path}");
}

fn practice_only(ids: &[&str]) -> TrainConfig {
    let mut c = tiny();
    c.courses_per_gen = 0;
    c.practice_courses = Some(ids.iter().map(|s| s.to_string()).collect());
    c
}

#[tokio::test(flavor = "multi_thread")]
async fn summaries_report_champion_completion_and_robot_currency() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let run = start_run(&mut c).await;
    let id = run.id.clone();
    assert_eq!(run.champion_completion, None);
    assert!(run.robot_current);
    wait_gen(&mut c, 3).await;

    // Live: list, detail and Hello all compute robot_current and carry the
    // latest champion completion.
    let l = list(&s).await;
    assert!(l[0].robot_current);
    assert!(l[0].champion_completion.is_some());
    assert!(detail(&s, &id).await.summary.robot_current);
    let (_, active) = Client::connect_hello(&s).await;
    let active = active.unwrap();
    assert!(active.robot_current);
    assert!(active.champion_completion.is_some());

    let stopped = stop_run(&mut c, &id).await;
    let d = detail(&s, &id).await;
    let last = d.gens.last().unwrap().champion_completion;
    assert_eq!(stopped.champion_completion, Some(last));
    assert_eq!(d.summary.champion_completion, Some(last));
    assert!(stopped.robot_current);

    // Editing the body of a robot with a brain is refused: the brain stays
    // current (it is "Save as a new robot" or "Save and reset") ...
    let original = common::preset_robot("rover");
    let mut edited = original.clone();
    edited.parts[0].density *= 1.5;
    let res = reqwest::Client::new().put(s.url("/api/robots/rover")).json(&edited).send().await.unwrap();
    assert_eq!(res.status(), StatusCode::CONFLICT);
    assert!(res.json::<ApiError>().await.unwrap().message.contains("reset"));
    assert!(list(&s).await[0].robot_current);
    assert!(detail(&s, &id).await.summary.robot_current);
    // ... a new name alone is saved and carried into the brain's summary ...
    let mut renamed = original.clone();
    renamed.name = "Renamed rover".into();
    put_json(&s, "/api/robots/rover", &renamed).await;
    let u = wait_update(&mut c, |r| r.id == id).await;
    assert!(u.robot_current);
    assert_eq!(u.robot_name, "Renamed rover");
    assert_eq!(list(&s).await[0].robot_name, "Renamed rover");
    // ... a save that changes nothing broadcasts nothing ...
    put_json(&s, "/api/robots/rover", &renamed).await;
    let quiet = c.try_recv(Duration::from_millis(400)).await;
    assert!(quiet.is_none(), "unexpected {quiet:?}");
    put_json(&s, "/api/robots/rover", &original).await;
    assert_eq!(wait_update(&mut c, |r| r.id == id).await.robot_name, original.name);
    // ... and a brain whose robot is gone (written past the API, as data
    // from before the rule could be) is not current.
    s.state.library.robots.delete("rover").unwrap();
    assert!(!list(&s).await[0].robot_current);
    assert!(!detail(&s, &id).await.summary.robot_current);
    put_json(&s, "/api/robots/rover", &original).await;
    assert!(list(&s).await[0].robot_current);
    s.shutdown().await;

    // A run stored before the field existed gets it from its history.
    let meta_path = data.join("runs").join(&id).join("run.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    let summary = meta["summary"].as_object_mut().unwrap();
    summary.remove("champion_completion");
    summary.remove("robot_current");
    std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
    let s = TestServer::start_with(data, web).await;
    let r = list(&s).await.remove(0);
    assert_eq!(r.champion_completion, Some(last));
    assert!(r.robot_current);
    // And a resumed run starts from it.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    let resumed = wait_update(&mut c, |r| r.status == RunStatus::Running).await;
    assert_eq!(resumed.champion_completion, Some(last));
    stop_run(&mut c, &id).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn practice_only_run_over_the_websocket() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: practice_only(&["flat-run"]),
    })
    .await;
    let run = wait_update(&mut c, |r| r.status == RunStatus::Running).await;
    let e = c
        .until(T, |m| match m {
            ServerMsg::Eval { stats } => Some(stats.clone()),
            _ => None,
        })
        .await;
    assert_eq!(e.generation, 0);
    let ids: Vec<_> = e.practice_courses.iter().map(|c| c.course_id.clone().unwrap()).collect();
    assert_eq!(ids, vec!["flat-run"]);
    // Every other saved course is held out, whatever its role.
    let held: Vec<_> = e.test_courses.iter().map(|c| c.course_id.clone().unwrap()).collect();
    assert_eq!(held, vec!["ledges", "moving-parts", "rolling-hills", "westward"]);
    let g = wait_gen(&mut c, 3).await;
    assert_eq!(g.episodes, 17); // 16 candidates + the champion, one course
    assert_eq!(g.difficulty, 0.0);
    let u = wait_update(&mut c, |r| r.id == run.id && r.generation >= 3).await;
    assert!(u.champion_completion.is_some());
    stop_run(&mut c, &run.id).await;
    let d = detail(&s, &run.id).await;
    assert_eq!(d.config.courses_per_gen, 0);
    assert!(d.evals.iter().all(|e| e.practice_courses.len() == 1));
}

#[tokio::test(flavor = "multi_thread")]
async fn nothing_to_practise_on_fails_cleanly() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;

    // Starting: the chosen course does not exist.
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: practice_only(&["nope"]),
    })
    .await;
    let (msg, rid, issues) = wait_error(&mut c).await;
    assert!(msg.starts_with("Nothing to practise on"), "{msg}");
    assert_eq!(rid, None);
    assert!(issues.iter().all(|i| i.target == IssueTarget::Config), "{issues:?}");
    assert!(list(&s).await.is_empty());

    // A run practising only on a saved course that is deleted mid-run keeps
    // training on it ...
    let mut solo: CourseSpec = preset_course("flat-run");
    solo.id = "solo".into();
    solo.name = "Solo".into();
    put_json(&s, "/api/courses/solo", &solo).await;
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: practice_only(&["solo"]),
    })
    .await;
    let run = wait_update(&mut c, |r| r.status == RunStatus::Running).await;
    wait_gen(&mut c, 2).await;
    delete(&s, "/api/courses/solo").await;
    let g = wait_gen(&mut c, 0).await;
    let e = c
        .until(T, |m| match m {
            ServerMsg::Eval { stats } if stats.generation > g.generation => Some(stats.clone()),
            _ => None,
        })
        .await;
    assert_eq!(e.practice_courses.len(), 1);
    assert_eq!(e.practice_courses[0].course_id.as_deref(), Some("solo"));
    assert_eq!(wait_gen(&mut c, e.generation + 1).await.episodes, 17);
    stop_run(&mut c, &run.id).await;

    // ... but cannot be resumed without it: a readable error, no panic.
    c.send(&ClientMsg::TrainResume { run_id: run.id.clone() }).await;
    let (msg, _, _) = wait_error(&mut c).await;
    assert!(msg.starts_with("Cannot continue this run") && msg.contains("solo"), "{msg}");
    assert!(s.state.runs.active_summary().is_none());
    assert_eq!(list(&s).await[0].status, RunStatus::Stopped);
    // Putting the course back makes it resumable.
    put_json(&s, "/api/courses/solo", &solo).await;
    c.send(&ClientMsg::TrainResume { run_id: run.id.clone() }).await;
    wait_update(&mut c, |r| r.id == run.id && r.status == RunStatus::Running).await;
    stop_run(&mut c, &run.id).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn body_tuning_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;

    // A fixed-body run first, of a copy of rover (rover's one brain is the
    // tuned run below): no body anywhere.
    rover_copy(&s, "rover-fixed").await;
    let fixed = start_run_of(&mut c, "rover-fixed", tiny()).await;
    assert!(!fixed.tunes_body);
    wait_gen(&mut c, 1).await;
    assert_eq!(detail(&s, &fixed.id).await.body, None);
    stop_run(&mut c, &fixed.id).await;

    let mut cfg = tiny();
    cfg.body = Some(tobor_model::BodyTuning::default());
    c.send(&ClientMsg::TrainStart { robot_id: "rover".into(), config: cfg }).await;
    let run = wait_update(&mut c, |r| r.status == RunStatus::Running).await;
    assert!(run.tunes_body);
    let id = run.id.clone();
    let rover = common::preset_robot("rover");
    wait_gen(&mut c, 4).await;

    // While training: the live champion's body.
    let d = detail(&s, &id).await;
    assert!(d.summary.tunes_body);
    let live = d.body.clone().expect("a tuned run reports its champion's body");
    assert_eq!(d.robot, rover, "the design stays the run's robot");
    assert_eq!(live.parts.len(), rover.parts.len());
    assert!(d.evals.iter().all(|e| e.body.is_some()));
    assert_eq!(d.evals[0].body.unwrap().change, 0.0, "generation 0 is the design");

    // Paused: still the live champion, which equals the trainer's state.
    c.send(&ClientMsg::TrainPause { run_id: id.clone() }).await;
    wait_update(&mut c, |r| r.id == id && r.status == RunStatus::Paused).await;
    let paused = detail(&s, &id).await;
    let (_, champ) = s.state.runs.live(&id).unwrap();
    assert_eq!(paused.body, champ.unwrap().body.clone());

    // Replays: the champion with its body; a swarm at a checkpoint with
    // each robot's own body (robot 0 = that checkpoint's champion).
    let (h, _, _) = replay(&mut c, req(1, &id, None, lib("flat-run"), ReplayWho::Champion)).await;
    assert_eq!(h.bodies, vec![paused.body.clone().unwrap()]);
    let (h, _, _) = replay(&mut c, req(2, &id, Some(3), lib("flat-run"), ReplayWho::Swarm { count: 4 })).await;
    assert_eq!(h.bodies.len(), 4);
    let cp3 = s.state.runs.checkpoint(&id, Some(3)).unwrap();
    assert_eq!(h.bodies[0], cp3.body().unwrap());
    assert_ne!(h.bodies[1], h.bodies[0]);

    // Stopped: the last checkpoint's body.
    stop_run(&mut c, &id).await;
    let stopped = detail(&s, &id).await;
    let last = s.state.runs.checkpoint(&id, None).unwrap();
    assert_eq!(stopped.body, last.body());
    assert!(stopped.body.is_some());
    s.shutdown().await;

    // After a restart: still a tuned run; a stored run from before
    // `tunes_body` existed reads false.
    let meta_path = data.join("runs").join(&fixed.id).join("run.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    meta["summary"].as_object_mut().unwrap().remove("tunes_body");
    meta["config"].as_object_mut().unwrap().remove("body");
    std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
    let s = TestServer::start_with(data, web).await;
    let l = list(&s).await;
    assert!(l.iter().find(|r| r.id == id).unwrap().tunes_body);
    assert!(!l.iter().find(|r| r.id == fixed.id).unwrap().tunes_body);
    let d = detail(&s, &id).await;
    assert!(d.summary.tunes_body);
    assert_eq!(d.body, stopped.body);
    assert_eq!(detail(&s, &fixed.id).await.body, None);

    // Resumes like any run.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    let g = wait_gen(&mut c, 0).await;
    assert_eq!(g.generation, stopped.summary.generation + 1);
    stop_run(&mut c, &id).await;
}

fn tiny_reinforcement() -> TrainConfig {
    let mut c = tiny();
    c.learner = tobor_model::Learner::Reinforcement {
        settings: tobor_model::ReinforcementConfig {
            attempts: 8,
            minibatch: 256,
            epochs: 1,
            value_hidden: vec![8],
            ..tobor_model::ReinforcementConfig::default()
        },
    };
    c
}

#[tokio::test(flavor = "multi_thread")]
async fn reinforcement_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;

    // The defaults the interface starts from.
    let d: tobor_model::ReinforcementConfig = reqwest::get(s.url("/api/reinforcement-defaults"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(d, tobor_model::ReinforcementConfig::default());

    let mut c = Client::connect(&s).await;
    // The evolution run is a copy's (rover's one brain is the reinforcement
    // run below).
    rover_copy(&s, "rover-evo").await;
    let evo = start_run_of(&mut c, "rover-evo", tiny()).await;
    assert_eq!(evo.learner, tobor_model::LearnerKind::Evolution);
    wait_gen(&mut c, 1).await;
    stop_run(&mut c, &evo.id).await;

    c.send(&ClientMsg::TrainStart { robot_id: "rover".into(), config: tiny_reinforcement() }).await;
    let run = wait_update(&mut c, |r| r.status == RunStatus::Running).await;
    assert_eq!(run.learner, tobor_model::LearnerKind::Reinforcement);
    let id = run.id.clone();
    let g = wait_gen(&mut c, 4).await;
    // 8 attempts plus the champion on the one generated course.
    assert_eq!(g.episodes, 9);
    let det = detail(&s, &id).await;
    assert_eq!(det.summary.learner, tobor_model::LearnerKind::Reinforcement);
    assert_eq!(det.config.learner, tiny_reinforcement().learner);
    // Evaluations try every course five times (the default for a new run),
    // and the summary's headline is the share of tries finished.
    assert!(!det.evals.is_empty());
    assert!(det.evals.iter().all(|e| e.validation.tries == 5));
    let last = det.evals.last().unwrap();
    assert!(last.validation.always <= last.validation.completion && last.validation.completion <= last.validation.ever);

    // Replays: the live champion with activations; a swarm at a checkpoint
    // is that checkpoint's champion (robot 0) and the same brain with nudges.
    let (h, _, _) = replay(&mut c, req(1, &id, None, lib("flat-run"), ReplayWho::Champion)).await;
    assert!(h.brain.is_some());
    let (h, _, _) = replay(&mut c, req(2, &id, Some(3), lib("flat-run"), ReplayWho::Swarm { count: 5 })).await;
    assert_eq!(h.robots.len(), 5);
    let (hc, _, _) = replay(&mut c, req(3, &id, Some(3), lib("flat-run"), ReplayWho::Champion)).await;
    assert_eq!(h.robots[0].result, hc.robots[0].result);
    assert!(h.robots[1..].iter().any(|r| r.result != h.robots[0].result));
    let cp3 = s.state.runs.checkpoint(&id, Some(3)).unwrap();
    assert_eq!(hc.brain.unwrap(), cp3.brain());
    assert!(cp3.nudges().is_some());

    let stopped = stop_run(&mut c, &id).await;
    s.shutdown().await;

    // After a restart: still a reinforcement run; a stored run from before
    // `learner` existed reads evolution.
    let meta_path = data.join("runs").join(&evo.id).join("run.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    meta["summary"].as_object_mut().unwrap().remove("learner");
    meta["config"].as_object_mut().unwrap().remove("learner");
    std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
    let s = TestServer::start_with(data, web).await;
    let l = list(&s).await;
    assert_eq!(l.iter().find(|r| r.id == id).unwrap().learner, tobor_model::LearnerKind::Reinforcement);
    assert_eq!(l.iter().find(|r| r.id == evo.id).unwrap().learner, tobor_model::LearnerKind::Evolution);
    assert_eq!(detail(&s, &id).await.summary.learner, tobor_model::LearnerKind::Reinforcement);
    assert_eq!(detail(&s, &evo.id).await.summary.learner, tobor_model::LearnerKind::Evolution);

    // Both resume.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    let g = wait_gen(&mut c, 0).await;
    assert_eq!(g.generation, stopped.generation + 1);
    let resumed = stop_run(&mut c, &id).await;
    assert_eq!(resumed.learner, tobor_model::LearnerKind::Reinforcement);
    c.send(&ClientMsg::TrainResume { run_id: evo.id.clone() }).await;
    wait_gen(&mut c, 0).await;
    stop_run(&mut c, &evo.id).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_standard_test_follows_evaluations_and_can_be_requested() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let run = start_run(&mut c).await;
    let id = run.id.clone();
    let eval = c
        .until(T, |m| match m {
            ServerMsg::Eval { stats } => Some(stats.clone()),
            _ => None,
        })
        .await;
    let bench = eval.benchmark.expect("an evaluation has the standard test");
    assert_eq!(bench.n, tobor_model::BENCHMARK_COURSES);
    assert_eq!(bench.tries, tobor_model::BENCHMARK_TRIES);
    // While the run trains the request is refused; its evaluations measure it.
    let post = |id: String| {
        let url = s.url(&format!("/api/runs/{id}/benchmark"));
        async move { reqwest::Client::new().post(url).send().await.unwrap() }
    };
    let res = post(id.clone()).await;
    assert_eq!(res.status(), StatusCode::CONFLICT);
    let stopped = stop_run(&mut c, &id).await;
    let d = detail(&s, &id).await;
    let last = d.evals.last().unwrap().benchmark.unwrap();
    assert_eq!(stopped.benchmark, Some(last.completion));
    assert_eq!(d.summary.benchmark, Some(last.completion));

    // A run from before the standard test: no benchmark in its summary or
    // history. The request scores its newest saved brain and leaves the
    // history alone.
    let dir = s.data_dir.join("runs").join(&id);
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap();
    meta["summary"].as_object_mut().unwrap().remove("benchmark");
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    let history = std::fs::read_to_string(dir.join("history.jsonl")).unwrap();
    let old: Vec<String> = history
        .lines()
        .map(|l| {
            let mut v: serde_json::Value = serde_json::from_str(l).unwrap();
            if let Some(o) = v.as_object_mut() {
                o.remove("benchmark");
            }
            serde_json::to_string(&v).unwrap()
        })
        .collect();
    let old = old.join("\n") + "\n";
    std::fs::write(dir.join("history.jsonl"), &old).unwrap();
    let before = detail(&s, &id).await;
    assert_eq!(before.summary.benchmark, None);
    assert!(before.evals.iter().all(|e| e.benchmark.is_none()));
    let res = post(id.clone()).await;
    assert_eq!(res.status(), StatusCode::OK);
    let got: RunSummary = res.json().await.unwrap();
    let b = got.benchmark.expect("scored");
    // The newest saved brain is the last checkpoint; scoring it on the spot
    // gives the standard test's completion.
    let cp: tobor_train::Checkpoint =
        serde_json::from_slice(&std::fs::read(dir.join("checkpoint.json")).unwrap_or_else(|_| {
            let g = d.summary.last_checkpoint.unwrap();
            std::fs::read(dir.join("checkpoints").join(format!("gen-{g:06}.json"))).unwrap()
        }))
        .unwrap();
    let mut t = tobor_train::Trainer::restore(cp, Vec::new()).unwrap();
    assert_eq!(t.benchmark().completion, b);
    assert_eq!(std::fs::read_to_string(dir.join("history.jsonl")).unwrap(), old);
    let after = detail(&s, &id).await;
    assert_eq!(after.summary.benchmark, Some(b));
    assert!(list(&s).await.iter().any(|r| r.id == id && r.benchmark == Some(b)));
    let res = post("no-such-run".into()).await;
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    s.shutdown().await;
}

/// The run's record and history as a cancelled evaluation at `g` leaves
/// them: no evaluation at `g` in the history, the record's newest older.
/// With `old`, a record from before the newest evaluation was kept.
fn give_up_evaluation(s: &TestServer, id: &str, g: u32, old: bool) {
    let dir = s.data_dir.join("runs").join(id);
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap();
    let o = meta.as_object_mut().unwrap();
    if old {
        o.remove("last_eval");
    } else {
        o.insert("last_eval".into(), serde_json::json!(g - 1));
    }
    std::fs::write(dir.join("run.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    let history = std::fs::read_to_string(dir.join("history.jsonl")).unwrap();
    let kept: String = history
        .lines()
        .filter(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            !(v["type"] == "eval" && v["generation"] == g)
        })
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(dir.join("history.jsonl"), kept).unwrap();
}

fn last_eval(s: &TestServer, id: &str) -> Option<u64> {
    let dir = s.data_dir.join("runs").join(id);
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap();
    meta.get("last_eval").and_then(|v| v.as_u64())
}

/// What comes after a resume up to its first generation: the evaluations.
async fn evals_before_first_gen(c: &mut Client) -> Vec<u32> {
    let mut evals = Vec::new();
    loop {
        match c.json().await {
            ServerMsg::Eval { stats } => evals.push(stats.generation),
            ServerMsg::Gen { .. } => return evals,
            _ => {}
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_evaluation_given_up_for_a_stop_is_made_first_at_the_resume() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let mut cfg = tiny();
    cfg.eval_every = 1;
    let run = start_run_of(&mut c, "rover", cfg).await;
    let id = run.id.clone();
    wait_gen(&mut c, 3).await;
    let stopped = stop_run(&mut c, &id).await;
    let g = stopped.generation;
    // Every evaluation is noted in the run's record: the newest is at the
    // stopped generation, or one before when the Stop gave it up.
    assert!(last_eval(&s, &id).is_some_and(|e| e + 1 >= g as u64));

    // Owed: made before the first generation, at the stopped generation.
    give_up_evaluation(&s, &id, g, false);
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    wait_update(&mut c, |r| r.id == id && r.status == RunStatus::Running).await;
    assert_eq!(evals_before_first_gen(&mut c).await, [g]);
    c.until(T, |m| match m {
        ServerMsg::Eval { stats } if stats.generation > g => Some(()),
        _ => None,
    })
    .await;
    let stopped = stop_run(&mut c, &id).await;
    let d = detail(&s, &id).await;
    let at: Vec<u32> = d.evals.iter().map(|e| e.generation).collect();
    assert_eq!(at.iter().filter(|&&e| e == g).count(), 1, "{at:?}");
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
    assert_eq!(last_eval(&s, &id), at.last().map(|&e| e as u64));

    // A record without the note owes nothing.
    let g2 = stopped.generation;
    give_up_evaluation(&s, &id, g2, true);
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    wait_update(&mut c, |r| r.id == id && r.status == RunStatus::Running).await;
    assert_eq!(evals_before_first_gen(&mut c).await, Vec::<u32>::new());
    c.until(T, |m| match m {
        ServerMsg::Eval { stats } if stats.generation > g2 => Some(()),
        _ => None,
    })
    .await;
    stop_run(&mut c, &id).await;
    let d = detail(&s, &id).await;
    assert!(d.evals.iter().all(|e| e.generation != g2));
    // The next evaluation is noted again.
    assert!(last_eval(&s, &id).is_some_and(|e| e > g2 as u64));
    s.shutdown().await;
}
