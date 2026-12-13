//! Body searches on the server: every body is an ordinary run.

mod common;

use common::{Client, TestServer};
use futures_util::StreamExt;
use reqwest::StatusCode;
use std::time::Duration;
use tobor_model::{
    AdoptRequest, AdoptResponse, BodySearchConfig, ClientMsg, CourseRef, GenStats, ReplayHeader, ReplayWho, RunDetail,
    RunStatus, RunSummary, SearchDetail, SearchInfo, SearchRef, ServerMsg, TRAJ_HEADER_BYTES, TrainConfig, TrajHeader,
};
use tokio_tungstenite::tungstenite::Message;

const T: Duration = Duration::from_secs(120);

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
    c.eval_tries = 1;
    c
}

fn tiny_search() -> BodySearchConfig {
    BodySearchConfig {
        variants: 3,
        stage_generations: 2,
        grace: 0,
        tries: 1,
        ..BodySearchConfig::default()
    }
}

fn start_msg(rounds: Option<u32>) -> ClientMsg {
    ClientMsg::SearchStart {
        robot_id: "rover".into(),
        config: Some(tiny()),
        search: tiny_search(),
        rounds,
    }
}

async fn wait_search(c: &mut Client, f: impl Fn(&SearchInfo) -> bool) -> SearchInfo {
    c.until(T, |m| match m {
        ServerMsg::SearchUpdate { search } if f(search) => Some(search.clone()),
        _ => None,
    })
    .await
}

async fn wait_error(c: &mut Client) -> String {
    c.until(T, |m| match m {
        ServerMsg::Error { message, .. } => Some(message.clone()),
        _ => None,
    })
    .await
}

async fn get<T: serde::de::DeserializeOwned>(s: &TestServer, path: &str) -> T {
    let r = reqwest::get(s.url(path)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK, "{path}");
    r.json().await.unwrap()
}

async fn replay(c: &mut Client, request_id: u32, run_id: &str, generation: Option<u32>) -> (ReplayHeader, TrajHeader) {
    c.send(&ClientMsg::ReplayRequest {
        request_id,
        run_id: run_id.into(),
        generation,
        course: CourseRef::Library { id: "flat-run".into() },
        who: ReplayWho::Champion,
    })
    .await;
    let header = c
        .until(T, |m| match m {
            ServerMsg::Replay { request_id: r, header } if *r == request_id => Some(header.clone()),
            ServerMsg::Error {
                request_id: Some(r),
                message,
                ..
            } if *r == request_id => panic!("replay failed: {message}"),
            _ => None,
        })
        .await;
    let next = tokio::time::timeout(T, c.ws.next()).await.unwrap().unwrap().unwrap();
    let Message::Binary(bytes) = next else {
        panic!("expected the binary, got {next:?}")
    };
    let h = TrajHeader::from_bytes(&bytes).unwrap();
    assert_eq!(bytes.len(), TRAJ_HEADER_BYTES + 4 * h.data_len());
    (header, h)
}

/// A finished search of `rounds` rounds; returns its id.
async fn run_search(c: &mut Client, rounds: u32) -> String {
    c.send(&start_msg(Some(rounds))).await;
    let id = wait_search(c, |i| i.status == RunStatus::Running).await.id;
    let done = wait_search(c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, rounds);
    id
}

fn untimed(mut g: GenStats) -> GenStats {
    g.elapsed_secs = 0.0;
    g.steps_per_sec = 0.0;
    g.run_id = String::new();
    g
}

#[tokio::test(flavor = "multi_thread")]
async fn a_search_runs_and_every_body_is_a_run() {
    let s = TestServer::start().await;
    let defaults: BodySearchConfig = get(&s, "/api/search-defaults").await;
    assert_eq!(defaults, BodySearchConfig::default());
    let mut c = Client::connect(&s).await;
    let id = run_search(&mut c, 3).await;

    let list: Vec<SearchInfo> = get(&s, "/api/searches").await;
    let info = list.iter().find(|i| i.id == id).unwrap();
    assert_eq!(info.round, 3);
    assert_eq!(info.robot_id, "rover");
    assert!(info.robot_current);
    assert!(info.best.is_some() && info.best_completion.is_some() && info.design_completion.is_some());
    assert_eq!(info.training, None);

    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d.summary.round, 3);
    assert_eq!(d.bodies.len(), d.summary.variants.len());
    assert_eq!(d.info.bodies as usize, d.summary.variants.len());
    assert!(d.summary.variants.len() > 3, "bodies were bred and retired");
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    for b in &d.bodies {
        let r = runs.iter().find(|r| r.id == b.run_id).expect("each body is a run");
        assert_eq!(
            r.search,
            Some(SearchRef {
                search: id.clone(),
                body: b.variant
            })
        );
        assert_eq!(r.robot_id, "rover");
        assert_eq!(r.status, RunStatus::Stopped);
        assert_eq!(r.robot_current, b.variant == 0);
        let detail: RunDetail = get(&s, &format!("/api/runs/{}", b.run_id)).await;
        assert_eq!(detail.robot, b.robot);
        assert!(!detail.checkpoints.is_empty());
        // Its history starts with an evaluation at the generation it inherits.
        let v = &d.summary.variants[b.variant as usize];
        let first_eval = detail.evals.first().unwrap();
        assert_eq!(first_eval.generation, v.born * tiny_search().stage_generations);
        assert_eq!(detail.checkpoints[0], v.born * tiny_search().stage_generations);
    }
    // A changed body replays, with its own parts and at the design's scale.
    let changed = d.bodies.iter().find(|b| b.robot.parts != d.design.parts).expect("a changed body");
    let (h, t) = replay(&mut c, 1, &changed.run_id, None).await;
    assert_eq!(h.n_parts as usize, changed.robot.parts.len());
    assert_eq!(t.n_parts as usize, changed.robot.parts.len());
    let cp = s.state.runs.checkpoint(&changed.run_id, None).unwrap();
    assert_eq!(cp.reference_scale(), Some(d.design.scale()));

    // A body's run is the search's: refused on its own.
    for msg in [
        ClientMsg::TrainResume {
            run_id: changed.run_id.clone(),
        },
        ClientMsg::TrainStop {
            run_id: changed.run_id.clone(),
        },
        ClientMsg::TrainPause {
            run_id: changed.run_id.clone(),
        },
    ] {
        c.send(&msg).await;
        let e = wait_error(&mut c).await;
        assert!(e.contains("body search"), "{e}");
    }
    let r = reqwest::Client::new()
        .delete(s.url(&format!("/api/runs/{}", changed.run_id)))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::CONFLICT);
    assert!(r.text().await.unwrap().contains("body search"));
}

#[tokio::test(flavor = "multi_thread")]
async fn pause_exclusion_live_replays_and_adopting_while_running() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.send(&start_msg(None)).await;
    let info = wait_search(&mut c, |i| i.training.is_some()).await;
    let id = info.id.clone();
    // The body in training is the active run.
    let (_, active) = common::Client::connect_hello(&s).await;
    let active = active.expect("a body is the active run");
    assert_eq!(active.search.as_ref().map(|r| r.search.as_str()), Some(id.as_str()));
    // Its live champion replays.
    let (h, _) = replay(&mut c, 7, &active.id, None).await;
    assert!(h.n_parts > 0);
    // Commands on it are refused.
    c.send(&ClientMsg::TrainPause { run_id: active.id.clone() }).await;
    assert!(wait_error(&mut c).await.contains("body search"));
    // Nothing else may start.
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    assert!(wait_error(&mut c).await.contains("Body search"));
    c.send(&start_msg(None)).await;
    assert!(wait_error(&mut c).await.contains("Body search"));
    // Body 0 is the robot itself: it cannot be saved as another robot.
    let r = reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/0/adopt")))
        .json(&AdoptRequest { name: "Copy".into() })
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    let msg = r.json::<tobor_model::ApiError>().await.unwrap().message;
    assert!(msg.contains("starting design") && msg.contains("Save as"), "{msg}");
    // A changed body is saved while the search runs.
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    let r: AdoptResponse = reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/{}/adopt", d.bodies[1].variant)))
        .json(&AdoptRequest { name: "Rover Two".into() })
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r.robot.id, "rover-two");
    assert_eq!(r.run.search, None);
    // Pause and unpause.
    c.send(&ClientMsg::SearchPause { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Paused).await;
    let (_, hello_search) = {
        let (cc, _) = common::Client::connect_hello(&s).await;
        drop(cc);
        ((), s.state.searches.active_report())
    };
    assert_eq!(hello_search.unwrap().status, RunStatus::Paused);
    c.send(&ClientMsg::SearchUnpause { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Running).await;
    c.send(&ClientMsg::SearchStop { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    // Body 0's run is rover's brain: it trains only through the search.
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    let e = wait_error(&mut c).await;
    assert!(e.contains("already has a brain") && e.contains("body search"), "{e}");
    // An ordinary run excludes a search the other way round.
    c.send(&ClientMsg::TrainResume { run_id: r.run.id.clone() }).await;
    let run = c
        .until(T, |m| match m {
            ServerMsg::RunUpdate { run } if run.status == RunStatus::Running && run.search.is_none() => Some(run.clone()),
            _ => None,
        })
        .await;
    assert_eq!(run.id, r.run.id);
    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: None,
    })
    .await;
    assert!(wait_error(&mut c).await.contains("stop it"));
    c.send(&ClientMsg::TrainStop { run_id: run.id.clone() }).await;
    c.until(T, |m| match m {
        ServerMsg::RunUpdate { run: r } if r.id == run.id && r.status == RunStatus::Stopped => Some(()),
        _ => None,
    })
    .await;
}

/// Every body's generation records by variant, timing and run id removed.
async fn histories(s: &TestServer, d: &SearchDetail) -> Vec<(u32, Vec<GenStats>)> {
    let mut out = Vec::new();
    for b in &d.bodies {
        let r: RunDetail = get(s, &format!("/api/runs/{}", b.run_id)).await;
        out.push((b.variant, r.gens.into_iter().map(untimed).collect()));
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn stopped_mid_round_and_resumed_equals_an_uninterrupted_search() {
    let a = TestServer::start().await;
    let mut ca = Client::connect(&a).await;
    let ida = run_search(&mut ca, 2).await;
    let da: SearchDetail = get(&a, &format!("/api/searches/{ida}")).await;

    let b = TestServer::start().await;
    let mut cb = Client::connect(&b).await;
    cb.send(&start_msg(None)).await;
    let idb = wait_search(&mut cb, |i| i.status == RunStatus::Running).await.id;
    // Stop in the middle of round 1: after body 1 has trained a generation.
    wait_search(&mut cb, |i| i.training == Some(1)).await;
    cb.until(T, |m| match m {
        ServerMsg::Gen { stats } if stats.run_id.ends_with("body001") => Some(()),
        _ => None,
    })
    .await;
    cb.send(&ClientMsg::SearchStop { search_id: idb.clone() }).await;
    let stopped = wait_search(&mut cb, |i| i.id == idb && i.status == RunStatus::Stopped).await;
    assert_eq!(stopped.round, 0, "stopped mid-round");
    cb.send(&ClientMsg::SearchResume {
        search_id: idb.clone(),
        rounds: Some(2),
    })
    .await;
    let done = wait_search(&mut cb, |i| i.id == idb && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, 2);
    let db: SearchDetail = get(&b, &format!("/api/searches/{idb}")).await;
    assert_eq!(db.summary, da.summary);
    assert_eq!(histories(&b, &db).await, histories(&a, &da).await);
    // The same evaluations: none lost, none made twice, none extra.
    assert_eq!(evaluations(&b, &db).await, evaluations(&a, &da).await);
}

/// Every body's evaluations by variant: (generation, completion).
async fn evaluations(s: &TestServer, d: &SearchDetail) -> Vec<(u32, Vec<(u32, f32)>)> {
    let mut out = Vec::new();
    for b in &d.bodies {
        let r: RunDetail = get(s, &format!("/api/runs/{}", b.run_id)).await;
        out.push((b.variant, r.evals.iter().map(|e| (e.generation, e.validation.completion)).collect()));
    }
    out
}

/// A body's run as a cancelled evaluation at `g` leaves it: no evaluation
/// at `g` in its history, its record's newest at `before`.
fn give_up_evaluation(s: &TestServer, run_id: &str, g: u32, before: u32) {
    let dir = s.data_dir.join("runs").join(run_id);
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap();
    meta.as_object_mut().unwrap().insert("last_eval".into(), serde_json::json!(before));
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

#[tokio::test(flavor = "multi_thread")]
async fn an_evaluation_owed_by_a_body_done_with_its_round_is_made_before_the_round_ends() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.send(&start_msg(None)).await;
    let id = wait_search(&mut c, |i| i.status == RunStatus::Running).await.id;
    // Body 0 has trained its round (to generation 2) and body 1 has begun.
    wait_search(&mut c, |i| i.training == Some(1)).await;
    c.until(T, |m| match m {
        ServerMsg::Gen { stats } if stats.run_id.ends_with("body001") => Some(()),
        _ => None,
    })
    .await;
    c.send(&ClientMsg::SearchStop { search_id: id.clone() }).await;
    let stopped = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(stopped.round, 0, "stopped mid-round");
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    let run0 = d.bodies.iter().find(|b| b.variant == 0).unwrap().run_id.clone();
    let before: RunDetail = get(&s, &format!("/api/runs/{run0}")).await;
    assert_eq!(before.summary.generation, 2);
    assert!(before.evals.iter().any(|e| e.generation == 2));
    // Its round-final evaluation was given up for the Stop.
    give_up_evaluation(&s, &run0, 2, 0);

    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: Some(1),
    })
    .await;
    // The owed evaluation comes before anything trains.
    let mut evals = Vec::new();
    loop {
        match c.json().await {
            ServerMsg::Eval { stats } => evals.push((stats.run_id.clone(), stats.generation)),
            ServerMsg::Gen { .. } => break,
            _ => {}
        }
    }
    assert_eq!(evals.iter().filter(|e| **e == (run0.clone(), 2)).count(), 1, "{evals:?}");
    let done = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, 1);
    let after: RunDetail = get(&s, &format!("/api/runs/{run0}")).await;
    assert_eq!(after.evals.iter().filter(|e| e.generation == 2).count(), 1);
    assert_eq!(after.evals.iter().map(|e| e.generation).collect::<Vec<_>>(), [0, 2]);
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d.summary.variants[0].scores.len(), 1, "compared once, after the evaluation");
    // The record notes it.
    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(s.data_dir.join("runs").join(&run0).join("run.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(meta["last_eval"], 2);
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn adopting_a_changed_body_and_deleting_the_search() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let id = run_search(&mut c, 2).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    let body = d.bodies.iter().find(|b| b.robot.parts != d.design.parts).expect("a changed body").clone();
    let resp = reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/{}/adopt", body.variant)))
        .json(&AdoptRequest { name: "Rover Plus".into(), })
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let r: AdoptResponse = resp.json().await.unwrap();
    assert_eq!(r.robot.id, "rover-plus");
    assert_eq!(r.robot.name, "Rover Plus");
    assert_eq!(r.robot.parts, body.robot.parts);
    assert_eq!(r.run.search, None);
    assert_eq!(r.run.robot_id, "rover-plus");
    assert!(r.run.robot_current);
    // In the library.
    let lib_robot: tobor_model::RobotSpec = get(&s, "/api/robots/rover-plus").await;
    assert_eq!(lib_robot, r.robot);
    // The copy is an ordinary run with the body's history.
    let src: RunDetail = get(&s, &format!("/api/runs/{}", body.run_id)).await;
    let dst: RunDetail = get(&s, &format!("/api/runs/{}", r.run.id)).await;
    assert_eq!(dst.robot, r.robot);
    assert_eq!(dst.gens.len(), src.gens.len());
    assert_eq!(dst.checkpoints, src.checkpoints);
    assert!(dst.gens.iter().all(|g| g.run_id == r.run.id));
    let cp = s.state.runs.checkpoint(&r.run.id, None).unwrap();
    assert_eq!(cp.robot(), &r.robot);
    assert_eq!(cp.reference_scale(), Some(d.design.scale()));
    assert_eq!(cp.brain(), s.state.runs.checkpoint(&body.run_id, None).unwrap().brain());
    // It replays and trains further on its own.
    let (h, _) = replay(&mut c, 3, &r.run.id, None).await;
    assert_eq!(h.n_parts as usize, r.robot.parts.len());
    c.send(&ClientMsg::TrainResume { run_id: r.run.id.clone() }).await;
    let g = c
        .until(T, |m| match m {
            ServerMsg::Gen { stats } if stats.run_id == r.run.id => Some(stats.clone()),
            _ => None,
        })
        .await;
    assert_eq!(g.generation, r.run.generation + 1);
    c.send(&ClientMsg::TrainStop { run_id: r.run.id.clone() }).await;
    c.until(T, |m| match m {
        ServerMsg::RunUpdate { run } if run.id == r.run.id && run.status == RunStatus::Stopped => Some(()),
        _ => None,
    })
    .await;
    // The search is untouched.
    let d2: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d2.summary, d.summary);
    // A second adoption with the same name gets a fresh id.
    let r2: AdoptResponse = reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/{}/adopt", body.variant)))
        .json(&AdoptRequest { name: "Rover Plus".into(), })
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r2.robot.id, "rover-plus-2");
    // Unknown body / search.
    let bad = reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/999/adopt")))
        .json(&AdoptRequest { name: "x".into(), })
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    let bad = reqwest::Client::new()
        .post(s.url("/api/searches/nope/bodies/0/adopt"))
        .json(&AdoptRequest { name: "x".into(), })
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::NOT_FOUND);

    // Discard: the search and its changed bodies' runs go; body 0's run
    // stays as rover's brain, and the adopted copies stay.
    let r = reqwest::Client::new().delete(s.url(&format!("/api/searches/{id}"))).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert!(runs.iter().all(|x| x.search.is_none()));
    assert!(runs.iter().any(|x| x.id == r2.run.id));
    assert!(runs.iter().any(|x| x.id == dst.summary.id));
    let body0 = &d.bodies[0];
    assert_eq!(body0.variant, 0);
    assert!(runs.iter().any(|x| x.id == body0.run_id && x.robot_id == "rover"));
    for b in d.bodies.iter().skip(1) {
        assert!(runs.iter().all(|x| x.id != b.run_id), "body {} is gone", b.variant);
    }
    let list: Vec<SearchInfo> = get(&s, "/api/searches").await;
    assert!(list.is_empty());
    assert_eq!(
        reqwest::get(s.url(&format!("/api/searches/{id}"))).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_restarted_server_brings_an_interrupted_search_back_stopped_and_resumable() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    c.send(&start_msg(None)).await;
    let id = wait_search(&mut c, |i| i.status == RunStatus::Running).await.id;
    // Past round 1, into round 2.
    wait_search(&mut c, |i| i.round >= 1 && i.training.is_some()).await;
    // Deleting a running search is refused.
    let r = reqwest::Client::new().delete(s.url(&format!("/api/searches/{id}"))).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::CONFLICT);
    s.shutdown().await;
    // Make it look like a crash: the record says Running, and a body's run
    // has an entry past what the state holds.
    let meta_path = data.join("searches").join(&id).join("search.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    meta["info"]["status"] = "running".into();
    std::fs::write(&meta_path, serde_json::to_vec(&meta).unwrap()).unwrap();
    let body0 = data.join("runs").join(format!("{id}-body000"));
    let hist = body0.join("history.jsonl");
    let last = std::fs::read_to_string(&hist).unwrap().lines().filter(|l| l.contains("\"gen\"")).last().unwrap().to_string();
    let mut fake: serde_json::Value = serde_json::from_str(&last).unwrap();
    fake["generation"] = 999.into();
    let mut text = std::fs::read_to_string(&hist).unwrap();
    text.push_str(&serde_json::to_string(&fake).unwrap());
    text.push('\n');
    std::fs::write(&hist, text).unwrap();
    let s = TestServer::start_with(data, web).await;
    let list: Vec<SearchInfo> = get(&s, "/api/searches").await;
    let info = list.iter().find(|i| i.id == id).unwrap();
    assert_eq!(info.status, RunStatus::Stopped);
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    // Every living body's run agrees with the search's state.
    for b in &d.bodies {
        let v = &d.summary.variants[b.variant as usize];
        let run: RunDetail = get(&s, &format!("/api/runs/{}", b.run_id)).await;
        assert_eq!(run.summary.status, RunStatus::Stopped);
        if v.retired.is_none() {
            let last = *run.checkpoints.last().unwrap();
            assert!(run.gens.iter().all(|g| g.generation <= last), "body {}", b.variant);
            assert_eq!(run.summary.generation, last);
        }
    }
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: Some(1),
    })
    .await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Running).await;
    let done = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, d.summary.round + 1);
}
