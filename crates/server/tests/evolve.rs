//! A body search that goes on without changing its bodies
//! (`ClientMsg::SearchEvolve`): it trains and compares the bodies it has,
//! and retires and makes none, until it is switched back.

mod common;

use common::{Client, TestServer};
use reqwest::StatusCode;
use std::path::Path;
use std::time::Duration;
use tobor_model::{BodySearchConfig, ClientMsg, RunStatus, SearchDetail, SearchInfo, ServerMsg, TrainConfig};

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

/// Grace 0: when bodies change, a round retires one at once.
fn tiny_search() -> BodySearchConfig {
    BodySearchConfig {
        variants: 3,
        stage_generations: 2,
        grace: 0,
        tries: 1,
        ..BodySearchConfig::default()
    }
}

async fn wait_search(c: &mut Client, f: impl Fn(&SearchInfo) -> bool) -> SearchInfo {
    c.until(T, |m| match m {
        ServerMsg::SearchUpdate { search } if f(search) => Some(search.clone()),
        _ => None,
    })
    .await
}

async fn get<T: serde::de::DeserializeOwned>(s: &TestServer, path: &str) -> T {
    let r = reqwest::get(s.url(path)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK, "{path}");
    r.json().await.unwrap()
}

async fn start(c: &mut Client, rounds: Option<u32>) -> String {
    c.send(&ClientMsg::SearchStart {
        robot_id: "rover".into(),
        config: Some(tiny()),
        search: tiny_search(),
        rounds,
    })
    .await;
    wait_search(c, |i| i.status == RunStatus::Running).await.id
}

async fn evolve(c: &mut Client, id: &str, on: bool) -> SearchInfo {
    c.send(&ClientMsg::SearchEvolve {
        search_id: id.into(),
        on,
    })
    .await;
    wait_search(c, |i| i.id == id && i.evolving == on).await
}

async fn resume(c: &mut Client, id: &str, rounds: u32) -> SearchInfo {
    c.send(&ClientMsg::SearchResume {
        search_id: id.into(),
        rounds: Some(rounds),
    })
    .await;
    wait_search(c, |i| i.id == id && i.status == RunStatus::Running).await;
    wait_search(c, |i| i.id == id && i.status == RunStatus::Stopped).await
}

/// The list, the detail and the summary all say `on`.
async fn agree(s: &TestServer, id: &str, on: bool) -> SearchDetail {
    let list: Vec<SearchInfo> = get(s, "/api/searches").await;
    assert_eq!(list.iter().find(|i| i.id == id).unwrap().evolving, on);
    let d: SearchDetail = get(s, &format!("/api/searches/{id}")).await;
    assert_eq!((d.info.evolving, d.summary.evolving), (on, on));
    d
}

/// Bodies ever made with their parents and retirement.
fn family(d: &SearchDetail) -> Vec<(u32, Option<u32>, Option<u32>)> {
    d.summary.variants.iter().map(|v| (v.id, v.parent, v.retired)).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stopped_search_switched_off_keeps_its_bodies_and_switched_on_changes_them_again() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let id = start(&mut c, Some(1)).await;
    let done = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert!(done.evolving, "a new search changes its bodies");
    let before = agree(&s, &id, true).await;

    let info = evolve(&mut c, &id, false).await;
    assert_eq!(info.status, RunStatus::Stopped);
    agree(&s, &id, false).await;
    // Said again: answered all the same.
    evolve(&mut c, &id, false).await;

    let done = resume(&mut c, &id, 2).await;
    assert_eq!(done.round, 3);
    assert!(!done.evolving);
    let held = agree(&s, &id, false).await;
    assert_eq!(family(&held), family(&before), "no body retired or made");
    assert_eq!(held.bodies.len(), before.bodies.len());
    assert_eq!(held.info.living, before.info.living);
    for v in held.summary.variants.iter().filter(|v| v.retired.is_none()) {
        let rounds: Vec<u32> = v.scores.iter().map(|s| s.round).collect();
        assert_eq!(rounds, (v.born + 1..=3).collect::<Vec<_>>(), "body {}", v.id);
    }
    assert!(held.info.best.is_some());

    evolve(&mut c, &id, true).await;
    agree(&s, &id, true).await;
    let done = resume(&mut c, &id, 1).await;
    assert_eq!(done.round, 4);
    let after = agree(&s, &id, true).await;
    assert!(
        after.summary.variants.iter().any(|v| v.retired == Some(4) || v.born == 4),
        "round 4 retires or makes a body"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn switched_off_while_running_it_applies_to_the_round_in_progress_and_survives_stop_resume_and_restart() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = start(&mut c, None).await;
    // Round 1 in progress, its first body training.
    wait_search(&mut c, |i| i.id == id && i.round == 0 && i.training == Some(0)).await;
    let info = evolve(&mut c, &id, false).await;
    assert_eq!(info.round, 0);
    assert_eq!(info.status, RunStatus::Running);
    let d = agree(&s, &id, false).await;
    let made = family(&d);
    // Round 1 ends without retiring or making a body; then stop in the
    // middle of round 2.
    wait_search(&mut c, |i| i.id == id && i.round == 1 && i.training.is_some()).await;
    c.send(&ClientMsg::SearchStop { search_id: id.clone() }).await;
    let stopped = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert!(!stopped.evolving);
    let d = agree(&s, &id, false).await;
    assert!(d.summary.round >= 1);
    assert_eq!(family(&d), made);
    // Resumed, it still keeps its bodies.
    let done = resume(&mut c, &id, 1).await;
    assert!(!done.evolving);
    let d = agree(&s, &id, false).await;
    assert_eq!(family(&d), made);
    // And after a restart.
    s.shutdown().await;
    let s = TestServer::start_with(data, web).await;
    let mut c = Client::connect(&s).await;
    agree(&s, &id, false).await;
    let done = resume(&mut c, &id, 1).await;
    assert_eq!(done.round, d.summary.round + 1);
    let d = agree(&s, &id, false).await;
    assert_eq!(family(&d), made);
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unknown_search_is_an_error() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::SearchEvolve {
        search_id: "nope".into(),
        on: false,
    })
    .await;
    let m = c
        .until(T, |m| match m {
            ServerMsg::Error { message, .. } => Some(message.clone()),
            _ => None,
        })
        .await;
    assert!(m.contains("No body search"), "{m}");
}

fn strip(path: &Path, outer: &str) {
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(v[outer].as_object_mut().unwrap().remove("evolving").is_some());
    std::fs::write(path, serde_json::to_vec(&v).unwrap()).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_search_saved_before_the_switch_opens_as_changing_its_bodies() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = start(&mut c, Some(1)).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    s.shutdown().await;
    let dir = data.join("searches").join(&id);
    strip(&dir.join("search.json"), "info");
    strip(&dir.join("state.json"), "summary");
    let s = TestServer::start_with(data, web).await;
    agree(&s, &id, true).await;
    let mut c = Client::connect(&s).await;
    let done = resume(&mut c, &id, 1).await;
    assert!(done.evolving);
    s.shutdown().await;
}
