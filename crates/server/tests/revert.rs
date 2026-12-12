//! Reverting a stopped body search to one of its bodies: the bodies made
//! from it go with their runs, a retired body lives again, and start-up
//! finishes a revert that was cut short.

mod common;

use common::{Client, TestServer};
use reqwest::StatusCode;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tobor_model::{
    ApiError, BodySearchConfig, BodySearchSummary, ClientMsg, RunDetail, RunStatus, RunSummary, SearchDetail, SearchInfo,
    SearchRef, ServerMsg, TrainConfig,
};
use tobor_train::Checkpoint;
use tobor_train::search::{DEFAULT_MUTATE, Search, SearchCheckpoint};

const T: Duration = Duration::from_secs(120);

fn tiny() -> TrainConfig {
    let mut c = TrainConfig::default();
    // With this seed, three rounds leave a retired body with living bodies
    // made from it (bodies 5 and 6 from body 3), so a revert to it frees
    // a place and the next breed step has more than one survivor to
    // choose from.
    c.seed = 9;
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

/// Grace 1, so a body reverted to survives the next comparison and breeds.
fn tiny_search() -> BodySearchConfig {
    BodySearchConfig {
        variants: 4,
        stage_generations: 2,
        grace: 1,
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

async fn get<T: serde::de::DeserializeOwned>(s: &TestServer, path: &str) -> T {
    let r = reqwest::get(s.url(path)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK, "{path}");
    r.json().await.unwrap()
}

async fn revert(s: &TestServer, id: &str, body: u32) -> reqwest::Response {
    reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/{body}/revert")))
        .send()
        .await
        .unwrap()
}

async fn refused(s: &TestServer, id: &str, body: u32, status: StatusCode) -> String {
    let r = revert(s, id, body).await;
    assert_eq!(r.status(), status);
    r.json::<ApiError>().await.unwrap().message
}

/// A finished search of `rounds` rounds; returns its id.
async fn run_search(c: &mut Client, rounds: u32) -> String {
    c.send(&start_msg(Some(rounds))).await;
    let id = wait_search(c, |i| i.status == RunStatus::Running).await.id;
    let done = wait_search(c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, rounds);
    id
}

/// Every body made from `id`, the long way.
fn descendants(summary: &BodySearchSummary, id: u32) -> Vec<u32> {
    summary
        .variants
        .iter()
        .filter(|v| !v.removed && v.id != id)
        .filter(|v| {
            let mut p = v.parent;
            while let Some(q) = p {
                if q == id {
                    return true;
                }
                p = summary.variants[q as usize].parent;
            }
            false
        })
        .map(|v| v.id)
        .collect()
}

/// The retired body with the most living bodies made from it.
fn a_retired_body(summary: &BodySearchSummary) -> u32 {
    let living_made_from = |id: u32| {
        descendants(summary, id)
            .into_iter()
            .filter(|d| summary.variants[*d as usize].retired.is_none())
            .count()
    };
    summary
        .variants
        .iter()
        .filter(|v| v.retired.is_some() && !v.removed)
        .map(|v| v.id)
        .max_by_key(|id| (living_made_from(*id), std::cmp::Reverse(*id)))
        .expect("something was retired")
}

fn body_run(id: &str, v: u32) -> String {
    format!("{id}-body{v:03}")
}

/// The search's counts and listed bodies agree with its family tree.
fn check_consistent(d: &SearchDetail) {
    let kept: Vec<u32> = d.summary.variants.iter().filter(|v| !v.removed).map(|v| v.id).collect();
    assert_eq!(d.bodies.iter().map(|b| b.variant).collect::<Vec<_>>(), kept);
    assert_eq!(d.info.bodies as usize, kept.len());
    let living = d.summary.variants.iter().filter(|v| !v.removed && v.retired.is_none()).count();
    assert_eq!(d.info.living as usize, living);
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dst = to.join(e.file_name());
        if e.path().is_dir() {
            copy_dir(&e.path(), &dst);
        } else {
            std::fs::copy(e.path(), dst).unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn reverting_a_stopped_search_removes_the_bodies_made_from_it_and_resumes_from_it() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = run_search(&mut c, 3).await;
    let before: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    let x = a_retired_body(&before.summary);
    let gone = descendants(&before.summary, x);
    let round = before.summary.round;

    // Unknown search or body, a running or paused search, a body with
    // nothing to take back.
    assert!(refused(&s, "nope", 1, StatusCode::NOT_FOUND).await.contains("No body search"));
    let n = before.summary.variants.len() as u32;
    assert!(refused(&s, &id, n + 5, StatusCode::NOT_FOUND).await.contains("no body"));
    let leaf = before
        .summary
        .variants
        .iter()
        .find(|v| v.retired.is_none() && descendants(&before.summary, v.id).is_empty())
        .expect("a living body with nothing made from it")
        .id;
    let m = refused(&s, &id, leaf, StatusCode::BAD_REQUEST).await;
    assert!(m.contains("nothing to take back"), "{m}");
    let unchanged: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(unchanged.summary, before.summary);

    // The revert.
    let r = revert(&s, &id, x).await;
    assert_eq!(r.status(), StatusCode::OK);
    let d: SearchDetail = r.json().await.unwrap();
    let again: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(again, d);
    check_consistent(&d);
    assert_eq!(d.summary.round, round);
    let xv = &d.summary.variants[x as usize];
    assert_eq!((xv.retired, xv.restored, xv.removed), (None, Some(round), false));
    for v in &gone {
        assert!(d.summary.variants[*v as usize].removed, "body {v}");
    }
    assert_eq!(d.summary.variants.iter().filter(|v| v.removed).count(), gone.len());
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    for v in &gone {
        assert!(runs.iter().all(|r| r.id != body_run(&id, *v)), "body {v}'s run is gone");
        assert!(!data.join("runs").join(body_run(&id, *v)).exists());
    }
    for b in &d.bodies {
        assert!(runs.iter().any(|r| r.id == b.run_id), "body {} keeps its run", b.variant);
    }
    let list: Vec<SearchInfo> = get(&s, "/api/searches").await;
    assert_eq!(list.iter().find(|i| i.id == id).unwrap(), &d.info);
    // A removed body cannot be reverted to or saved.
    if let Some(&g) = gone.first() {
        let m = refused(&s, &id, g, StatusCode::BAD_REQUEST).await;
        assert!(m.contains("removed"), "{m}");
        let r = reqwest::Client::new()
            .post(s.url(&format!("/api/searches/{id}/bodies/{g}/adopt")))
            .json(&tobor_model::AdoptRequest { name: "Gone".into() })
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    }

    // A new server over the same data shows the same search.
    s.shutdown().await;
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let reopened: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(reopened.summary, d.summary);
    assert_eq!(reopened.bodies, d.bodies);
    assert_eq!(reopened.info.bodies, d.info.bodies);
    assert_eq!(reopened.info.living, d.info.living);

    // Resumed: the body reverted to makes up its generations, the round
    // finishes, and the new bodies are made from it.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: Some(1),
    })
    .await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Running).await;
    let done = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, round + 1);
    let after: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    check_consistent(&after);
    let born: Vec<_> = after.summary.variants.iter().filter(|v| v.born == round + 1).collect();
    assert!(!born.is_empty());
    assert!(
        after.summary.variants.iter().filter(|v| v.retired.is_none() && v.born < round + 1).count() > 1,
        "the body reverted to was not the only survivor"
    );
    for v in born {
        assert_eq!(v.parent, Some(x), "body {}", v.id);
    }
    let xv = &after.summary.variants[x as usize];
    assert!(xv.retired.is_none(), "protected after the revert");
    let target = (round + 1) * tiny_search().stage_generations;
    assert_eq!(xv.scores.last().unwrap().generations, target);
    let xr: RunDetail = get(&s, &format!("/api/runs/{}", body_run(&id, x))).await;
    assert_eq!(xr.summary.generation, target);
    assert_eq!(*xr.checkpoints.last().unwrap(), target);

    // Discard still works: the changed bodies' runs go, body 0's stays.
    let r = reqwest::Client::new().delete(s.url(&format!("/api/searches/{id}"))).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert!(runs.iter().all(|r| r.search.is_none()));
    assert_eq!(runs.iter().filter(|r| r.robot_id == "rover").count(), 1);
    assert!(runs.iter().any(|r| r.id == after.bodies[0].run_id));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_running_or_paused_search_is_not_reverted_and_reset_brain_works_after_a_revert() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.send(&start_msg(None)).await;
    let id = wait_search(&mut c, |i| i.training.is_some()).await.id;
    let m = refused(&s, &id, 0, StatusCode::CONFLICT).await;
    assert!(m.contains("stop it"), "{m}");
    c.send(&ClientMsg::SearchPause { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Paused).await;
    let m = refused(&s, &id, 0, StatusCode::CONFLICT).await;
    assert!(m.contains("stop it"), "{m}");
    c.send(&ClientMsg::SearchStop { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;

    // Stopped (mid-round, round 0): back to body 0, the others go.
    let r = revert(&s, &id, 0).await;
    assert_eq!(r.status(), StatusCode::OK);
    let d: SearchDetail = r.json().await.unwrap();
    check_consistent(&d);
    assert_eq!(d.bodies.len(), 1);
    assert_eq!(d.info.living, 1);
    assert_eq!(d.summary.best, 0);
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert_eq!(runs.iter().filter(|r| r.search.is_some()).count(), 1);

    // Reset brain: body 0's run goes with the whole search.
    let r = reqwest::Client::new()
        .delete(s.url(&format!("/api/runs/{}", d.bodies[0].run_id)))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert!(runs.is_empty());
    let list: Vec<SearchInfo> = get(&s, "/api/searches").await;
    assert!(list.is_empty());
}

/// The revert as the server does it, cut short right after `state.json`:
/// the record still lists the removed bodies and their runs are there.
fn revert_state_only(data: &Path, id: &str, x: u32) -> Vec<u32> {
    let dir = data.join("searches").join(id);
    let state: SearchCheckpoint = serde_json::from_slice(&std::fs::read(dir.join("state.json")).unwrap()).unwrap();
    let v = state.summary().variants[x as usize].clone();
    let mut s = Search::restore(state, vec![], DEFAULT_MUTATE).unwrap();
    let revived = v.retired.map(|_| {
        let p: PathBuf = data
            .join("runs")
            .join(body_run(id, x))
            .join("checkpoints")
            .join(format!("gen-{:06}.json", v.generations));
        serde_json::from_slice::<Checkpoint>(&std::fs::read(p).unwrap()).unwrap()
    });
    let removed = s.revert(x, revived).unwrap();
    std::fs::write(dir.join("state.json"), serde_json::to_vec(&s.checkpoint()).unwrap()).unwrap();
    removed
}

#[tokio::test(flavor = "multi_thread")]
async fn start_up_finishes_a_revert_that_was_cut_short() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = run_search(&mut c, 3).await;
    let before: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    s.shutdown().await;

    // Cut short after `state.json`: start-up drops the removed bodies from
    // the record and deletes their runs.
    let x = a_retired_body(&before.summary);
    let removed = revert_state_only(&data, &id, x);
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    check_consistent(&d);
    assert_eq!(d.info.status, RunStatus::Stopped);
    assert!(d.summary.variants[x as usize].retired.is_none());
    for v in &removed {
        assert!(!data.join("runs").join(body_run(&id, *v)).exists(), "body {v}'s run is deleted");
    }
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(data.join("searches").join(&id).join("search.json")).unwrap()).unwrap();
    let listed: Vec<u64> = record["bodies"].as_array().unwrap().iter().map(|b| b["variant"].as_u64().unwrap()).collect();
    assert!(removed.iter().all(|v| !listed.contains(&(*v as u64))));
    // It resumes.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: Some(1),
    })
    .await;
    let done = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped && i.round > d.summary.round).await;
    assert_eq!(done.round, d.summary.round + 1);
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn start_up_deletes_a_removed_bodys_run_left_behind_and_nothing_else() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = run_search(&mut c, 3).await;
    let before: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    // Body 0: everything else is made from it.
    let gone = descendants(&before.summary, 0);
    assert!(gone.len() >= 2);
    let keep = tmp.path().join("kept");
    copy_dir(&data.join("runs").join(body_run(&id, gone[0])), &keep.join("a"));
    copy_dir(&data.join("runs").join(body_run(&id, gone[1])), &keep.join("b"));
    let r = revert(&s, &id, 0).await;
    assert_eq!(r.status(), StatusCode::OK);
    let d: SearchDetail = r.json().await.unwrap();
    s.shutdown().await;
    // Cut short after the record, before the runs went: one run is back.
    // The other comes back naming another body: not this body's run, so it
    // is not deleted.
    copy_dir(&keep.join("a"), &data.join("runs").join(body_run(&id, gone[0])));
    let other = data.join("runs").join(body_run(&id, gone[1]));
    copy_dir(&keep.join("b"), &other);
    let run_json = other.join("run.json");
    let mut m: serde_json::Value = serde_json::from_slice(&std::fs::read(&run_json).unwrap()).unwrap();
    m["summary"]["search"] = serde_json::to_value(SearchRef {
        search: "another-search".into(),
        body: gone[1],
    })
    .unwrap();
    std::fs::write(&run_json, serde_json::to_vec(&m).unwrap()).unwrap();

    let s = TestServer::start_with(data.clone(), web.clone()).await;
    assert!(!data.join("runs").join(body_run(&id, gone[0])).exists(), "the removed body's run is deleted");
    assert!(other.exists(), "a run that names something else is left");
    let again: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(again.summary, d.summary);
    assert_eq!(again.bodies, d.bodies);
    check_consistent(&again);
    s.shutdown().await;
}
