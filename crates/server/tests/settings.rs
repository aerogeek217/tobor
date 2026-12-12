//! Changing the settings of a training after it has started:
//! `PUT /api/runs/{id}/config` and `PUT /api/searches/{id}/config` (see
//! "Changing the settings" in `tobor_model::protocol`).

mod common;

use common::{Client, TestServer};
use reqwest::StatusCode;
use std::time::Duration;
use tobor_model::{
    ApiError, BodySearchConfig, ClientMsg, GenStats, RunDetail, RunStatus, RunSummary, SearchDetail, SearchInfo,
    SearchSettings, ServerMsg, TrainConfig,
};

const T: Duration = Duration::from_secs(120);

/// A generation takes milliseconds: 16 individuals on one short course.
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

/// Settings that show in every generation: 20 individuals.
fn bigger() -> TrainConfig {
    let mut c = tiny();
    c.population = 20;
    c.eval_every = 3;
    c.fitness.finish_bonus += 1.0;
    c
}

/// Episodes of one generation of `c` (one course per generation).
fn episodes(c: &TrainConfig) -> u32 {
    c.population + 1
}

fn tiny_search(stage: u32) -> BodySearchConfig {
    BodySearchConfig {
        variants: 3,
        stage_generations: stage,
        grace: 1,
        tries: 1,
        ..BodySearchConfig::default()
    }
}

async fn wait_update(c: &mut Client, f: impl Fn(&RunSummary) -> bool) -> RunSummary {
    c.until(T, |m| match m {
        ServerMsg::RunUpdate { run } if f(run) => Some(run.clone()),
        _ => None,
    })
    .await
}

async fn wait_gen(c: &mut Client, f: impl Fn(&GenStats) -> bool) -> GenStats {
    c.until(T, |m| match m {
        ServerMsg::Gen { stats } if f(stats) => Some(stats.clone()),
        _ => None,
    })
    .await
}

async fn wait_search(c: &mut Client, f: impl Fn(&SearchInfo) -> bool) -> SearchInfo {
    c.until(T, |m| match m {
        ServerMsg::SearchUpdate { search } if f(search) => Some(search.clone()),
        _ => None,
    })
    .await
}

async fn get<R: serde::de::DeserializeOwned>(s: &TestServer, path: &str) -> R {
    let r = reqwest::get(s.url(path)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK, "{path}");
    r.json().await.unwrap()
}

/// `PUT` of a JSON body: the status and the body as text.
async fn put<B: serde::Serialize>(s: &TestServer, path: &str, body: &B) -> (StatusCode, String) {
    let r = reqwest::Client::new().put(s.url(path)).json(body).send().await.unwrap();
    let status = r.status();
    (status, r.text().await.unwrap())
}

async fn put_run(s: &TestServer, id: &str, config: &TrainConfig) -> RunDetail {
    let (status, text) = put(s, &format!("/api/runs/{id}/config"), config).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    serde_json::from_str(&text).unwrap()
}

async fn put_search(s: &TestServer, id: &str, settings: &SearchSettings) -> SearchDetail {
    let (status, text) = put(s, &format!("/api/searches/{id}/config"), settings).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    serde_json::from_str(&text).unwrap()
}

fn api_error(text: &str) -> ApiError {
    serde_json::from_str(text).unwrap()
}

async fn start_run(c: &mut Client) -> String {
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    wait_update(c, |r| r.status == RunStatus::Running).await.id
}

async fn stop_run(c: &mut Client, id: &str) -> RunSummary {
    c.send(&ClientMsg::TrainStop { run_id: id.into() }).await;
    wait_update(c, |r| r.id == id && r.status == RunStatus::Stopped).await
}

/// Every generation up to `at` was trained with `before`, every later one
/// with `after` (by its episode count).
fn trained_with(gens: &[GenStats], at: u32, before: &TrainConfig, after: &TrainConfig) {
    for g in gens {
        let want = if g.generation <= at { episodes(before) } else { episodes(after) };
        assert_eq!(g.episodes, want, "generation {} (change after {at})", g.generation);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stopped_run_takes_new_settings_at_once_and_keeps_them() {
    let tmp = tempfile::tempdir().unwrap();
    let (data, web) = (tmp.path().join("data"), tmp.path().join("web"));
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = start_run(&mut c).await;
    wait_gen(&mut c, |g| g.generation >= 3).await;
    let stopped = stop_run(&mut c, &id).await;
    let g0 = stopped.generation;

    let d = put_run(&s, &id, &bigger()).await;
    assert_eq!(d.config, bigger());
    assert_eq!(d.config_changes, vec![g0]);
    // The update says that settings took hold: a client reads the detail again.
    assert_eq!(stopped.settings_changes, 0);
    wait_update(&mut c, |r| r.id == id && r.settings_changes == 1).await;
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!((d.config.clone(), d.config_changes.clone()), (bigger(), vec![g0]));
    assert_eq!(d.summary.settings_changes, 1);
    // Asked again with the same settings: nothing new is recorded.
    assert_eq!(put_run(&s, &id, &bigger()).await.config_changes, vec![g0]);

    // Resumed, it trains with them from its next generation.
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    wait_gen(&mut c, |g| g.generation >= g0 + 3).await;
    let stopped = stop_run(&mut c, &id).await;
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!(d.config_changes, vec![g0]);
    trained_with(&d.gens, g0, &tiny(), &bigger());

    // And after a restart.
    s.shutdown().await;
    let s = TestServer::start_with(data, web).await;
    let mut c = Client::connect(&s).await;
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!((d.config.clone(), d.config_changes.clone()), (bigger(), vec![g0]));
    assert_eq!(d.summary.settings_changes, 1);
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    let g = wait_gen(&mut c, |g| g.generation > stopped.generation).await;
    assert_eq!(g.episodes, episodes(&bigger()));
    stop_run(&mut c, &id).await;
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_running_run_takes_new_settings_between_generations() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let id = start_run(&mut c).await;
    wait_gen(&mut c, |g| g.generation >= 2).await;
    let d = put_run(&s, &id, &bigger()).await;
    // Reported from the moment the request is answered.
    assert_eq!(d.config, bigger());
    // While it trains every update carries other news too: the count in
    // the summary is what says that the settings took hold.
    let u = wait_update(&mut c, |r| r.id == id && r.settings_changes == 1).await;
    let g = wait_gen(&mut c, |g| g.episodes == episodes(&bigger())).await;
    assert_eq!(u.generation, g.generation - 1);
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!(d.config_changes, vec![g.generation - 1]);

    // Paused, the change takes hold at once, at the paused generation.
    c.send(&ClientMsg::TrainPause { run_id: id.clone() }).await;
    let paused = wait_update(&mut c, |r| r.id == id && r.status == RunStatus::Paused).await;
    let mut third = bigger();
    third.population = 24;
    assert_eq!(put_run(&s, &id, &third).await.config, third);
    let mut changes = Vec::new();
    for _ in 0..100 {
        let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
        changes = d.config_changes;
        if changes.len() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(changes, vec![g.generation - 1, paused.generation]);
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!(d.summary.settings_changes, 2);
    c.send(&ClientMsg::TrainUnpause { run_id: id.clone() }).await;
    wait_gen(&mut c, |g| g.generation > paused.generation + 1).await;
    let stopped = stop_run(&mut c, &id).await;

    // Stopped and resumed, it goes on with the newest settings.
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!(d.config, third);
    for gs in &d.gens {
        let want = if gs.generation < g.generation {
            episodes(&tiny())
        } else if gs.generation <= paused.generation {
            episodes(&bigger())
        } else {
            episodes(&third)
        };
        assert_eq!(gs.episodes, want, "generation {}", gs.generation);
    }
    c.send(&ClientMsg::TrainResume { run_id: id.clone() }).await;
    let next = wait_gen(&mut c, |g| g.generation > stopped.generation).await;
    assert_eq!(next.episodes, episodes(&third));
    stop_run(&mut c, &id).await;
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!(d.config_changes, vec![g.generation - 1, paused.generation]);
}

#[tokio::test(flavor = "multi_thread")]
async fn refusals_have_the_contracts_statuses() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    // Unknown.
    let (status, _) = put(&s, "/api/runs/nope/config", &tiny()).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let settings = SearchSettings {
        train: tiny(),
        search: tiny_search(2),
    };
    let (status, _) = put(&s, "/api/searches/nope/config", &settings).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let id = start_run(&mut c).await;
    wait_gen(&mut c, |g| g.generation >= 1).await;
    // A fixed setting, while training: 400 with the issue.
    let mut seed = tiny();
    seed.seed += 1;
    let (status, text) = put(&s, &format!("/api/runs/{id}/config"), &seed).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let e = api_error(&text);
    assert!(e.issues.iter().any(|i| i.message.starts_with("The seed cannot be changed")), "{e:?}");
    // An invalid one.
    let mut bad = tiny();
    bad.eval_every = 0;
    let (status, text) = put(&s, &format!("/api/runs/{id}/config"), &bad).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(!api_error(&text).issues.is_empty());
    // Nothing to practise on.
    let mut none = tiny();
    none.courses_per_gen = 0;
    none.practice_courses = Some(vec!["no-such-course".into()]);
    let (status, text) = put(&s, &format!("/api/runs/{id}/config"), &none).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(api_error(&text).message.contains("Nothing to practise on"), "{text}");
    // Not a TrainConfig.
    let (status, _) = put(&s, &format!("/api/runs/{id}/config"), &serde_json::json!({"seed": 1})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // Nothing of it changed the run.
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!(d.config, tiny());
    assert!(d.config_changes.is_empty());
    stop_run(&mut c, &id).await;
    let d: RunDetail = get(&s, &format!("/api/runs/{id}")).await;
    assert_eq!(d.config, tiny());
    // The same refusal while stopped.
    let (status, _) = put(&s, &format!("/api/runs/{id}/config"), &seed).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// Starts a search of rover from its brain-less design, for `rounds`.
async fn start_search(c: &mut Client, stage: u32, rounds: Option<u32>) -> String {
    c.send(&ClientMsg::SearchStart {
        robot_id: "rover".into(),
        config: Some(tiny()),
        search: tiny_search(stage),
        rounds,
    })
    .await;
    wait_search(c, |i| i.status == RunStatus::Running).await.id
}

/// The run details of the search's living bodies, by body.
async fn living_runs(s: &TestServer, d: &SearchDetail) -> Vec<(u32, RunDetail)> {
    let mut out = Vec::new();
    for b in &d.bodies {
        let v = &d.summary.variants[b.variant as usize];
        if v.retired.is_none() && !v.removed {
            out.push((b.variant, get(s, &format!("/api/runs/{}", b.run_id)).await));
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stopped_search_between_rounds_takes_new_settings_at_once() {
    let tmp = tempfile::tempdir().unwrap();
    let (data, web) = (tmp.path().join("data"), tmp.path().join("web"));
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = start_search(&mut c, 2, Some(1)).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    let before: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!((before.summary.round, before.summary.round_end), (1, 4));

    let new = SearchSettings {
        train: bigger(),
        search: tiny_search(3),
    };
    let d = put_search(&s, &id, &new).await;
    wait_search(&mut c, |i| i.id == id).await;
    assert_eq!((d.config.clone(), d.summary.config.clone()), (new.train.clone(), new.search.clone()));
    // No body has trained in round 2: it is 3 generations long now.
    assert_eq!(d.summary.round_end, 2 + 3);
    for (v, r) in living_runs(&s, &d).await {
        assert_eq!(r.config, bigger(), "body {v}");
        assert_eq!(r.config_changes, vec![2], "body {v}");
    }
    // A body's run is changed through its search only.
    let body = &d.bodies[0].run_id;
    let (status, text) = put(&s, &format!("/api/runs/{body}/config"), &bigger()).await;
    assert_eq!(status, StatusCode::CONFLICT, "{text}");

    // Resumed for a round: every body trains generations 3 to 5 with them.
    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: Some(1),
    })
    .await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Running).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!((d.summary.round, d.summary.round_end), (2, 8));
    for (v, r) in living_runs(&s, &d).await {
        let born = d.summary.variants[v as usize].born;
        if born < 2 {
            assert_eq!(r.config_changes, vec![2], "body {v}");
            trained_with(&r.gens, 2, &tiny(), &bigger());
            assert_eq!(r.gens.last().unwrap().generation, 5);
        } else {
            assert!(r.config_changes.is_empty(), "body {v} was made with them");
            assert_eq!(r.config, bigger());
        }
    }

    // A restart keeps them.
    s.shutdown().await;
    let s = TestServer::start_with(data.clone(), web).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!((d.config, d.summary.config), (new.train.clone(), new.search.clone()));

    // Refusals: a fixed setting, invalid search settings, a search being
    // discarded.
    let mut seed = new.clone();
    seed.train.seed += 1;
    let (status, text) = put(&s, &format!("/api/searches/{id}/config"), &seed).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(api_error(&text).issues.iter().any(|i| i.message.starts_with("The seed")), "{text}");
    let mut variants = new.clone();
    variants.search.variants = 0;
    let (status, text) = put(&s, &format!("/api/searches/{id}/config"), &variants).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(!api_error(&text).issues.is_empty());
    std::fs::write(data.join("searches").join(&id).join("discarding"), "x").unwrap();
    let (status, _) = put(&s, &format!("/api/searches/{id}/config"), &new).await;
    assert_eq!(status, StatusCode::CONFLICT);
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_change_in_the_middle_of_a_round_waits_for_its_end() {
    let tmp = tempfile::tempdir().unwrap();
    let (data, web) = (tmp.path().join("data"), tmp.path().join("web"));
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = start_search(&mut c, 4, None).await;
    // Round 1, body 0 done: pause there, so the change is surely mid-round.
    wait_search(&mut c, |i| i.id == id && i.round == 0 && i.training == Some(1)).await;
    c.send(&ClientMsg::SearchPause { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Paused).await;
    let new = SearchSettings {
        train: bigger(),
        search: tiny_search(3),
    };
    let d = put_search(&s, &id, &new).await;
    assert_eq!(d.info.round, 0, "still in round 1");
    // Reported at once; the round in progress keeps its length.
    assert_eq!((d.config.clone(), d.summary.config.clone()), (new.train.clone(), new.search.clone()));
    assert_eq!(d.summary.round_end, 4);
    wait_search(&mut c, |i| i.id == id).await;
    c.send(&ClientMsg::SearchUnpause { search_id: id.clone() }).await;
    // When round 1 ends, the runs of the bodies that live on say so.
    let u = wait_update(&mut c, |r| r.settings_changes == 1).await;
    assert_eq!((u.search.map(|r| r.search), u.generation), (Some(id.clone()), 4));
    // Through round 2, then stop.
    wait_search(&mut c, |i| i.id == id && i.round == 2).await;
    c.send(&ClientMsg::SearchStop { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert!(d.summary.round >= 2);
    assert_eq!(d.summary.config, new.search);
    let mut seen = 0;
    for (v, r) in living_runs(&s, &d).await {
        let born = d.summary.variants[v as usize].born;
        if born == 0 {
            // Trained all of round 1 with the old settings, round 2 with
            // the new, handed over when round 1 ended.
            assert_eq!(r.config, bigger(), "body {v}");
            assert_eq!(r.config_changes, vec![4], "body {v}");
            assert_eq!(r.summary.settings_changes, 1, "body {v}");
            trained_with(&r.gens, 4, &tiny(), &bigger());
            assert!(r.gens.iter().any(|g| g.generation == 7), "body {v} trained round 2 to 4 + 3");
            seen += 1;
        }
    }
    assert!(seen >= 1);

    // A restart keeps the settings, and a resume goes on with them.
    s.shutdown().await;
    let s = TestServer::start_with(data, web).await;
    let mut c = Client::connect(&s).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!((d.config, d.summary.config), (new.train.clone(), new.search.clone()));
    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: Some(1),
    })
    .await;
    let g = wait_gen(&mut c, |_| true).await;
    assert_eq!(g.episodes, episodes(&bigger()));
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    s.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn data_saved_before_settings_could_change_opens_unchanged() {
    let tmp = tempfile::tempdir().unwrap();
    let (data, web) = (tmp.path().join("data"), tmp.path().join("web"));
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = start_search(&mut c, 2, Some(1)).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    let before: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    s.shutdown().await;
    // A run record never written with changes has no `config_changes`.
    let run_json = data.join("runs").join(&before.bodies[0].run_id).join("run.json");
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&run_json).unwrap()).unwrap();
    assert!(meta.get("config_changes").is_none());
    // A search saved before `round_end`.
    let state = data.join("searches").join(&id).join("state.json");
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&state).unwrap()).unwrap();
    assert!(v["summary"].as_object_mut().unwrap().remove("round_end").is_some());
    std::fs::write(&state, serde_json::to_vec(&v).unwrap()).unwrap();

    let s = TestServer::start_with(data, web).await;
    let mut c = Client::connect(&s).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d.summary.round_end, 4, "never reported as 0");
    assert_eq!(d.summary, before.summary);
    let r: RunDetail = get(&s, &format!("/api/runs/{}", before.bodies[0].run_id)).await;
    assert!(r.config_changes.is_empty());
    c.send(&ClientMsg::SearchResume {
        search_id: id.clone(),
        rounds: Some(1),
    })
    .await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Running).await;
    let done = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, 2);
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d.summary.round_end, 6);
    s.shutdown().await;
}
