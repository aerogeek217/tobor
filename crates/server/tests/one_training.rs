//! One training: a body search is the robot's training with changed bodies
//! tried alongside. Body 0's run is the robot's brain: a search started on a
//! robot with a brain continues it, Discard leaves it as an ordinary run,
//! Reset deletes it with the search. Also the start-up repairs that go with
//! it and the migration of a robot that had both a brain and a search.

mod common;

use common::{Client, TestServer, preset_robot};
use reqwest::StatusCode;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tobor_model::{
    AdoptRequest, ApiError, BodySearchConfig, ClientMsg, GenStats, LearnerKind, RobotSpec, RunDetail, RunStatus,
    RunSummary, SearchDetail, SearchInfo, SearchRef, ServerMsg, TrainConfig,
};
use tobor_server::migrate::{LOG_FILE, Move, MoveKind, PENDING_FILE};
use tobor_server::runs::storage::{RunDir, RunMeta};
use tobor_server::searches::storage::{BodyRun, SearchDir, SearchMeta};
use tobor_train::Trainer;
use tobor_train::search::{DEFAULT_MUTATE, Search, body_run_id};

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

async fn get<T: serde::de::DeserializeOwned>(s: &TestServer, path: &str) -> T {
    let r = reqwest::get(s.url(path)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK, "{path}");
    r.json().await.unwrap()
}

async fn delete(s: &TestServer, path: &str) -> reqwest::Response {
    reqwest::Client::new().delete(s.url(path)).send().await.unwrap()
}

async fn message(r: reqwest::Response) -> String {
    r.json::<ApiError>().await.unwrap().message
}

async fn wait_update(c: &mut Client, f: impl Fn(&RunSummary) -> bool) -> RunSummary {
    c.until(T, |m| match m {
        ServerMsg::RunUpdate { run } if f(run) => Some(run.clone()),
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

async fn wait_error(c: &mut Client) -> String {
    c.until(T, |m| match m {
        ServerMsg::Error { message, .. } => Some(message.clone()),
        _ => None,
    })
    .await
}

/// Trains rover's brain to at least `generations` generations and stops it.
async fn train_rover(c: &mut Client, generations: u32) -> RunSummary {
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    let run = wait_update(c, |r| r.status == RunStatus::Running).await;
    wait_update(c, |r| r.id == run.id && r.generation >= generations).await;
    c.send(&ClientMsg::TrainStop { run_id: run.id.clone() }).await;
    wait_update(c, |r| r.id == run.id && r.status == RunStatus::Stopped).await
}

fn start(config: Option<TrainConfig>, rounds: Option<u32>) -> ClientMsg {
    ClientMsg::SearchStart {
        robot_id: "rover".into(),
        config,
        search: tiny_search(),
        rounds,
    }
}

/// A finished search of rover of `rounds` rounds; returns its id.
async fn search_rover(c: &mut Client, config: Option<TrainConfig>, rounds: u32) -> String {
    c.send(&start(config, Some(rounds))).await;
    let id = wait_search(c, |i| i.status == RunStatus::Running).await.id;
    wait_search(c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    id
}

fn untimed(mut g: GenStats) -> GenStats {
    g.elapsed_secs = 0.0;
    g.steps_per_sec = 0.0;
    g
}

#[tokio::test(flavor = "multi_thread")]
async fn a_search_from_a_brain_continues_it_and_discard_gives_it_back() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let stage = tiny_search().stage_generations;

    // Without a brain, the search needs training settings.
    c.send(&start(None, Some(1))).await;
    let e = wait_error(&mut c).await;
    assert!(e.contains("no brain yet") && e.contains("training settings"), "{e}");

    let brain = train_rover(&mut c, 3).await;
    let g = brain.generation;
    let before: RunDetail = get(&s, &format!("/api/runs/{}", brain.id)).await;
    assert_eq!(before.checkpoints.last(), Some(&g));

    // With a brain, training settings are refused: the brain's are used.
    c.send(&start(Some(tiny()), Some(1))).await;
    let e = wait_error(&mut c).await;
    assert!(e.contains("has a brain") && e.contains("Reset the brain"), "{e}");
    assert!(get::<Vec<SearchInfo>>(&s, "/api/searches").await.is_empty());

    // Started from the brain: that run becomes body 0, and clients see it.
    c.send(&start(None, Some(1))).await;
    let flagged = wait_update(&mut c, |r| r.id == brain.id && r.search.is_some()).await;
    let id = flagged.search.as_ref().unwrap().search.clone();
    assert_eq!(flagged.search, Some(SearchRef { search: id.clone(), body: 0 }));
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;

    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d.summary.start_generation, g);
    assert_eq!(d.config, tiny(), "the brain's own settings");
    assert_eq!(d.bodies[0].variant, 0);
    assert_eq!(d.bodies[0].run_id, brain.id, "body 0 is the brain's run");
    for v in d.summary.variants.iter().filter(|v| v.born == 0) {
        assert_eq!(v.scores[0].generations, g + stage, "body {} trained from G to G + stage", v.id);
    }
    // The run keeps its id, its history and its checkpoints, and continues them.
    let after: RunDetail = get(&s, &format!("/api/runs/{}", brain.id)).await;
    assert_eq!(after.summary.search, Some(SearchRef { search: id.clone(), body: 0 }));
    assert_eq!(after.summary.generation, g + stage);
    let old: Vec<GenStats> = before.gens.iter().cloned().map(untimed).collect();
    let new: Vec<GenStats> = after.gens.iter().cloned().map(untimed).collect();
    assert_eq!(&new[..old.len()], &old[..]);
    assert_eq!(new.iter().map(|x| x.generation).collect::<Vec<_>>(), (1..=g + stage).collect::<Vec<_>>());
    assert!(new.iter().all(|x| x.run_id == brain.id));
    assert!(before.checkpoints.iter().all(|x| after.checkpoints.contains(x)));
    assert_eq!(after.checkpoints.last(), Some(&(g + stage)));
    // The changed bodies were bred from it at generation G.
    for b in d.bodies.iter().skip(1).filter(|b| d.summary.variants[b.variant as usize].born == 0) {
        let r: RunDetail = get(&s, &format!("/api/runs/{}", b.run_id)).await;
        assert_eq!(r.evals[0].generation, g, "body {}", b.variant);
        assert_eq!(r.checkpoints[0], g);
    }

    // The brain trains only through the search.
    for msg in [
        ClientMsg::TrainResume { run_id: brain.id.clone() },
        ClientMsg::TrainPause { run_id: brain.id.clone() },
        ClientMsg::TrainUnpause { run_id: brain.id.clone() },
        ClientMsg::TrainStop { run_id: brain.id.clone() },
    ] {
        c.send(&msg).await;
        let e = wait_error(&mut c).await;
        assert!(e.contains("Resume the body search") && e.contains("Discard"), "{e}");
    }
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    let e = wait_error(&mut c).await;
    assert!(e.contains("already has a brain") && e.contains("body search"), "{e}");
    // A changed body's run cannot be reset; body 0 cannot be saved as another robot.
    let r = delete(&s, &format!("/api/runs/{}", d.bodies[1].run_id)).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    let r = reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/0/adopt")))
        .json(&AdoptRequest { name: "Copy".into() })
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);

    // Discard: the brain stays, an ordinary run at the generation the search
    // left it; the changed bodies go.
    let r = delete(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    let back = wait_update(&mut c, |r| r.id == brain.id && r.search.is_none()).await;
    assert_eq!(back.generation, g + stage);
    assert!(get::<Vec<SearchInfo>>(&s, "/api/searches").await.is_empty());
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert_eq!(runs[0].id, brain.id);
    assert!(!s.data_dir.join("searches").join(&id).exists());
    // And it trains alone again, from there.
    c.send(&ClientMsg::TrainResume { run_id: brain.id.clone() }).await;
    let next = c
        .until(T, |m| match m {
            ServerMsg::Gen { stats } if stats.run_id == brain.id => Some(stats.clone()),
            _ => None,
        })
        .await;
    assert_eq!(next.generation, g + stage + 1);
    c.send(&ClientMsg::TrainStop { run_id: brain.id.clone() }).await;
    let stopped = wait_update(&mut c, |r| r.id == brain.id && r.status == RunStatus::Stopped).await;

    // A new search starts from it; Reset deletes the search and every body
    // with the brain (refused while the search runs).
    c.send(&start(None, None)).await;
    let id2 = wait_search(&mut c, |i| i.status == RunStatus::Running).await.id;
    let r = delete(&s, &format!("/api/runs/{}", brain.id)).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    assert!(message(r).await.contains("stop the body search"));
    c.send(&ClientMsg::SearchStop { search_id: id2.clone() }).await;
    wait_search(&mut c, |i| i.id == id2 && i.status == RunStatus::Stopped).await;
    let d2: SearchDetail = get(&s, &format!("/api/searches/{id2}")).await;
    assert_eq!(d2.summary.start_generation, stopped.generation);
    assert_eq!(d2.bodies[0].run_id, brain.id);
    let r = delete(&s, &format!("/api/runs/{}", brain.id)).await;
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    assert!(get::<Vec<RunSummary>>(&s, "/api/runs").await.is_empty());
    assert!(get::<Vec<SearchInfo>>(&s, "/api/searches").await.is_empty());
    // Rover has no brain now: a search needs settings again.
    c.send(&start(None, Some(1))).await;
    assert!(wait_error(&mut c).await.contains("no brain yet"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_standard_test_is_refused_for_a_body_of_a_running_search() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.send(&start(Some(tiny()), None)).await;
    let id = wait_search(&mut c, |i| i.training == Some(1)).await.id;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    // Body 0 is not the one training now, but its search runs.
    let bench = |run: String| {
        let url = s.url(&format!("/api/runs/{run}/benchmark"));
        async move { reqwest::Client::new().post(url).send().await.unwrap() }
    };
    let r = bench(d.bodies[0].run_id.clone()).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    assert!(message(r).await.contains("body search"));
    c.send(&ClientMsg::SearchPause { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Paused).await;
    assert_eq!(bench(d.bodies[2].run_id.clone()).await.status(), StatusCode::CONFLICT);
    c.send(&ClientMsg::SearchStop { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    let r = bench(d.bodies[0].run_id.clone()).await;
    assert_eq!(r.status(), StatusCode::OK);
    assert!(r.json::<RunSummary>().await.unwrap().benchmark.is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_discard_cut_short_is_finished_at_start_up() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");

    // 1. Cut short after its marker and first step: body 0's run is
    //    ordinary again, the search and the changed bodies are still there.
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let brain = train_rover(&mut c, 2).await;
    let id = search_rover(&mut c, None, 1).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    let left_at = get::<RunDetail>(&s, &format!("/api/runs/{}", brain.id)).await.summary.generation;
    s.shutdown().await;
    SearchDir::new(&data.join("searches"), &id).mark_discarding().unwrap();
    let rd = RunDir::new(&data.join("runs"), &brain.id);
    let mut m = rd.read_meta().unwrap();
    m.summary.search = None;
    rd.write_meta(&m).unwrap();
    // One changed body already gone too.
    RunDir::new(&data.join("runs"), &d.bodies[1].run_id).delete().unwrap();
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    assert!(get::<Vec<SearchInfo>>(&s, "/api/searches").await.is_empty());
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert_eq!((runs[0].id.as_str(), runs[0].search.as_ref(), runs[0].generation), (brain.id.as_str(), None, left_at));
    assert!(!data.join("searches").join(&id).exists());

    // 2. A deletion cut short while the folder was being removed (its
    //    record goes first): the folder is the evidence; its changed bodies
    //    go and body 0's run is ordinary.
    let mut c = Client::connect(&s).await;
    let id = search_rover(&mut c, None, 1).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    s.shutdown().await;
    std::fs::remove_file(data.join("searches").join(&id).join("search.json")).unwrap();
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    assert!(get::<Vec<SearchInfo>>(&s, "/api/searches").await.is_empty());
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert_eq!(runs.len(), 1, "{runs:?}");
    assert_eq!((runs[0].id.as_str(), runs[0].search.as_ref()), (d.bodies[0].run_id.as_str(), None));
    assert!(!data.join("searches").join(&id).exists());
    // The brain trains alone again.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::TrainResume { run_id: brain.id.clone() }).await;
    wait_update(&mut c, |r| r.id == brain.id && r.status == RunStatus::Running).await;
    c.send(&ClientMsg::TrainStop { run_id: brain.id.clone() }).await;
    wait_update(&mut c, |r| r.id == brain.id && r.status == RunStatus::Stopped).await;
    s.shutdown().await;

    // A further start changes nothing.
    let before = snapshot(&data);
    let s = TestServer::start_with(data.clone(), web).await;
    s.shutdown().await;
    assert!(before == snapshot(&data));
}

#[tokio::test(flavor = "multi_thread")]
async fn bodies_the_saved_state_knows_are_listed_again_at_start_up() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = search_rover(&mut c, Some(tiny()), 1).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    let born: Vec<u32> = d.summary.variants.iter().filter(|v| v.born == 1).map(|v| v.id).collect();
    assert!(!born.is_empty(), "round 1 bred bodies");
    s.shutdown().await;
    // A death between `state.json` and `search.json` at the end of round 1:
    // the record says running and does not list the new bodies.
    let sd = SearchDir::new(&data.join("searches"), &id);
    let mut meta = sd.read_meta().unwrap();
    meta.bodies.retain(|b| !born.contains(&b.variant));
    meta.info.status = RunStatus::Running;
    sd.write_meta(&meta).unwrap();
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let d2: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d2.info.status, RunStatus::Stopped);
    assert_eq!(d2.bodies, d.bodies, "every body is listed again");
    // A listed body can be saved, and goes with the search.
    let r = reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{id}/bodies/{}/adopt", born[0])))
        .json(&AdoptRequest { name: "Late".into() })
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    s.shutdown().await;
    let before = snapshot(&data);
    let s = TestServer::start_with(data.clone(), web).await;
    assert!(before == snapshot(&data), "a second start changed files");
    assert_eq!(delete(&s, &format!("/api/searches/{id}")).await.status(), StatusCode::NO_CONTENT);
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    for v in &born {
        assert!(runs.iter().all(|r| r.id != body_run_id(&id, *v)), "body {v} went with the search");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_body_0_run_that_lost_its_reference_is_repaired_and_nothing_is_deleted() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let brain = train_rover(&mut c, 2).await;
    let id = search_rover(&mut c, None, 1).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    s.shutdown().await;
    // No marker: not a Discard, whatever else happened.
    let rd = RunDir::new(&data.join("runs"), &brain.id);
    let mut m = rd.read_meta().unwrap();
    m.summary.search = None;
    rd.write_meta(&m).unwrap();
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let d2: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    assert_eq!(d2.bodies, d.bodies, "every body is kept");
    assert_eq!(d2.summary, d.summary);
    for b in &d.bodies {
        let r: RunDetail = get(&s, &format!("/api/runs/{}", b.run_id)).await;
        assert_eq!(r.summary.search, Some(SearchRef { search: id.clone(), body: b.variant }), "body {}", b.variant);
    }
    // And it resumes as a search.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::SearchResume { search_id: id.clone(), rounds: Some(1) }).await;
    let done = wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    assert_eq!(done.round, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn changed_bodies_of_a_search_whose_folder_is_gone_stay_on_disk() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let id = search_rover(&mut c, Some(tiny()), 1).await;
    let d: SearchDetail = get(&s, &format!("/api/searches/{id}")).await;
    s.shutdown().await;
    // The data folder restored without its search folder.
    std::fs::remove_dir_all(data.join("searches").join(&id)).unwrap();
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    for b in d.bodies.iter().skip(1) {
        let rd = RunDir::new(&data.join("runs"), &b.run_id);
        assert!(rd.exists(), "body {} is still on disk", b.variant);
        assert_eq!(rd.read_meta().unwrap().summary.search, Some(SearchRef { search: id.clone(), body: b.variant }));
    }
    // Body 0's run is an ordinary run again: rover's brain.
    let b0: RunDetail = get(&s, &format!("/api/runs/{}", d.bodies[0].run_id)).await;
    assert_eq!(b0.summary.search, None);
    s.shutdown().await;
    // A further start changes nothing.
    let before = snapshot(&data);
    let s = TestServer::start_with(data.clone(), web).await;
    s.shutdown().await;
    assert!(before == snapshot(&data));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_start_cut_short_before_its_record_is_undone_at_start_up() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    let brain = train_rover(&mut c, 2).await;
    let before: RunDetail = get(&s, &format!("/api/runs/{}", brain.id)).await;
    s.shutdown().await;
    let runs_dir = data.join("runs");
    let brain_files = snapshot(&runs_dir.join(&brain.id));
    // What a start from the brain leaves when it dies just before writing
    // `search.json`: the folder with `state.json`, a changed body's run, and
    // the brain flagged as body 0.
    let sid = "rover-search-cut";
    let sd = SearchDir::new(&data.join("searches"), sid);
    sd.create().unwrap();
    std::fs::write(sd.dir.join("state.json"), b"{}").unwrap();
    let rd = RunDir::new(&runs_dir, &brain.id);
    let mut m = rd.read_meta().unwrap();
    let body1 = body_run_id(sid, 1);
    let mut child = m.clone();
    child.summary.id = body1.clone();
    child.summary.search = Some(SearchRef { search: sid.into(), body: 1 });
    RunDir::new(&runs_dir, &body1).create(&child).unwrap();
    m.summary.search = Some(SearchRef { search: sid.into(), body: 0 });
    rd.write_meta(&m).unwrap();

    let s = TestServer::start_with(data.clone(), web).await;
    assert!(!sd.dir.exists());
    assert!(!runs_dir.join(&body1).exists(), "the changed body's run is removed");
    assert!(get::<Vec<SearchInfo>>(&s, "/api/searches").await.is_empty());
    let after: RunDetail = get(&s, &format!("/api/runs/{}", brain.id)).await;
    assert_eq!(after.summary, before.summary, "the brain is ordinary and unchanged");
    assert_eq!(after.gens, before.gens);
    assert_eq!(after.checkpoints, before.checkpoints);
    let differ = differing(&brain_files, &snapshot(&runs_dir.join(&brain.id)));
    assert!(differ.is_empty(), "the brain's files are as they were, but these differ: {differ:#?}");
}

// ---------------------------------------------------------------------------
// The start-up migration of a robot with both a brain and a search
// ---------------------------------------------------------------------------


fn write_run_of(data: &Path, id: &str, robot: &RobotSpec, t: &Trainer, generation: u32, created_at: f64, search: Option<SearchRef>) {
    let meta = RunMeta {
        summary: RunSummary {
            id: id.into(),
            robot_id: robot.id.clone(),
            robot_name: robot.name.clone(),
            status: RunStatus::Stopped,
            generation,
            created_at,
            elapsed_secs: 1.0,
            difficulty: 0.0,
            last_checkpoint: Some(0),
            validation_completion: Some(0.1),
            test_completion: None,
            champion_completion: None,
            robot_current: false,
            tunes_body: false,
            learner: LearnerKind::Evolution,
            search,
            benchmark: None,
            settings_changes: 0,
        },
        config: tiny(),
        robot: robot.clone(),
        layout: t.layout().clone(),
        config_changes: Vec::new(),
        last_eval: None,
    };
    let dir = RunDir::new(&data.join("runs"), id);
    dir.create(&meta).unwrap();
    dir.write_checkpoint(&t.checkpoint()).unwrap();
}

/// A stored, stopped search of `design` that claims `round` rounds done,
/// saved the way the server saved searches before "One training" (body 0's
/// run made by the search).
fn write_search(data: &Path, id: &str, design: &RobotSpec, round: u32, created_at: f64) {
    let mut s = Search::new(id, design.clone(), tiny(), tiny_search(), Vec::new(), DEFAULT_MUTATE).unwrap();
    let mut bodies = Vec::new();
    for v in s.living() {
        let robot = s.robot(v).unwrap().clone();
        let run_id = body_run_id(id, v);
        let t = s.trainer_mut(v).unwrap();
        write_run_of(data, &run_id, &robot, t, 0, created_at, Some(SearchRef { search: id.into(), body: v }));
        bodies.push(BodyRun { variant: v, run_id });
    }
    let meta = SearchMeta {
        info: SearchInfo {
            id: id.into(),
            robot_id: design.id.clone(),
            robot_name: design.name.clone(),
            status: RunStatus::Stopped,
            created_at,
            learner: LearnerKind::Evolution,
            round,
            training: None,
            bodies: bodies.len() as u32,
            living: bodies.len() as u32,
            best: None,
            best_completion: None,
            design_completion: None,
            courses: 1,
            stop_at_round: None,
            robot_current: false,
            evolving: true,
        },
        config: tiny(),
        design: design.clone(),
        search: tiny_search(),
        stop_at_round: None,
        bodies,
    };
    let d = SearchDir::new(&data.join("searches"), id);
    d.create().unwrap();
    d.write_meta(&meta).unwrap();
    d.write_state(&s.checkpoint()).unwrap();
}

/// Every file under `dir` with its bytes.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.insert(p.strip_prefix(dir).unwrap().to_path_buf(), std::fs::read(&p).unwrap());
            }
        }
    }
    out
}

/// The files that differ between two snapshots, each with its first
/// differing lines, for a failure that says what changed.
fn differing(was: &BTreeMap<PathBuf, Vec<u8>>, is: &BTreeMap<PathBuf, Vec<u8>>) -> Vec<String> {
    let names: std::collections::BTreeSet<&PathBuf> = was.keys().chain(is.keys()).collect();
    names
        .into_iter()
        .filter(|k| was.get(*k) != is.get(*k))
        .map(|k| {
            let text = |m: &BTreeMap<PathBuf, Vec<u8>>| m.get(k).map(|v| String::from_utf8_lossy(v).into_owned());
            match (text(was), text(is)) {
                (Some(a), Some(b)) => {
                    let lines: Vec<String> = a
                        .lines()
                        .zip(b.lines())
                        .filter(|(x, y)| x != y)
                        .take(4)
                        .map(|(x, y)| format!("{} -> {}", x.trim(), y.trim()))
                        .collect();
                    format!("{}: {}", k.display(), lines.join(" | "))
                }
                (Some(_), None) => format!("{}: gone", k.display()),
                _ => format!("{}: new", k.display()),
            }
        })
        .collect()
}

/// Data saved under "One robot, one brain": rover has a brain and two
/// searches (one would not have been allowed, but older migrations left
/// such data too), the library already has a robot named "Rover (search)",
/// walker has no brain and two searches, and an earlier migration left a
/// log entry.
fn both_data(root: &Path) -> PathBuf {
    let data = root.join("data");
    let robots = data.join("robots");
    for d in [&robots, &data.join("runs"), &data.join("searches")] {
        std::fs::create_dir_all(d).unwrap();
    }
    let rover = preset_robot("rover");
    let walker = preset_robot("walker");
    let mut taken = rover.clone();
    taken.id = "older-copy".into();
    taken.name = "Rover (search)".into();
    for r in [&rover, &walker, &taken] {
        std::fs::write(robots.join(format!("{}.json", r.id)), serde_json::to_vec_pretty(r).unwrap()).unwrap();
    }
    let t = Trainer::new("brain-r", rover.clone(), tiny(), Vec::new()).unwrap();
    write_run_of(&data, "brain-r", &rover, &t, 0, 50.0, None);
    write_search(&data, "s-a", &rover, 2, 100.0);
    write_search(&data, "s-b", &rover, 4, 200.0);
    write_search(&data, "w-1", &walker, 1, 300.0);
    write_search(&data, "w-2", &walker, 3, 400.0);
    let earlier = serde_json::json!([{
        "kind": "brain", "item": "old-run", "from_id": "rover", "from_name": "Rover",
        "reason": "the robot keeps a better brain", "to_id": "rover-brain-2", "to_name": "Rover (brain 2)", "at": 1.0
    }]);
    std::fs::write(data.join(LOG_FILE), serde_json::to_vec_pretty(&earlier).unwrap()).unwrap();
    data
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_with_a_brain_and_a_search_keeps_its_brain_and_the_search_moves() {
    let tmp = tempfile::tempdir().unwrap();
    let data = both_data(tmp.path());
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;

    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    let searches: Vec<SearchInfo> = get(&s, "/api/searches").await;
    let robots: Vec<RobotSpec> = get(&s, "/api/robots").await;
    // Every robot has at most one brain and one search under the new rule.
    for r in &robots {
        let brains: Vec<_> = runs
            .iter()
            .filter(|x| x.robot_id == r.id && x.search.as_ref().is_none_or(|y| y.body == 0))
            .collect();
        assert!(brains.len() <= 1, "{}: {brains:?}", r.id);
        assert!(searches.iter().filter(|x| x.robot_id == r.id).count() <= 1, "{}", r.id);
    }
    let search_of = |id: &str| searches.iter().find(|x| x.id == id).unwrap().clone();
    // Rover keeps its own brain; both its searches move, best first, past
    // the name the library already has.
    assert_eq!(runs.iter().find(|r| r.id == "brain-r").unwrap().robot_id, "rover");
    assert!(searches.iter().all(|x| x.robot_id != "rover"));
    for (sid, id, name) in [("s-b", "rover-search-2", "Rover (search 2)"), ("s-a", "rover-search-3", "Rover (search 3)")] {
        let x = search_of(sid);
        assert_eq!((x.robot_id.as_str(), x.robot_name.as_str()), (id, name));
        assert!(x.robot_current);
        // Its body 0 is the new robot's brain.
        let b0 = runs.iter().find(|r| r.id == body_run_id(sid, 0)).unwrap();
        assert_eq!(b0.robot_id, id);
        assert_eq!(b0.search, Some(SearchRef { search: sid.into(), body: 0 }));
    }
    let older: RobotSpec = get(&s, "/api/robots/older-copy").await;
    assert_eq!(older.name, "Rover (search)", "an existing robot is not clobbered");
    // Walker has no brain of its own: it keeps its best search, whose body
    // 0 is its brain; the other moves.
    assert_eq!(search_of("w-2").robot_id, "walker");
    let w1 = search_of("w-1");
    assert_eq!((w1.robot_id.as_str(), w1.robot_name.as_str()), ("walker-search", "Walker (search)"));

    let moves: Vec<Move> = serde_json::from_slice(&std::fs::read(data.join(LOG_FILE)).unwrap()).unwrap();
    assert_eq!(moves.len(), 4, "{moves:#?}");
    assert_eq!(moves[0].item, "old-run", "earlier entries are kept");
    assert!(moves[1..].iter().all(|m| m.kind == MoveKind::Search && m.at > 0.0));
    assert!(moves.iter().find(|m| m.item == "s-a").unwrap().reason.contains("keeps its own brain"));
    assert!(moves.iter().find(|m| m.item == "w-1").unwrap().reason.contains("more rounds"));
    assert!(!data.join(PENDING_FILE).exists());

    // A moved search resumes on its new robot.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::SearchResume {
        search_id: "s-a".into(),
        rounds: Some(1),
    })
    .await;
    let done = wait_search(&mut c, |i| i.id == "s-a" && i.status == RunStatus::Stopped).await;
    assert_eq!(done.robot_id, "rover-search-3");
    s.shutdown().await;

    // A second start changes nothing.
    let before = snapshot(&data);
    let s = TestServer::start_with(data.clone(), web).await;
    let _: Vec<RunSummary> = get(&s, "/api/runs").await;
    s.shutdown().await;
    assert!(before == snapshot(&data), "a second start changed files");
}
