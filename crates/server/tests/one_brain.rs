//! One robot, one brain: the rules the server keeps (a robot has at most
//! one brain and one body search, both for its current body) and the
//! start-up migration of data saved before them.

mod common;

use common::{Client, TestServer, preset_robot};
use reqwest::StatusCode;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tobor_model::{
    AdoptRequest, AdoptResponse, ApiError, BodySearchConfig, ClientMsg, LearnerKind, RobotSpec, RunStatus, RunSummary,
    SearchInfo, SearchRef, ServerMsg, TrainConfig,
};
use tobor_server::migrate::{LOG_FILE, Move, MoveKind, PENDING_FILE};
use tobor_server::runs::same_body;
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

fn edited_rover() -> RobotSpec {
    let mut r = preset_robot("rover");
    r.parts[0].density *= 1.5;
    r
}

async fn get<T: serde::de::DeserializeOwned>(s: &TestServer, path: &str) -> T {
    let r = reqwest::get(s.url(path)).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK, "{path}");
    r.json().await.unwrap()
}

async fn put_robot(s: &TestServer, query: &str, robot: &RobotSpec) -> reqwest::Response {
    reqwest::Client::new()
        .put(s.url(&format!("/api/robots/{}{query}", robot.id)))
        .json(robot)
        .send()
        .await
        .unwrap()
}

async fn adopt(s: &TestServer, search: &str, body: u32, replace: bool) -> reqwest::Response {
    reqwest::Client::new()
        .post(s.url(&format!("/api/searches/{search}/bodies/{body}/adopt")))
        .json(&AdoptRequest { name: "ignored".into(), replace })
        .send()
        .await
        .unwrap()
}

async fn message(r: reqwest::Response) -> String {
    r.json::<ApiError>().await.unwrap().message
}

/// Ordinary runs (brains) of `robot`.
async fn brains(s: &TestServer, robot: &str) -> Vec<RunSummary> {
    let runs: Vec<RunSummary> = get(s, "/api/runs").await;
    runs.into_iter().filter(|r| r.robot_id == robot && r.search.is_none()).collect()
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

/// Trains rover's brain for a few generations and stops it.
async fn train_rover(c: &mut Client) -> RunSummary {
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    let run = wait_update(c, |r| r.status == RunStatus::Running).await;
    wait_update(c, |r| r.id == run.id && r.generation >= 2).await;
    c.send(&ClientMsg::TrainStop { run_id: run.id.clone() }).await;
    wait_update(c, |r| r.id == run.id && r.status == RunStatus::Stopped).await
}

/// A finished one-round search of rover; returns its id.
async fn search_rover(c: &mut Client) -> String {
    c.send(&ClientMsg::SearchStart {
        robot_id: "rover".into(),
        config: tiny(),
        search: tiny_search(),
        rounds: Some(1),
    })
    .await;
    let id = wait_search(c, |i| i.status == RunStatus::Running).await.id;
    wait_search(c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    id
}

// ---------------------------------------------------------------------------
// The rules
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn train_and_search_start_are_refused_for_a_second_brain_or_search() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let brain = train_rover(&mut c).await;
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    let e = wait_error(&mut c).await;
    assert!(e.contains("already has a brain") && e.contains("reset its brain"), "{e}");
    assert_eq!(brains(&s, "rover").await.len(), 1);
    // Another robot trains as usual.
    c.send(&ClientMsg::TrainStart {
        robot_id: "walker".into(),
        config: tiny(),
    })
    .await;
    let w = wait_update(&mut c, |r| r.robot_id == "walker" && r.status == RunStatus::Running).await;
    c.send(&ClientMsg::TrainStop { run_id: w.id.clone() }).await;
    wait_update(&mut c, |r| r.id == w.id && r.status == RunStatus::Stopped).await;
    // Reset (delete the brain): rover can be trained from nothing again.
    let r = reqwest::Client::new().delete(s.url(&format!("/api/runs/{}", brain.id))).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    train_rover(&mut c).await;

    // One body search.
    let id = search_rover(&mut c).await;
    c.send(&ClientMsg::SearchStart {
        robot_id: "rover".into(),
        config: tiny(),
        search: tiny_search(),
        rounds: Some(1),
    })
    .await;
    let e = wait_error(&mut c).await;
    assert!(e.contains("already has a body search") && e.contains("discard it"), "{e}");
    // Discard: a new search can start.
    let r = reqwest::Client::new().delete(s.url(&format!("/api/searches/{id}"))).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    let id2 = search_rover(&mut c).await;
    let list: Vec<SearchInfo> = get(&s, "/api/searches").await;
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].id, id2);
}

#[tokio::test(flavor = "multi_thread")]
async fn adopting_the_starting_design_makes_or_replaces_the_one_brain() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let id = search_rover(&mut c).await;

    // No brain yet: body 0 becomes rover's brain without `replace`.
    let r = adopt(&s, &id, 0, false).await;
    assert_eq!(r.status(), StatusCode::OK);
    let first: AdoptResponse = r.json().await.unwrap();
    assert_eq!(first.robot.id, "rover");
    assert!(first.run.robot_current);
    assert_eq!(brains(&s, "rover").await.len(), 1);

    // Now it has one: refused without `replace` ...
    let r = adopt(&s, &id, 0, false).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    let m = message(r).await;
    assert!(m.contains("already has a brain") && m.contains("Replace it"), "{m}");
    assert_eq!(brains(&s, "rover").await.len(), 1);
    // ... and with it the new run takes the old one's place.
    let r = adopt(&s, &id, 0, true).await;
    assert_eq!(r.status(), StatusCode::OK);
    let second: AdoptResponse = r.json().await.unwrap();
    assert_ne!(second.run.id, first.run.id);
    let b = brains(&s, "rover").await;
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].id, second.run.id);
    assert!(!s.data_dir.join("runs").join(&first.run.id).exists());
    // Nothing half-built is left behind.
    let leftovers: Vec<_> = std::fs::read_dir(s.data_dir.join("runs"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with('.'))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    // The search keeps its bodies.
    assert!(reqwest::get(s.url(&format!("/api/runs/{}", body_run_id(&id, 0)))).await.unwrap().status().is_success());

    // The library's design changed under the search (written past the API,
    // which refuses it): body 0 no longer fits rover.
    s.state.library.robots.put(&edited_rover()).unwrap();
    let r = adopt(&s, &id, 0, true).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    let m = message(r).await;
    assert!(m.contains("has been changed since this search started") && m.contains("new robot"), "{m}");
    // Removed from the library: likewise.
    s.state.library.robots.delete("rover").unwrap();
    let r = adopt(&s, &id, 0, true).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    assert!(message(r).await.contains("no longer in the library"));
    // The rover's brain was not touched by either refusal.
    assert_eq!(brains(&s, "rover").await[0].id, second.run.id);
}

#[tokio::test(flavor = "multi_thread")]
async fn changing_a_robot_body_needs_reset_and_renaming_carries_the_name() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let rover = preset_robot("rover");
    let edited = edited_rover();

    // While the brain trains, a body change is refused whatever the query.
    c.send(&ClientMsg::TrainStart {
        robot_id: "rover".into(),
        config: tiny(),
    })
    .await;
    let run = wait_update(&mut c, |r| r.status == RunStatus::Running).await;
    for q in ["", "?reset=true"] {
        let r = put_robot(&s, q, &edited).await;
        assert_eq!(r.status(), StatusCode::CONFLICT, "{q}");
        let m = message(r).await;
        assert!(m.contains("brain is training; stop it"), "{m}");
    }
    // A change of name alone is saved, and the live brain carries it.
    let mut renamed = rover.clone();
    renamed.name = "Rover Mk2".into();
    assert_eq!(put_robot(&s, "", &renamed).await.status(), StatusCode::OK);
    let u = wait_update(&mut c, |r| r.id == run.id && r.robot_name == "Rover Mk2").await;
    assert!(u.robot_current);
    c.send(&ClientMsg::TrainStop { run_id: run.id.clone() }).await;
    let stopped = wait_update(&mut c, |r| r.id == run.id && r.status == RunStatus::Stopped).await;
    assert_eq!(stopped.robot_name, "Rover Mk2");

    // Stopped: a body change is refused without reset ...
    let r = put_robot(&s, "", &edited).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    let m = message(r).await;
    assert!(m.contains("has a brain") && m.contains("reset=true"), "{m}");
    let lib: RobotSpec = get(&s, "/api/robots/rover").await;
    assert_eq!(lib, renamed, "nothing saved");
    // ... a stopped brain is renamed on disk too ...
    renamed.name = "Rover Mk3".into();
    assert_eq!(put_robot(&s, "", &renamed).await.status(), StatusCode::OK);
    wait_update(&mut c, |r| r.id == run.id && r.robot_name == "Rover Mk3").await;
    assert_eq!(brains(&s, "rover").await[0].robot_name, "Rover Mk3");

    // ... and with a search too, both are named in the refusal.
    let search = search_rover(&mut c).await;
    let r = put_robot(&s, "", &edited).await;
    assert_eq!(r.status(), StatusCode::CONFLICT);
    let m = message(r).await;
    assert!(m.contains("a brain (") && m.contains("and a body search"), "{m}");
    // A rename reaches the search and its bodies.
    renamed.name = "Rover Mk4".into();
    assert_eq!(put_robot(&s, "", &renamed).await.status(), StatusCode::OK);
    let info: tobor_model::SearchDetail = get(&s, &format!("/api/searches/{search}")).await;
    assert_eq!(info.info.robot_name, "Rover Mk4");
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert!(runs.iter().filter(|r| r.robot_id == "rover").all(|r| r.robot_name == "Rover Mk4"));

    // reset=true deletes the brain and the search (with its bodies), then saves.
    let r = put_robot(&s, "?reset=true", &edited).await;
    assert_eq!(r.status(), StatusCode::OK);
    let lib: RobotSpec = get(&s, "/api/robots/rover").await;
    assert_eq!(lib, edited);
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert!(runs.iter().all(|r| r.robot_id != "rover"), "{runs:?}");
    let searches: Vec<SearchInfo> = get(&s, "/api/searches").await;
    assert!(searches.is_empty());
    // A robot with nothing trained saves a body change as before.
    assert_eq!(put_robot(&s, "", &rover).await.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread")]
async fn deleting_a_robot_deletes_its_brain_and_search() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    train_rover(&mut c).await;
    // While the search runs: refused.
    c.send(&ClientMsg::SearchStart {
        robot_id: "rover".into(),
        config: tiny(),
        search: tiny_search(),
        rounds: None,
    })
    .await;
    let id = wait_search(&mut c, |i| i.status == RunStatus::Running).await.id;
    let r = reqwest::Client::new().delete(s.url("/api/robots/rover")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::CONFLICT);
    assert!(message(r).await.contains("body search is running; stop it"));
    c.send(&ClientMsg::SearchStop { search_id: id.clone() }).await;
    wait_search(&mut c, |i| i.id == id && i.status == RunStatus::Stopped).await;
    // Stopped: the robot, its brain, its search and every body's run go.
    let r = reqwest::Client::new().delete(s.url("/api/robots/rover")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::NO_CONTENT);
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    assert!(runs.is_empty(), "{runs:?}");
    let searches: Vec<SearchInfo> = get(&s, "/api/searches").await;
    assert!(searches.is_empty());
    assert_eq!(
        reqwest::get(s.url("/api/robots/rover")).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );
    // Unknown robot: 404.
    let r = reqwest::Client::new().delete(s.url("/api/robots/rover")).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
}

// ---------------------------------------------------------------------------
// The start-up migration, on data written by hand
// ---------------------------------------------------------------------------

/// A stored, stopped run of `robot` with checkpoints at `checkpoints`.
#[allow(clippy::too_many_arguments)]
fn write_run(
    data: &Path,
    id: &str,
    robot: &RobotSpec,
    generation: u32,
    benchmark: Option<f32>,
    created_at: f64,
    checkpoints: &[u32],
    search: Option<SearchRef>,
) {
    let t = Trainer::new(id, robot.clone(), tiny(), Vec::new()).unwrap();
    write_run_of(data, id, robot, &t, generation, benchmark, created_at, checkpoints, search);
}

#[allow(clippy::too_many_arguments)]
fn write_run_of(
    data: &Path,
    id: &str,
    robot: &RobotSpec,
    t: &Trainer,
    generation: u32,
    benchmark: Option<f32>,
    created_at: f64,
    checkpoints: &[u32],
    search: Option<SearchRef>,
) {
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
            last_checkpoint: checkpoints.last().copied(),
            validation_completion: Some(0.1),
            test_completion: None,
            champion_completion: None,
            robot_current: false,
            tunes_body: false,
            learner: LearnerKind::Evolution,
            search,
            benchmark,
        },
        config: tiny(),
        robot: robot.clone(),
        layout: t.layout().clone(),
    };
    let dir = RunDir::new(&data.join("runs"), id);
    dir.create(&meta).unwrap();
    let mut cp = serde_json::to_value(t.checkpoint()).unwrap();
    for g in checkpoints {
        cp["generation"] = (*g).into();
        std::fs::write(dir.dir.join("checkpoints").join(format!("gen-{g:06}.json")), serde_json::to_vec(&cp).unwrap())
            .unwrap();
    }
}

/// A stored, stopped search of `design` that claims `round` rounds done.
fn write_search(data: &Path, id: &str, design: &RobotSpec, round: u32, created_at: f64) {
    let mut s = Search::new(id, design.clone(), tiny(), tiny_search(), Vec::new(), DEFAULT_MUTATE).unwrap();
    let mut bodies = Vec::new();
    for v in s.living() {
        let robot = s.robot(v).unwrap().clone();
        let run_id = body_run_id(id, v);
        let t = s.trainer_mut(v).unwrap();
        write_run_of(
            data,
            &run_id,
            &robot,
            t,
            0,
            None,
            created_at,
            &[0],
            Some(SearchRef { search: id.into(), body: v }),
        );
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

/// A data directory saved before the rule: rover with four brains (one on
/// an earlier body) and three searches (one from an earlier body), and a
/// brain of walker, a preset robot deleted from the library, whose stored
/// body no longer passes today's checks.
fn old_data(root: &Path) -> PathBuf {
    let data = root.join("data");
    let robots = data.join("robots");
    for d in [&robots, &data.join("runs"), &data.join("searches")] {
        std::fs::create_dir_all(d).unwrap();
    }
    let rover = preset_robot("rover");
    std::fs::write(robots.join("rover.json"), serde_json::to_vec_pretty(&rover).unwrap()).unwrap();
    let edited = edited_rover();
    write_run(&data, "run-a", &rover, 10, Some(0.5), 1000.0, &[0], None);
    write_run(&data, "run-b", &rover, 5, Some(0.7), 2000.0, &[0], None);
    write_run(&data, "run-c", &rover, 100, None, 3000.0, &[0, 3], None);
    write_run(&data, "run-d", &edited, 50, Some(0.9), 4000.0, &[0], None);
    let walker = preset_robot("walker");
    write_run(&data, "run-w", &walker, 7, None, 500.0, &[0], None);
    // Walker's stored body: out of today's range.
    let w = RunDir::new(&data.join("runs"), "run-w");
    let mut m = w.read_meta().unwrap();
    m.robot.parts[0].density = 1.0e9;
    w.write_meta(&m).unwrap();
    write_search(&data, "s-1", &rover, 3, 100.0);
    write_search(&data, "s-2", &rover, 5, 200.0);
    write_search(&data, "s-3", &edited, 9, 300.0);
    data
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

fn log(data: &Path) -> Vec<Move> {
    serde_json::from_slice(&std::fs::read(data.join(LOG_FILE)).unwrap()).unwrap()
}

/// Checks the migrated data directory through the API.
async fn check_migrated(s: &TestServer) {
    let rover = preset_robot("rover");
    let edited = edited_rover();
    let runs: Vec<RunSummary> = get(s, "/api/runs").await;
    let robot_of = |run: &str| runs.iter().find(|r| r.id == run).unwrap().clone();
    // Every robot has at most one brain, and every brain is current.
    let mut per_robot: BTreeMap<String, u32> = BTreeMap::new();
    for r in runs.iter().filter(|r| r.search.is_none()) {
        *per_robot.entry(r.robot_id.clone()).or_default() += 1;
        assert!(r.robot_current, "{r:?}");
    }
    assert!(per_robot.values().all(|n| *n == 1), "{per_robot:?}");
    // Rover keeps its best measured brain on its current body; the others
    // go in rank order.
    assert_eq!(robot_of("run-b").robot_id, "rover");
    for (run, id, name, body) in [
        ("run-d", "rover-brain-2", "Rover (brain 2)", &edited),
        ("run-a", "rover-brain-3", "Rover (brain 3)", &rover),
        ("run-c", "rover-brain-4", "Rover (brain 4)", &rover),
    ] {
        let r = robot_of(run);
        assert_eq!((r.robot_id.as_str(), r.robot_name.as_str()), (id, name), "{run}");
        let lib: RobotSpec = get(s, &format!("/api/robots/{id}")).await;
        assert_eq!(lib.name, name);
        assert_eq!((&lib.parts, &lib.joints, &lib.sensors, lib.core), (&body.parts, &body.joints, &body.sensors, body.core));
        // Its checkpoints name it too.
        let dir = RunDir::new(&s.data_dir.join("runs"), run);
        for g in dir.checkpoints().unwrap() {
            let cp = dir.read_checkpoint(g).unwrap().unwrap();
            assert_eq!(cp.robot().id, id);
            assert_eq!(cp.robot().name, name);
            assert_eq!(cp.run_id(), run, "the run keeps its id");
        }
    }
    // The deleted preset robot's brain gets a robot of its own, invalid body
    // and all.
    let w = robot_of("run-w");
    assert_eq!((w.robot_id.as_str(), w.robot_name.as_str()), ("walker-brain-2", "Walker (brain 2)"));
    let lib: RobotSpec = get(s, "/api/robots/walker-brain-2").await;
    assert_eq!(lib.parts[0].density, 1.0e9);
    assert_eq!(
        reqwest::get(s.url("/api/robots/walker")).await.unwrap().status(),
        StatusCode::NOT_FOUND,
        "a preset is not brought back"
    );

    // Searches: rover keeps the one with most rounds on its current body.
    let searches: Vec<SearchInfo> = get(s, "/api/searches").await;
    let search_of = |id: &str| searches.iter().find(|x| x.id == id).unwrap().clone();
    assert!(searches.iter().all(|x| x.robot_current), "{searches:?}");
    assert_eq!(search_of("s-2").robot_id, "rover");
    for (sid, id, name, body) in [
        ("s-3", "rover-search-2", "Rover (search 2)", &edited),
        ("s-1", "rover-search-3", "Rover (search 3)", &rover),
    ] {
        let x = search_of(sid);
        assert_eq!((x.robot_id.as_str(), x.robot_name.as_str()), (id, name));
        let lib: RobotSpec = get(s, &format!("/api/robots/{id}")).await;
        assert!(same_body(&lib, &RobotSpec { id: id.into(), ..body.clone() }));
        // Every body's run, and the search's saved state, follow.
        assert!(runs
            .iter()
            .filter(|r| r.search.as_ref().is_some_and(|x| x.search == sid))
            .all(|r| r.robot_id == id && r.robot_name == name));
        let state = SearchDir::new(&s.data_dir.join("searches"), sid).read_state().unwrap();
        assert_eq!(state.design().id, id);
        assert!(state.robots().iter().all(|r| r.robot.id == id));
    }
    assert!(!s.data_dir.join(PENDING_FILE).exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn migration_gives_every_extra_brain_and_search_a_robot_of_its_own() {
    let tmp = tempfile::tempdir().unwrap();
    let data = old_data(tmp.path());
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    check_migrated(&s).await;
    let moves = log(&data);
    assert_eq!(moves.len(), 6, "{moves:#?}");
    assert_eq!(moves.iter().filter(|m| m.kind == MoveKind::Brain).count(), 4);
    let w = moves.iter().find(|m| m.item == "run-w").unwrap();
    assert_eq!((w.from_id.as_str(), w.to_id.as_str()), ("walker", "walker-brain-2"));
    assert!(w.note.as_deref().is_some_and(|n| n.contains("today's robot checks")), "{w:?}");
    assert!(moves.iter().find(|m| m.item == "run-d").unwrap().reason.contains("earlier body"));
    assert!(moves.iter().all(|m| m.at > 0.0));

    // A moved search resumes on its new robot, and the bodies it makes are
    // that robot's.
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::SearchResume {
        search_id: "s-1".into(),
        rounds: Some(1),
    })
    .await;
    wait_search(&mut c, |i| i.id == "s-1" && i.status == RunStatus::Running).await;
    let done = wait_search(&mut c, |i| i.id == "s-1" && i.status == RunStatus::Stopped).await;
    assert_eq!(done.robot_id, "rover-search-3");
    let runs: Vec<RunSummary> = get(&s, "/api/runs").await;
    let bodies: Vec<_> = runs.iter().filter(|r| r.search.as_ref().is_some_and(|x| x.search == "s-1")).collect();
    assert!(bodies.len() > 3, "bodies were bred");
    assert!(bodies.iter().all(|r| r.robot_id == "rover-search-3"));
    s.shutdown().await;

    // A second start changes nothing at all.
    let before = snapshot(&data);
    let s = TestServer::start_with(data.clone(), web).await;
    let _: Vec<RunSummary> = get(&s, "/api/runs").await;
    s.shutdown().await;
    assert!(before == snapshot(&data), "a second start changed files");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_interrupted_migration_is_finished_at_the_next_start() {
    let tmp = tempfile::tempdir().unwrap();
    let data = old_data(tmp.path());
    let web = tmp.path().join("web");
    // Run C's second checkpoint cannot be read: its move stops half done
    // (its first checkpoint already names the new robot).
    let cp3 = data.join("runs").join("run-c").join("checkpoints").join("gen-000003.json");
    let good = std::fs::read(&cp3).unwrap();
    std::fs::write(&cp3, b"{ not json").unwrap();
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let moves = log(&data);
    assert_eq!(moves.len(), 5, "the other moves are done: {moves:#?}");
    assert!(moves.iter().all(|m| m.item != "run-c"));
    assert!(data.join(PENDING_FILE).is_file());
    let c = RunDir::new(&data.join("runs"), "run-c");
    assert_eq!(c.read_meta().unwrap().summary.robot_id, "rover");
    assert_eq!(c.read_checkpoint(0).unwrap().unwrap().robot().id, "rover-brain-4");
    s.shutdown().await;

    // Repaired: the next start finishes the planned move, to the planned
    // robot, and logs it once.
    std::fs::write(&cp3, good).unwrap();
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    check_migrated(&s).await;
    let moves = log(&data);
    assert_eq!(moves.len(), 6);
    assert_eq!(moves.iter().filter(|m| m.item == "run-c").count(), 1);
    s.shutdown().await;

    let before = snapshot(&data);
    let s = TestServer::start_with(data.clone(), web).await;
    s.shutdown().await;
    assert!(before == snapshot(&data), "a third start changed files");
}

#[tokio::test(flavor = "multi_thread")]
async fn data_already_under_the_rule_is_left_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    let mut c = Client::connect(&s).await;
    train_rover(&mut c).await;
    search_rover(&mut c).await;
    s.shutdown().await;
    let before = snapshot(&data);
    let s = TestServer::start_with(data.clone(), web).await;
    s.shutdown().await;
    assert!(before == snapshot(&data));
    assert!(!data.join(LOG_FILE).exists());
}
