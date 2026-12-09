mod common;

use common::{TestServer, preset_course, preset_robot};
use reqwest::StatusCode;
use tobor_model::{
    ApiError, BodyPlan, BodyPlanRequest, BodyTuning, CourseSpec, GenParams, IssueTarget, PartShape, RobotSpec, RunSummary, Severity,
    TerrainFeature, TrainConfig, validate_course,
};

fn client() -> reqwest::Client {
    reqwest::Client::new()
}

async fn api_error(res: reqwest::Response) -> ApiError {
    let ct = res
        .headers()
        .get("content-type")
        .map(|v| v.to_str().unwrap().to_string())
        .unwrap_or_default();
    assert!(ct.contains("json"), "error body is not JSON ({ct})");
    res.json::<ApiError>().await.unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn seeds_presets_on_first_start_with_stable_order() {
    let s = TestServer::start().await;
    let res = client().get(s.url("/api/robots")).send().await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(
        res.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("application/json"),
        "the web client's detectBackend requires a JSON content type"
    );
    let robots: Vec<RobotSpec> = res.json().await.unwrap();
    let names: Vec<_> = robots.iter().map(|r| r.name.clone()).collect();
    let mut sorted = names.clone();
    sorted.sort_by_key(|n| n.to_lowercase());
    assert_eq!(names, sorted);
    let mut ids: Vec<_> = robots.iter().map(|r| r.id.as_str()).collect();
    ids.sort();
    assert_eq!(ids, ["biped", "dog", "hopper", "rover", "walker"]);
    assert_eq!(robots.iter().find(|r| r.id == "rover").unwrap(), &preset_robot("rover"));

    let courses: Vec<CourseSpec> = client()
        .get(s.url("/api/courses"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let mut ids: Vec<_> = courses.iter().map(|c| c.id.as_str()).collect();
    ids.sort();
    assert_eq!(ids, ["flat-run", "ledges", "moving-parts", "rolling-hills", "westward"]);

    // Files exist and are pretty JSON.
    let text = std::fs::read_to_string(s.data_dir.join("robots/rover.json")).unwrap();
    assert!(text.contains("\n  \"id\": \"rover\""), "{text}");
    assert!(s.data_dir.join("runs").is_dir());
}

#[tokio::test(flavor = "multi_thread")]
async fn does_not_reseed_a_library_in_use() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let web = tmp.path().join("web");
    let s = TestServer::start_with(data.clone(), web.clone()).await;
    for id in ["biped", "dog", "hopper", "walker"] {
        let r = client()
            .delete(s.url(&format!("/api/robots/{id}")))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::NO_CONTENT);
    }
    s.shutdown().await;

    let s = TestServer::start_with(data, web).await;
    let robots: Vec<RobotSpec> = client()
        .get(s.url("/api/robots"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(robots.len(), 1);
    assert_eq!(robots[0].id, "rover");
}

#[tokio::test(flavor = "multi_thread")]
async fn robot_round_trip() {
    let s = TestServer::start().await;
    let c = client();
    let mut robot = preset_robot("rover");
    robot.id = "my-rover_2".into();
    robot.name = "Aardvark".into();

    let res = c
        .put(s.url("/api/robots/my-rover_2"))
        .json(&robot)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.json::<RobotSpec>().await.unwrap(), robot);

    // The saved file parses back into the same spec; no temp files remain.
    let bytes = std::fs::read(s.data_dir.join("robots/my-rover_2.json")).unwrap();
    assert_eq!(serde_json::from_slice::<RobotSpec>(&bytes).unwrap(), robot);
    let leftovers: Vec<_> = std::fs::read_dir(s.data_dir.join("robots"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| !e.file_name().to_string_lossy().ends_with(".json"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");

    let got: RobotSpec = c
        .get(s.url("/api/robots/my-rover_2"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(got, robot);

    let list: Vec<RobotSpec> = c
        .get(s.url("/api/robots"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list.len(), 6, "the five presets and the new robot");
    assert_eq!(list[0].id, "my-rover_2", "sorted by name");

    // Replace.
    robot.name = "Zebra".into();
    let res = c
        .put(s.url("/api/robots/my-rover_2"))
        .json(&robot)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let list: Vec<RobotSpec> = c
        .get(s.url("/api/robots"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list.last().unwrap().name, "Zebra");

    let res = c
        .delete(s.url("/api/robots/my-rover_2"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NO_CONTENT);
    assert!(res.bytes().await.unwrap().is_empty());
    let res = c
        .get(s.url("/api/robots/my-rover_2"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let err = api_error(res).await;
    assert!(err.message.contains("my-rover_2"), "{}", err.message);
    let res = c
        .delete(s.url("/api/robots/my-rover_2"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread")]
async fn course_round_trip() {
    let s = TestServer::start().await;
    let c = client();
    let mut course = preset_course("ledges");
    course.id = "ledges-2".into();
    course.goal.x += 1.0;

    let res = c
        .put(s.url("/api/courses/ledges-2"))
        .json(&course)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(res.json::<CourseSpec>().await.unwrap(), course);
    let bytes = std::fs::read(s.data_dir.join("courses/ledges-2.json")).unwrap();
    assert_eq!(serde_json::from_slice::<CourseSpec>(&bytes).unwrap(), course);

    let got: CourseSpec = c
        .get(s.url("/api/courses/ledges-2"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(got, course);
    let res = c
        .delete(s.url("/api/courses/ledges-2"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NO_CONTENT);
    let res = c
        .get(s.url("/api/courses/ledges-2"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    api_error(res).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn validation_errors_are_422_with_issues_and_warnings_do_not_block() {
    let s = TestServer::start().await;
    let c = client();

    let mut robot = preset_robot("rover");
    if let PartShape::Circle { radius, .. } = &mut robot.parts[1].shape {
        *radius = 0.0;
    }
    let res = c
        .put(s.url("/api/robots/rover"))
        .json(&robot)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let err = api_error(res).await;
    assert!(!err.issues.is_empty());
    assert!(err.issues.iter().all(|i| i.severity == Severity::Error));
    assert!(
        err.issues
            .iter()
            .any(|i| i.target == IssueTarget::Part { id: robot.parts[1].id }),
        "{:?}",
        err.issues
    );
    // Nothing was written.
    let on_disk: RobotSpec =
        serde_json::from_slice(&std::fs::read(s.data_dir.join("robots/rover.json")).unwrap())
            .unwrap();
    assert_eq!(on_disk, preset_robot("rover"));

    // Warnings only (no rangefinders): saved.
    let mut robot = preset_robot("rover");
    robot.sensors.clear();
    let res = c
        .put(s.url("/api/robots/rover"))
        .json(&robot)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // Invalid course.
    let mut course = preset_course("flat-run");
    course.terrain.clear();
    let res = c
        .put(s.url("/api/courses/flat-run"))
        .json(&course)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let err = api_error(res).await;
    assert!(err.issues.iter().any(|i| i.target == IssueTarget::Course));
}

#[tokio::test(flavor = "multi_thread")]
async fn rejects_bad_ids_mismatches_and_bodies() {
    let s = TestServer::start().await;
    let c = client();
    let robot = preset_robot("rover");

    // Body id does not match the path.
    let res = c
        .put(s.url("/api/robots/other"))
        .json(&robot)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert!(api_error(res).await.message.contains("does not match"));

    // Bad ids and traversal attempts, for every method.
    let long = "x".repeat(65);
    let bad = [
        "a.b",
        "%2e%2e",
        "..%2F..%2Fescape",
        "..%5C..%5Cescape",
        "x%20y",
        "con",
        "c%3A",
        long.as_str(),
    ];
    for id in bad {
        let mut r = robot.clone();
        r.id = id.into();
        for res in [
            c.get(s.url(&format!("/api/robots/{id}"))).send().await.unwrap(),
            c.put(s.url(&format!("/api/robots/{id}")))
                .json(&r)
                .send()
                .await
                .unwrap(),
            c.delete(s.url(&format!("/api/courses/{id}")))
                .send()
                .await
                .unwrap(),
        ] {
            let status = res.status();
            assert!(
                status == StatusCode::BAD_REQUEST || status == StatusCode::NOT_FOUND,
                "{id}: {status}"
            );
            api_error(res).await;
        }
    }
    // Nothing escaped the data dir.
    assert!(!s.data_dir.join("escape.json").exists());
    assert!(!s.data_dir.parent().unwrap().join("escape.json").exists());
    let n = std::fs::read_dir(s.data_dir.join("robots")).unwrap().count();
    assert_eq!(n, 5);

    // Malformed JSON body.
    let res = c
        .put(s.url("/api/robots/rover"))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    api_error(res).await;
    // A course where a robot is expected.
    let res = c
        .put(s.url("/api/robots/flat-run"))
        .json(&preset_course("flat-run"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    api_error(res).await;

    // Unknown ids and endpoints.
    let res = c.get(s.url("/api/robots/nope")).send().await.unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    api_error(res).await;
    let res = c.get(s.url("/api/nothing-here")).send().await.unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    api_error(res).await;
}

fn gen_params(seed: u32) -> GenParams {
    GenParams {
        seed,
        difficulty: 0.6,
        scale: 0.6,
        length: 30.0,
        features: TerrainFeature::STATIC.to_vec(),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn generate_course_is_valid_and_deterministic() {
    let s = TestServer::start().await;
    let c = client();
    let gen_course = |p: GenParams| {
        let c = c.clone();
        let url = s.url("/api/generate-course");
        async move {
            let res = c.post(url).json(&p).send().await.unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            res.json::<CourseSpec>().await.unwrap()
        }
    };
    let a = gen_course(gen_params(42)).await;
    let b = gen_course(gen_params(42)).await;
    let other = gen_course(gen_params(43)).await;
    assert_eq!(a, b);
    assert_ne!(a.terrain, other.terrain);
    assert_eq!(a, tobor_terrain::generate(&gen_params(42)));
    assert!(
        validate_course(&a)
            .iter()
            .all(|i| i.severity != Severity::Error)
    );
    // Not saved.
    let n = std::fs::read_dir(s.data_dir.join("courses")).unwrap().count();
    assert_eq!(n, 5, "only the five starter courses");

    // Garbage params.
    let res = c
        .post(s.url("/api/generate-course"))
        .header("content-type", "application/json")
        .body(r#"{"seed": -1}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    api_error(res).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn train_defaults_and_stage1_runs() {
    let s = TestServer::start().await;
    let c = client();
    let cfg: TrainConfig = c
        .get(s.url("/api/train-defaults"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cfg, TrainConfig::default());
    // A new run tries every test course five times.
    assert_eq!(cfg.eval_tries, 5);

    let runs: Vec<RunSummary> = c
        .get(s.url("/api/runs"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(runs.is_empty());
    for res in [
        c.get(s.url("/api/runs/abc")).send().await.unwrap(),
        c.delete(s.url("/api/runs/abc")).send().await.unwrap(),
    ] {
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
        api_error(res).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn body_defaults_and_body_plan() {
    let s = TestServer::start().await;
    let c = client();
    let t: BodyTuning = c
        .get(s.url("/api/body-defaults"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(t, BodyTuning::default());

    let walker = preset_robot("walker");
    let req = BodyPlanRequest {
        robot: walker.clone(),
        tuning: BodyTuning::default(),
    };
    let res = c.post(s.url("/api/body-plan")).json(&req).send().await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let plan: BodyPlan = res.json().await.unwrap();
    assert_eq!(plan, tobor_morph::plan(&req));
    assert_eq!(plan.values, 43);
    assert_eq!(plan.pairs, vec![[2, 4], [3, 5]]);
    assert!(plan.loop_parts.is_empty());
    assert!((plan.design.mass - walker.mass()).abs() < 1e-4);
    assert!((plan.design.height - walker.scale()).abs() < 1e-6);

    // Locks and switches change the count; nothing is saved.
    let locked = BodyPlanRequest {
        robot: walker.clone(),
        tuning: BodyTuning {
            mirror: false,
            sensors: false,
            locked_parts: vec![1],
            ..BodyTuning::default()
        },
    };
    let plan: BodyPlan = c
        .post(s.url("/api/body-plan"))
        .json(&locked)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(plan.pairs.is_empty());
    assert_eq!(plan.values, 6 * 3 + 6 * 4, "6 unlocked parts, 6 joints, sensors off");

    // An invalid robot: 422 with its errors; malformed JSON: 400.
    let mut broken = walker.clone();
    broken.parts[1].density = -1.0;
    let res = c
        .post(s.url("/api/body-plan"))
        .json(&BodyPlanRequest { robot: broken, tuning: BodyTuning::default() })
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let e = api_error(res).await;
    assert!(!e.issues.is_empty());
    let res = c
        .post(s.url("/api/body-plan"))
        .header("content-type", "application/json")
        .body("{\"robot\": 3}")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    api_error(res).await;
}
