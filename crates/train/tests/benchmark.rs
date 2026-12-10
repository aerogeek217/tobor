//! The standard test (`EvalStats::benchmark`) and fixed test courses
//! (`TrainConfig::fixed_test_courses`).

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use tobor_model::*;
use tobor_train::*;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn robot(name: &str) -> RobotSpec {
    let p = root().join(format!("presets/robots/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn preset_course(name: &str) -> CourseSpec {
    let p = root().join(format!("presets/courses/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn library() -> Vec<CourseSpec> {
    ["flat-run", "ledges"].into_iter().map(preset_course).collect()
}

/// Small and quick, with the standard terrain settings and time limits
/// (so its validation set is the standard test).
fn standard_config(seed: u32) -> TrainConfig {
    let mut c = TrainConfig::default();
    c.seed = seed;
    c.population = 8;
    c.courses_per_gen = 2;
    c.brain.hidden = vec![8];
    c
}

/// Small, quick and on other terrain settings and time limits.
fn other_config(seed: u32) -> TrainConfig {
    let mut c = standard_config(seed);
    c.terrain.course_length_scales = 6.0;
    c.terrain.features = vec![TerrainFeature::Flat, TerrainFeature::Step];
    c.max_episode_secs = 4.0;
    c
}

fn untimed(mut s: GenStats) -> GenStats {
    s.elapsed_secs = 0.0;
    s.steps_per_sec = 0.0;
    s
}

#[test]
fn new_runs_have_fixed_test_courses_and_old_ones_do_not() {
    assert!(TrainConfig::default().fixed_test_courses);
    assert_eq!(TrainConfig::default().terrain, TerrainConfig::benchmark());
    assert!(validation_is_benchmark(&TrainConfig::default(), TrainConfig::default().eval_tries));
    let t = Trainer::new("old", robot("rover"), other_config(3), library()).unwrap();
    let mut v = serde_json::to_value(t.checkpoint()).unwrap();
    v["config"].as_object_mut().unwrap().remove("fixed_test_courses");
    let cp: Checkpoint = serde_json::from_value(v).unwrap();
    assert!(!cp.config().fixed_test_courses);
}

#[test]
fn without_the_flag_validation_courses_and_try_seeds_are_the_old_ones() {
    let r = robot("walker");
    for seed in [1u32, 2, 77] {
        let mut c = other_config(seed);
        c.fixed_test_courses = false;
        let ps = validation_params(&r, &c);
        assert_eq!(ps.len() as u32, VALIDATION_COURSES);
        for (i, p) in ps.iter().enumerate() {
            // Exactly the formula from before fixed test courses existed.
            assert_eq!(p.seed, seeds::validation_course_seed(seed, i as u32));
            assert_eq!(p.difficulty, c.terrain.max_difficulty * i as f32 / 31.0);
            assert_eq!(p.length, c.terrain.course_length_scales * r.scale());
            assert_eq!(p.features, c.terrain.features);
        }
        let bp = tobor_sim::CourseBlueprint::new(&tobor_terrain::generate(&ps[3])).unwrap();
        for t in 1..5 {
            let o = eval_try_options(&c, r.scale(), &bp, TryCourse::Validation(3), t);
            assert_eq!(o.seed, seeds::eval_try_seed(seed, seeds::validation_course_key(3), t));
        }
        assert_eq!(eval_try_options(&c, r.scale(), &bp, TryCourse::Validation(3), 0).seed, 0);
    }
}

#[test]
fn with_the_flag_every_run_seed_gets_the_same_test_courses_and_tries() {
    let r = robot("dog");
    let a = standard_config(1);
    let b = standard_config(9);
    assert_eq!(validation_params(&r, &a), validation_params(&r, &b));
    // ... and they are the standard test's.
    assert_eq!(validation_params(&r, &a), benchmark_params(r.scale()));
    let p = &validation_params(&r, &a)[7];
    let bp = tobor_sim::CourseBlueprint::new(&tobor_terrain::generate(p)).unwrap();
    for t in 0..5 {
        let oa = eval_try_options(&a, r.scale(), &bp, TryCourse::Validation(7), t);
        let ob = eval_try_options(&b, r.scale(), &bp, TryCourse::Validation(7), t);
        let ok = eval_try_options(&b, r.scale(), &bp, TryCourse::Benchmark(7), t);
        assert_eq!(oa, ob);
        assert_eq!(oa, ok);
    }
    // Other terrain settings change the validation set but not the standard test.
    let o = other_config(1);
    assert_ne!(validation_params(&r, &o), benchmark_params(r.scale()));
    assert!(!validation_is_benchmark(&o, 5));
    let ok = eval_try_options(&o, r.scale(), &bp, TryCourse::Benchmark(7), 2);
    assert_eq!(ok, eval_try_options(&a, r.scale(), &bp, TryCourse::Benchmark(7), 2));
}

#[test]
fn the_standard_test_does_not_depend_on_the_runs_seed_terrain_or_tries() {
    let c = AtomicBool::new(false);
    let mut t = Trainer::new("b", robot("rover"), other_config(4), library()).unwrap();
    for _ in 0..2 {
        t.step(&c).unwrap();
    }
    let e = t.evaluate();
    let bench = e.benchmark.expect("every evaluation has the standard test");
    assert_eq!(bench.n, BENCHMARK_COURSES);
    assert_eq!(bench.tries, BENCHMARK_TRIES);
    assert_ne!(bench, e.validation);
    assert_eq!(t.benchmark(), bench);
    // The same brain in a run with another seed, the standard terrain
    // settings, other tries and no fixed courses scores the same.
    let mut v = serde_json::to_value(t.checkpoint()).unwrap();
    v["config"]["seed"] = 99.into();
    v["config"]["terrain"] = serde_json::to_value(TerrainConfig::benchmark()).unwrap();
    v["config"]["eval_tries"] = 2.into();
    v["config"]["fixed_test_courses"] = false.into();
    v["config"]["max_episode_secs"] = 120.0.into();
    let cp: Checkpoint = serde_json::from_value(v).unwrap();
    let mut u = Trainer::restore(cp, library()).unwrap();
    assert_eq!(u.evaluate().benchmark, Some(bench));
    assert_eq!(u.benchmark(), bench);
}

#[test]
fn in_the_default_setup_the_standard_test_is_the_validation_set() {
    let c = AtomicBool::new(false);
    let mut t = Trainer::new("d", robot("rover"), standard_config(2), library()).unwrap();
    t.step(&c).unwrap();
    let e = t.evaluate();
    assert_eq!(e.benchmark, Some(e.validation));
    // Run on its own, it gives the same, field for field.
    assert_eq!(t.benchmark(), e.validation);
    // With other tries the validation set is no longer the standard test,
    // which then runs separately and still gives the same.
    t.set_eval_tries(2);
    let e2 = t.evaluate();
    assert_eq!(e2.validation.tries, 2);
    assert_eq!(e2.benchmark, e.benchmark);
}

#[test]
fn no_training_course_or_episode_seed_is_a_test_seed() {
    let courses: HashSet<u32> = (0..BENCHMARK_COURSES.max(VALIDATION_COURSES))
        .map(seeds::fixed_test_course_seed)
        .collect();
    let tries: HashSet<u64> = (0..BENCHMARK_COURSES)
        .flat_map(|i| (1..MAX_EVAL_TRIES).map(move |t| seeds::fixed_eval_try_seed(i, t)))
        .collect();
    assert_eq!(courses.len() as u32, BENCHMARK_COURSES.max(VALIDATION_COURSES));
    for run_seed in [0u32, 1, 2, 3, 42, 12345, u32::MAX] {
        for g in 0..3000 {
            for slot in 0..8 {
                assert!(!courses.contains(&seeds::training_course_seed(run_seed, g, slot)));
                assert!(!tries.contains(&seeds::episode_seed(run_seed, g, slot)));
                assert!(!tries.contains(&seeds::attempt_seed(run_seed, g, slot)));
            }
        }
        for i in 0..32 {
            assert!(!courses.contains(&seeds::validation_course_seed(run_seed, i)));
        }
    }
}

#[test]
fn evaluation_with_the_standard_test_does_not_change_training() {
    for cfg in [other_config(5), standard_config(5)] {
        let run = |evaluate: bool| {
            let mut t = Trainer::new("e", robot("rover"), cfg.clone(), library()).unwrap();
            let c = AtomicBool::new(false);
            let mut out = Vec::new();
            for _ in 0..3 {
                out.push(untimed(t.step(&c).unwrap()));
                if evaluate {
                    let _ = t.evaluate();
                    let _ = t.benchmark();
                }
            }
            (out, t.champion())
        };
        assert_eq!(run(false), run(true));
    }
}
