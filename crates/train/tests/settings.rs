//! Changing a run's settings after it has started (`Trainer::set_config`,
//! `Checkpoint::with_config`), for both learners.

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
    ["flat-run", "ledges", "rolling-hills", "westward"].into_iter().map(preset_course).collect()
}

/// Small and fast: 8 individuals or 8 attempts, 2 short generated courses
/// and no saved ones, 4 s episodes, a small brain.
fn config(learner: Learner) -> TrainConfig {
    let mut c = TrainConfig::default();
    c.population = 8;
    c.courses_per_gen = 2;
    c.use_library_courses = false;
    c.terrain.course_length_scales = 6.0;
    c.max_episode_secs = 4.0;
    c.brain.hidden = vec![8];
    c.eval_tries = 1;
    c.learner = learner;
    c
}

fn reinforcement() -> Learner {
    Learner::Reinforcement {
        settings: ReinforcementConfig {
            attempts: 8,
            minibatch: 256,
            epochs: 1,
            value_hidden: vec![8],
            ..ReinforcementConfig::default()
        },
    }
}

fn learners() -> [Learner; 2] {
    [Learner::Evolution, reinforcement()]
}

fn untimed(mut s: GenStats) -> GenStats {
    s.elapsed_secs = 0.0;
    s.steps_per_sec = 0.0;
    s
}

fn run(t: &mut Trainer, n: usize) -> Vec<GenStats> {
    let c = AtomicBool::new(false);
    (0..n).map(|_| untimed(t.step(&c).unwrap())).collect()
}

/// A checkpoint as JSON without its timing field.
fn untimed_checkpoint(t: &Trainer) -> serde_json::Value {
    let mut v = serde_json::to_value(t.checkpoint()).unwrap();
    v["elapsed_secs"] = serde_json::json!(0.0);
    v
}

/// Settings that differ from `config(learner)` in everything that may
/// change and that shows in a generation: more individuals or attempts,
/// another course count and other rewards.
fn changed(learner: &Learner) -> TrainConfig {
    let mut c = config(learner.clone());
    c.population = 12;
    c.sigma *= 0.5;
    c.learning_rate *= 0.5;
    c.weight_decay = 0.004;
    c.courses_per_gen = 3;
    c.fitness.finish_bonus += 2.0;
    c.max_episode_secs = 3.0;
    if let Learner::Reinforcement { settings } = &mut c.learner {
        settings.attempts = 10;
        settings.horizon_secs += 0.5;
        settings.gae_lambda = 0.9;
        settings.clip = 0.1;
        settings.epochs = 2;
        settings.minibatch = 128;
    }
    c
}

/// Episodes of one generation of `config` on `courses` courses.
fn episodes(config: &TrainConfig, courses: u32) -> u32 {
    match &config.learner {
        Learner::Evolution => (config.population + 1) * courses,
        Learner::Reinforcement { settings } => settings.attempts + courses,
    }
}

#[test]
fn a_change_holds_from_the_next_generation_and_resets_nothing() {
    for learner in learners() {
        let old = config(learner.clone());
        let new = changed(&learner);
        let mut t = Trainer::new("c", robot("rover"), old.clone(), vec![]).unwrap();
        let before = run(&mut t, 2);
        assert!(before.iter().all(|g| g.episodes == episodes(&old, 2)));
        let champion = t.champion();
        let nudges = t.nudges();
        let (g, elapsed, level) = (t.generation(), t.elapsed_secs(), t.difficulty());
        t.set_config(new.clone()).unwrap();
        // Nothing trained is reset.
        assert_eq!(t.champion(), champion);
        assert_eq!(t.nudges(), nudges);
        assert_eq!((t.generation(), t.elapsed_secs(), t.difficulty()), (g, elapsed, level));
        assert_eq!(t.config(), &new);
        assert_eq!(t.checkpoint().config(), &new);
        // The next generation trains with the new settings.
        let after = run(&mut t, 2);
        assert_eq!(after[0].generation, g + 1);
        assert!(after.iter().all(|g| g.episodes == episodes(&new, 3)), "{learner:?}");
        assert_eq!(t.generation_course_params().len(), 3);
        if let Learner::Evolution = learner {
            assert_eq!(t.checkpoint().sigma(), new.sigma);
        }
    }
}

#[test]
fn fixed_settings_are_refused_and_change_nothing() {
    for learner in learners() {
        let old = config(learner.clone());
        let mut t = Trainer::new("f", robot("rover"), old.clone(), vec![]).unwrap();
        run(&mut t, 1);
        let saved = untimed_checkpoint(&t);
        let mut fixed: Vec<TrainConfig> = Vec::new();
        let with = |f: &dyn Fn(&mut TrainConfig)| {
            let mut c = old.clone();
            f(&mut c);
            c
        };
        fixed.push(with(&|c| c.seed += 1));
        fixed.push(with(&|c| c.brain.hidden = vec![6]));
        fixed.push(with(&|c| c.fixed_test_courses = !c.fixed_test_courses));
        match &learner {
            Learner::Evolution => fixed.push(with(&|c| c.learner = reinforcement())),
            Learner::Reinforcement { .. } => {
                fixed.push(with(&|c| c.learner = Learner::Evolution));
                for f in [
                    (|s: &mut ReinforcementConfig| s.learning_rate *= 0.5) as fn(&mut ReinforcementConfig),
                    |s| s.action_noise *= 0.5,
                    |s| s.value_hidden = vec![4],
                ] {
                    fixed.push(with(&|c| {
                        if let Learner::Reinforcement { settings } = &mut c.learner {
                            f(settings);
                        }
                    }));
                }
            }
        }
        // An invalid value is refused too.
        fixed.push(with(&|c| c.eval_every = 0));
        for c in fixed {
            match t.set_config(c.clone()) {
                Err(TrainError::InvalidConfig(issues)) => assert!(has_errors(&issues)),
                other => panic!("{c:?} was not refused: {other:?}"),
            }
            assert!(t.checkpoint().with_config(c).is_err());
            assert_eq!(untimed_checkpoint(&t), saved);
        }
    }
}

#[test]
fn new_difficulty_limits_move_the_level_only_as_far_as_needed() {
    let old = config(Learner::Evolution);
    let mut t = Trainer::new("d", robot("rover"), old.clone(), vec![]).unwrap();
    run(&mut t, 1);
    assert_eq!(t.difficulty(), 0.0);
    // A higher floor lifts the level to it; the average and the count
    // restart.
    let mut c = old.clone();
    c.terrain.start_difficulty = 0.3;
    c.terrain.max_difficulty = 0.9;
    t.set_config(c.clone()).unwrap();
    let cur = t.curriculum().clone();
    assert_eq!((cur.level, cur.floor, cur.cap, cur.gens_at_level), (0.3, 0.3, 0.9, 0));
    assert_eq!(cur.smoothed, 0.5 * (curriculum::RAISE_THRESHOLD + curriculum::LOWER_THRESHOLD));
    let g = run(&mut t, 1);
    assert_eq!(g[0].difficulty, 0.3);
    // Limits around the level leave it, its average and its count alone.
    let cur = t.curriculum().clone();
    let mut c2 = c.clone();
    c2.terrain.start_difficulty = 0.1;
    c2.terrain.auto_curriculum = false;
    t.set_config(c2).unwrap();
    let now = t.curriculum();
    assert_eq!((now.level, now.smoothed, now.gens_at_level), (cur.level, cur.smoothed, cur.gens_at_level));
    assert_eq!((now.floor, now.auto), (0.1, false));
    // A cap below it brings it down.
    let mut c3 = c.clone();
    c3.terrain.max_difficulty = 0.2;
    c3.terrain.start_difficulty = 0.0;
    t.set_config(c3).unwrap();
    assert_eq!(t.difficulty(), 0.2);
}

#[test]
fn stop_and_resume_after_a_change_is_exact() {
    for learner in learners() {
        let new = changed(&learner);
        // Uninterrupted: 2 generations, the change, 3 more.
        let mut a = Trainer::new("r", robot("rover"), config(learner.clone()), vec![]).unwrap();
        run(&mut a, 2);
        a.set_config(new.clone()).unwrap();
        let whole = run(&mut a, 3);
        // Changed while training, stopped after the change and resumed.
        let mut b = Trainer::new("r", robot("rover"), config(learner.clone()), vec![]).unwrap();
        run(&mut b, 2);
        b.set_config(new.clone()).unwrap();
        let rest = run(&mut b, 1);
        let json = serde_json::to_string(&b.checkpoint()).unwrap();
        let mut b = Trainer::restore(serde_json::from_str(&json).unwrap(), vec![]).unwrap();
        let mut rest_b = rest;
        rest_b.extend(run(&mut b, 2));
        assert_eq!(rest_b, whole, "{learner:?}");
        assert_eq!(untimed_checkpoint(&b), untimed_checkpoint(&a));
        // Changed while stopped (the saved state changed, then resumed).
        let mut c = Trainer::new("r", robot("rover"), config(learner.clone()), vec![]).unwrap();
        run(&mut c, 2);
        let cp = c.checkpoint().with_config(new.clone()).unwrap();
        let json = serde_json::to_string(&cp).unwrap();
        let mut c = Trainer::restore(serde_json::from_str(&json).unwrap(), vec![]).unwrap();
        assert_eq!(c.config(), &new);
        assert_eq!(run(&mut c, 3), whole, "{learner:?}");
        assert_eq!(untimed_checkpoint(&c), untimed_checkpoint(&a));
        assert_eq!(c.evaluate().validation, a.evaluate().validation);
    }
}

#[test]
fn a_changed_terrain_rebuilds_the_validation_set() {
    let old = config(Learner::Evolution);
    let mut t = Trainer::new("v", robot("rover"), old.clone(), vec![]).unwrap();
    run(&mut t, 1);
    let mut new = old.clone();
    new.terrain.max_difficulty = 0.5;
    new.terrain.course_length_scales = 5.0;
    t.set_config(new.clone()).unwrap();
    let difficulties: Vec<f32> = t.validation_detail().iter().map(|(d, _)| *d).collect();
    let expect: Vec<f32> = validation_params(&robot("rover"), &new).iter().map(|p| p.difficulty).collect();
    assert_eq!(difficulties, expect);
    // The same courses as a run that had these settings from the start
    // would have, at this brain.
    let mut r = Trainer::restore(t.checkpoint(), vec![]).unwrap();
    assert_eq!(t.validation_detail(), r.validation_detail());
    assert_eq!(t.evaluate().validation, r.evaluate().validation);
    // Whether the validation set is the standard test is decided from the
    // settings in force.
    assert!(!validation_is_benchmark(t.config(), t.eval_tries()));
}

#[test]
fn whether_the_validation_set_is_the_standard_test_follows_a_change() {
    let mut old = TrainConfig::default();
    old.population = 8;
    old.brain.hidden = vec![8];
    old.fixed_test_courses = true;
    old.eval_tries = BENCHMARK_TRIES;
    old.max_episode_secs = 30.0;
    let t0 = Trainer::new("b", robot("rover"), old.clone(), vec![]).unwrap();
    assert!(!validation_is_benchmark(t0.config(), t0.eval_tries()));
    let mut t = t0;
    let mut new = old.clone();
    new.max_episode_secs = TrainConfig::default().max_episode_secs;
    t.set_config(new).unwrap();
    assert!(validation_is_benchmark(t.config(), t.eval_tries()));
}

#[test]
fn practised_courses_follow_a_change() {
    let lib = library();
    let mut old = config(Learner::Evolution);
    old.practice_courses = Some(vec!["flat-run".into()]);
    let mut t = Trainer::new("p", robot("rover"), old.clone(), lib.clone()).unwrap();
    run(&mut t, 1);
    let ids = |t: &Trainer| t.generation_library_courses().iter().map(|c| c.id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&t), ["flat-run"]);
    let mut new = old.clone();
    new.practice_courses = Some(vec!["ledges".into(), "westward".into()]);
    t.set_config(new.clone()).unwrap();
    assert_eq!(ids(&t), ["ledges", "westward"]);
    assert!(t.held_out_courses().iter().any(|c| c.id == "flat-run"));
    let g = run(&mut t, 1);
    assert_eq!(g[0].episodes, (8 + 1) * (2 + 2));
    // Nothing to practise on is refused, with nothing changed.
    let mut none = new.clone();
    none.courses_per_gen = 0;
    none.practice_courses = Some(vec!["no-such-course".into()]);
    assert!(matches!(t.set_config(none.clone()), Err(TrainError::InvalidConfig(_))));
    assert!(check_practice_courses(&none, &lib).is_err());
    assert!(check_practice_courses(&new, &lib).is_ok());
    assert_eq!(t.config(), &new);
}
