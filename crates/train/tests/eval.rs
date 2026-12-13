//! Evaluations with several tries per course (`TrainConfig::eval_tries`).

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
    ["flat-run", "ledges", "rolling-hills", "westward"].into_iter().map(preset_course).collect()
}

fn config(tries: u32) -> TrainConfig {
    let mut c = TrainConfig::default();
    c.population = 8;
    c.courses_per_gen = 2;
    c.terrain.course_length_scales = 6.0;
    c.max_episode_secs = 4.0;
    c.brain.hidden = vec![8];
    c.eval_tries = tries;
    c
}

fn untimed(mut s: GenStats) -> GenStats {
    s.elapsed_secs = 0.0;
    s.steps_per_sec = 0.0;
    s
}

fn trained(tries: u32, gens: usize) -> Trainer {
    let mut t = Trainer::new("ev", robot("rover"), config(tries), library()).unwrap();
    let c = AtomicBool::new(false);
    for _ in 0..gens {
        t.step(&c).unwrap();
    }
    t
}

#[test]
fn new_runs_try_five_times() {
    assert_eq!(TrainConfig::default().eval_tries, DEFAULT_EVAL_TRIES);
    assert_eq!(DEFAULT_EVAL_TRIES, 5);
}

#[test]
fn one_try_is_exactly_the_old_evaluation() {
    let mut t = trained(1, 2);
    let e = t.evaluate();
    // The old evaluation: one plain try per course.
    let detail = t.validation_detail();
    let n = detail.len();
    let reached = detail.iter().filter(|(_, r)| r.reached).count();
    let progress = (detail.iter().map(|(_, r)| r.progress as f64).sum::<f64>() / n as f64) as f32;
    assert_eq!(e.validation.n, n as u32);
    assert_eq!(e.validation.completion, reached as f32 / n as f32);
    assert_eq!(e.validation.progress, progress);
    for s in [e.validation, e.validation_trained]
        .into_iter()
        .chain(e.validation_bins.iter().copied())
        .chain(e.test)
    {
        assert_eq!(s.tries, 1);
        assert_eq!(s.always, s.completion);
        assert_eq!(s.ever, s.completion);
    }
    for c in e.test_courses.iter().chain(&e.practice_courses) {
        assert_eq!(c.tries, 1);
        assert_eq!(c.finished, c.result.reached as u32);
    }
    // The old field values, from the plain tries (validation_detail runs
    // them on their own), match bin by bin too.
    let max_d = t.config().terrain.max_difficulty;
    for (b, s) in e.validation_bins.iter().enumerate() {
        let rs: Vec<_> = detail.iter().filter(|(d, _)| difficulty_bin(*d, max_d) == b).collect();
        let done = rs.iter().filter(|(_, r)| r.reached).count();
        assert_eq!(s.n as usize, rs.len());
        let want = if rs.is_empty() { 0.0 } else { done as f32 / rs.len() as f32 };
        assert_eq!(s.completion, want);
    }
}

#[test]
fn the_plain_try_is_the_first_of_many() {
    let mut one = trained(1, 2);
    let mut five = trained(5, 2);
    let a = one.evaluate();
    let b = five.evaluate();
    for (x, y) in a.test_courses.iter().zip(&b.test_courses) {
        assert_eq!(x.result, y.result, "the plain try does not depend on eval_tries");
        assert_eq!(y.tries, 5);
    }
    assert_eq!(b.validation.tries, 5);
}

#[test]
fn an_evaluation_is_the_same_on_any_number_of_threads_and_when_repeated() {
    let eval_in = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let mut t = trained(5, 2);
            (t.evaluate(), t.evaluate())
        })
    };
    let (a1, a2) = eval_in(1);
    let (b1, _) = eval_in(8);
    assert_eq!(a1, a2);
    assert_eq!(a1, b1);
}

#[test]
fn training_does_not_depend_on_eval_tries() {
    let run = |tries: u32| {
        let mut t = Trainer::new("g", robot("rover"), config(tries), library()).unwrap();
        let c = AtomicBool::new(false);
        let mut out = Vec::new();
        for _ in 0..3 {
            out.push(untimed(t.step(&c).unwrap()));
            let _ = t.evaluate();
        }
        (out, t.champion())
    };
    let (a, ca) = run(1);
    let (b, cb) = run(5);
    assert_eq!(a, b);
    assert_eq!(ca, cb);
}

#[test]
fn a_config_without_the_field_resumes_with_one_try() {
    let t = trained(5, 1);
    let mut v = serde_json::to_value(t.checkpoint()).unwrap();
    v["config"].as_object_mut().unwrap().remove("eval_tries");
    let cp: Checkpoint = serde_json::from_value(v).unwrap();
    assert_eq!(cp.config().eval_tries, 1);
    let mut r = Trainer::restore(cp, library()).unwrap();
    assert_eq!(r.eval_tries(), 1);
    assert_eq!(r.evaluate().validation.tries, 1);
    // An override changes evaluation only.
    r.set_eval_tries(3);
    assert_eq!(r.evaluate().validation.tries, 3);
    assert_eq!(r.config().eval_tries, 1);
}

#[test]
fn scores_are_consistent() {
    let mut t = trained(5, 3);
    let e = t.evaluate();
    for s in [e.validation, e.validation_trained]
        .into_iter()
        .chain(e.validation_bins.iter().copied())
        .chain(e.test)
    {
        assert!(s.always <= s.completion + 1e-6 && s.completion <= s.ever + 1e-6, "{s:?}");
        assert!((0.0..=1.0).contains(&s.progress));
        let k = s.tries as f32;
        // The share of tries is a whole number of tries over n · tries.
        let tries_done = s.completion * s.n as f32 * k;
        assert!((tries_done - tries_done.round()).abs() < 1e-3, "{s:?}");
    }
    assert_eq!(e.validation_bins.iter().map(|b| b.n).sum::<u32>(), e.validation.n);
    for c in e.test_courses.iter().chain(&e.practice_courses) {
        let (f, k) = c.tally();
        assert_eq!(k, 5);
        assert!(f <= k);
        assert!(f >= c.result.reached as u32);
    }
    let test = e.test.unwrap();
    let n = e.test_courses.len() as f32;
    let always = e.test_courses.iter().filter(|c| c.finished == c.tries).count() as f32;
    let ever = e.test_courses.iter().filter(|c| c.finished > 0).count() as f32;
    assert_eq!(test.always, always / n);
    assert_eq!(test.ever, ever / n);
}

#[test]
fn try_seeds_differ_by_try_and_by_course_and_not_by_library_order() {
    let mut seen = HashSet::new();
    for course in 0..32 {
        for t in 1..MAX_EVAL_TRIES {
            assert!(seen.insert(seeds::eval_try_seed(1, seeds::validation_course_key(course), t)));
        }
    }
    for id in ["flat-run", "ledges", "rolling-hills"] {
        for t in 1..MAX_EVAL_TRIES {
            assert!(seen.insert(seeds::eval_try_seed(1, seeds::saved_course_key(id), t)));
        }
    }
    assert_ne!(
        seeds::eval_try_seed(1, seeds::validation_course_key(0), 1),
        seeds::eval_try_seed(2, seeds::validation_course_key(0), 1)
    );
    // None equals a training seed of the first generations.
    for g in 0..50 {
        for slot in 0..16 {
            assert!(!seen.contains(&seeds::episode_seed(1, g, slot)));
            assert!(!seen.contains(&seeds::attempt_seed(1, g, slot)));
        }
    }
    // A saved course is scored the same wherever it sits in the library.
    let mut a = trained(5, 1);
    let mut lib = library();
    lib.reverse();
    let mut b = Trainer::restore(a.checkpoint(), lib).unwrap();
    let ea = a.evaluate();
    let eb = b.evaluate();
    for c in &ea.test_courses {
        let d = eb.test_courses.iter().find(|x| x.course_id == c.course_id).unwrap();
        assert_eq!((c.result, c.finished), (d.result, d.finished));
    }
}

#[test]
fn a_cancelled_evaluation_changes_nothing_and_an_uncancelled_one_is_the_same() {
    let mut t = trained(2, 2);
    let mut twin = trained(2, 2);
    let before = t.checkpoint();
    let raised = AtomicBool::new(true);
    assert!(t.evaluate_until(&raised).is_none());
    assert!(t.validation_score_until(2, &raised).is_none());
    assert_eq!(t.checkpoint(), before);
    // Raised part-way through: given up with nothing changed, or finished
    // with the result of an uncancelled one.
    let want = twin.evaluate();
    let flag = AtomicBool::new(false);
    let got = std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(2));
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        t.evaluate_until(&flag)
    });
    match got {
        None => assert_eq!(t.checkpoint(), before),
        Some(e) => assert_eq!(e, want),
    }
    let low = AtomicBool::new(false);
    let mut t = trained(2, 2);
    assert_eq!(t.evaluate_until(&low), Some(want));
    assert_eq!(t.validation_score_until(3, &low), Some(twin.validation_score(3)));
}
