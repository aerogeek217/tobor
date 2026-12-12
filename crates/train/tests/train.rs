use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tobor_brain::Mlp;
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

fn presets_library() -> Vec<CourseSpec> {
    ["flat-run", "ledges", "rolling-hills", "westward"]
        .into_iter()
        .map(preset_course)
        .collect()
}

/// Small and fast: 8 individuals, 2 short courses, 4 s episodes.
fn small_config() -> TrainConfig {
    let mut c = TrainConfig::default();
    c.population = 8;
    c.courses_per_gen = 2;
    c.terrain.course_length_scales = 6.0;
    c.max_episode_secs = 4.0;
    c.brain.hidden = vec![8];
    c
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

/// GenStats with the timing fields zeroed.
fn untimed(mut s: GenStats) -> GenStats {
    s.elapsed_secs = 0.0;
    s.steps_per_sec = 0.0;
    s
}

fn run(trainer: &mut Trainer, n: usize) -> Vec<GenStats> {
    let c = no_cancel();
    (0..n).map(|_| untimed(trainer.step(&c).unwrap())).collect()
}

fn result(end: EndReason, reached: bool, progress: f32, secs: f32, effort: f32) -> EpisodeResult {
    EpisodeResult {
        end,
        reached,
        progress,
        secs,
        effort,
        final_x: 0.0,
        final_y: 0.0,
        posture: 0.0,
        slip: 0.0,
        action_change: 0.0,
    }
}

// ---------------------------------------------------------------------------
// Fitness
// ---------------------------------------------------------------------------

#[test]
fn episode_fitness_matches_the_documented_formula() {
    let w = FitnessWeights {
        finish_bonus: 1.0,
        speed_bonus: 0.5,
        effort_penalty: 0.05,
        fall_penalty: 0.1,
        posture_penalty: 0.0,
        slip_penalty: 0.0,
        smoothness_penalty: 0.0,
    };
    let close = |a: f32, b: f32| assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    // Reached in 10 of 40 s with effort 0.2.
    let r = result(EndReason::Reached, true, 1.0, 10.0, 0.2);
    close(episode_fitness(&r, &w, 40.0), 1.0 + 1.0 + 0.5 * 0.75 - 0.05 * 0.2);
    // Fell after reaching 30 % progress.
    let r = result(EndReason::Fell, false, 0.3, 3.0, 0.5);
    close(episode_fitness(&r, &w, 40.0), 0.3 - 0.05 * 0.5 - 0.1);
    // Stalled: no fall penalty, no bonus.
    let r = result(EndReason::Stalled, false, 0.4, 5.0, 0.1);
    close(episode_fitness(&r, &w, 40.0), 0.4 - 0.005);
    // Reached at the time limit: no speed bonus.
    let r = result(EndReason::Reached, true, 1.0, 40.0, 0.0);
    close(episode_fitness(&r, &w, 40.0), 2.0);
    // Other weights.
    let w2 = FitnessWeights {
        finish_bonus: 3.0,
        speed_bonus: 2.0,
        effort_penalty: 1.0,
        fall_penalty: 0.7,
        posture_penalty: 0.0,
        slip_penalty: 0.0,
        smoothness_penalty: 0.0,
    };
    let r = result(EndReason::Reached, true, 1.0, 5.0, 0.3);
    close(episode_fitness(&r, &w2, 20.0), 1.0 + 3.0 + 2.0 * 0.75 - 0.3);
    let r = result(EndReason::OutOfBounds, false, 0.1, 5.0, 0.3);
    close(episode_fitness(&r, &w2, 20.0), 0.1 - 0.3);
    // Degenerate time limit: speed term vanishes, still finite.
    let r = result(EndReason::Reached, true, 1.0, 5.0, 0.0);
    close(episode_fitness(&r, &w2, 0.0), 4.0);
    assert!(episode_fitness(&r, &w2, f32::NAN).is_finite());
    // Gait-quality terms.
    let w3 = FitnessWeights {
        posture_penalty: 0.5,
        slip_penalty: 2.0,
        smoothness_penalty: 4.0,
        ..w
    };
    let mut r = result(EndReason::Stalled, false, 0.4, 5.0, 0.1);
    r.posture = 0.2;
    r.slip = 0.05;
    r.action_change = 0.01;
    close(episode_fitness(&r, &w3, 40.0), 0.4 / (1.0 + 0.1 + 0.1 + 0.04) - 0.005);
    // A finished episode: the whole earned part is divided.
    let mut r = result(EndReason::Reached, true, 1.0, 10.0, 0.2);
    r.posture = 0.1;
    close(episode_fitness(&r, &w3, 40.0), (1.0 + 1.0 + 0.5 * 0.75) / 1.05 - 0.05 * 0.2);
    // Progress always beats standing still, however clumsy.
    let mut clumsy = result(EndReason::Stalled, false, 0.05, 5.0, 0.0);
    clumsy.posture = 1.0;
    clumsy.slip = 1.0;
    clumsy.action_change = 1.0;
    let still = result(EndReason::Stalled, false, 0.0, 5.0, 0.0);
    assert!(episode_fitness(&clumsy, &w3, 40.0) > episode_fitness(&still, &w3, 40.0));
}

// ---------------------------------------------------------------------------
// Common random numbers
// ---------------------------------------------------------------------------

#[test]
fn every_individual_runs_the_same_courses_with_the_same_seeds() {
    // With a vanishing σ every candidate equals the champion bit for bit, so
    // with full randomization on, identical fitness for everyone proves that
    // all individuals (and the champion) saw the same courses and the same
    // randomization seeds.
    let mut c = small_config();
    c.sigma = 1e-30;
    c.randomization = Randomization {
        motor_strength: 0.3,
        friction: 0.5,
        sensor_noise: 0.2,
    };
    let mut t = Trainer::new("crn", robot("rover"), c, vec![]).unwrap();
    for s in run(&mut t, 2) {
        assert_eq!(s.fitness_best, s.fitness_mean, "{s:?}");
        assert_eq!(s.fitness_median, s.fitness_mean);
        assert_eq!(s.champion_fitness, s.fitness_mean);
        assert_eq!(s.population_completion, s.champion_completion);
    }
}

#[test]
fn randomization_seeds_change_between_generations() {
    // Control for the test above: different generations do differ.
    let mut c = small_config();
    c.sigma = 1e-30;
    c.learning_rate = 1e-30;
    c.weight_decay = 0.0;
    c.randomization.friction = 0.5;
    c.terrain.auto_curriculum = false;
    let mut t = Trainer::new("crn2", robot("rover"), c, vec![]).unwrap();
    let s = run(&mut t, 3);
    assert!(s[0].champion_fitness != s[1].champion_fitness || s[1].champion_fitness != s[2].champion_fitness);
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

fn run_in_pool(threads: usize, cfg: TrainConfig, gens: usize) -> (Vec<GenStats>, BrainSnapshot) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let mut t = Trainer::new("det", robot("rover"), cfg, presets_library()).unwrap();
        let s = run(&mut t, gens);
        (s, t.champion())
    })
}

#[test]
fn identical_results_across_repeats_and_thread_counts() {
    let cfg = small_config();
    let (a, ba) = run_in_pool(1, cfg.clone(), 3);
    let (b, bb) = run_in_pool(4, cfg.clone(), 3);
    let (c, bc) = run_in_pool(8, cfg.clone(), 3);
    let (d, bd) = run_in_pool(8, cfg, 3);
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_eq!(c, d);
    assert_eq!(ba, bb);
    assert_eq!(ba, bc);
    assert_eq!(bc, bd);
    // Library train courses joined every generation (2 train presets).
    assert_eq!(a[0].episodes, 9 * 4);
    assert!(a.iter().all(|s| s.sim_steps > 0.0));
    assert_eq!(a.iter().map(|s| s.generation).collect::<Vec<_>>(), vec![1, 2, 3]);
}

#[test]
fn checkpoint_round_trip_continues_identically() {
    let cfg = small_config();
    let lib = presets_library();
    let mut a = Trainer::new("cp", robot("rover"), cfg.clone(), lib.clone()).unwrap();
    let full = run(&mut a, 4);

    let mut b = Trainer::new("cp", robot("rover"), cfg, lib.clone()).unwrap();
    let first = run(&mut b, 2);
    assert_eq!(first[..], full[..2]);
    let json = serde_json::to_string(&b.checkpoint()).unwrap();
    drop(b);
    let cp: Checkpoint = serde_json::from_str(&json).unwrap();
    assert_eq!(cp.generation(), 2);
    assert_eq!(cp.run_id(), "cp");
    let mut r = Trainer::restore(cp, lib).unwrap();
    assert_eq!(r.generation(), 2);
    let rest = run(&mut r, 2);
    assert_eq!(rest[..], full[2..]);
    assert_eq!(r.champion(), a.champion());
    assert_eq!(r.difficulty(), a.difficulty());
    assert_eq!(r.checkpoint().brain(), a.champion());
    assert_eq!(r.checkpoint().sigma(), a.checkpoint().sigma());
    assert_eq!(r.evaluate().validation, a.evaluate().validation);
}

#[test]
fn checkpoint_accessors() {
    let cfg = small_config();
    let mut t = Trainer::new("acc", robot("rover"), cfg.clone(), vec![]).unwrap();
    run(&mut t, 1);
    let cp = t.checkpoint();
    assert_eq!(cp.robot(), t.robot());
    assert_eq!(cp.config(), &cfg);
    assert_eq!(cp.brain(), t.champion());
    assert_eq!(cp.brain().layout, *t.layout());
    assert_eq!(cp.sigma(), cfg.sigma);
    assert_eq!(cp.difficulty(), t.difficulty());
    assert!(t.elapsed_secs() > 0.0);
}

// ---------------------------------------------------------------------------
// Cancellation
// ---------------------------------------------------------------------------

#[test]
fn cancel_before_start_returns_none_and_changes_nothing() {
    let mut t = Trainer::new("c", robot("rover"), small_config(), vec![]).unwrap();
    run(&mut t, 1);
    let before = serde_json::to_string(&t.checkpoint()).unwrap();
    assert!(t.step(&AtomicBool::new(true)).is_none());
    assert_eq!(serde_json::to_string(&t.checkpoint()).unwrap(), before);
    assert_eq!(t.generation(), 1);
}

#[test]
fn cancel_mid_generation_leaves_state_untouched() {
    // Sized so one generation takes far longer than the cancel delay even on
    // the fast physics backend (which finishes a small generation in ~30 ms).
    let mut cfg = small_config();
    cfg.population = 512;
    cfg.courses_per_gen = 8;
    cfg.max_episode_secs = 10.0;
    cfg.terrain.course_length_scales = 20.0;
    let mut t = Trainer::new("cm", robot("biped"), cfg.clone(), vec![]).unwrap();
    let before = serde_json::to_string(&t.checkpoint()).unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let f2 = flag.clone();
    let setter = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(10));
        f2.store(true, Ordering::Relaxed);
    });
    let started = std::time::Instant::now();
    let out = t.step(&flag);
    let took = started.elapsed();
    setter.join().unwrap();
    assert!(out.is_none(), "generation finished before the cancel ({took:?}); make it longer");
    assert!(took.as_secs_f32() < 2.0, "cancel was not prompt: {took:?}");
    assert_eq!(serde_json::to_string(&t.checkpoint()).unwrap(), before);
    // And it continues exactly like a trainer that was never cancelled.
    let mut u = Trainer::new("cm", robot("biped"), cfg, vec![]).unwrap();
    assert_eq!(run(&mut t, 1), run(&mut u, 1));
}

// ---------------------------------------------------------------------------
// Curriculum (integration; the synthetic sequences are unit tests)
// ---------------------------------------------------------------------------

#[test]
fn gen_stats_report_the_level_used_and_fixed_level_stays() {
    let mut cfg = small_config();
    cfg.terrain.auto_curriculum = false;
    cfg.terrain.start_difficulty = 0.4;
    let mut t = Trainer::new("cur", robot("rover"), cfg, vec![]).unwrap();
    let d: Vec<f32> = t.generation_course_params().iter().map(|p| p.difficulty).collect();
    assert!((d[0] - 0.1).abs() < 1e-6 && (d[1] - 0.4).abs() < 1e-6, "{d:?}");
    for s in run(&mut t, 3) {
        assert_eq!(s.difficulty, 0.4);
    }
    assert_eq!(t.difficulty(), 0.4);
}

// ---------------------------------------------------------------------------
// Seeds and held-out sets
// ---------------------------------------------------------------------------

#[test]
fn validation_and_training_seeds_are_disjoint() {
    for run_seed in [0u32, 1, 2, 7, 12345, u32::MAX] {
        for g in (0..2000).step_by(37) {
            for slot in 0..64 {
                assert_eq!(seeds::training_course_seed(run_seed, g, slot) & seeds::VALIDATION_BIT, 0);
            }
        }
        for i in 0..1000 {
            assert_ne!(seeds::validation_course_seed(run_seed, i) & seeds::VALIDATION_BIT, 0);
        }
    }
    let r = robot("rover");
    let cfg = small_config();
    let val = validation_params(&r, &cfg);
    assert_eq!(val.len(), VALIDATION_COURSES as usize);
    assert!(val.iter().all(|p| p.seed >= seeds::VALIDATION_BIT));
    // Validation difficulties are evenly spread over [0, max].
    assert_eq!(val[0].difficulty, 0.0);
    assert!((val.last().unwrap().difficulty - cfg.terrain.max_difficulty).abs() < 1e-6);
    // Seeds are distinct (no duplicated validation course).
    let mut s: Vec<u32> = val.iter().map(|p| p.seed).collect();
    s.sort();
    s.dedup();
    assert_eq!(s.len(), val.len());

    let mut t = Trainer::new("seeds", r, cfg, vec![]).unwrap();
    let c = no_cancel();
    for _ in 0..3 {
        for p in t.generation_course_params() {
            assert!(p.seed < seeds::VALIDATION_BIT);
        }
        t.step(&c).unwrap();
    }
}

fn gen_course(id: &str, seed: u32, role: CourseRole, scale: f32) -> CourseSpec {
    let mut c = tobor_terrain::generate(&GenParams {
        seed,
        difficulty: 0.1,
        scale,
        length: 6.0 * scale,
        features: TerrainFeature::STATIC.to_vec(),
    });
    c.id = id.into();
    c.name = id.into();
    c.role = role;
    c
}

#[test]
fn held_out_courses_never_join_training_and_library_rotates() {
    let r = robot("rover");
    let s = r.scale();
    let mut lib: Vec<CourseSpec> = (0..6)
        .map(|i| gen_course(&format!("train-{i}"), i, CourseRole::Train, s))
        .collect();
    lib.push(gen_course("test-a", 100, CourseRole::Test, s));
    lib.push(gen_course("test-b", 101, CourseRole::Test, s));
    // A train course sharing an id with a test course is excluded too.
    lib.push(gen_course("test-a", 102, CourseRole::Train, s));
    let mut t = Trainer::new("held", r, small_config(), lib.clone()).unwrap();
    let ids = |t: &Trainer| -> Vec<String> {
        t.generation_library_courses().iter().map(|c| c.id.clone()).collect()
    };
    let c = no_cancel();
    let mut seen = std::collections::BTreeSet::new();
    let expected = [
        vec!["train-0", "train-1", "train-2", "train-3"],
        vec!["train-4", "train-5", "train-0", "train-1"],
        vec!["train-2", "train-3", "train-4", "train-5"],
    ];
    for exp in &expected {
        let now = ids(&t);
        assert_eq!(&now, exp);
        assert!(now.iter().all(|id| !id.starts_with("test")));
        seen.extend(now);
        let st = t.step(&c).unwrap();
        assert_eq!(st.episodes, 9 * (2 + LIBRARY_COURSES_PER_GEN as u32));
    }
    assert_eq!(seen.len(), 6);

    // The evaluation covers exactly the test courses.
    let e = t.evaluate();
    let test_ids: Vec<_> = e.test_courses.iter().map(|c| c.course_id.clone().unwrap()).collect();
    assert_eq!(test_ids, vec!["test-a", "test-b"]);
    assert_eq!(e.test.unwrap().n, 2);
    assert_eq!(e.validation.n, VALIDATION_COURSES);
    assert_eq!(e.generation, 3);

    // use_library_courses = false: no library course trains.
    let mut cfg = small_config();
    cfg.use_library_courses = false;
    let mut t2 = Trainer::new("nolib", robot("rover"), cfg, lib).unwrap();
    assert!(t2.generation_library_courses().is_empty());
    assert_eq!(t2.step(&c).unwrap().episodes, 9 * 2);
}

#[test]
fn validation_bins_and_trained_range() {
    // Bins: four equal bins over [0, max]; boundaries go to the harder bin.
    assert_eq!(difficulty_bin(0.0, 1.0), 0);
    assert_eq!(difficulty_bin(0.2499, 1.0), 0);
    assert_eq!(difficulty_bin(0.25, 1.0), 1);
    assert_eq!(difficulty_bin(0.5, 1.0), 2);
    assert_eq!(difficulty_bin(0.75, 1.0), 3);
    assert_eq!(difficulty_bin(1.0, 1.0), 3);
    assert_eq!(difficulty_bin(0.3, 0.6), 2);
    assert_eq!(difficulty_bin(0.3, 0.0), 0);
    // The validation set's 32 evenly spaced courses split 8/8/8/8.
    let d: Vec<f32> = (0..32).map(|i| i as f32 / 31.0).collect();
    let mut counts = [0; 4];
    for &x in &d {
        counts[difficulty_bin(x, 1.0)] += 1;
    }
    assert_eq!(counts, [8, 8, 8, 8]);
    // Trained range: everything at or below the level, at least the easiest
    // VALIDATION_TRAINED_MIN.
    let min = VALIDATION_TRAINED_MIN as usize;
    assert_eq!(trained_validation_indices(&d, 0.0), (0..min).collect::<Vec<_>>());
    assert_eq!(trained_validation_indices(&d, 10.0 / 31.0), (0..=10).collect::<Vec<_>>());
    assert_eq!(trained_validation_indices(&d, 1.0).len(), 32);
    assert!(trained_validation_indices(&[], 0.5).is_empty());

    // In an evaluation: bins partition the set and the trained range follows
    // the curriculum level (0 for a fresh run → the easiest few).
    let mut t = Trainer::new("bins", robot("rover"), small_config(), vec![]).unwrap();
    let e = t.evaluate();
    assert_eq!(e.validation_bins.len(), VALIDATION_BINS);
    assert_eq!(e.validation_bins.iter().map(|b| b.n).sum::<u32>(), e.validation.n);
    assert_eq!(e.validation_trained.n, VALIDATION_TRAINED_MIN);
    let reached_in_bins: f32 = e.validation_bins.iter().map(|b| b.completion * b.n as f32).sum();
    assert!((reached_in_bins - e.validation.completion * e.validation.n as f32).abs() < 1e-3);
    assert_eq!(e.headline_completion(), e.validation_trained.completion);
    // GenStats::sim_secs sums the simulated time of every episode.
    let st = t.step(&no_cancel()).unwrap();
    assert!(st.sim_secs > 0.0);
    assert!(st.sim_secs <= st.episodes as f32 * 4.0 + 1e-3);
    let steps_per_sec = tobor_sim::TICK_HZ as f64 * tobor_sim::PHYSICS_STEPS_PER_TICK as f64;
    assert!((st.sim_secs as f64 * steps_per_sec - st.sim_steps).abs() < 1.0 + 1e-3 * st.sim_steps);
}

#[test]
fn evaluate_without_test_courses_reports_none_and_set_library_applies() {
    let mut t = Trainer::new("ev", robot("rover"), small_config(), vec![]).unwrap();
    let e = t.evaluate();
    assert!(e.test.is_none());
    assert!(e.test_courses.is_empty());
    assert_eq!(e.run_id, "ev");
    assert_eq!(e.generation, 0);
    t.set_library(presets_library());
    let e = t.evaluate();
    let ts = e.test.unwrap();
    assert_eq!(ts.n, 2);
    assert_eq!(e.test_courses.len(), 2);
    assert!(e.test_courses.iter().all(|c| c.difficulty.is_none()));
    // Edited course: the cached blueprint is rebuilt.
    let mut lib = presets_library();
    for c in &mut lib {
        if c.id == "westward" {
            c.goal.x = -3.0;
        }
    }
    t.set_library(lib);
    let e2 = t.evaluate();
    let w = |e: &EvalStats| e.test_courses.iter().find(|c| c.course_id.as_deref() == Some("westward")).unwrap().result;
    assert_ne!(w(&e), w(&e2));
}

#[test]
fn test_courses_names_which_held_out_courses_are_tested() {
    let ids = |e: &EvalStats| e.test_courses.iter().map(|c| c.course_id.clone().unwrap()).collect::<Vec<_>>();
    let lib = presets_library();
    let all: Vec<String> = lib.iter().map(|c| c.id.clone()).collect();
    assert!(all.len() >= 3, "the presets have several courses");
    // Practise on the first; of the others, test only the second.
    let mut cfg = small_config();
    cfg.practice_courses = Some(vec![all[0].clone()]);
    let mut t = Trainer::new("roles", robot("rover"), cfg.clone(), lib.clone()).unwrap();
    assert_eq!(ids(&t.evaluate()), all[1..].to_vec(), "None: every held-out course is tested");
    cfg.test_courses = Some(vec![all[1].clone(), all[0].clone(), "no-such-course".into()]);
    t.set_config(cfg.clone()).unwrap();
    let e = t.evaluate();
    assert_eq!(ids(&e), vec![all[1].clone()], "a practised id stays a practice course, an unknown one is skipped");
    assert_eq!(e.test.unwrap().n, 1);
    assert_eq!(e.practice_courses.len(), 1);
    // None named: no saved course is tested; the generated ones still are.
    cfg.test_courses = Some(vec![]);
    t.set_config(cfg.clone()).unwrap();
    let e = t.evaluate();
    assert!(e.test.is_none() && e.test_courses.is_empty());
    assert_eq!(e.validation.n, VALIDATION_COURSES);
    // And back.
    cfg.test_courses = None;
    t.set_config(cfg).unwrap();
    assert_eq!(ids(&t.evaluate()), all[1..].to_vec());
}

// ---------------------------------------------------------------------------
// Replays
// ---------------------------------------------------------------------------

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes[TRAJ_HEADER_BYTES..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn champion_replay_has_the_documented_shape() {
    let cfg = small_config();
    let mut t = Trainer::new("rp", robot("rover"), cfg.clone(), presets_library()).unwrap();
    run(&mut t, 2);
    let brain = t.champion();
    let course = preset_course("westward");
    let r = robot("rover");
    let req = ReplayRequest {
        replay_id: 77,
        run_id: "rp",
        generation: t.generation(),
        robot: &r,
        brain: &brain,
        config: &cfg,
        sigma: t.sigma(),
        nudges: None,
        reference_scale: None,
        course: &course,
        body: None,
        who: ReplayWho::Champion,
    };
    let d = replay(&req).unwrap();
    let h = TrajHeader::from_bytes(&d.bytes).unwrap();
    let mlp = Mlp::new(&cfg.brain, t.layout().n_inputs(), t.layout().n_outputs());
    assert_eq!(h.id, 77);
    assert_eq!(h.kind, TRAJ_KIND_REPLAY);
    assert_eq!(h.n_robots, 1);
    assert_eq!(h.n_parts, 3);
    assert_eq!(h.fps, TRAJ_FPS);
    assert_eq!(h.extra as usize, mlp.activation_count());
    assert_eq!(
        h.extra as usize,
        t.layout().n_inputs() + 8 + t.layout().n_outputs()
    );
    assert_eq!(d.bytes.len(), TRAJ_HEADER_BYTES + 4 * h.data_len());
    assert!(d.header.mirrored, "westward runs right to left");
    assert_eq!(d.header.course, course);
    assert_eq!(d.header.n_frames, h.n_frames);
    assert_eq!(d.header.extra, h.extra);
    assert_eq!(d.header.n_parts, h.n_parts);
    assert_eq!(d.header.replay_id, 77);
    assert_eq!(d.header.generation, 2);
    assert_eq!(d.header.brain.as_ref(), Some(&brain));
    assert_eq!(d.header.robots.len(), 1);
    let info = d.header.robots[0];
    assert_eq!(info.frames, h.n_frames);
    // n ticks → n + 1 frames; the time is secs · 60.
    assert_eq!(info.frames as f32 - 1.0, (info.result.secs * TRAJ_FPS).round());
    assert_eq!(
        info.fitness,
        episode_fitness(&info.result, &cfg.fitness, cfg.max_episode_secs)
    );
    // Same episode as the held-out evaluation of this course.
    let e = t.evaluate();
    let ev = e.test_courses.iter().find(|c| c.course_id.as_deref() == Some("westward")).unwrap();
    assert_eq!(ev.result, info.result);

    // Frame 0 is the spawn pose (all angles 0); the activation block starts
    // with the observation and ends with the outputs in [-1, 1].
    let data = floats(&d.bytes);
    let stride = h.stride();
    for p in 0..3 {
        assert_eq!(data[3 * p + 2], 0.0);
    }
    let n_in = t.layout().n_inputs();
    for f in 0..h.n_frames as usize {
        let fr = &data[f * stride..(f + 1) * stride];
        let acts = &fr[9..];
        assert!(acts[..n_in].iter().all(|v| v.abs() <= OBS_CLAMP));
        assert!(acts[acts.len() - 2..].iter().all(|v| v.abs() <= 1.0));
    }
    // Deterministic.
    assert_eq!(replay(&req).unwrap(), d);
}

#[test]
fn swarm_replay_has_the_documented_shape() {
    let cfg = small_config();
    let mut t = Trainer::new("sw", robot("rover"), cfg.clone(), vec![]).unwrap();
    run(&mut t, 1);
    let brain = t.champion();
    let course = preset_course("flat-run");
    let r = robot("rover");
    let mut req = ReplayRequest {
        replay_id: 5,
        run_id: "sw",
        generation: 1,
        robot: &r,
        brain: &brain,
        config: &cfg,
        sigma: 0.5,
        nudges: None,
        reference_scale: None,
        course: &course,
        body: None,
        who: ReplayWho::Swarm { count: 7 },
    };
    let d = replay(&req).unwrap();
    let h = TrajHeader::from_bytes(&d.bytes).unwrap();
    assert_eq!(h.n_robots, 7);
    assert_eq!(h.extra, 0);
    assert_eq!(h.fps, TRAJ_FPS / 2.0);
    assert_eq!(d.header.fps, TRAJ_FPS / 2.0);
    assert_eq!(d.header.extra, 0);
    assert!(d.header.brain.is_none());
    assert!(!d.header.mirrored);
    assert_eq!(d.bytes.len(), TRAJ_HEADER_BYTES + 4 * h.data_len());
    assert_eq!(d.header.robots.len(), 7);
    let n_frames = h.n_frames as usize;
    assert_eq!(
        n_frames as u32,
        d.header.robots.iter().map(|r| r.frames).max().unwrap()
    );
    let data = floats(&d.bytes);
    let stride = h.stride();
    assert_eq!(stride, 9);
    let mut padded = 0;
    for (ri, info) in d.header.robots.iter().enumerate() {
        let f = |k: usize| &data[(ri * n_frames + k) * stride..(ri * n_frames + k + 1) * stride];
        let valid = info.frames as usize;
        for k in valid..n_frames {
            assert_eq!(f(k), f(valid - 1), "robot {ri} frame {k} is not padding");
            padded += 1;
        }
    }
    // σ = 0.5 makes the robots behave differently.
    let results: Vec<_> = d.header.robots.iter().map(|r| r.result).collect();
    assert!(results.windows(2).any(|w| w[0] != w[1]));
    let _ = padded;

    // Robot 0 is the champion.
    req.who = ReplayWho::Champion;
    let champ = replay(&req).unwrap();
    assert_eq!(champ.header.robots[0].result, d.header.robots[0].result);
    let ch = TrajHeader::from_bytes(&champ.bytes).unwrap();
    let cdata = floats(&champ.bytes);
    // Swarm frame k is champion frame 2k (30 vs 60 fps); the last valid
    // swarm frame is the champion's final state.
    let champ_frames = champ.header.robots[0].frames as usize;
    let swarm_frames = d.header.robots[0].frames as usize;
    assert_eq!(swarm_frames, (champ_frames - 1).div_ceil(2) + 1);
    for k in 0..swarm_frames {
        let ck = (2 * k).min(champ_frames - 1);
        assert_eq!(&cdata[ck * ch.stride()..ck * ch.stride() + 9], &data[k * 9..k * 9 + 9], "frame {k}");
    }
    // Deterministic, and a 1-robot swarm is just the champion.
    req.who = ReplayWho::Swarm { count: 7 };
    assert_eq!(replay(&req).unwrap(), d);
    req.who = ReplayWho::Swarm { count: 1 };
    let one = replay(&req).unwrap();
    assert_eq!(one.header.robots[0].result, champ.header.robots[0].result);
}

#[test]
fn replays_carry_moving_parts_in_trajectory_format_2() {
    let course = preset_course("moving-parts");
    let n_movers = course.movers.len();
    assert_eq!(n_movers, 5);
    // The sliding platform is the third moving part.
    let slide = course.movers.iter().position(|m| matches!(m.motion, Motion::Slide { .. })).unwrap();
    let r = robot("rover");
    for tuned in [false, true] {
        let cfg = if tuned { tuned_config() } else { small_config() };
        let mut t = Trainer::new("mv", r.clone(), cfg.clone(), vec![]).unwrap();
        run(&mut t, 1);
        let cp = t.checkpoint();
        let brain = cp.brain();
        let values = cp.body_values();
        let mut req = ReplayRequest {
            replay_id: 3,
            run_id: "mv",
            generation: 1,
            robot: &r,
            brain: &brain,
            config: &cfg,
            sigma: 0.3,
            nudges: None,
            reference_scale: None,
            course: &course,
            body: values.as_ref().map(|v| ReplayBody { values: v, step: cp.body_step() }),
            who: ReplayWho::Champion,
        };
        let champ = replay(&req).unwrap();
        let h = TrajHeader::from_bytes(&champ.bytes).unwrap();
        assert_eq!(h.n_movers as usize, n_movers);
        assert_eq!(champ.header.n_movers as usize, n_movers);
        assert_eq!(champ.bytes.len(), TRAJ_HEADER_BYTES + 4 * h.data_len());
        assert_eq!(h.stride(), 3 * 3 + 3 * n_movers + h.extra as usize);
        assert_eq!(h.movers_offset(), 9);
        assert_eq!(champ.header.bodies.len(), usize::from(tuned));
        let data = floats(&champ.bytes);
        let stride = h.stride();
        // Frame 0: every moving part as drawn. Frame f: the platform where
        // its schedule puts it at f / 60 s.
        assert!(data[9..9 + 3 * n_movers].iter().all(|&x| x == 0.0));
        for f in 0..champ.header.robots[0].frames as usize {
            let k = f * stride + 9 + 3 * slide;
            let (x, y, a) = course.movers[slide].scheduled_transform((f as f64 / 60.0) as f32).unwrap();
            assert_eq!([data[k], data[k + 1], data[k + 2]], [x, y, a], "frame {f}");
        }
        // The activations follow the moving parts.
        let n_in = t.layout().n_inputs();
        let acts = &data[h.extra_offset()..h.extra_offset() + n_in];
        assert!(acts.iter().all(|v| v.abs() <= OBS_CLAMP));

        // A swarm: every robot has its own copy of the moving parts; robot
        // 0 is the champion, at 30 fps.
        req.who = ReplayWho::Swarm { count: 5 };
        let swarm = replay(&req).unwrap();
        let sh = TrajHeader::from_bytes(&swarm.bytes).unwrap();
        assert_eq!(sh.n_movers as usize, n_movers);
        assert_eq!(sh.stride(), 9 + 3 * n_movers);
        assert_eq!(swarm.bytes.len(), TRAJ_HEADER_BYTES + 4 * sh.data_len());
        let sdata = floats(&swarm.bytes);
        let sf = swarm.header.robots[0].frames as usize;
        let cf = champ.header.robots[0].frames as usize;
        for k in 0..sf {
            let ck = (2 * k).min(cf - 1);
            assert_eq!(&data[ck * stride..ck * stride + sh.stride()], &sdata[k * sh.stride()..(k + 1) * sh.stride()], "frame {k}");
        }
        assert_eq!(replay(&req).unwrap(), swarm, "deterministic");
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[test]
fn error_cases() {
    let cfg = small_config();
    // No driven joints.
    let mut r = robot("rover");
    for j in &mut r.joints {
        j.motor = MotorSpec::Passive { stiffness: 0.0, damping: 0.0 };
    }
    assert!(matches!(Trainer::new("e", r, cfg.clone(), vec![]), Err(TrainError::InvalidRobot(_))));
    // No parts.
    let mut r = robot("rover");
    r.parts.clear();
    assert!(matches!(Trainer::new("e", r, cfg.clone(), vec![]), Err(TrainError::InvalidRobot(_))));
    // Bad configs.
    let fs: [fn(&mut TrainConfig); 6] = [
        |c: &mut TrainConfig| c.population = 7,
        |c: &mut TrainConfig| c.sigma = f32::NAN,
        |c: &mut TrainConfig| c.courses_per_gen = 0,
        |c: &mut TrainConfig| c.max_episode_secs = f32::INFINITY,
        |c: &mut TrainConfig| c.brain.hidden = vec![0],
        |c: &mut TrainConfig| c.terrain.start_difficulty = 2.0,
    ];
    for f in fs {
        let mut c = cfg.clone();
        f(&mut c);
        let e = Trainer::new("e", robot("rover"), c, vec![]);
        assert!(matches!(e, Err(TrainError::InvalidConfig(_))), "{:?}", e.err());
    }
    // A broken library course is skipped, not fatal.
    let mut bad = preset_course("ledges");
    bad.terrain.clear();
    let mut t = Trainer::new("e", robot("rover"), cfg.clone(), vec![bad.clone()]).unwrap();
    t.step(&no_cancel()).unwrap();
    bad.role = CourseRole::Test;
    t.set_library(vec![bad]);
    assert!(t.evaluate().test.is_none());

    // Corrupt checkpoints.
    let cp = t.checkpoint();
    let mut v = serde_json::to_value(&cp).unwrap();
    v["config"]["population"] = serde_json::json!(16);
    let cp2: Checkpoint = serde_json::from_value(v).unwrap();
    assert!(matches!(Trainer::restore(cp2, vec![]), Err(TrainError::BadCheckpoint(_))));
    let mut v = serde_json::to_value(&cp).unwrap();
    v["generation"] = serde_json::json!(5);
    let cp3: Checkpoint = serde_json::from_value(v).unwrap();
    assert!(matches!(Trainer::restore(cp3, vec![]), Err(TrainError::BadCheckpoint(_))));
    let mut v = serde_json::to_value(&cp).unwrap();
    v["config"]["brain"]["hidden"] = serde_json::json!([9]);
    let cp4: Checkpoint = serde_json::from_value(v).unwrap();
    assert!(matches!(Trainer::restore(cp4, vec![]), Err(TrainError::BadCheckpoint(_))));
    let mut v = serde_json::to_value(&cp).unwrap();
    v["curriculum"]["level"] = serde_json::json!(3.0);
    let cp5: Checkpoint = serde_json::from_value(v).unwrap();
    assert!(matches!(Trainer::restore(cp5, vec![]), Err(TrainError::BadCheckpoint(_))));
    assert!(Trainer::restore(cp, vec![]).is_ok());

    // Replay errors.
    let rover = robot("rover");
    let biped = robot("biped");
    let brain = t.champion();
    let course = preset_course("flat-run");
    let base = ReplayRequest {
        replay_id: 1,
        run_id: "e",
        generation: 1,
        robot: &rover,
        brain: &brain,
        config: &cfg,
        sigma: 0.1,
        nudges: None,
        reference_scale: None,
        course: &course,
        body: None,
        who: ReplayWho::Swarm { count: 0 },
    };
    assert!(matches!(replay(&base), Err(TrainError::BadRequest(_))));
    let req = ReplayRequest { who: ReplayWho::Swarm { count: MAX_SWARM + 1 }, ..base };
    assert!(matches!(replay(&req), Err(TrainError::BadRequest(_))));
    let req = ReplayRequest { who: ReplayWho::Swarm { count: 3 }, sigma: f32::NAN, ..base };
    assert!(matches!(replay(&req), Err(TrainError::BadRequest(_))));
    let req = ReplayRequest { who: ReplayWho::Champion, robot: &biped, ..base };
    assert!(matches!(replay(&req), Err(TrainError::BadBrain(_))));
    let mut short = brain.clone();
    short.params.pop();
    let req = ReplayRequest { who: ReplayWho::Champion, brain: &short, ..base };
    assert!(matches!(replay(&req), Err(TrainError::BadBrain(_))));
    let mut broken = course.clone();
    broken.goal = broken.start;
    let req = ReplayRequest { who: ReplayWho::Champion, course: &broken, ..base };
    assert!(matches!(replay(&req), Err(TrainError::InvalidCourse(_))));
    // Errors display.
    let e = Trainer::new("e", robot("rover"), TrainConfig { population: 3, ..cfg }, vec![]).err().unwrap();
    assert!(e.to_string().contains("Population"));
}

#[test]
fn trainer_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<Trainer>();
    assert_send::<Checkpoint>();
}

// ---------------------------------------------------------------------------
// Gait report
// ---------------------------------------------------------------------------

#[test]
fn gait_report_measures_an_episode_and_draws_a_filmstrip() {
    use tobor_train::gait;
    let r = robot("rover");
    let cfg = small_config();
    let t = Trainer::new("gait", r.clone(), cfg.clone(), vec![]).unwrap();
    let brain = t.champion();
    let rbp = tobor_sim::RobotBlueprint::new(&r, &brain.spec).unwrap();
    let course = preset_course("flat-run");
    let cbp = tobor_sim::CourseBlueprint::new(&course).unwrap();
    let (acc, trace) = gait::analyze(&r, &rbp, &brain, &cbp, 3.0);
    // One frame per tick plus the spawn frame; the replay sees the same run.
    assert_eq!(acc.episodes, 1);
    assert_eq!(trace.frames() as u64, acc.ticks + 1);
    assert_eq!(trace.tilt.len(), trace.frames());
    assert_eq!(trace.contacts.len(), trace.frames() * r.parts.len());
    assert!((acc.secs - trace.result.secs as f64).abs() < 1e-6);
    let g = acc.summary(r.scale());
    // A rover on flat ground: wheels always down, chassis level.
    assert!(g.flight < 0.05, "{g:?}");
    assert!(g.tilt_mean_deg < 10.0, "{g:?}");
    assert!((0.0..=1.0).contains(&g.slip) && (0.0..=1.0).contains(&g.at_limit));
    // Merging two copies keeps rates and doubles counts.
    let mut two = acc.clone();
    two.merge(&acc);
    let g2 = two.summary(r.scale());
    assert_eq!(g2.episodes, 2);
    assert!((g2.flight - g.flight).abs() < 1e-6 && (g2.speed - g.speed).abs() < 1e-5);
    let table = gait::table(&[("flat".into(), g)]);
    assert_eq!(table.lines().count(), 2);
    // The filmstrip is a self-contained page with the poses drawn.
    let html = gait::filmstrip_html(
        "test",
        &r,
        &[gait::FilmRow { title: "flat".into(), trace: &trace, summary: g }],
        12,
    );
    assert!(html.starts_with("<!doctype html>"));
    assert!(html.matches("<svg").count() >= 3);
    assert!(html.contains("<circle"));
    assert!(!html.contains("http"));
}

// ---------------------------------------------------------------------------
// Practice courses (`TrainConfig::practice_courses`)
// ---------------------------------------------------------------------------

fn practise(ids: &[&str]) -> Option<Vec<String>> {
    Some(ids.iter().map(|s| s.to_string()).collect())
}

fn ids_of(courses: &[&CourseSpec]) -> Vec<String> {
    courses.iter().map(|c| c.id.clone()).collect()
}

fn score_ids(scores: &[CourseScore]) -> Vec<String> {
    scores.iter().map(|c| c.course_id.clone().unwrap()).collect()
}

#[test]
fn practice_courses_are_chosen_by_id_whatever_their_role() {
    // Presets: flat-run and rolling-hills are `train`, ledges and westward
    // `test`. Practise on the two test courses (a repeated id and an unknown
    // one are ignored); the train courses become the held-out set.
    let mut cfg = small_config();
    cfg.practice_courses = practise(&["westward", "ledges", "ledges", "no-such-course"]);
    let mut t = Trainer::new("pick", robot("rover"), cfg, presets_library()).unwrap();
    assert_eq!(ids_of(&t.generation_library_courses()), vec!["ledges", "westward"]);
    assert_eq!(ids_of(&t.practice_courses()), vec!["ledges", "westward"]);
    assert_eq!(ids_of(&t.held_out_courses()), vec!["flat-run", "rolling-hills"]);
    let st = t.step(&no_cancel()).unwrap();
    assert_eq!(st.episodes, 9 * (2 + 2));
    let e = t.evaluate();
    assert_eq!(score_ids(&e.test_courses), vec!["flat-run", "rolling-hills"]);
    assert_eq!(e.test.unwrap().n, 2);
    assert_eq!(score_ids(&e.practice_courses), vec!["ledges", "westward"]);
    assert!(e.practice_courses.iter().all(|c| c.difficulty.is_none()));
    assert_eq!(e.practice_courses[0].name, preset_course("ledges").name);

    // `use_library_courses` is not consulted with an explicit choice.
    let mut cfg = small_config();
    cfg.use_library_courses = false;
    cfg.practice_courses = practise(&["flat-run"]);
    let t = Trainer::new("pick2", robot("rover"), cfg, presets_library()).unwrap();
    assert_eq!(ids_of(&t.generation_library_courses()), vec!["flat-run"]);
    assert_eq!(ids_of(&t.held_out_courses()), vec!["ledges", "rolling-hills", "westward"]);

    // An empty choice practises on nothing and holds out everything valid
    // (an invalid course is neither).
    let mut cfg = small_config();
    cfg.practice_courses = Some(Vec::new());
    let mut lib = presets_library();
    let mut broken = preset_course("ledges");
    broken.id = "broken".into();
    broken.terrain.clear();
    lib.push(broken);
    let mut t = Trainer::new("pick3", robot("rover"), cfg, lib).unwrap();
    assert!(t.generation_library_courses().is_empty());
    assert_eq!(t.held_out_courses().len(), 4);
    assert_eq!(t.step(&no_cancel()).unwrap().episodes, 9 * 2);
    let e = t.evaluate();
    assert_eq!(e.test.unwrap().n, 4);
    assert!(e.practice_courses.is_empty());
}

#[test]
fn practice_courses_rotate_like_the_legacy_train_set() {
    let r = robot("rover");
    let s = r.scale();
    // Six practised courses of role `test` and two others.
    let mut lib: Vec<CourseSpec> = (0..6)
        .rev()
        .map(|i| gen_course(&format!("p-{i}"), i, CourseRole::Test, s))
        .collect();
    lib.push(gen_course("other-a", 100, CourseRole::Train, s));
    lib.push(gen_course("other-b", 101, CourseRole::Test, s));
    let mut cfg = small_config();
    cfg.practice_courses = practise(&["p-0", "p-1", "p-2", "p-3", "p-4", "p-5"]);
    let mut t = Trainer::new("rot", r, cfg, lib).unwrap();
    let c = no_cancel();
    for exp in [
        ["p-0", "p-1", "p-2", "p-3"],
        ["p-4", "p-5", "p-0", "p-1"],
        ["p-2", "p-3", "p-4", "p-5"],
    ] {
        assert_eq!(ids_of(&t.generation_library_courses()), exp);
        assert_eq!(t.step(&c).unwrap().episodes, 9 * (2 + LIBRARY_COURSES_PER_GEN as u32));
    }
    // The evaluation scores all six (library order), not one rotation.
    let e = t.evaluate();
    assert_eq!(score_ids(&e.practice_courses), vec!["p-5", "p-4", "p-3", "p-2", "p-1", "p-0"]);
    assert_eq!(score_ids(&e.test_courses), vec!["other-a", "other-b"]);
}

#[test]
fn legacy_selection_is_unchanged_and_equals_the_explicit_choice() {
    // `None`: role `train` practised, role `test` held out.
    let lib = presets_library();
    let mut legacy = Trainer::new("same", robot("rover"), small_config(), lib.clone()).unwrap();
    assert!(legacy.config().practice_courses.is_none());
    assert_eq!(ids_of(&legacy.practice_courses()), vec!["flat-run", "rolling-hills"]);
    assert_eq!(ids_of(&legacy.held_out_courses()), vec!["ledges", "westward"]);
    // Choosing exactly those courses gives the very same run.
    let mut cfg = small_config();
    cfg.practice_courses = practise(&["rolling-hills", "flat-run"]);
    let mut explicit = Trainer::new("same", robot("rover"), cfg, lib).unwrap();
    assert_eq!(run(&mut legacy, 3), run(&mut explicit, 3));
    let (a, b) = (legacy.evaluate(), explicit.evaluate());
    assert_eq!(score_ids(&a.practice_courses), vec!["flat-run", "rolling-hills"]);
    assert_eq!(a, b);
    assert_eq!(legacy.champion(), explicit.champion());

    // A config or checkpoint written before the field existed reads as None.
    let mut v = serde_json::to_value(small_config()).unwrap();
    v.as_object_mut().unwrap().remove("practice_courses");
    let old: TrainConfig = serde_json::from_value(v).unwrap();
    assert_eq!(old, small_config());
}

fn practice_only_config() -> TrainConfig {
    let mut c = small_config();
    c.courses_per_gen = 0;
    c.practice_courses = practise(&["flat-run", "ledges"]);
    c.terrain.start_difficulty = 0.2;
    c
}

#[test]
fn practice_only_runs_are_deterministic_and_resume_identically() {
    let cfg = practice_only_config();
    let (a, ba) = run_in_pool(1, cfg.clone(), 3);
    let (b, bb) = run_in_pool(4, cfg.clone(), 3);
    let (c, bc) = run_in_pool(8, cfg.clone(), 3);
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_eq!(ba, bb);
    assert_eq!(ba, bc);
    for s in &a {
        // Two library courses, no generated ones; the level never moves.
        assert_eq!(s.episodes, 9 * 2);
        assert_eq!(s.difficulty, 0.2);
        assert!(s.fitness_best.is_finite() && s.fitness_mean.is_finite() && s.fitness_median.is_finite());
        assert!((0.0..=1.0).contains(&s.champion_completion));
        assert!((0.0..=1.0).contains(&s.population_completion));
        assert!(s.sim_steps > 0.0 && s.sim_secs > 0.0);
    }
    // Fitness is the mean over the library courses: with σ → 0 every
    // candidate is the champion.
    let mut z = cfg.clone();
    z.sigma = 1e-30;
    let mut tz = Trainer::new("z", robot("rover"), z, presets_library()).unwrap();
    for s in run(&mut tz, 2) {
        assert_eq!(s.fitness_best, s.champion_fitness);
        assert_eq!(s.fitness_mean, s.champion_fitness);
    }

    // Checkpoint → JSON → restore continues bit-identically.
    let lib = presets_library();
    let mut full = Trainer::new("pcp", robot("rover"), cfg.clone(), lib.clone()).unwrap();
    let all = run(&mut full, 4);
    let mut half = Trainer::new("pcp", robot("rover"), cfg, lib.clone()).unwrap();
    assert_eq!(run(&mut half, 2)[..], all[..2]);
    let json = serde_json::to_string(&half.checkpoint()).unwrap();
    let mut r = Trainer::restore(serde_json::from_str(&json).unwrap(), lib).unwrap();
    assert_eq!(run(&mut r, 2)[..], all[2..]);
    assert_eq!(r.champion(), full.champion());
    assert_eq!(r.difficulty(), 0.2);
    let e = full.evaluate();
    assert_eq!(r.evaluate(), e);
    // No generated courses, so no trained range: the headline is the whole
    // validation set, not just the courses at or below the (fixed) level.
    assert_eq!(e.validation.n, VALIDATION_COURSES);
    assert_eq!(e.validation_trained, e.validation);
    assert_eq!(e.headline_completion(), e.validation.completion);
}

#[test]
fn old_checkpoints_restore_as_legacy_runs() {
    let cfg = small_config();
    let lib = presets_library();
    let mut a = Trainer::new("old", robot("rover"), cfg.clone(), lib.clone()).unwrap();
    let all = run(&mut a, 3);
    let mut b = Trainer::new("old", robot("rover"), cfg, lib.clone()).unwrap();
    run(&mut b, 1);
    let mut v = serde_json::to_value(b.checkpoint()).unwrap();
    v["config"].as_object_mut().unwrap().remove("practice_courses");
    let cp: Checkpoint = serde_json::from_value(v).unwrap();
    let mut r = Trainer::restore(cp, lib).unwrap();
    assert!(r.config().practice_courses.is_none());
    assert_eq!(run(&mut r, 2)[..], all[1..]);
}

#[test]
fn nothing_to_practise_on_is_a_readable_error() {
    let msg = |e: TrainError| match e {
        TrainError::InvalidConfig(issues) => {
            assert_eq!(issues.len(), 1, "{issues:?}");
            assert_eq!(issues[0].target, IssueTarget::Config);
            issues[0].message.clone()
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    };
    let mut cfg = small_config();
    cfg.courses_per_gen = 0;
    // Unknown id.
    cfg.practice_courses = practise(&["nope", "nope"]);
    let m = msg(Trainer::new("n", robot("rover"), cfg.clone(), presets_library()).err().unwrap());
    assert!(m.starts_with("Nothing to practise on") && m.contains("(nope)"), "{m}");
    // Known id, invalid course.
    let mut bad = preset_course("ledges");
    bad.terrain.clear();
    cfg.practice_courses = practise(&["ledges"]);
    let m = msg(Trainer::new("n", robot("rover"), cfg.clone(), vec![bad]).err().unwrap());
    assert!(m.contains("ledges"), "{m}");
    // Empty choice: the config validation says so.
    cfg.practice_courses = Some(Vec::new());
    assert!(matches!(
        Trainer::new("n", robot("rover"), cfg.clone(), presets_library()),
        Err(TrainError::InvalidConfig(_))
    ));
    cfg.practice_courses = None;
    assert!(matches!(
        Trainer::new("n", robot("rover"), cfg.clone(), presets_library()),
        Err(TrainError::InvalidConfig(_))
    ));
    // With generated courses, missing practice courses are just skipped.
    let mut ok = small_config();
    ok.practice_courses = practise(&["nope"]);
    let mut t = Trainer::new("n", robot("rover"), ok, presets_library()).unwrap();
    assert!(t.generation_library_courses().is_empty());
    assert_eq!(t.step(&no_cancel()).unwrap().episodes, 9 * 2);

    // Restoring a practice-only run whose courses left the library.
    let mut t = Trainer::new("n", robot("rover"), practice_only_config(), presets_library()).unwrap();
    run(&mut t, 1);
    let lib: Vec<CourseSpec> = presets_library()
        .into_iter()
        .filter(|c| c.id != "flat-run" && c.id != "ledges")
        .collect();
    let m = msg(Trainer::restore(t.checkpoint(), lib).err().unwrap());
    assert!(m.starts_with("Cannot continue this run") && m.contains("flat-run, ledges"), "{m}");
    // One of them back is enough.
    assert!(Trainer::restore(t.checkpoint(), vec![preset_course("ledges")]).is_ok());
}

#[test]
fn a_practised_course_deleted_or_broken_mid_run_is_kept() {
    let mut t = Trainer::new("keep", robot("rover"), practice_only_config(), presets_library()).unwrap();
    let c = no_cancel();
    run(&mut t, 1);
    let ledges = preset_course("ledges");
    // Delete ledges, break flat-run: both keep their last valid version.
    let mut broken = preset_course("flat-run");
    broken.terrain.clear();
    t.set_library(vec![broken, preset_course("westward")]);
    assert_eq!(ids_of(&t.generation_library_courses()), vec!["flat-run", "ledges"]);
    assert_eq!(t.practice_courses()[1], &ledges);
    assert_eq!(t.practice_courses()[0], &preset_course("flat-run"));
    assert_eq!(t.step(&c).unwrap().episodes, 9 * 2);
    let e = t.evaluate();
    // Library order first (flat-run is still listed), deleted ones after.
    assert_eq!(score_ids(&e.practice_courses), vec!["flat-run", "ledges"]);
    assert_eq!(score_ids(&e.test_courses), vec!["westward"]);
    // Even an empty library leaves something to train on.
    t.set_library(Vec::new());
    assert_eq!(t.step(&c).unwrap().episodes, 9 * 2);
    // A valid edit replaces the retained version from the next generation.
    let mut moved = ledges.clone();
    moved.goal.x -= 2.0;
    t.set_library(vec![moved.clone()]);
    assert_eq!(t.practice_courses(), vec![&moved, &preset_course("flat-run")]);
    let e2 = t.evaluate();
    assert_eq!(score_ids(&e2.practice_courses), vec!["ledges", "flat-run"]);
    // A course added to the library later joins the practice set if chosen.
    let mut cfg = small_config();
    cfg.practice_courses = practise(&["flat-run", "late"]);
    let mut t = Trainer::new("late", robot("rover"), cfg, presets_library()).unwrap();
    assert_eq!(ids_of(&t.generation_library_courses()), vec!["flat-run"]);
    let mut late = preset_course("rolling-hills");
    late.id = "late".into();
    let mut lib = presets_library();
    lib.push(late);
    t.set_library(lib);
    assert_eq!(ids_of(&t.generation_library_courses()), vec!["flat-run", "late"]);
    assert_eq!(t.step(&c).unwrap().episodes, 9 * 4);
}

#[test]
fn practice_course_scores_are_the_champions_deterministic_episodes() {
    let mut cfg = practice_only_config();
    cfg.practice_courses = practise(&["ledges", "flat-run", "westward"]);
    let mut t = Trainer::new("score", robot("rover"), cfg.clone(), presets_library()).unwrap();
    run(&mut t, 2);
    let e = t.evaluate();
    assert_eq!(score_ids(&e.practice_courses), vec!["flat-run", "ledges", "westward"]);
    assert_eq!(t.evaluate().practice_courses, e.practice_courses);
    // Each equals a champion replay of that course (seed 0, no
    // randomization), mirrored westward included.
    let brain = t.champion();
    for score in &e.practice_courses {
        let course = preset_course(score.course_id.as_deref().unwrap());
        let d = replay(&ReplayRequest {
            replay_id: 1,
            run_id: "score",
            generation: t.generation(),
            robot: t.robot(),
            brain: &brain,
            config: &cfg,
            sigma: t.sigma(),
            nudges: None,
            reference_scale: None,
            course: &course,
            body: None,
            who: ReplayWho::Champion,
        })
        .unwrap();
        assert_eq!(d.header.robots[0].result, score.result, "{}", course.id);
    }
}

#[test]
fn practising_only_flat_run_reaches_the_goal() {
    // Rover, no generated terrain, one saved course.
    let mut cfg = TrainConfig {
        population: 32,
        courses_per_gen: 0,
        practice_courses: practise(&["flat-run"]),
        ..TrainConfig::default()
    };
    cfg.brain.hidden = vec![16];
    let mut t = Trainer::new("flat", robot("rover"), cfg, presets_library()).unwrap();
    let start = t.evaluate().practice_courses[0].result;
    assert!(!start.reached, "an untrained brain should not finish: {start:?}");
    let c = no_cancel();
    let mut reached_at = None;
    for _ in 0..60 {
        let s = t.step(&c).unwrap();
        assert_eq!(s.episodes, 33);
        assert_eq!(s.difficulty, 0.0);
        if s.champion_completion == 1.0 {
            reached_at = Some(s.generation);
            break;
        }
    }
    let g = reached_at.expect("the champion never finished flat-run in 60 generations");
    let e = t.evaluate();
    assert_eq!(score_ids(&e.practice_courses), vec!["flat-run"]);
    assert!(e.practice_courses[0].result.progress > start.progress, "gen {g}: {e:?}");
    assert_eq!(t.difficulty(), 0.0);
}

// ---------------------------------------------------------------------------
// Body tuning
// ---------------------------------------------------------------------------

fn tuned_config() -> TrainConfig {
    let mut c = small_config();
    c.body = Some(BodyTuning::default());
    c
}

fn run_tuned_in_pool(threads: usize, gens: usize) -> (Vec<GenStats>, BrainSnapshot, Option<RobotSpec>) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let mut t = Trainer::new("tuned", robot("biped"), tuned_config(), presets_library()).unwrap();
        let s = run(&mut t, gens);
        (s, t.champion(), t.champion_body())
    })
}

#[test]
fn tuned_runs_are_deterministic_across_thread_counts() {
    let a = run_tuned_in_pool(1, 3);
    let b = run_tuned_in_pool(4, 3);
    let c = run_tuned_in_pool(8, 3);
    assert_eq!(a, b);
    assert_eq!(a, c);
    let design = robot("biped");
    let body = a.2.unwrap();
    assert_ne!(body, design, "the champion's body moved");
    assert!(!has_errors(&validate_robot(&body)));
    assert_eq!(body.parts.len(), design.parts.len());
    // The brain is the brain part of the optimiser's vector only.
    let layout = io_layout(&design, &tuned_config().brain);
    assert_eq!(a.1.params.len(), tuned_config().brain.param_count(layout.n_inputs(), layout.n_outputs()));
}

#[test]
fn tuned_checkpoints_rebuild_the_body_and_resume_exactly() {
    let cfg = tuned_config();
    let lib = presets_library();
    let mut a = Trainer::new("tcp", robot("biped"), cfg.clone(), lib.clone()).unwrap();
    let full = run(&mut a, 4);

    let mut b = Trainer::new("tcp", robot("biped"), cfg.clone(), lib.clone()).unwrap();
    assert_eq!(b.champion_body(), Some(robot("biped")), "generation 0 is the design");
    assert_eq!(b.champion_body_stats().unwrap().change, 0.0);
    let first = run(&mut b, 2);
    assert_eq!(first[..], full[..2]);
    let cp0 = b.checkpoint();
    assert_eq!(cp0.body(), b.champion_body());
    assert_eq!(cp0.body_values(), b.champion_body_values());
    assert_eq!(cp0.body_values().unwrap().len(), b.body_value_count());
    assert_eq!(cp0.body_step(), BODY_STEP);
    assert_eq!(cp0.brain(), b.champion());
    let json = serde_json::to_string(&cp0).unwrap();
    let cp: Checkpoint = serde_json::from_str(&json).unwrap();
    assert_eq!(cp.body(), b.champion_body());
    drop(b);
    let mut r = Trainer::restore(cp, lib.clone()).unwrap();
    let rest = run(&mut r, 2);
    assert_eq!(rest[..], full[2..]);
    assert_eq!(r.champion(), a.champion());
    assert_eq!(r.champion_body(), a.champion_body());
    let (ea, er) = (a.evaluate(), r.evaluate());
    assert_eq!(ea.validation, er.validation);
    assert_eq!(ea.body, er.body);
    let stats = ea.body.unwrap();
    assert!(stats.change > 0.0 && stats.change <= 1.0);
    assert_eq!(stats.mass, a.champion_body().unwrap().mass());

    // A checkpoint whose optimiser does not fit the body is refused.
    let mut v = serde_json::to_value(a.checkpoint()).unwrap();
    v["config"]["body"]["sensors"] = false.into();
    let bad: Checkpoint = serde_json::from_value(v).unwrap();
    assert!(matches!(Trainer::restore(bad, lib), Err(TrainError::BadCheckpoint(_))));
}

#[test]
fn fixed_body_runs_have_no_body_anywhere() {
    let cfg = small_config();
    let mut t = Trainer::new("fixed", robot("rover"), cfg, vec![]).unwrap();
    run(&mut t, 1);
    assert_eq!(t.champion_body(), None);
    assert_eq!(t.champion_body_values(), None);
    assert_eq!(t.evaluate().body, None);
    let cp = t.checkpoint();
    assert_eq!(cp.body(), None);
    assert_eq!(cp.body_values(), None);
    // The checkpoint JSON has no body step, as before body tuning existed,
    // and a config written before `body` existed still loads.
    let mut v = serde_json::to_value(&cp).unwrap();
    assert!(v.get("body_step").is_none());
    v["config"].as_object_mut().unwrap().remove("body");
    let old: Checkpoint = serde_json::from_value(v).unwrap();
    let r = Trainer::restore(old, vec![]).unwrap();
    assert_eq!(r.champion(), t.champion());
}

#[test]
fn tuned_replays_carry_each_robots_body() {
    let cfg = tuned_config();
    let mut t = Trainer::new("trp", robot("biped"), cfg.clone(), vec![]).unwrap();
    run(&mut t, 2);
    let cp = t.checkpoint();
    let brain = cp.brain();
    let values = cp.body_values().unwrap();
    let course = preset_course("flat-run");
    let design = robot("biped");
    let base = ReplayRequest {
        replay_id: 9,
        run_id: "trp",
        generation: cp.generation(),
        robot: &design,
        brain: &brain,
        config: &cfg,
        sigma: cp.sigma(),
        nudges: None,
        reference_scale: None,
        course: &course,
        body: Some(ReplayBody { values: &values, step: cp.body_step() }),
        who: ReplayWho::Champion,
    };
    let champ = replay(&base).unwrap();
    assert_eq!(champ.header.bodies, vec![cp.body().unwrap()]);
    assert_eq!(champ.header.bodies.len(), champ.header.robots.len());
    // The champion replay simulates the champion's body: the same episode
    // as the trainer's evaluation of that course (seed 0, no noise).
    let e = {
        let mut lib_t = Trainer::restore(cp.clone(), vec![course.clone()]).unwrap();
        lib_t.evaluate()
    };
    assert_eq!(champ.header.robots[0].result, e.practice_courses[0].result);

    let swarm = replay(&ReplayRequest { who: ReplayWho::Swarm { count: 5 }, ..base }).unwrap();
    let bodies = &swarm.header.bodies;
    assert_eq!(bodies.len(), 5);
    assert_eq!(bodies.len(), swarm.header.robots.len(), "one body per robot in the binary");
    assert_eq!(bodies[0], cp.body().unwrap());
    for (i, b) in bodies.iter().enumerate() {
        assert!(!has_errors(&validate_robot(b)), "robot {i}");
        assert_eq!(b.parts.len(), design.parts.len());
    }
    assert_ne!(bodies[1], bodies[0]);
    assert_ne!(bodies[1], bodies[2], "antithetic pair");
    // Deterministic.
    assert_eq!(replay(&ReplayRequest { who: ReplayWho::Swarm { count: 5 }, ..base }).unwrap(), swarm);

    // Fixed-body requests list no bodies; body values without a tuning are
    // refused.
    let fixed_cfg = small_config();
    let r = replay(&ReplayRequest { config: &fixed_cfg, body: None, ..base }).unwrap();
    assert!(r.header.bodies.is_empty());
    assert!(matches!(replay(&ReplayRequest { config: &fixed_cfg, ..base }), Err(TrainError::BadRequest(_))));
}
