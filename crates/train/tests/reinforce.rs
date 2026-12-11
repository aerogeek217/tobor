//! The reinforcement learner behind `Trainer`: determinism, resume,
//! cancellation, checkpoints, statistics, replays and the feedback formula.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use tobor_model::*;
use tobor_train::reinforce::{FEEDBACK_SCALE, Feedback};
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

/// Small and fast: 12 attempts on 2 short generated courses (+ the 2
/// practised presets), 4 s episodes, a small brain.
fn rl_config() -> TrainConfig {
    let mut c = TrainConfig::default();
    c.courses_per_gen = 2;
    c.terrain.course_length_scales = 6.0;
    c.max_episode_secs = 4.0;
    c.brain.hidden = vec![8];
    c.learner = Learner::Reinforcement {
        settings: ReinforcementConfig {
            attempts: 12,
            minibatch: 300,
            epochs: 2,
            value_hidden: vec![16],
            ..ReinforcementConfig::default()
        },
    };
    c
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
    v["elapsed_secs"] = serde_json::json!(0);
    v
}

fn run_in_pool(threads: usize, gens: usize) -> (Vec<GenStats>, serde_json::Value) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let mut t = Trainer::new("rl", robot("rover"), rl_config(), library()).unwrap();
        let s = run(&mut t, gens);
        (s, untimed_checkpoint(&t))
    })
}

#[test]
fn a_run_is_a_pure_function_of_its_seed_whatever_the_thread_count() {
    let (a, ca) = run_in_pool(1, 3);
    let (b, cb) = run_in_pool(4, 3);
    let (c, cc) = run_in_pool(16, 3);
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_eq!(ca, cb);
    assert_eq!(ca, cc);
    // 12 attempts + the champion on each of 4 courses.
    assert!(a.iter().all(|s| s.episodes == 12 + 4), "{a:?}");
    assert_eq!(a.iter().map(|s| s.generation).collect::<Vec<_>>(), vec![1, 2, 3]);
    // A different seed is a different run.
    let mut cfg = rl_config();
    cfg.seed = 2;
    let mut t = Trainer::new("rl", robot("rover"), cfg, library()).unwrap();
    assert_ne!(run(&mut t, 1)[0], a[0]);
}

#[test]
fn a_resumed_run_continues_exactly_like_an_uninterrupted_one() {
    let lib = library();
    let mut a = Trainer::new("rs", robot("rover"), rl_config(), lib.clone()).unwrap();
    let full = run(&mut a, 4);
    let mut b = Trainer::new("rs", robot("rover"), rl_config(), lib.clone()).unwrap();
    assert_eq!(run(&mut b, 2)[..], full[..2]);
    let json = serde_json::to_string(&b.checkpoint()).unwrap();
    drop(b);
    let cp: Checkpoint = serde_json::from_str(&json).unwrap();
    assert_eq!(cp.generation(), 2);
    let mut r = Trainer::restore(cp, lib).unwrap();
    assert_eq!(run(&mut r, 2)[..], full[2..]);
    assert_eq!(r.champion(), a.champion());
    assert_eq!(untimed_checkpoint(&r), untimed_checkpoint(&a));
    assert_eq!(r.evaluate().validation, a.evaluate().validation);
}

#[test]
fn checkpoints_hold_the_learner_and_reject_a_mismatch() {
    let mut t = Trainer::new("ck", robot("rover"), rl_config(), vec![]).unwrap();
    let untrained = t.champion();
    run(&mut t, 1);
    assert_ne!(t.champion(), untrained, "one round moved the brain");
    let cp = t.checkpoint();
    assert_eq!(cp.brain(), t.champion());
    assert_eq!(cp.brain().params.len(), untrained.params.len());
    let nudges = cp.nudges().unwrap();
    assert_eq!(nudges.len(), t.layout().n_outputs());
    assert_eq!(Some(nudges.clone()), t.nudges());
    let mean = nudges.iter().sum::<f32>() / nudges.len() as f32;
    assert!((cp.sigma() - mean).abs() < 1e-6);
    assert!((t.sigma() - mean).abs() < 1e-6);
    assert_eq!(t.learner(), LearnerKind::Reinforcement);
    assert!(t.reinforcement_diagnostics().is_some());
    let json = serde_json::to_value(&cp).unwrap();
    assert!(json.get("optimizer").is_none());
    assert!(json.get("reinforcement").is_some());

    // The state of one learner does not restore as the other.
    let mut swapped = json.clone();
    swapped["config"]["learner"] = serde_json::json!({ "type": "evolution" });
    let cp2: Checkpoint = serde_json::from_value(swapped).unwrap();
    assert!(matches!(Trainer::restore(cp2, vec![]), Err(TrainError::BadCheckpoint(_))));
    // A wrong round count is caught.
    let mut wrong = json.clone();
    wrong["generation"] = serde_json::json!(5);
    let cp3: Checkpoint = serde_json::from_value(wrong).unwrap();
    assert!(matches!(Trainer::restore(cp3, vec![]), Err(TrainError::BadCheckpoint(_))));

    // Evolution checkpoints are unchanged: an optimizer, no reinforcement.
    let mut evo = rl_config();
    evo.learner = Learner::Evolution;
    evo.population = 8;
    let e = Trainer::new("ev", robot("rover"), evo, vec![]).unwrap();
    let ej = serde_json::to_value(e.checkpoint()).unwrap();
    assert!(ej.get("optimizer").is_some());
    assert!(ej.get("reinforcement").is_none());
    assert!(e.checkpoint().nudges().is_none());
    assert!(e.nudges().is_none());
    assert!(e.reinforcement_diagnostics().is_none());
}

#[test]
fn the_untrained_brain_is_the_one_evolution_starts_from() {
    let r = Trainer::new("a", robot("walker"), rl_config(), vec![]).unwrap();
    let mut evo = rl_config();
    evo.learner = Learner::Evolution;
    let e = Trainer::new("a", robot("walker"), evo, vec![]).unwrap();
    assert_eq!(r.champion(), e.champion());
}

#[test]
fn a_cancelled_round_changes_nothing() {
    let mut t = Trainer::new("c", robot("rover"), rl_config(), vec![]).unwrap();
    run(&mut t, 1);
    let before = serde_json::to_string(&t.checkpoint()).unwrap();
    assert!(t.step(&AtomicBool::new(true)).is_none());
    assert_eq!(serde_json::to_string(&t.checkpoint()).unwrap(), before);
    assert_eq!(t.generation(), 1);
}

#[test]
fn statistics_follow_the_contract() {
    let mut cfg = rl_config();
    cfg.terrain.auto_curriculum = false;
    let mut t = Trainer::new("st", robot("rover"), cfg.clone(), vec![]).unwrap();
    let s = run(&mut t, 2);
    for g in &s {
        assert!(g.fitness_best >= g.fitness_median && g.fitness_median >= -1.0);
        assert!(g.fitness_best >= g.fitness_mean);
        assert!((0.0..=1.0).contains(&g.population_completion));
        assert!((0.0..=1.0).contains(&g.champion_completion));
        assert!(g.sim_steps > 0.0 && g.sim_secs > 0.0);
        assert_eq!(g.difficulty, 0.0);
        // 12 attempts and the champion on the 2 generated courses.
        assert_eq!(g.episodes, 14);
    }
    // The champion's score is the evaluation-free attempt score of the
    // brain without nudges: equal to a fresh trainer's champion at round 0.
    let mut evo = cfg;
    evo.learner = Learner::Evolution;
    evo.population = 8;
    let mut e = Trainer::new("st", robot("rover"), evo, vec![]).unwrap();
    let es = run(&mut e, 1);
    assert_eq!(es[0].champion_fitness, s[0].champion_fitness);
    assert_eq!(es[0].champion_completion, s[0].champion_completion);
}

#[test]
fn swarm_replays_are_the_champion_with_nudges() {
    let cfg = rl_config();
    let mut t = Trainer::new("sw", robot("rover"), cfg.clone(), vec![]).unwrap();
    run(&mut t, 1);
    let cp = t.checkpoint();
    let brain = cp.brain();
    let nudges = cp.nudges().unwrap();
    let course = preset_course("flat-run");
    let r = robot("rover");
    let req = ReplayRequest {
        replay_id: 1,
        run_id: "sw",
        generation: cp.generation(),
        robot: &r,
        brain: &brain,
        config: &cfg,
        sigma: 0.0,
        nudges: Some(&nudges),
        reference_scale: None,
        course: &course,
        body: None,
        who: ReplayWho::Swarm { count: 5 },
    };
    let d = replay(&req).unwrap();
    assert_eq!(d.header.robots.len(), 5);
    let champ = replay(&ReplayRequest { who: ReplayWho::Champion, ..req }).unwrap();
    assert_eq!(champ.header.robots[0].result, d.header.robots[0].result);
    let res: Vec<_> = d.header.robots.iter().map(|x| x.result).collect();
    assert!(res[1..].iter().any(|x| *x != res[0]), "nudges change what the robots do");
    // Reproducible.
    assert_eq!(replay(&req).unwrap(), d);
    // Zero nudges: everyone is the champion.
    let zero = vec![0.0; nudges.len()];
    let z = replay(&ReplayRequest { nudges: Some(&zero), ..req }).unwrap();
    assert!(z.header.robots.iter().all(|x| x.result == res[0]));
    // Bad nudges are refused.
    let short = vec![0.1; nudges.len() - 1];
    assert!(matches!(replay(&ReplayRequest { nudges: Some(&short), ..req }), Err(TrainError::BadRequest(_))));
    let nan = vec![f32::NAN; nudges.len()];
    assert!(matches!(replay(&ReplayRequest { nudges: Some(&nan), ..req }), Err(TrainError::BadRequest(_))));
}

#[test]
fn feedback_sums_to_the_attempt_score_without_gait_terms() {
    // With the gait and effort weights at 0 the divisor is 1 and the
    // feedback of an attempt adds up to FEEDBACK_SCALE × its attempt score.
    let r = robot("rover");
    let course = preset_course("flat-run");
    let brain = BrainSpec::default();
    let rbp = tobor_sim::RobotBlueprint::new(&r, &brain).unwrap();
    let cbp = tobor_sim::CourseBlueprint::new(&course).unwrap();
    let w = FitnessWeights {
        finish_bonus: 1.0,
        speed_bonus: 0.5,
        effort_penalty: 0.0,
        fall_penalty: 0.1,
        posture_penalty: 0.0,
        slip_penalty: 0.0,
        smoothness_penalty: 0.0,
    };
    for (drive, max_secs) in [(1.0f32, 60.0f32), (0.3, 3.0), (-0.5, 5.0)] {
        let opts = tobor_sim::EpisodeOptions {
            seed: 0,
            randomization: Randomization::NONE,
            max_secs,
            terminate: true,
        };
        let mut ep = tobor_sim::Episode::new(&rbp, &cbp, &opts);
        let mut fb = Feedback::new(&ep, w, max_secs);
        let actions = vec![drive; ep.n_outputs()];
        let mut total = 0.0f64;
        loop {
            let end = ep.step(&actions);
            total += fb.tick(&ep, end, &actions) as f64;
            if end.is_some() {
                break;
            }
        }
        let score = episode_fitness(&ep.result(), &w, max_secs) as f64;
        assert!(
            (total - FEEDBACK_SCALE as f64 * score).abs() < 1e-3,
            "drive {drive}: feedback {total} vs score {score} ({:?})",
            ep.result()
        );
        assert!((fb.terms.total() - score).abs() < 1e-4);
    }
    // With gait weights on, clumsy progress earns less but never below 0.
    let w2 = FitnessWeights {
        posture_penalty: 4.0,
        slip_penalty: 2.0,
        smoothness_penalty: 1.0,
        ..w
    };
    let opts = tobor_sim::EpisodeOptions {
        seed: 0,
        randomization: Randomization::NONE,
        max_secs: 5.0,
        terminate: true,
    };
    let mut ep = tobor_sim::Episode::new(&rbp, &cbp, &opts);
    let mut fb = Feedback::new(&ep, w2, 5.0);
    let mut t = 0;
    loop {
        // Jerky commands.
        let a = if t % 2 == 0 { 1.0 } else { -0.2 };
        t += 1;
        let cmd = vec![a; ep.n_outputs()];
        let end = ep.step(&cmd);
        assert!(fb.tick(&ep, end, &cmd) >= 0.0 || end == Some(EndReason::Fell));
        if end.is_some() {
            break;
        }
    }
    assert!(fb.terms.gait_loss > 0.0);
    assert!(fb.terms.progress > 0.0);
    assert!((fb.terms.progress + fb.terms.gait_loss - ep.result().progress as f64).abs() < 1e-4);
    // The diagnostic split of the loss adds up to it, and the raw progress
    // and progress-weighted divisor are consistent with it.
    let split: f64 = fb.terms.gait_split.iter().sum();
    assert!((split - fb.terms.gait_loss).abs() < 1e-9, "{split} vs {}", fb.terms.gait_loss);
    assert!(fb.terms.gait_split.iter().all(|&x| x >= 0.0));
    assert!((fb.terms.raw_progress - ep.result().progress as f64).abs() < 1e-4);
    assert!(fb.terms.weighted_divisor >= fb.terms.raw_progress);
}

#[test]
fn the_learner_is_validated() {
    let mut cfg = rl_config();
    cfg.body = Some(BodyTuning::default());
    assert!(matches!(Trainer::new("v", robot("rover"), cfg, vec![]), Err(TrainError::InvalidConfig(_))));
    let mut cfg = rl_config();
    if let Learner::Reinforcement { settings } = &mut cfg.learner {
        settings.attempts = 2;
    }
    assert!(matches!(Trainer::new("v", robot("rover"), cfg, vec![]), Err(TrainError::InvalidConfig(_))));
}

#[test]
fn the_rover_learns_to_drive() {
    // A short run on flat terrain: the brain without nudges gets further.
    let mut cfg = rl_config();
    cfg.terrain.auto_curriculum = false;
    cfg.max_episode_secs = 8.0;
    if let Learner::Reinforcement { settings } = &mut cfg.learner {
        settings.attempts = 32;
        settings.learning_rate = 1e-3;
        settings.epochs = 4;
    }
    let mut t = Trainer::new("learn", robot("rover"), cfg, vec![]).unwrap();
    let before = t.evaluate().validation.progress;
    run(&mut t, 15);
    let after = t.evaluate().validation.progress;
    assert!(after > before + 0.05, "progress {before} -> {after}");
}

#[test]
fn a_run_can_start_from_another_runs_champion() {
    let mut a = Trainer::new("src", robot("rover"), rl_config(), vec![]).unwrap();
    run(&mut a, 2);
    let cp = a.checkpoint();
    let mut b = Trainer::new("dst", robot("rover"), rl_config(), vec![]).unwrap();
    b.warm_start(&cp).unwrap();
    assert_eq!(b.champion(), a.champion());
    assert_eq!(b.nudges(), a.nudges());
    assert_eq!(b.generation(), 0);
    // Not after training, and not across learners onto another shape.
    run(&mut b, 1);
    assert!(b.warm_start(&cp).is_err());
    let mut small = rl_config();
    small.brain.hidden = vec![4];
    let mut c = Trainer::new("dst", robot("rover"), small, vec![]).unwrap();
    assert!(c.warm_start(&cp).is_err());
    // Evolution restarts around the given brain.
    let mut evo = rl_config();
    evo.learner = Learner::Evolution;
    evo.population = 8;
    let mut e = Trainer::new("evo", robot("rover"), evo, vec![]).unwrap();
    e.warm_start(&cp).unwrap();
    assert_eq!(e.champion(), a.champion());
}

#[test]
fn the_reward_experiment_is_off_by_default_and_kept_in_checkpoints() {
    use tobor_train::reinforce::RewardExperiment;
    let base = {
        let mut t = Trainer::new("x", robot("rover"), rl_config(), library()).unwrap();
        (run(&mut t, 3), untimed_checkpoint(&t))
    };
    // Explicitly off: identical, and the checkpoint does not mention it.
    let mut off = Trainer::new("x", robot("rover"), rl_config(), library()).unwrap();
    off.set_reward_experiment(RewardExperiment::default());
    assert_eq!((run(&mut off, 3), untimed_checkpoint(&off)), base);
    assert!(base.1.get("reward_experiment").is_none());
    // On: different rounds, kept in the checkpoint, and a restored run
    // continues exactly as an uninterrupted one.
    let e = RewardExperiment {
        speed_cap: Some(0.05),
        flat_finish: true,
        contact_slip: Some(0.1),
        flight_penalty: 0.05,
        excess_cost: 1.0,
        contact_slip_max: Some(10.0),
    };
    let mut on = Trainer::new("x", robot("rover"), rl_config(), library()).unwrap();
    on.set_reward_experiment(e);
    let first = run(&mut on, 2);
    assert_ne!(first, base.0[..2].to_vec());
    let cp = on.checkpoint();
    assert!(serde_json::to_value(&cp).unwrap().get("reward_experiment").is_some());
    let mut back = Trainer::restore(cp, library()).unwrap();
    assert_eq!(back.reward_experiment(), e);
    assert_eq!(run(&mut back, 2), run(&mut on, 2));
}

#[test]
fn the_speed_cap_and_flat_finish_change_the_feedback_as_documented() {
    use tobor_train::reinforce::RewardExperiment;
    let r = robot("rover");
    let course = preset_course("flat-run");
    let brain = BrainSpec::default();
    let rbp = tobor_sim::RobotBlueprint::new(&r, &brain).unwrap();
    let cbp = tobor_sim::CourseBlueprint::new(&course).unwrap();
    let w = FitnessWeights {
        finish_bonus: 1.0,
        speed_bonus: 0.5,
        effort_penalty: 0.0,
        fall_penalty: 0.1,
        posture_penalty: 0.0,
        slip_penalty: 0.0,
        smoothness_penalty: 0.0,
    };
    let opts = tobor_sim::EpisodeOptions {
        seed: 0,
        randomization: Randomization::NONE,
        max_secs: 60.0,
        terminate: true,
    };
    let cap = 0.05f32;
    let e = RewardExperiment {
        speed_cap: Some(cap),
        flat_finish: true,
        ..RewardExperiment::default()
    };
    let mut ep = tobor_sim::Episode::new(&rbp, &cbp, &opts);
    let mut fb = Feedback::with_experiment(&ep, w, 60.0, e, r.scale());
    let max_dp = cap as f64 * speed_ref(r.scale()) as f64 / 60.0 / ep.start_goal_distance() as f64;
    let actions = vec![1.0; ep.n_outputs()];
    let mut ticks = 0u32;
    loop {
        let before = fb.terms.progress;
        let end = ep.step(&actions);
        fb.tick(&ep, end, &actions);
        ticks += 1;
        assert!(fb.terms.progress - before <= max_dp + 1e-12);
        if end.is_some() {
            break;
        }
    }
    assert!(fb.terms.progress <= ticks as f64 * max_dp + 1e-9);
    if ep.result().reached {
        assert_eq!(fb.terms.finish_raw, 1.0, "no speed bonus with a flat finish");
    }
}

#[test]
fn the_excess_cost_and_the_slip_ceiling_change_the_feedback_as_documented() {
    use tobor_train::reinforce::{FEEDBACK_SCALE, RewardExperiment};
    let r = robot("rover");
    let course = preset_course("flat-run");
    let brain = BrainSpec::default();
    let rbp = tobor_sim::RobotBlueprint::new(&r, &brain).unwrap();
    let cbp = tobor_sim::CourseBlueprint::new(&course).unwrap();
    let w = FitnessWeights {
        finish_bonus: 1.0,
        speed_bonus: 0.5,
        effort_penalty: 0.0,
        fall_penalty: 0.1,
        posture_penalty: 0.0,
        slip_penalty: 1.0,
        smoothness_penalty: 0.0,
    };
    let opts = tobor_sim::EpisodeOptions {
        seed: 0,
        randomization: Randomization::NONE,
        max_secs: 20.0,
        terminate: true,
    };
    let cap = 0.05f32;
    // One attempt: the feedback of every tick with that tick's progress.
    let attempt = |e: RewardExperiment| {
        let mut ep = tobor_sim::Episode::new(&rbp, &cbp, &opts);
        let mut fb = Feedback::with_experiment(&ep, w, 20.0, e, r.scale());
        let actions = vec![1.0; ep.n_outputs()];
        let mut out = Vec::new();
        let mut p = ep.progress();
        loop {
            let end = ep.step(&actions);
            let f = fb.tick(&ep, end, &actions);
            out.push((f, (ep.progress() - p).max(0.0) as f64));
            p = ep.progress();
            if end.is_some() {
                break;
            }
        }
        (out, fb.terms, ep.start_goal_distance())
    };
    let capped = RewardExperiment {
        speed_cap: Some(cap),
        flat_finish: true,
        contact_slip: Some(0.01),
        ..RewardExperiment::default()
    };
    let (a, ta, dist) = attempt(capped);
    let (b, tb, _) = attempt(RewardExperiment {
        excess_cost: 1.0,
        ..capped
    });
    assert_eq!(a.len(), b.len());
    let max_dp = cap as f64 * speed_ref(r.scale()) as f64 / 60.0 / dist as f64;
    let mut excess = 0.0;
    for ((fa, dp), (fb, _)) in a.iter().zip(&b) {
        let x = (dp - max_dp).max(0.0);
        excess += x;
        // The cost is the excess itself (before the feedback scale).
        assert!(((fa - fb) as f64 - x * FEEDBACK_SCALE as f64).abs() < 1e-4);
    }
    assert!(excess > 0.0, "full throttle exceeds the cap");
    assert!((tb.excess - excess).abs() < 1e-6);
    assert_eq!(ta.excess, 0.0);
    // Without the ceiling at 1 the slip term costs at least as much.
    let (_, tc, _) = attempt(RewardExperiment {
        contact_slip_max: Some(1e9),
        ..capped
    });
    assert!(tc.gait_split[1] >= ta.gait_split[1] - 1e-12);
    assert!(tc.progress <= ta.progress + 1e-12);
}
