//! Determinism and isolation: an episode is a pure function of
//! (robot, course, options, actions), alone, repeated or concurrent.

mod common;
use common::*;
use rayon::prelude::*;
use tobor_model::*;
use tobor_sim::*;

#[test]
fn repeated_runs_are_bit_identical() {
    for name in all_robot_names() {
        let b = rb(&robot(&name));
        let c = cb(&course("rolling-hills"));
        let o = EpisodeOptions {
            seed: 99,
            randomization: TrainConfig::default().randomization,
            max_secs: 6.0,
            terminate: false,
        };
        let first = trajectory_hash(&b, &c, &o, &mut RandomPolicy::new(1, 7));
        for _ in 0..3 {
            let again = trajectory_hash(&b, &c, &o, &mut RandomPolicy::new(1, 7));
            assert_eq!(first.1, again.1, "{name}");
            assert_eq!(format!("{:?}", first.0), format!("{:?}", again.0));
        }
        // Rebuilding the blueprints does not change anything either.
        let b2 = rb(&robot(&name));
        let c2 = cb(&course("rolling-hills"));
        assert_eq!(first.1, trajectory_hash(&b2, &c2, &o, &mut RandomPolicy::new(1, 7)).1);
    }
}

#[test]
fn concurrent_runs_match_serial_runs() {
    let robots: Vec<RobotBlueprint> = all_robot_names().iter().map(|n| rb(&robot(n))).collect();
    let courses: Vec<CourseBlueprint> = ["flat-run", "ledges", "rolling-hills", "westward"]
        .iter()
        .map(|n| cb(&course(n)))
        .collect();
    let jobs: Vec<(usize, usize, u64)> = (0..400u64)
        .map(|i| ((i as usize) % robots.len(), (i as usize / 3) % courses.len(), i))
        .collect();
    let run = |&(r, c, seed): &(usize, usize, u64)| {
        let o = EpisodeOptions {
            seed,
            randomization: TrainConfig::default().randomization,
            max_secs: 4.0,
            terminate: true,
        };
        trajectory_hash(&robots[r], &courses[c], &o, &mut RandomPolicy::new(seed, 5))
    };
    let serial: Vec<_> = jobs.iter().map(run).collect();
    // Several parallel passes, in different orders, on a busy pool.
    for pass in 0..3 {
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        if pass == 1 {
            order.reverse();
        }
        let par: Vec<(usize, (EpisodeResult, u64))> = order
            .par_iter()
            .map(|&i| (i, run(&jobs[i])))
            .collect();
        for (i, res) in par {
            assert_eq!(serial[i].1, res.1, "job {i} differs in pass {pass}");
            assert_eq!(
                format!("{:?}", serial[i].0),
                format!("{:?}", res.0),
                "job {i} result differs"
            );
        }
    }
}

#[test]
fn interleaved_episodes_on_one_thread_do_not_interfere() {
    let b = rb(&robot("biped"));
    let c = cb(&course("ledges"));
    let o = EpisodeOptions {
        seed: 5,
        randomization: TrainConfig::default().randomization,
        ..playground(3.0)
    };
    let solo = trajectory_hash(&b, &c, &o, &mut RandomPolicy::new(2, 4)).0;
    let mut eps: Vec<Episode> = (0..5).map(|_| Episode::new(&b, &c, &o)).collect();
    let mut pols: Vec<RandomPolicy> = (0..5).map(|i| RandomPolicy::new(if i == 2 { 2 } else { 40 + i }, 4)).collect();
    for p in &mut pols {
        p.reset();
    }
    let mut obs = vec![0.0; b.layout().n_inputs()];
    let mut act = vec![0.0; b.layout().n_outputs()];
    for _ in 0..180 {
        for (ep, p) in eps.iter_mut().zip(&mut pols) {
            ep.observe(&mut obs);
            p.act(&obs, &mut act);
            ep.step(&act);
        }
    }
    assert_eq!(format!("{:?}", eps[2].result()), format!("{solo:?}"));
}

#[test]
fn seed_is_irrelevant_without_randomization() {
    for name in ["rover", "biped", "dog"] {
        let b = rb(&robot(name));
        let c = cb(&course("rolling-hills"));
        let o = |seed| EpisodeOptions {
            seed,
            randomization: Randomization::NONE,
            max_secs: 5.0,
            terminate: false,
        };
        let a = trajectory_hash(&b, &c, &o(1), &mut RandomPolicy::new(3, 6));
        let z = trajectory_hash(&b, &c, &o(123_456_789), &mut RandomPolicy::new(3, 6));
        assert_eq!(a.1, z.1, "{name}");
    }
}

#[test]
fn randomization_varies_with_seed_and_is_reproducible() {
    let b = rb(&robot("biped"));
    let c = cb(&course("rolling-hills"));
    let o = |seed, rz| EpisodeOptions {
        seed,
        randomization: rz,
        max_secs: 4.0,
        terminate: false,
    };
    let full = TrainConfig::default().randomization;
    let a = trajectory_hash(&b, &c, &o(1, full), &mut RandomPolicy::new(3, 6));
    let a2 = trajectory_hash(&b, &c, &o(1, full), &mut RandomPolicy::new(3, 6));
    let z = trajectory_hash(&b, &c, &o(2, full), &mut RandomPolicy::new(3, 6));
    let none = trajectory_hash(&b, &c, &o(1, Randomization::NONE), &mut RandomPolicy::new(3, 6));
    assert_eq!(a.1, a2.1);
    assert_ne!(a.1, z.1);
    assert_ne!(a.1, none.1);

    // Each kind of randomization acts on its own.
    for rz in [
        Randomization { motor_strength: 0.3, ..Randomization::NONE },
        Randomization { friction: 0.3, ..Randomization::NONE },
        Randomization { sensor_noise: 0.1, ..Randomization::NONE },
    ] {
        let h1 = trajectory_hash(&b, &c, &o(1, rz), &mut RandomPolicy::new(3, 6)).1;
        let h2 = trajectory_hash(&b, &c, &o(2, rz), &mut RandomPolicy::new(3, 6)).1;
        assert_ne!(h1, h2, "{rz:?}");
        assert_ne!(h1, none.1, "{rz:?}");
    }
}

#[test]
fn motor_strength_scales_stay_within_bounds() {
    let b = rb(&robot("dog"));
    let c = cb(&course("flat-run"));
    let mut seen_lo = false;
    let mut seen_hi = false;
    for seed in 0..64 {
        let o = EpisodeOptions {
            seed,
            randomization: Randomization { motor_strength: 0.2, ..Randomization::NONE },
            ..opts(1.0)
        };
        let ep = Episode::new(&b, &c, &o);
        for &s in ep.motor_strength_scales() {
            assert!((0.8..=1.2).contains(&s), "{s}");
            seen_lo |= s < 0.85;
            seen_hi |= s > 1.15;
        }
    }
    assert!(seen_lo && seen_hi);
}

#[test]
fn sensor_noise_is_bounded() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let noisy = EpisodeOptions {
        randomization: Randomization { sensor_noise: 0.05, ..Randomization::NONE },
        ..opts(5.0)
    };
    let mut clean_ep = Episode::new(&b, &c, &opts(5.0));
    let mut noisy_ep = Episode::new(&b, &c, &noisy);
    let n = b.layout().n_inputs();
    let (mut o1, mut o2) = (vec![0.0; n], vec![0.0; n]);
    let mut max_diff = 0.0f32;
    for _ in 0..60 {
        clean_ep.step(&[0.5, 0.5]);
        noisy_ep.step(&[0.5, 0.5]);
        clean_ep.observe(&mut o1);
        noisy_ep.observe(&mut o2);
        for (a, b) in o1.iter().zip(&o2) {
            max_diff = max_diff.max((a - b).abs());
        }
    }
    assert!(max_diff > 0.01 && max_diff <= 0.05 + 1e-6, "{max_diff}");
}
