//! The backend seam: what must be identical whichever backend is compiled
//! in (`cargo test -p tobor-sim` and `cargo test -p tobor-sim
//! --no-default-features --features backend-physics` both run this file
//! against the same golden values).

mod common;
use common::*;
use tobor_model::*;
use tobor_sim::*;

#[test]
fn backend_identity_and_step_accounting() {
    match BACKEND {
        "rapier" => assert_eq!(PHYSICS_STEPS_PER_TICK, 2),
        "physics" => assert_eq!(PHYSICS_STEPS_PER_TICK, 1),
        other => panic!("unknown backend {other}"),
    }
    let b = rb(&robot("biped"));
    let c = cb(&course("flat-run"));
    let mut ep = Episode::new(&b, &c, &playground(10.0));
    for _ in 0..37 {
        ep.step(&[0.0; 4]);
    }
    assert_eq!(ep.physics_steps(), 37 * PHYSICS_STEPS_PER_TICK as u64);
}

#[test]
fn only_the_physics_backend_simulates_moving_parts() {
    let spec = course("moving-parts");
    match BACKEND {
        "rapier" => {
            let Err(SimError::InvalidCourse(issues)) = CourseBlueprint::new(&spec) else {
                panic!("the Rapier backend must refuse moving parts");
            };
            assert!(issues[0].message.contains("moving parts"), "{issues:?}");
            let mut fixed = spec.clone();
            fixed.movers.clear();
            assert!(CourseBlueprint::new(&fixed).is_ok());
        }
        _ => assert_eq!(cb(&spec).n_movers(), 4),
    }
}

#[test]
fn randomisation_draws_do_not_depend_on_the_backend() {
    let b = rb(&robot("dog"));
    let c = cb(&course("flat-run"));
    let o = EpisodeOptions {
        seed: 42,
        randomization: TrainConfig::default().randomization,
        ..opts(10.0)
    };
    let ep = Episode::new(&b, &c, &o);
    let got: Vec<String> = ep.motor_strength_scales().iter().map(|s| format!("{s:.6}")).collect();
    let golden = GOLDEN_SCALES;
    assert_eq!(got.join(" "), golden);
}

#[test]
fn spawn_observation_does_not_depend_on_the_backend() {
    // Before any step the robot sits exactly where the shared spawn rule put
    // it, so every input (incl. rangefinders against the same thick terrain
    // and sensor noise) must agree across backends.
    let b = rb(&robot("biped"));
    let c = cb(&course("rolling-hills"));
    let o = EpisodeOptions {
        seed: 3,
        randomization: TrainConfig::default().randomization,
        ..opts(10.0)
    };
    let mut ep = Episode::new(&b, &c, &o);
    let mut obs = vec![0.0; ep.n_inputs()];
    ep.observe(&mut obs);
    let golden: Vec<f32> = GOLDEN_OBS.split_whitespace().map(|s| s.parse().unwrap()).collect();
    assert_eq!(obs.len(), golden.len());
    for (i, (a, g)) in obs.iter().zip(&golden).enumerate() {
        assert!((a - g).abs() < 1e-5, "input {i}: {a} vs golden {g}");
    }
    let mut tf = vec![0.0; 3 * b.n_parts()];
    ep.write_transforms(&mut tf);
    let first = tf[0..2].to_vec();
    assert!(tf.chunks(3).all(|t| t[0] == first[0] && t[1] == first[1] && t[2] == 0.0));
}

const GOLDEN_SCALES: &str = "1.011878 0.914682 0.945534 0.957702 0.948222 1.094437 1.074792 1.085885";
const GOLDEN_OBS: &str = "-0.0059420 0.9857589 -0.0134751 -0.0147921 -0.0140661 0.9968020 -0.0193599 0.7762418 0.0088957 1.0027828 -0.0040413 0.0156495 -0.0131936 0.0001325 -0.0086806 0.0079987 0.0035019 -0.0053482 0.2863983 0.5447325 0.5924747 0.0155253 0.0029040";
