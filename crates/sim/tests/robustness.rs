//! Physics robustness: no tunnelling, no energy blow-ups, stable standing,
//! graceful handling of extreme input.

mod common;
use common::*;
use tobor_model::*;
use tobor_sim::*;

/// Lowest point of the whole robot from its transforms.
fn robot_lowest_y(spec: &RobotSpec, tf: &[f32]) -> f32 {
    spec.parts
        .iter()
        .enumerate()
        .map(|(i, p)| part_lowest_y(&p.shape, tf[3 * i], tf[3 * i + 1], tf[3 * i + 2]))
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn rover_flat_out_into_a_ledge_does_not_tunnel() {
    // A 1 m wall: far too tall for 0.25 m wheels.
    let cs = CourseSpec {
        movers: Vec::new(),
        id: "wall".into(),
        name: "wall".into(),
        terrain: vec![Polyline {
            points: vec![
                Vec2::new(-10.0, 0.0),
                Vec2::new(3.0, 0.0),
                Vec2::new(3.0, 1.0),
                Vec2::new(20.0, 1.0),
            ],
        }],
        start: Vec2::new(0.0, 0.0),
        goal: Vec2::new(15.0, 1.0),
        goal_radius: 0.5,
        role: CourseRole::Train,
    };
    let spec = robot("rover");
    let b = rb(&spec);
    let c = cb(&cs);
    for strength in [0.0, 0.5] {
        let o = EpisodeOptions {
            randomization: Randomization {
                motor_strength: strength,
                friction: 0.0,
                sensor_noise: 0.0,
            },
            ..playground(10.0)
        };
        let mut tf = vec![0.0; 3 * b.n_parts()];
        let mut max_x = f32::MIN;
        let r = run_episode_with(&b, &c, &o, &mut Constant(vec![1.0, 1.0]), &mut |ep, _, _| {
            ep.write_transforms(&mut tf);
            for (i, p) in spec.parts.iter().enumerate() {
                let bb = p.shape.bounds();
                for q in [bb.min, bb.max, p.shape.center()] {
                    max_x = max_x.max(to_world(&tf, i, q).x);
                }
            }
            assert!(ep.core_position().y < 1.0 + 0.6, "climbed the wall: {:?}", ep.core_position());
        });
        // Nothing passes the wall face (corner points of the bounding boxes
        // may stick out past the rounded wheels, so allow the wheel radius).
        assert!(max_x < 3.0 + 0.3, "max_x {max_x}");
        assert!(r.final_x < 3.0, "{r:?}");
    }
}

#[test]
fn rover_flat_out_into_a_thin_wall_does_not_tunnel() {
    // A free-standing thin wall (a single vertical segment).
    let cs = CourseSpec {
        movers: Vec::new(),
        id: "thin".into(),
        name: "thin".into(),
        terrain: vec![
            Polyline {
                points: vec![Vec2::new(-10.0, 0.0), Vec2::new(20.0, 0.0)],
            },
            Polyline {
                points: vec![Vec2::new(3.0, 0.0), Vec2::new(3.0, 2.0)],
            },
        ],
        start: Vec2::new(0.0, 0.0),
        goal: Vec2::new(15.0, 0.0),
        goal_radius: 0.5,
        role: CourseRole::Train,
    };
    let b = rb(&robot("rover"));
    let c = cb(&cs);
    let r = run_episode(&b, &c, &playground(8.0), &mut Constant(vec![1.0, 1.0]));
    assert!(r.final_x < 3.0, "{r:?}");
}

#[test]
fn robots_dropped_from_height_land_on_the_terrain() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let b = rb(&spec);
        for height in [5.0f32, 30.0] {
            // Start high above a flat floor at y = 0.
            let c = cb(&flat_course(-50.0, 50.0, 0.0, height, 40.0));
            let mut tf = vec![0.0; 3 * b.n_parts()];
            let mut lowest = f32::INFINITY;
            let r = run_episode_with(
                &b,
                &c,
                &playground(5.0),
                &mut Constant(rest_actions(&spec)),
                &mut |ep, _, _| {
                    ep.write_transforms(&mut tf);
                    lowest = lowest.min(robot_lowest_y(&spec, &tf));
                },
            );
            assert!(
                lowest > -0.05,
                "{name} from {height} m penetrated to {lowest}: {r:?}"
            );
            // And it ends up resting on the floor, not below it.
            ep_rests_on_floor(&spec, &tf, &name);
        }
    }
}

fn ep_rests_on_floor(spec: &RobotSpec, tf: &[f32], name: &str) {
    let low = robot_lowest_y(spec, tf);
    assert!(low > -0.03 && low < 0.1, "{name} resting at {low}");
}

#[test]
fn thin_fast_stick_does_not_tunnel() {
    // A thin (2 cm) stick dropped from 40 m (≈ 28 m/s at impact), flat and tilted.
    for angle in [0.0f32, 0.7] {
        let (s, c) = angle.sin_cos();
        let spec: RobotSpec = serde_json::from_str(&format!(
            r#"{{
            "id": "stick", "name": "stick", "core": 1,
            "parts": [
              {{ "id": 1, "shape": {{ "type": "capsule", "a": {{ "x": 0.0, "y": 0.0 }}, "b": {{ "x": {}, "y": {} }}, "radius": 0.01 }}, "density": 100, "friction": 1.0, "fragile": false }}
            ],
            "joints": [], "sensors": []
        }}"#,
            0.6 * c,
            0.6 * s
        ))
        .unwrap();
        let b = rb(&spec);
        let course = cb(&flat_course(-50.0, 50.0, 0.0, 40.0, 40.0));
        let mut tf = vec![0.0; 3];
        let mut lowest = f32::INFINITY;
        run_episode_with(&b, &course, &playground(5.0), &mut Constant(vec![]), &mut |ep, _, _| {
            ep.write_transforms(&mut tf);
            lowest = lowest.min(robot_lowest_y(&spec, &tf));
        });
        assert!(lowest > -0.04, "angle {angle}: penetrated to {lowest}");
        assert!(robot_lowest_y(&spec, &tf) > -0.02);
    }
}

#[test]
fn servo_pushing_a_limb_into_the_ground_does_not_tunnel() {
    // Strong, fast servos slam the biped's legs around; no part may end up
    // under the floor.
    let mut spec = robot("biped");
    for j in &mut spec.joints {
        j.motor = MotorSpec::Servo {
            max_torque: 2000.0,
            max_speed: 40.0,
        };
    }
    let b = rb(&spec);
    let c = cb(&course("flat-run"));
    for seed in 0..6 {
        let mut tf = vec![0.0; 3 * b.n_parts()];
        let mut lowest = f32::INFINITY;
        run_episode_with(&b, &c, &playground(6.0), &mut RandomPolicy::new(seed, 5), &mut |ep, _, _| {
            ep.write_transforms(&mut tf);
            lowest = lowest.min(robot_lowest_y(&spec, &tf));
        });
        assert!(lowest > -0.05, "seed {seed}: {lowest}");
    }
}

#[test]
fn presets_hold_their_rest_pose_without_jitter() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let b = rb(&spec);
        let c = cb(&course("flat-run"));
        let rest = rest_actions(&spec);
        let mut ep = Episode::new(&b, &c, &playground(20.0));
        let mut obs = vec![0.0; b.layout().n_inputs()];
        let mut tf = vec![0.0; 3 * b.n_parts()];
        for _ in 0..60 {
            ep.step(&rest);
        }
        let p1 = ep.core_position();
        let mut max_speed = 0.0f32;
        for _ in 0..(10 * 60) {
            ep.step(&rest);
            ep.observe(&mut obs);
            max_speed = max_speed.max(obs[3].abs()).max(obs[4].abs()).max(obs[2].abs());
        }
        let p2 = ep.core_position();
        ep.write_transforms(&mut tf);
        let core = spec.part_index(spec.core).unwrap();
        assert!(tf[3 * core + 2].abs() < 0.02, "{name} tilted {}", tf[3 * core + 2]);
        assert!(p1.distance(p2) < 0.01, "{name} drifted {p1:?} → {p2:?}");
        assert!(max_speed < 0.02, "{name} jitters: {max_speed}");
        for (k, j) in spec.joints.iter().enumerate() {
            if matches!(j.motor, MotorSpec::Servo { .. }) {
                assert!(ep.joint_angles()[k].abs() < 0.03, "{name} joint {} sags", j.id);
            }
        }
    }
}

#[test]
fn neutral_actions_never_blow_up() {
    // All-zero actions (which, for servos, means "hold the rest pose") for
    // 20 s on every preset course: finite, slow, never out of bounds.
    for name in all_robot_names() {
        let spec = robot(&name);
        let b = rb(&spec);
        for cname in ["flat-run", "ledges", "rolling-hills", "westward"] {
            let c = cb(&course(cname));
            let zero = vec![0.0; b.layout().n_outputs()];
            let mut ep = Episode::new(&b, &c, &playground(20.0));
            for t in 0..(20 * 60) {
                ep.step(&zero);
                if t > 5 * 60 {
                    let mut obs = vec![0.0; b.layout().n_inputs()];
                    ep.observe(&mut obs);
                    let speed = obs[3].hypot(obs[4]);
                    assert!(speed < 0.5, "{name} on {cname} at {t}: speed {speed}");
                }
            }
            assert!(!ep.faulted());
            let p = ep.core_position();
            assert!(p.x.abs() < 3.0 && p.y > -0.5 && p.y < 3.0, "{name} on {cname}: {p:?}");
        }
    }
}

#[test]
fn random_flailing_stays_finite_with_all_presets() {
    let opts = EpisodeOptions {
        randomization: TrainConfig::default().randomization,
        ..playground(15.0)
    };
    for name in all_robot_names() {
        let spec = robot(&name);
        let b = rb(&spec);
        for cname in ["ledges", "rolling-hills"] {
            let c = cb(&course(cname));
            for seed in 0..4 {
                let mut tf = vec![0.0; 3 * b.n_parts()];
                let mut max_v = 0.0f32;
                run_episode_with(&b, &c, &EpisodeOptions { seed, ..opts }, &mut RandomPolicy::new(seed, 3), &mut |ep, obs, _| {
                    ep.write_transforms(&mut tf);
                    assert!(tf.iter().all(|v| v.is_finite()));
                    max_v = max_v.max(obs[3].hypot(obs[4]) * speed_ref(b.scale()));
                    assert!(!ep.faulted(), "{name}");
                });
                // Flailing limbs can fling the robot, but not to absurd speeds.
                assert!(max_v < 15.0, "{name} on {cname} seed {seed}: {max_v} m/s");
            }
        }
    }
}

#[test]
fn extreme_specs_do_not_panic_or_produce_nans() {
    // Maximal torque and speed on tiny, light parts.
    let spec: RobotSpec = serde_json::from_str(
        r#"{
        "id": "x", "name": "x", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "circle", "center": { "x": 0.0, "y": 0.2 }, "radius": 0.02 }, "density": 1, "friction": 4, "fragile": false },
          { "id": 2, "shape": { "type": "capsule", "a": { "x": 0.0, "y": 0.2 }, "b": { "x": 5.0, "y": 0.2 }, "radius": 0.01 }, "density": 2000, "friction": 0, "fragile": false },
          { "id": 3, "shape": { "type": "circle", "center": { "x": 5.0, "y": 0.2 }, "radius": 0.15 }, "density": 1, "friction": 4, "fragile": false }
        ],
        "joints": [
          { "id": 1, "a": 1, "b": 2, "anchor": { "x": 0.0, "y": 0.2 }, "limits": { "min": -6.0, "max": 6.0 }, "motor": { "type": "servo", "max_torque": 20000, "max_speed": 60 } },
          { "id": 2, "a": 2, "b": 3, "anchor": { "x": 5.0, "y": 0.2 }, "limits": null, "motor": { "type": "spin", "max_torque": 20000, "max_speed": 60 } }
        ],
        "sensors": [ { "type": "rangefinder", "id": 1, "part": 1, "origin": { "x": 0.0, "y": 0.2 }, "angle": -1.0, "range": 30 } ]
    }"#,
    )
    .unwrap();
    let b = rb(&spec);
    let c = cb(&course("rolling-hills"));
    for seed in 0..4 {
        let r = run_episode_with(&b, &c, &EpisodeOptions { seed, ..opts(10.0) }, &mut RandomPolicy::new(seed, 2), &mut |ep, obs, _| {
            assert!(obs.iter().all(|v| v.is_finite()));
            let mut tf = vec![0.0; 9];
            ep.write_transforms(&mut tf);
            assert!(tf.iter().all(|v| v.is_finite()));
        });
        assert!(r.final_x.is_finite() && r.progress.is_finite() && r.effort.is_finite());
    }
}

#[test]
fn reference_scale_is_given_or_taken_from_the_spec() {
    let spec = robot("biped");
    let brain = BrainSpec::default();
    let own = RobotBlueprint::new(&spec, &brain).unwrap();
    assert_eq!(own.scale(), spec.scale());
    let same = RobotBlueprint::with_reference_scale(&spec, &brain, spec.scale()).unwrap();
    let other = RobotBlueprint::with_reference_scale(&spec, &brain, 2.0 * spec.scale()).unwrap();
    assert_eq!(other.scale(), 2.0 * spec.scale());
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(RobotBlueprint::with_reference_scale(&spec, &brain, bad).is_err());
    }
    // The same scale simulates identically; another one changes the
    // observations that are measured in robot scales.
    let c = cb(&flat_course(-5.0, 30.0, 0.0, 0.0, 20.0));
    let o = opts(2.0);
    let obs = |b: &RobotBlueprint| {
        let mut ep = Episode::new(b, &c, &o);
        let mut v = vec![0.0; ep.n_inputs()];
        ep.observe(&mut v);
        v
    };
    assert_eq!(obs(&own), obs(&same));
    assert_ne!(obs(&own), obs(&other));
}
