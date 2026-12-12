//! Episode semantics: blueprints, spawn, observations, motors, sensors, goal,
//! termination, mirroring, effort.

mod common;
use common::*;
use tobor_model::*;
use tobor_sim::*;

#[test]
fn blueprints_reject_invalid_specs() {
    let mut r = robot("rover");
    r.core = 99;
    assert!(matches!(
        RobotBlueprint::new(&r, &BrainSpec::default()),
        Err(SimError::InvalidRobot(_))
    ));
    let bad_brain = BrainSpec {
        hidden: vec![],
        clock_hz: f32::NAN,
    };
    assert!(matches!(
        RobotBlueprint::new(&robot("rover"), &bad_brain),
        Err(SimError::InvalidBrain(_))
    ));

    let mut c = course("flat-run");
    c.terrain.clear();
    let err = CourseBlueprint::new(&c).unwrap_err();
    assert!(matches!(err, SimError::InvalidCourse(_)));
    assert!(err.to_string().contains("no terrain"), "{err}");

    let mut c = course("flat-run");
    c.terrain[0].points = vec![Vec2::new(1.0, 0.0), Vec2::new(1.0, 0.0)];
    assert!(matches!(
        CourseBlueprint::new(&c),
        Err(SimError::InvalidCourse(_))
    ));

    // Three points that are one: the last two are more than the merging
    // distance from each other, but each is within it of the first.
    let mut c = course("flat-run");
    c.terrain[0].points = vec![Vec2::new(0.0, 0.0), Vec2::new(6e-6, 0.0), Vec2::new(-5e-6, 0.0)];
    assert!(!has_errors(&validate_course(&c)), "{:?}", validate_course(&c));
    let err = CourseBlueprint::new(&c).unwrap_err();
    assert!(matches!(err, SimError::InvalidCourse(_)));
    assert!(err.to_string().contains("no segment of non-zero length"), "{err}");
    // The same three with a real segment in another line are fine.
    c.terrain.push(Polyline {
        points: vec![Vec2::new(-5.0, 0.0), Vec2::new(60.0, 0.0)],
    });
    assert!(CourseBlueprint::new(&c).is_ok());
}

#[test]
fn blueprints_are_send_sync_and_episode_is_send() {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send>() {}
    send_sync::<RobotBlueprint>();
    send_sync::<CourseBlueprint>();
    send::<Episode>();
}

#[test]
fn blueprint_accessors() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let b = rb(&spec);
        assert_eq!(b.spec(), &spec);
        assert_eq!(b.layout(), &io_layout(&spec, &BrainSpec::default()));
        assert_eq!(b.n_parts(), spec.parts.len());
        assert_eq!(b.scale(), spec.scale());
    }
    let c = course("westward");
    let b = cb(&c);
    assert_eq!(b.spec(), &c);
    assert!(b.mirrored());
    assert!(!cb(&course("flat-run")).mirrored());
}

#[test]
fn spawn_places_bounding_box_on_start() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let b = rb(&spec);
        for cname in ["flat-run", "ledges", "westward"] {
            let c = cb(&course(cname));
            let ep = Episode::new(&b, &c, &opts(10.0));
            let mut tf = vec![0.0; 3 * b.n_parts()];
            ep.write_transforms(&mut tf);
            let mut bb = Aabb::EMPTY;
            for (i, p) in spec.parts.iter().enumerate() {
                assert_eq!(tf[3 * i + 2], 0.0, "rest angle is 0");
                let pb = p.shape.bounds();
                bb.include(to_world(&tf, i, pb.min));
                bb.include(to_world(&tf, i, pb.max));
            }
            let start = c.canonical_start();
            assert!((bb.center().x - start.x).abs() < 1e-4, "{name} on {cname}: {bb:?}");
            assert!(
                (bb.min.y - (start.y + SPAWN_CLEARANCE)).abs() < 1e-4,
                "{name} on {cname}: {bb:?}"
            );
            // Bottom of the robot is above the thickened terrain surface.
            assert!(bb.min.y > start.y + TERRAIN_RADIUS);
        }
    }
}

#[test]
fn transforms_follow_the_protocol_convention() {
    // Joint anchors are shared design-space points: transforming the anchor
    // with either part's transform must give (nearly) the same world point.
    let spec = robot("biped");
    let b = rb(&spec);
    let c = cb(&course("flat-run"));
    let mut ep = Episode::new(&b, &c, &playground(10.0));
    let mut pol = RandomPolicy::new(3, 12);
    pol.reset();
    let mut obs = vec![0.0; b.layout().n_inputs()];
    let mut act = vec![0.0; b.layout().n_outputs()];
    let mut tf = vec![0.0; 3 * b.n_parts()];
    let mut moved = false;
    for _ in 0..240 {
        ep.observe(&mut obs);
        pol.act(&obs, &mut act);
        ep.step(&act);
        ep.write_transforms(&mut tf);
        for j in &spec.joints {
            let ia = spec.part_index(j.a).unwrap();
            let ib = spec.part_index(j.b).unwrap();
            let pa = to_world(&tf, ia, j.anchor);
            let pb = to_world(&tf, ib, j.anchor);
            // Rapier's softened joints stretch more under flailing (the crate
            // docs: under ~2 cm); tobor-physics stays under 1 cm.
            let tol = if tobor_sim::BACKEND == "rapier" { 0.02 } else { 0.01 };
            assert!(pa.distance(pb) < tol, "joint {} drifted {}", j.id, pa.distance(pb));
            // Transform angle difference = joint angle (mod 2π).
            let rel = tf[3 * ib + 2] - tf[3 * ia + 2];
            let ja = ep.joint_angles()[spec.joints.iter().position(|x| x.id == j.id).unwrap()];
            let d = (rel - ja).rem_euclid(std::f32::consts::TAU);
            assert!(d < 1e-3 || d > std::f32::consts::TAU - 1e-3, "{rel} vs {ja}");
        }
        moved |= tf.iter().skip(2).step_by(3).any(|a| a.abs() > 0.2);
    }
    assert!(moved, "random actions should move the parts");
}

#[test]
fn observation_vector_shape_and_values_at_spawn() {
    for name in all_robot_names() {
        let spec = robot(&name);
        for brain in [
            BrainSpec::default(),
            BrainSpec {
                hidden: vec![],
                clock_hz: 0.0,
            },
        ] {
            let b = RobotBlueprint::new(&spec, &brain).unwrap();
            let layout = b.layout().clone();
            let c = cb(&course("flat-run"));
            let mut ep = Episode::new(&b, &c, &opts(10.0));
            assert_eq!(ep.n_inputs(), layout.n_inputs());
            assert_eq!(ep.n_outputs(), layout.n_outputs());
            let mut obs = vec![f32::NAN; layout.n_inputs()];
            ep.observe(&mut obs);
            let get = |group: IoGroup, n: &str| {
                obs[layout
                    .inputs
                    .iter()
                    .position(|l| l.group == group && l.name == n)
                    .unwrap()]
            };
            assert_eq!(get(IoGroup::Core, "tilt_sin"), 0.0);
            assert_eq!(get(IoGroup::Core, "tilt_cos"), 1.0);
            assert_eq!(get(IoGroup::Core, "spin"), 0.0);
            assert_eq!(get(IoGroup::Core, "vel_x"), 0.0);
            assert!(get(IoGroup::Goal, "goal_dx") > 0.99);
            let gd = get(IoGroup::Goal, "goal_dist");
            let expect = (25.0f32 / (GOAL_DIST_SCALES * spec.scale())).min(1.0);
            assert!((gd - expect).abs() < 0.06, "{name}: {gd} vs {expect}");
            if brain.clock_hz > 0.0 {
                assert_eq!(get(IoGroup::Clock, "clock_sin"), 0.0);
                assert_eq!(get(IoGroup::Clock, "clock_cos"), 1.0);
            }
            for (i, l) in layout.inputs.iter().enumerate() {
                match (l.group, l.name.as_str()) {
                    (IoGroup::Joint, "angle") => {
                        let j = spec.joint(l.target.unwrap()).unwrap();
                        assert!(j.limits.is_some());
                        // The rest pose observes as 0 (`AngleLimits::normalize`).
                        assert!(obs[i].abs() < 1e-6);
                    }
                    (IoGroup::Joint, "sin") => assert_eq!(obs[i], 0.0),
                    (IoGroup::Joint, "cos") => assert_eq!(obs[i], 1.0),
                    (IoGroup::Joint, "speed") => assert_eq!(obs[i], 0.0),
                    (IoGroup::Contact, _) => assert_eq!(obs[i], 0.0, "no contact before any step"),
                    (IoGroup::Rangefinder, _) => assert!((0.0..=1.0).contains(&obs[i])),
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn observations_stay_bounded_and_finite_under_random_actions() {
    for name in all_robot_names() {
        let b = rb(&robot(&name));
        let c = cb(&course("rolling-hills"));
        let o = EpisodeOptions {
            randomization: TrainConfig::default().randomization,
            ..playground(8.0)
        };
        let mut maxabs = 0.0f32;
        run_episode_with(&b, &c, &o, &mut RandomPolicy::new(11, 8), &mut |_, obs, act| {
            for &v in obs {
                assert!(v.is_finite() && v.abs() <= OBS_CLAMP, "{name}: {v}");
                maxabs = maxabs.max(v.abs());
            }
            assert!(act.iter().all(|a| (-1.0..=1.0).contains(a)));
        });
        assert!(maxabs > 0.0);
    }
}

#[test]
fn observe_is_idempotent_within_a_tick() {
    let b = rb(&robot("biped"));
    let c = cb(&course("flat-run"));
    let o = EpisodeOptions {
        randomization: Randomization {
            motor_strength: 0.1,
            friction: 0.1,
            sensor_noise: 0.05,
        },
        ..opts(10.0)
    };
    let mut ep = Episode::new(&b, &c, &o);
    let mut a = vec![0.0; ep.n_inputs()];
    let mut b2 = vec![0.0; ep.n_inputs()];
    ep.step(&rest_actions(b.spec()));
    ep.observe(&mut a);
    ep.observe(&mut b2);
    assert_eq!(a, b2);
}

#[test]
fn servo_tracks_its_target_within_speed_limit() {
    // A heavy base lying on the ground and a light arm on a servo.
    let spec: RobotSpec = serde_json::from_str(
        r#"{
        "id": "arm", "name": "arm", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "capsule", "a": { "x": -1.0, "y": 0.1 }, "b": { "x": 1.0, "y": 0.1 }, "radius": 0.1 }, "density": 200, "friction": 1.0, "fragile": false },
          { "id": 2, "shape": { "type": "capsule", "a": { "x": 0.0, "y": 0.1 }, "b": { "x": 0.0, "y": 0.6 }, "radius": 0.03 }, "density": 20, "friction": 1.0, "fragile": false }
        ],
        "joints": [
          { "id": 1, "a": 1, "b": 2, "anchor": { "x": 0.0, "y": 0.1 }, "limits": { "min": -1.2, "max": 1.2 }, "motor": { "type": "servo", "max_torque": 30, "max_speed": 3 } }
        ],
        "sensors": []
    }"#,
    )
    .unwrap();
    let b = rb(&spec);
    let c = cb(&flat_course(-10.0, 10.0, 0.0, 0.0, 8.0));
    for action in [1.0f32, -1.0, 0.5, -0.25, 0.0] {
        let target = -1.2 + 0.5 * (action + 1.0) * 2.4;
        let mut ep = Episode::new(&b, &c, &playground(10.0));
        let mut max_speed = 0.0f32;
        let mut prev = 0.0;
        for _ in 0..90 {
            ep.step(&[action]);
            let a = ep.joint_angles()[0];
            max_speed = max_speed.max((a - prev).abs() * TICK_HZ);
            prev = a;
        }
        let err = (ep.joint_angles()[0] - target).abs();
        assert!(err < 0.02, "action {action}: angle {} target {target}", ep.joint_angles()[0]);
        assert!(max_speed < 3.0 * 1.1, "speed {max_speed} exceeds max_speed");
        // Reaching ±1.2 rad at ≤ 3 rad/s takes at least 0.4 s.
        if action.abs() == 1.0 {
            let mut ep = Episode::new(&b, &c, &playground(10.0));
            for _ in 0..12 {
                ep.step(&[action]);
            }
            assert!(ep.joint_angles()[0].abs() < 0.2 * 3.0 + 0.05);
        }
    }
}

#[test]
fn servo_holds_rest_pose_before_first_action_and_respects_torque() {
    // A weak servo cannot lift a heavy arm: it sags under gravity.
    let make = |torque: f32| -> RobotSpec {
        serde_json::from_str(&format!(
            r#"{{
            "id": "arm", "name": "arm", "core": 1,
            "parts": [
              {{ "id": 1, "shape": {{ "type": "capsule", "a": {{ "x": -1.0, "y": 0.1 }}, "b": {{ "x": 1.0, "y": 0.1 }}, "radius": 0.1 }}, "density": 500, "friction": 1.0, "fragile": false }},
              {{ "id": 2, "shape": {{ "type": "capsule", "a": {{ "x": 0.0, "y": 0.3 }}, "b": {{ "x": 0.8, "y": 0.3 }}, "radius": 0.05 }}, "density": 100, "friction": 1.0, "fragile": false }}
            ],
            "joints": [
              {{ "id": 1, "a": 1, "b": 2, "anchor": {{ "x": 0.0, "y": 0.3 }}, "limits": {{ "min": -1.0, "max": 1.0 }}, "motor": {{ "type": "servo", "max_torque": {torque}, "max_speed": 5 }} }}
            ],
            "sensors": []
        }}"#
        ))
        .unwrap()
    };
    let c = cb(&flat_course(-10.0, 10.0, 0.0, 0.0, 8.0));
    // Arm: mass ≈ 100 × (0.8·0.1 + π·0.0025) ≈ 8.8 kg, lever 0.4 m → ≈ 35 N·m.
    let strong = rb(&make(200.0));
    let weak = rb(&make(5.0));
    let rest = rest_actions(strong.spec());
    let mut s = Episode::new(&strong, &c, &playground(10.0));
    let mut w = Episode::new(&weak, &c, &playground(10.0));
    for _ in 0..60 {
        s.step(&rest);
        w.step(&rest);
    }
    assert!(s.joint_angles()[0].abs() < 0.02, "strong servo holds: {}", s.joint_angles()[0]);
    // It sags until the arm tip rests on the ground (≈ −0.3 rad).
    assert!(w.joint_angles()[0] < -0.2, "weak servo sags: {}", w.joint_angles()[0]);
}

#[test]
fn joint_limits_are_enforced_under_random_actions() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let b = rb(&spec);
        let c = cb(&course("rolling-hills"));
        run_episode_with(&b, &c, &playground(8.0), &mut RandomPolicy::new(5, 6), &mut |ep, _, _| {
            for (k, j) in spec.joints.iter().enumerate() {
                if let Some(l) = j.limits {
                    let a = ep.joint_angles()[k];
                    assert!(
                        a >= l.min - 0.08 && a <= l.max + 0.08,
                        "{name} joint {}: {a} outside [{}, {}]",
                        j.id,
                        l.min,
                        l.max
                    );
                }
            }
        });
    }
}

#[test]
fn passive_joint_springs_back_to_rest() {
    // A pendulum on a passive spring, released from a deflected start because
    // gravity pulls it: it settles where spring torque balances gravity.
    let spec: RobotSpec = serde_json::from_str(
        r#"{
        "id": "flop", "name": "flop", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "capsule", "a": { "x": -1.0, "y": 0.1 }, "b": { "x": 1.0, "y": 0.1 }, "radius": 0.1 }, "density": 500, "friction": 1.0, "fragile": false },
          { "id": 2, "shape": { "type": "capsule", "a": { "x": 0.0, "y": 0.3 }, "b": { "x": 0.5, "y": 0.3 }, "radius": 0.03 }, "density": 10, "friction": 1.0, "fragile": false }
        ],
        "joints": [
          { "id": 1, "a": 1, "b": 2, "anchor": { "x": 0.0, "y": 0.3 }, "limits": null, "motor": { "type": "passive", "stiffness": 50, "damping": 2 } }
        ],
        "sensors": []
    }"#,
    )
    .unwrap();
    let b = rb(&spec);
    let c = cb(&flat_course(-10.0, 10.0, 0.0, 0.0, 8.0));
    let mut ep = Episode::new(&b, &c, &playground(10.0));
    for _ in 0..240 {
        ep.step(&[]);
    }
    // Arm mass ≈ 10·(0.5·0.06 + π·0.0009) ≈ 0.33 kg, torque ≈ 0.33·9.81·0.25 ≈ 0.81 N·m.
    let expect = -0.81 / 50.0;
    let a = ep.joint_angles()[0];
    assert!((a - expect).abs() < 0.01, "{a} vs {expect}");
}

#[test]
fn rover_drives_to_the_goal_on_flat_run() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let r = run_episode(&b, &c, &opts(40.0), &mut Constant(vec![1.0, 1.0]));
    assert_eq!(r.end, EndReason::Reached, "{r:?}");
    assert!(r.reached);
    assert_eq!(r.progress, 1.0);
    assert!(r.secs < 15.0, "{r:?}");
    assert!(r.final_x > 20.0);
    assert!(r.effort > 0.5 && r.effort <= 1.0, "{r:?}");
}

#[test]
fn rover_reaches_goal_on_mirrored_westward_course() {
    let b = rb(&robot("rover"));
    let c = cb(&course("westward"));
    assert!(c.mirrored());
    let goal = c.canonical_goal();
    assert_eq!(goal, Vec2::new(20.0, 0.4));
    let r = run_episode(&b, &c, &opts(40.0), &mut Constant(vec![1.0, 1.0]));
    assert_eq!(r.end, EndReason::Reached, "{r:?}");
    // Canonical frame: the robot moved toward +x.
    assert!(r.final_x > 15.0, "{r:?}");
}

#[test]
fn rover_reversing_moves_away_from_goal() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let mut ep = Episode::new(&b, &c, &opts(40.0));
    for _ in 0..120 {
        ep.step(&[-1.0, -1.0]);
    }
    assert!(ep.core_position().x < -2.0);
    assert_eq!(ep.progress(), 0.0);
}

#[test]
fn fragile_part_touching_terrain_ends_as_fell() {
    let spec: RobotSpec = serde_json::from_str(
        r#"{
        "id": "egg", "name": "egg", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "circle", "center": { "x": 0.0, "y": 0.0 }, "radius": 0.2 }, "density": 50, "friction": 1.0, "fragile": true }
        ],
        "joints": [], "sensors": []
    }"#,
    )
    .unwrap();
    let b = rb(&spec);
    let c = cb(&course("flat-run"));
    let r = run_episode(&b, &c, &opts(10.0), &mut Constant(vec![]));
    assert_eq!(r.end, EndReason::Fell, "{r:?}");
    assert!(r.secs < 0.5);

    // The dog's body is fragile: tipping it over ends the episode.
    let b = rb(&robot("dog"));
    let mut ends = Vec::new();
    for seed in 0..12 {
        let r = run_episode(&b, &c, &opts(30.0), &mut RandomPolicy::new(seed, 4));
        ends.push(r.end);
    }
    assert!(ends.contains(&EndReason::Fell), "{ends:?}");

    // Playground mode never ends, even when a fragile part touches.
    let b = rb(&spec);
    let mut ep = Episode::new(&b, &c, &playground(1.0));
    for _ in 0..120 {
        assert_eq!(ep.step(&[]), None);
    }
    assert!(ep.part_contacts()[0]);
}

#[test]
fn idle_robot_stalls_after_grace_period() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let r = run_episode(&b, &c, &opts(40.0), &mut Constant(vec![0.0, 0.0]));
    assert_eq!(r.end, EndReason::Stalled, "{r:?}");
    let expect = STALL_GRACE_SECS + STALL_SECS;
    assert!((r.secs - expect).abs() < 0.05, "{} vs {expect}", r.secs);
    assert!(r.effort < 1e-3, "{r:?}");
    assert!(!r.reached);
}

#[test]
fn slow_but_steady_progress_does_not_stall() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    // 10 % of top speed ≈ 0.3 m/s: far more than STALL_MIN_GAIN per STALL_SECS.
    let r = run_episode(&b, &c, &opts(12.0), &mut Constant(vec![0.1, 0.1]));
    assert_eq!(r.end, EndReason::TimeUp, "{r:?}");
}

#[test]
fn time_limit_ends_episode() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let r = run_episode(&b, &c, &opts(1.5), &mut Constant(vec![0.3, 0.3]));
    assert_eq!(r.end, EndReason::TimeUp, "{r:?}");
    assert!((r.secs - 1.5).abs() < 1e-4, "{}", r.secs);
}

#[test]
fn ended_episode_stops_simulating() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let mut ep = Episode::new(&b, &c, &opts(0.5));
    let mut end = None;
    while end.is_none() {
        end = ep.step(&[1.0, 1.0]);
    }
    assert_eq!(end, Some(EndReason::TimeUp));
    let (t, steps, pos) = (ep.time(), ep.physics_steps(), ep.core_position());
    assert_eq!(ep.step(&[1.0, 1.0]), Some(EndReason::TimeUp));
    assert_eq!(ep.ended(), Some(EndReason::TimeUp));
    assert_eq!((ep.time(), ep.physics_steps(), ep.core_position()), (t, steps, pos));
    assert_eq!(steps, ep.ticks() * PHYSICS_STEPS_PER_TICK as u64);
}

#[test]
fn driving_off_the_edge_is_out_of_bounds() {
    let b = rb(&robot("rover"));
    let c = cb(&flat_course(-3.0, 3.0, 0.0, 0.0, 40.0));
    let r = run_episode(&b, &c, &opts(30.0), &mut Constant(vec![1.0, 1.0]));
    assert_eq!(r.end, EndReason::OutOfBounds, "{r:?}");
    assert!(r.final_y < -2.0 - 2.0 * 0.5, "{r:?}");
}

#[test]
fn playground_mode_never_ends() {
    let b = rb(&robot("rover"));
    let c = cb(&flat_course(-3.0, 3.0, 0.0, 0.0, 40.0));
    let mut ep = Episode::new(&b, &c, &playground(0.5));
    for _ in 0..600 {
        assert_eq!(ep.step(&[1.0, 1.0]), None);
    }
    assert_eq!(ep.ended(), None);
    assert!(ep.time() > 9.9);
    // run_episode stops playground episodes at max_secs.
    let r = run_episode(&b, &c, &playground(0.5), &mut Constant(vec![0.0, 0.0]));
    assert!((r.secs - 0.5).abs() < 1e-4);
}

#[test]
fn goal_is_reached_by_any_part_within_radius() {
    // Goal 3 m ahead with a 1 m radius: the rover's front wheel gets there
    // while the core is still more than a metre away.
    let b = rb(&robot("rover"));
    let mut cs = flat_course(-10.0, 10.0, 0.0, 0.0, 3.0);
    cs.goal_radius = 1.0;
    let c = cb(&cs);
    let mut ep = Episode::new(&b, &c, &opts(20.0));
    let mut end = None;
    while end.is_none() {
        end = ep.step(&[1.0, 1.0]);
    }
    assert_eq!(end, Some(EndReason::Reached));
    let core = ep.core_position();
    assert!(core.distance(Vec2::new(3.0, 0.0)) > 1.2, "{core:?}");
    assert_eq!(ep.result().progress, 1.0);
}

#[test]
fn progress_matches_definition() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let mut ep = Episode::new(&b, &c, &opts(40.0));
    for _ in 0..120 {
        ep.step(&[1.0, 1.0]);
    }
    let core = ep.core_position();
    let expect = 1.0 - core.distance(Vec2::new(25.0, 0.0)) / 25.0;
    assert!((ep.progress() - expect).abs() < 1e-3, "{} vs {expect}", ep.progress());
    // Best progress never decreases, even when reversing away from the goal.
    let mut best = ep.progress();
    for _ in 0..120 {
        ep.step(&[-1.0, -1.0]);
        assert!(ep.progress() >= best);
        best = ep.progress();
    }
    assert!(ep.core_position().x < core.x - 1.0, "reversed");
    assert_eq!(ep.result().progress, best);
}

#[test]
fn rangefinder_reads_known_geometry() {
    // A box-ish robot (one capsule) with rays down, up, and forward toward a wall.
    let spec: RobotSpec = serde_json::from_str(
        r#"{
        "id": "eye", "name": "eye", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "capsule", "a": { "x": -0.5, "y": 0.2 }, "b": { "x": 0.5, "y": 0.2 }, "radius": 0.2 }, "density": 50, "friction": 1.0, "fragile": false }
        ],
        "joints": [],
        "sensors": [
          { "type": "rangefinder", "id": 1, "part": 1, "origin": { "x": 0.0, "y": 0.3 }, "angle": -1.5707964, "range": 2.0 },
          { "type": "rangefinder", "id": 2, "part": 1, "origin": { "x": 0.0, "y": 0.3 }, "angle": 1.5707964, "range": 2.0 },
          { "type": "rangefinder", "id": 3, "part": 1, "origin": { "x": 0.5, "y": 0.3 }, "angle": 0.0, "range": 3.0 },
          { "type": "rangefinder", "id": 4, "part": 1, "origin": { "x": 0.5, "y": 0.3 }, "angle": 0.0, "range": 1.0 },
          { "type": "contact", "id": 5, "part": 1 }
        ]
    }"#,
    )
    .unwrap();
    let b = RobotBlueprint::new(&spec, &BrainSpec { hidden: vec![], clock_hz: 0.0 }).unwrap();
    let cs = CourseSpec {
        movers: Vec::new(),
        id: "wall".into(),
        name: "wall".into(),
        terrain: vec![
            Polyline {
                points: vec![Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)],
            },
            Polyline {
                points: vec![Vec2::new(2.0, 0.0), Vec2::new(2.0, 3.0)],
            },
        ],
        start: Vec2::new(0.0, 0.0),
        goal: Vec2::new(8.0, 0.0),
        goal_radius: 0.5,
        role: CourseRole::Train,
    };
    let c = cb(&cs);
    let mut ep = Episode::new(&b, &c, &opts(10.0));
    let n = b.layout().n_inputs();
    let mut obs = vec![0.0; n];
    ep.observe(&mut obs);
    let rf = &obs[n - 5..];
    // Spawn: robot bottom at SPAWN_CLEARANCE, so the ray origin (0.3 above the
    // bottom) is 0.3 + SPAWN_CLEARANCE above y = 0; the surface is at TERRAIN_RADIUS.
    let down = 0.3 + SPAWN_CLEARANCE - TERRAIN_RADIUS;
    assert!((rf[0] - (1.0 - down / 2.0)).abs() < 1e-4, "{} vs {}", rf[0], 1.0 - down / 2.0);
    assert_eq!(rf[1], 0.0, "nothing above");
    let fwd = 2.0 - TERRAIN_RADIUS - 0.5;
    assert!((rf[2] - (1.0 - fwd / 3.0)).abs() < 1e-4, "{} vs {}", rf[2], 1.0 - fwd / 3.0);
    assert_eq!(rf[3], 0.0, "wall out of range");
    assert_eq!(rf[4], 0.0, "not touching yet");

    // After settling: resting on the ground, touching; the down ray shortens.
    for _ in 0..60 {
        ep.step(&[]);
    }
    ep.observe(&mut obs);
    let rf = &obs[n - 5..];
    let down = 0.3;
    assert!((rf[0] - (1.0 - down / 2.0)).abs() < 0.01, "{}", rf[0]);
    assert_eq!(rf[4], 1.0, "touching the ground");

    // Rays rotate with the part (mirrored world: the wall is now behind).
    let mut mirrored = cs.clone();
    for pl in &mut mirrored.terrain {
        for p in &mut pl.points {
            p.x = -p.x;
        }
    }
    mirrored.goal.x = -8.0;
    let c = cb(&mirrored);
    assert!(c.mirrored());
    let mut ep = Episode::new(&b, &c, &opts(10.0));
    ep.observe(&mut obs);
    // Canonical frame = original course: same readings.
    assert!((obs[n - 3] - (1.0 - fwd / 3.0)).abs() < 1e-4);
}

#[test]
fn contact_sensors_report_feet_on_the_ground() {
    let spec = robot("biped");
    let b = rb(&spec);
    let c = cb(&course("flat-run"));
    let layout = b.layout().clone();
    let mut ep = Episode::new(&b, &c, &playground(10.0));
    let rest = rest_actions(&spec);
    let mut obs = vec![0.0; layout.n_inputs()];
    for _ in 0..60 {
        ep.step(&rest);
    }
    ep.observe(&mut obs);
    let contacts: Vec<f32> = layout
        .inputs
        .iter()
        .zip(&obs)
        .filter(|(l, _)| l.group == IoGroup::Contact)
        .map(|(_, &v)| v)
        .collect();
    assert_eq!(contacts, vec![1.0, 1.0], "both shins on the ground");
    // The torso is not touching.
    assert!(!ep.part_contacts()[0]);
}

#[test]
fn clock_input_follows_time() {
    let b = RobotBlueprint::new(
        &robot("biped"),
        &BrainSpec {
            hidden: vec![],
            clock_hz: 1.0,
        },
    )
    .unwrap();
    let c = cb(&course("flat-run"));
    let mut ep = Episode::new(&b, &c, &playground(10.0));
    let rest = rest_actions(b.spec());
    for _ in 0..15 {
        ep.step(&rest);
    }
    let mut obs = vec![0.0; b.layout().n_inputs()];
    ep.observe(&mut obs);
    // t = 0.25 s at 1 Hz: sin = 1, cos = 0.
    assert!((obs[8] - 1.0).abs() < 1e-5 && obs[9].abs() < 1e-5, "{:?}", &obs[8..10]);
}

#[test]
fn velocity_observation_uses_froude_reference() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let mut ep = Episode::new(&b, &c, &opts(40.0));
    for _ in 0..180 {
        ep.step(&[1.0, 1.0]);
    }
    let x0 = ep.core_position().x;
    let mut obs = vec![0.0; b.layout().n_inputs()];
    ep.observe(&mut obs);
    ep.step(&[1.0, 1.0]);
    let v = (ep.core_position().x - x0) * TICK_HZ;
    let expect = v / speed_ref(0.5);
    assert!((obs[3] - expect).abs() < 0.03, "{} vs {expect}", obs[3]);
    // Wheels at 12 rad/s × 0.25 m ≈ 3 m/s.
    assert!(v > 2.5 && v < 3.2, "{v}");
}

#[test]
fn nan_and_out_of_range_actions_are_sanitised() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let mut a = Episode::new(&b, &c, &opts(5.0));
    let mut z = Episode::new(&b, &c, &opts(5.0));
    let mut big = Episode::new(&b, &c, &opts(5.0));
    let mut one = Episode::new(&b, &c, &opts(5.0));
    for _ in 0..60 {
        a.step(&[f32::NAN, f32::INFINITY * 0.0]);
        z.step(&[0.0, 0.0]);
        big.step(&[50.0, 50.0]);
        one.step(&[1.0, 1.0]);
    }
    assert_eq!(a.core_position(), z.core_position());
    assert_eq!(big.core_position(), one.core_position());
}

#[test]
fn effort_is_zero_idle_and_grows_with_drive() {
    let b = rb(&robot("rover"));
    let c = cb(&course("flat-run"));
    let idle = run_episode(&b, &c, &opts(3.0), &mut Constant(vec![0.0, 0.0]));
    let half = run_episode(&b, &c, &opts(3.0), &mut Constant(vec![0.5, 0.5]));
    let full = run_episode(&b, &c, &opts(3.0), &mut Constant(vec![1.0, 1.0]));
    assert!(idle.effort < 1e-3, "{idle:?}");
    assert!(half.effort > 0.1 && half.effort < full.effort, "{half:?} {full:?}");
    assert!(full.effort > 0.8 && full.effort <= 1.0, "{full:?}");
}

/// Alternates every output between +1 and −1 each tick.
struct Flip(f32);

impl Policy for Flip {
    fn act(&mut self, _obs: &[f32], actions: &mut [f32]) {
        self.0 = -self.0;
        actions.fill(self.0);
    }
}

#[test]
fn gait_quality_measures() {
    // Standing still as designed: nothing to report.
    let biped = robot("biped");
    let b = rb(&biped);
    let flat = cb(&course("flat-run"));
    let idle = run_episode(&b, &flat, &opts(3.0), &mut Constant(rest_actions(&biped)));
    assert!(idle.posture < 0.01, "{idle:?}");
    assert!(idle.slip < 0.01, "{idle:?}");
    assert_eq!(idle.action_change, 0.0);

    // Crouching (knees fully bent) lowers the core: posture rises.
    let crouch: Vec<f32> = biped
        .joints
        .iter()
        .map(|j| if j.limits.is_some_and(|l| l.min < -1.0) { -1.0 } else { 0.0 })
        .collect();
    let low = run_episode(&b, &flat, &opts(3.0), &mut Constant(crouch));
    assert!(low.posture > 0.1, "{low:?}");

    // Bang-bang flipping every tick is the maximum action change; random
    // re-draws every tick average |a − b| / 2 = 1/3.
    let flip = run_episode(&b, &flat, &opts(2.0), &mut Flip(1.0));
    assert!(flip.action_change > 0.99, "{flip:?}");
    let rnd = run_episode(&b, &flat, &opts(4.0), &mut RandomPolicy::new(3, 1));
    assert!((rnd.action_change - 1.0 / 3.0).abs() < 0.05, "{rnd:?}");

    // A wheel rolling without slipping does not slip.
    let rover = rb(&robot("rover"));
    let drive = run_episode(&rover, &flat, &opts(3.0), &mut Constant(vec![1.0, 1.0]));
    assert!(drive.progress > 0.2, "{drive:?}");
    assert!(drive.slip < 0.05, "{drive:?}");
    assert!(drive.posture < 0.02, "{drive:?}");

    // Held wheels with almost no friction on a downhill: the rover skates,
    // so nearly all of its progress is slip.
    let mut slick = robot("rover");
    for p in &mut slick.parts {
        p.friction = 0.02;
    }
    let slope = CourseSpec {
        movers: Vec::new(),
        id: "slope".into(),
        name: "slope".into(),
        terrain: vec![Polyline {
            points: vec![Vec2::new(-5.0, 1.2), Vec2::new(20.0, -4.8)],
        }],
        start: Vec2::new(0.0, 0.0),
        goal: Vec2::new(18.0, -4.32),
        goal_radius: 0.5,
        role: CourseRole::Train,
    };
    let skate = run_episode(&rb(&slick), &cb(&slope), &opts(4.0), &mut Constant(vec![0.0, 0.0]));
    assert!(skate.progress > 0.1, "{skate:?}");
    assert!(skate.slip > 0.6, "{skate:?}");
}

#[test]
fn motor_commands_follow_a_response_lag() {
    // A rover on flat ground: commanded wheel speed builds up with the lag
    // instead of jumping, so after one tick it has moved far less than at
    // full speed, and it settles at full speed.
    let rover = rb(&robot("rover"));
    let flat = cb(&course("flat-run"));
    let mut ep = Episode::new(&rover, &flat, &opts(5.0));
    let x0 = ep.core_position().x;
    ep.step(&[1.0, 1.0]);
    let first_tick = ep.core_position().x - x0;
    for _ in 0..119 {
        ep.step(&[1.0, 1.0]);
    }
    let x1 = ep.core_position().x;
    ep.step(&[1.0, 1.0]);
    let late_tick = ep.core_position().x - x1;
    assert!(first_tick < 0.3 * late_tick, "{first_tick} vs {late_tick}");

    // Bang-bang flipping of a servo every tick barely moves the joint: the
    // lag averages the commands out (no buzzing at 30 Hz).
    let biped = robot("biped");
    let b = rb(&biped);
    let mut flip = Episode::new(&b, &flat, &opts(5.0));
    let mut steady = Episode::new(&b, &flat, &opts(5.0));
    let n = b.n_outputs();
    let mut max_flip = 0.0f32;
    for t in 0..60 {
        let s = if t % 2 == 0 { 1.0 } else { -1.0 };
        flip.step(&vec![s; n]);
        steady.step(&vec![1.0; n]);
        max_flip = max_flip.max(flip.joint_angles()[0].abs());
    }
    let steady_hip = steady.joint_angles()[0].abs();
    assert!(steady_hip > 0.5, "{steady_hip}");
    assert!(max_flip < 0.25 * steady_hip, "{max_flip} vs {steady_hip}");
}

#[test]
fn a_goal_that_reaches_the_start_is_not_a_course() {
    // A goal 0.5 m from the start with a radius of 10 m: the robot would
    // stand in it from the first tick and every brain would score full
    // marks for nothing.
    let mut c = flat_course(-20.0, 20.0, 0.0, 0.0, 0.5);
    c.goal_radius = 10.0;
    let err = CourseBlueprint::new(&c).unwrap_err();
    assert!(matches!(err, SimError::InvalidCourse(_)));
    assert!(err.to_string().contains("inside the goal"), "{err}");
    // With the goal's edge half a metre off it is a (short) course again.
    c.goal = Vec2::new(10.5, 0.0);
    let r = rb(&robot("hopper"));
    let mut ep = Episode::new(&r, &cb(&c), &opts(10.0));
    assert_eq!(ep.step(&vec![0.0; r.n_outputs()]), None);
    assert!(!ep.reached() && ep.progress() < 0.5);
}

#[test]
fn a_freely_turning_joint_with_limits_keeps_a_useful_angle_input() {
    // Limits spanning a full turn or more are not enforced. A wheel that
    // has them turns freely, driven or not, and its angle input has to go
    // on telling the brain where the wheel is, not run off to the clamp
    // and stay there.
    let wide = AngleLimits { min: -6.0, max: 6.0 };
    let mut spec = robot("rover");
    spec.joints[0].limits = Some(wide);
    spec.joints[1].limits = Some(wide);
    spec.joints[1].motor = MotorSpec::Passive {
        stiffness: 0.0,
        damping: 0.0,
    };
    assert!(!has_errors(&validate_robot(&spec)), "{:?}", validate_robot(&spec));
    let b = rb(&spec);
    let layout = b.layout().clone();
    let c = cb(&flat_course(-10.0, 400.0, 0.0, 0.0, 390.0));
    let mut obs = vec![0.0; layout.n_inputs()];
    for (j, joint) in spec.joints.iter().enumerate() {
        let k = layout
            .inputs
            .iter()
            .position(|l| l.group == IoGroup::Joint && l.name == "angle" && l.target == Some(joint.id))
            .unwrap();
        let mut ep = Episode::new(&b, &c, &playground(60.0));
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for t in 0..600 {
            ep.step(&[1.0]);
            ep.observe(&mut obs);
            let angle = ep.joint_angles()[j];
            if angle.abs() <= 6.0 {
                assert_eq!(obs[k], wide.normalize(angle), "joint {j}, tick {t}: within the limits it is the angle");
            }
            assert!(obs[k].abs() <= 1.0, "joint {j}, tick {t}: {} at {angle} rad", obs[k]);
            let turns = (wide.target(obs[k]) - angle) / std::f32::consts::TAU;
            assert!((turns - turns.round()).abs() < 1e-3, "joint {j}, tick {t}: {} is not {angle} rad", obs[k]);
            if t >= 540 {
                (lo, hi) = (lo.min(obs[k]), hi.max(obs[k]));
            }
        }
        assert!(ep.joint_angles()[j].abs() > 30.0, "joint {j} has turned many times: {}", ep.joint_angles()[j]);
        assert!(hi - lo > 0.5, "joint {j}: the input still follows the wheel: {lo}..{hi}");
    }
}
