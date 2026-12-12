//! Joints and motors: servo tracking and torque caps, spin motors, limits,
//! joint separation under violent flailing, passive springs, kinematic loops.

mod common;
use common::*;
use std::sync::Arc;
use tobor_model::{MotorSpec, RobotSpec};
use tobor_physics::*;

fn spec_from(json: &str) -> RobotSpec {
    serde_json::from_str(json).unwrap()
}

/// A heavy base lying on the ground and a light arm on a servo (the
/// simulator's servo test).
fn arm_rig() -> Rig {
    let spec = spec_from(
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
    );
    Rig::new(&spec, &flat_course(-10.0, 10.0, 0.0, 0.0, 8.0))
}

#[test]
fn servo_tracks_its_target_within_speed_limit() {
    let rig = arm_rig();
    for action in [1.0f32, -1.0, 0.5, -0.25, 0.0] {
        let target = action * 1.2; // limits are symmetric (±1.2)
        let mut w = rig.world();
        let mut max_speed = 0.0f32;
        let mut prev = 0.0;
        for _ in 0..90 {
            tick(&mut w, &rig.spec, &[action]);
            let a = w.joint_angle(0);
            max_speed = max_speed.max((a - prev).abs() / DT);
            prev = a;
            assert!(w.motor_torque(0).abs() <= 30.0 * (1.0 + 1e-4));
        }
        let err = (w.joint_angle(0) - target).abs();
        assert!(err < 0.01, "action {action}: angle {} target {target}", w.joint_angle(0));
        assert!(max_speed < 3.0 * 1.05, "speed {max_speed} exceeds max_speed");
        assert!(max_speed > 3.0 * 0.9 || action.abs() < 0.5, "never reached max speed: {max_speed}");
    }
}

fn heavy_arm(torque: f32) -> Rig {
    let spec = spec_from(&format!(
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
    ));
    Rig::new(&spec, &flat_course(-10.0, 10.0, 0.0, 0.0, 8.0))
}

#[test]
fn servo_holds_against_gravity_up_to_its_torque_cap_and_stalls_gracefully() {
    // Arm ≈ 8.8 kg, lever 0.4 m: holding needs ≈ 35 N·m.
    let need = {
        let r = heavy_arm(1.0);
        r.model.body_mass(1) * 9.81 * 0.4
    };
    let strong = heavy_arm(need * 1.5);
    let mut w = strong.world();
    for _ in 0..120 {
        tick(&mut w, &strong.spec, &[0.0]);
    }
    assert!(w.joint_angle(0).abs() < 0.01, "strong servo holds: {}", w.joint_angle(0));
    assert!((w.motor_torque(0).abs() - need).abs() < 0.05 * need, "holding torque {} vs {need}", w.motor_torque(0));

    // Slightly too weak: sags until the tip rests on the ground (≈ −0.3 rad),
    // pushing at exactly its cap, without oscillating or exploding.
    for torque in [need * 0.8, 5.0] {
        let weak = heavy_arm(torque);
        let mut w = weak.world();
        for _ in 0..180 {
            tick(&mut w, &weak.spec, &[0.0]);
            assert!(w.motor_torque(0).abs() <= torque * (1.0 + 1e-4));
        }
        let a = w.joint_angle(0);
        assert!(a < -0.2 && a > -0.45, "weak servo ({torque}) sags to the ground: {a}");
        assert!(w.angular_velocity(1).abs() < 1e-2);
        assert!((w.motor_torque(0).abs() - torque).abs() < 1e-3 * torque.max(1.0), "pushes at its cap");
    }
}

/// A wheel on a fixed axle, in the air.
fn axle(max_torque: f32, max_speed: f32) -> (World, f32) {
    let terrain = Arc::new(Terrain::new(&[vec![Vec2::new(-10.0, -10.0), Vec2::new(10.0, -10.0)]], 0.02).unwrap());
    let model = Arc::new(
        RobotModel::new(
            &[
                BodyDef {
                    shape: Shape::Circle {
                        center: Vec2::ZERO,
                        radius: 0.05,
                    },
                    density: 10.0,
                    friction: 1.0,
                    fixed: true,
                },
                BodyDef {
                    shape: Shape::Circle {
                        center: Vec2::ZERO,
                        radius: 0.25,
                    },
                    density: 50.0,
                    friction: 1.0,
                    fixed: false,
                },
            ],
            &[JointDef {
                a: 0,
                b: 1,
                anchor: Vec2::ZERO,
                limits: None,
                stiffness: 0.0,
                damping: 0.0,
            }],
            Settings::default(),
        )
        .unwrap(),
    );
    let inertia = model.body_inertia(1);
    let mut w = World::new(&model, &terrain, Vec2::ZERO);
    w.set_motor(
        0,
        Motor::Spin {
            speed: max_speed,
            gain: spec::SERVO_GAIN,
            window: spec::SPIN_HOLD_WINDOW,
            max_speed,
            max_torque,
        },
    );
    (w, inertia)
}

#[test]
fn spin_motor_reaches_target_speed_with_capped_torque() {
    let (mut w, inertia) = axle(2.0, 12.0);
    // ω(t) = T t / I until the target is reached.
    let t_reach = 12.0 * inertia / 2.0;
    let mut t = 0.0;
    let mut reached_at = None;
    for _ in 0..(3.0 * t_reach * 60.0) as usize {
        w.step(DT);
        t += DT;
        let s = w.joint_speed(0);
        assert!(w.motor_torque(0).abs() <= 2.0 * (1.0 + 1e-4));
        assert!(s <= 12.0 * 1.01, "overshoot {s}");
        if t < 0.9 * t_reach {
            let expect = 2.0 * t / inertia;
            assert!((s - expect).abs() < 0.03 * expect + 0.05, "t {t}: {s} vs {expect}");
        }
        if reached_at.is_none() && s > 12.0 * 0.99 {
            reached_at = Some(t);
        }
    }
    let r = reached_at.expect("reaches target speed");
    assert!((r - t_reach).abs() < 0.1 * t_reach + 0.05, "reached at {r} vs {t_reach}");
    assert!((w.joint_speed(0) - 12.0).abs() < 0.05);
    // Unwrapped angle counts full turns.
    assert!(w.joint_angle(0) > 12.0 * 0.5 * 3.0 * t_reach);
}

#[test]
fn spin_motor_holds_still_at_zero_command() {
    let (mut w, _) = axle(5.0, 12.0);
    w.set_motor(
        0,
        Motor::Spin {
            speed: 0.0,
            gain: spec::SERVO_GAIN,
            window: spec::SPIN_HOLD_WINDOW,
            max_speed: 12.0,
            max_torque: 5.0,
        },
    );
    w.set_body_velocity(1, Vec2::ZERO, 3.0);
    for _ in 0..120 {
        w.step(DT);
    }
    let a = w.joint_angle(0);
    for _ in 0..600 {
        w.step(DT);
    }
    assert!((w.joint_angle(0) - a).abs() < 1e-4, "creeps");
}

#[test]
fn limits_hold_under_max_torque() {
    // A 0.66 kg arm driven into its limit at full torque: preset-scale
    // (150 N·m) and absurd (2000 N·m ≈ 36 000 rad/s² of angular acceleration).
    let rig = arm_rig();
    for (torque, tol) in [(150.0f32, 0.01f32), (2000.0, 0.1)] {
        for (speed, limit) in [(50.0f32, 1.2f32), (-50.0, -1.2)] {
            let mut w = rig.world();
            let mut worst = 0.0f32;
            for _ in 0..240 {
                w.set_motor(0, Motor::Velocity { speed, max_torque: torque });
                w.step(DT);
                worst = worst.max((w.joint_angle(0).abs() - 1.2).max(0.0));
            }
            assert!(worst < tol, "{torque} N·m: limit {limit} exceeded by {worst}");
            assert!((w.joint_angle(0) - limit).abs() < tol, "rests at the limit: {}", w.joint_angle(0));
            assert!(w.max_joint_separation() < 0.02, "{torque} N·m: {}", w.max_joint_separation());
            assert!(w.is_finite());
            // Released, it stays within its limits.
            w.set_motor(0, Motor::Off);
            for _ in 0..60 {
                w.step(DT);
            }
            assert!(w.joint_angle(0).abs() < 1.2 + 0.01);
        }
    }
}

#[test]
fn joint_limits_hold_under_random_actions_on_presets() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let rig = Rig::new(&spec, &course("rolling-hills"));
        let mut w = rig.world();
        let mut pol = RandomPolicy::new(5, 6);
        let mut act = vec![0.0; rig.n_out()];
        for _ in 0..8 * 60 {
            pol.act(&mut act);
            tick(&mut w, &spec, &act);
            for (k, j) in spec.joints.iter().enumerate() {
                if let Some(l) = j.limits {
                    let a = w.joint_angle(k);
                    assert!(a >= l.min - 0.03 && a <= l.max + 0.03, "{name} joint {}: {a}", j.id);
                }
            }
        }
    }
}

#[test]
fn joints_stay_together_under_violent_flailing_on_every_preset() {
    for name in all_robot_names() {
        let spec = robot(&name);
        for cname in ["rolling-hills", "ledges"] {
            let rig = Rig::new(&spec, &course(cname));
            for seed in 0..4 {
                let mut w = rig.world();
                let mut pol = RandomPolicy::new(seed, 3);
                let mut act = vec![0.0; rig.n_out()];
                let mut worst = 0.0f32;
                for _ in 0..15 * 60 {
                    pol.act(&mut act);
                    tick(&mut w, &spec, &act);
                    worst = worst.max(w.max_joint_separation());
                }
                assert!(worst < 0.02, "{name} on {cname} seed {seed}: separation {worst}");
                assert!(w.is_finite());
            }
        }
    }
}

#[test]
fn joints_stay_together_with_motors_at_the_model_limits() {
    // Every joint a 20 kN·m, 60 rad/s servo (the model's maxima).
    for name in all_robot_names() {
        let mut spec = robot(&name);
        for j in &mut spec.joints {
            j.motor = match j.motor {
                MotorSpec::Spin { .. } => MotorSpec::Spin {
                    max_torque: 20_000.0,
                    max_speed: 60.0,
                },
                _ => MotorSpec::Servo {
                    max_torque: 20_000.0,
                    max_speed: 60.0,
                },
            };
        }
        let rig = Rig::new(&spec, &flat_course(-200.0, 200.0, 0.0, 0.0, 190.0));
        for seed in 0..3 {
            let mut w = rig.world();
            let mut pol = RandomPolicy::new(seed, 5);
            let mut act = vec![0.0; rig.n_out()];
            let mut worst = 0.0f32;
            let mut low = f32::INFINITY;
            for _ in 0..6 * 60 {
                pol.act(&mut act);
                tick(&mut w, &spec, &act);
                worst = worst.max(w.max_joint_separation());
                low = low.min(rig.lowest_y(&w));
                assert!(w.is_finite(), "{name}");
            }
            // 1000× the torque-to-inertia ratio of the presets: joints stretch a
            // few cm and feet are driven a few cm into the soft contact, but
            // nothing breaks (the simulator holds Rapier to −0.05 m below the
            // terrain centre line, i.e. −0.07 below the surface, here).
            assert!(worst < 0.15, "{name} seed {seed}: separation {worst}");
            assert!(low > -0.07 + 0.02, "{name} seed {seed}: penetrated to {low}");
        }
    }
}

#[test]
fn passive_joint_springs_back_to_rest() {
    let spec = spec_from(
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
    );
    let rig = Rig::new(&spec, &flat_course(-10.0, 10.0, 0.0, 0.0, 8.0));
    let mut w = rig.world();
    for _ in 0..240 {
        tick(&mut w, &spec, &[]);
    }
    let m = rig.model.body_mass(1);
    let expect = -(m * 9.81 * 0.25) / 50.0;
    let a = w.joint_angle(0);
    assert!((a - expect).abs() < 0.003, "{a} vs {expect}");
}

#[test]
fn four_bar_linkage_is_stable() {
    // Ground link (fixed) from (0,0) to (2,0); crank 0→(0,1); coupler
    // (0,1)→(2,1.5); rocker (2,1.5)→(2,0). A kinematic loop of 4 joints.
    let terrain = Arc::new(Terrain::new(&[vec![Vec2::new(-10.0, -5.0), Vec2::new(10.0, -5.0)]], 0.02).unwrap());
    let cap = |a: (f32, f32), b: (f32, f32), fixed: bool| BodyDef {
        shape: Shape::Capsule {
            a: Vec2::new(a.0, a.1),
            b: Vec2::new(b.0, b.1),
            radius: 0.03,
        },
        density: 30.0,
        friction: 1.0,
        fixed,
    };
    let joint = |a: usize, b: usize, p: (f32, f32)| JointDef {
        a,
        b,
        anchor: Vec2::new(p.0, p.1),
        limits: None,
        stiffness: 0.0,
        damping: 0.0,
    };
    let model = Arc::new(
        RobotModel::new(
            &[
                cap((0.0, 0.0), (2.0, 0.0), true),
                cap((0.0, 0.0), (0.0, 0.5), false),
                cap((0.0, 0.5), (2.0, 1.5), false),
                cap((2.0, 1.5), (2.0, 0.0), false),
            ],
            &[
                joint(0, 1, (0.0, 0.0)),
                joint(1, 2, (0.0, 0.5)),
                joint(2, 3, (2.0, 1.5)),
                joint(3, 0, (2.0, 0.0)),
            ],
            Settings::default(),
        )
        .unwrap(),
    );
    let mut w = World::new(&model, &terrain, Vec2::ZERO);
    w.set_motor(
        0,
        Motor::Velocity {
            speed: 3.0,
            max_torque: 500.0,
        },
    );
    let mut worst = 0.0f32;
    for _ in 0..10 * 60 {
        w.step(DT);
        worst = worst.max(w.max_joint_separation());
        assert!(w.is_finite());
    }
    // A Grashof crank-rocker: the crank turns fully.
    assert!(w.joint_angle(0) > 25.0, "crank angle {}", w.joint_angle(0));
    assert!(worst < 0.02, "loop separated by {worst}");
    // The rocker only rocks.
    assert!(w.joint_angle(3).abs() < 2.0, "rocker {}", w.joint_angle(3));
}

#[test]
fn unwrapped_limits_beyond_a_full_turn_are_enforced() {
    let (mut w, _) = {
        let terrain = Arc::new(Terrain::new(&[vec![Vec2::new(-10.0, -10.0), Vec2::new(10.0, -10.0)]], 0.02).unwrap());
        let model = Arc::new(
            RobotModel::new(
                &[
                    BodyDef {
                        shape: Shape::Circle {
                            center: Vec2::ZERO,
                            radius: 0.05,
                        },
                        density: 10.0,
                        friction: 1.0,
                        fixed: true,
                    },
                    BodyDef {
                        shape: Shape::Capsule {
                            a: Vec2::ZERO,
                            b: Vec2::new(0.5, 0.0),
                            radius: 0.03,
                        },
                        density: 50.0,
                        friction: 1.0,
                        fixed: false,
                    },
                ],
                &[JointDef {
                    a: 0,
                    b: 1,
                    anchor: Vec2::ZERO,
                    limits: Some((-6.0, 6.0)),
                    stiffness: 0.0,
                    damping: 0.0,
                }],
                Settings::default(),
            )
            .unwrap(),
        );
        (World::new(&model, &terrain, Vec2::ZERO), ())
    };
    w.set_motor(
        0,
        Motor::Velocity {
            speed: 10.0,
            max_torque: 100.0,
        },
    );
    for _ in 0..240 {
        w.step(DT);
    }
    assert!((w.joint_angle(0) - 6.0).abs() < 0.02, "{}", w.joint_angle(0));
}

/// A heavy base and a small, light ball on a servo whose hinge is `arm`
/// metres from the ball (a weightless rod).
fn ball_on_a_rod(radius: f32, arm: f32, torque: f32) -> Rig {
    let spec = spec_from(&format!(
        r#"{{
        "id": "rod", "name": "rod", "core": 1,
        "parts": [
          {{ "id": 1, "shape": {{ "type": "capsule", "a": {{ "x": -0.5, "y": 0.6 }}, "b": {{ "x": 0.5, "y": 0.6 }}, "radius": 0.15 }}, "density": 100, "friction": 1.0, "fragile": false }},
          {{ "id": 2, "shape": {{ "type": "circle", "center": {{ "x": {arm}, "y": 0.6 }}, "radius": {radius} }}, "density": 40, "friction": 1.0, "fragile": false }}
        ],
        "joints": [
          {{ "id": 1, "a": 1, "b": 2, "anchor": {{ "x": 0.0, "y": 0.6 }}, "limits": {{ "min": -1.5, "max": 1.5 }}, "motor": {{ "type": "servo", "max_torque": {torque}, "max_speed": 8 }} }}
        ],
        "sensors": []
    }}"#
    ));
    assert!(!tobor_model::has_errors(&tobor_model::validate_robot(&spec)), "a valid robot");
    Rig::new(&spec, &flat_course(-20.0, 20.0, 0.0, 0.0, 8.0))
}

#[test]
fn a_small_part_hinged_far_from_itself_stays_finite() {
    // The ball's own inertia is tens to thousands of times smaller than
    // that of its mass about the hinge, so the point constraint is far
    // stiffer across the rod than along it, and that direction turns with
    // the rod as the servo swings it: an effective mass taken once per
    // step went unstable within a quarter of a second.
    let rods = [(0.05f32, 0.25f32, 80.0f32), (0.05, 0.4, 80.0), (0.05, 1.5, 80.0), (0.02, 0.4, 300.0), (0.01, 19.0, 300.0)];
    for (radius, arm, torque) in rods {
        let rig = ball_on_a_rod(radius, arm, torque);
        for seed in 1..=8u64 {
            let mut w = rig.world();
            let mut policy = RandomPolicy::new(seed, 5);
            let mut actions = [0.0f32];
            for k in 0..600 {
                policy.act(&mut actions);
                tick(&mut w, &rig.spec, &actions);
                assert!(w.is_finite(), "radius {radius}, arm {arm}, seed {seed}: not finite at tick {k}");
            }
        }
    }
}

#[test]
fn a_small_part_hinged_far_from_itself_goes_where_its_servo_sends_it() {
    // The same ball on a servo that is not slammed about ends where it is
    // sent. The hinge is softer than one inside its parts: the motor turns
    // the ball, whose own inertia is tiny, and the hinge then has to drag
    // its mass along, so it gives on the way and sags a little at rest.
    let rig = ball_on_a_rod(0.05, 0.4, 5.0);
    let mut w = rig.world();
    let mut worst = 0.0f32;
    for k in 0..240 {
        tick(&mut w, &rig.spec, &[0.6]);
        assert!(w.is_finite(), "tick {k}");
        worst = worst.max(w.joint_separation(0));
    }
    assert!(worst < 0.1, "stays near its hinge on the way: {worst} m apart at worst");
    assert!(w.joint_separation(0) < 0.02, "and at rest: {}", w.joint_separation(0));
    assert!((w.joint_angle(0) - 0.9).abs() < 0.01, "turned to its target: {}", w.joint_angle(0));
    assert!(w.joint_speed(0).abs() < 0.01 && w.linear_velocity(1).length() < 0.01, "at rest");
    // The ball is where the rod puts it: 0.4 m from the hinge, 0.9 rad up.
    let rod = w.body_center(1) - w.body_point(0, v(0.0, 0.6));
    assert!((rod.length() - 0.4).abs() < 0.005, "rod {rod:?}");
    let up = rod.y.atan2(rod.x) - w.body_angle(0);
    assert!((up - 0.9).abs() < 0.05, "rod at {up}");
}
