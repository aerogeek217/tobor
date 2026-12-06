//! Wheels (rolling speed, climbing) and queries (rays, distances,
//! transforms, construction from a prototype).

mod common;
use common::*;
use std::sync::Arc;
use tobor_model::{MotorSpec, RobotSpec};
use tobor_physics::*;

#[test]
fn rover_rolls_at_wheel_speed_times_radius() {
    let spec = robot("rover");
    let rig = Rig::new(&spec, &course("flat-run"));
    for a in [1.0f32, 0.5, -0.5] {
        let mut w = rig.world();
        for _ in 0..180 {
            tick(&mut w, &spec, &[a, a]);
        }
        let x0 = rig.core_pos(&w).x;
        for _ in 0..60 {
            tick(&mut w, &spec, &[a, a]);
        }
        let v = rig.core_pos(&w).x - x0;
        let expect = a * 12.0 * 0.25;
        assert!((v - expect).abs() < 0.02 * expect.abs(), "action {a}: {v} m/s vs {expect}");
        // No slip: wheel spin matches ground speed.
        let wheel_v = -w.angular_velocity(1) * 0.25;
        assert!((wheel_v - v).abs() < 0.02 * v.abs(), "slip: {wheel_v} vs {v}");
    }
}

fn slope_course(deg: f32) -> tobor_model::CourseSpec {
    let t = deg.to_radians().tan();
    course_from(vec![vec![(-10.0, 0.0), (2.0, 0.0), (30.0, 28.0 * t)]], (0.0, 0.0), (28.0, 26.0 * t))
}

fn weak_rover(torque: f32) -> RobotSpec {
    let mut spec = robot("rover");
    for j in &mut spec.joints {
        j.motor = MotorSpec::Spin {
            max_torque: torque,
            max_speed: 12.0,
        };
    }
    spec
}

#[test]
fn rover_climbs_slopes_its_torque_allows_and_fails_gracefully_otherwise() {
    // Rover mass ≈ 30 kg, wheel radius 0.25: climbing θ needs
    // m g r sin θ ≈ 74 sin θ N·m in total.
    let spec = weak_rover(10.0); // 20 N·m total → θ_max ≈ 15.7°
    let mass = spec.mass();
    let theta_max = (20.0 / (mass * 9.81 * 0.25)).asin().to_degrees();
    assert!((theta_max - 15.7).abs() < 1.0, "{theta_max}");
    for (deg, climbs) in [(8.0f32, true), (25.0, false)] {
        let rig = Rig::new(&spec, &slope_course(deg));
        let mut w = rig.world();
        let mut max_x = f32::MIN;
        for _ in 0..20 * 60 {
            tick(&mut w, &spec, &[1.0, 1.0]);
            max_x = max_x.max(rig.core_pos(&w).x);
            assert!(w.is_finite());
            assert!(w.motor_torque(0).abs() <= 10.0 * 1.0001);
        }
        let x = rig.core_pos(&w).x;
        if climbs {
            assert!(x > 20.0, "{deg}°: should climb, got to {x}");
        } else {
            assert!(max_x < 6.0, "{deg}°: should fail, got to {max_x}");
            assert!(w.max_joint_separation() < 0.005);
        }
    }
    // The stock rover (60 N·m per wheel) climbs 25°.
    let spec = robot("rover");
    let rig = Rig::new(&spec, &slope_course(25.0));
    let mut w = rig.world();
    for _ in 0..20 * 60 {
        tick(&mut w, &spec, &[1.0, 1.0]);
    }
    assert!(rig.core_pos(&w).x > 20.0, "stock rover on 25°: {:?}", rig.core_pos(&w));
}

#[test]
fn rover_parks_on_a_slope_with_zero_command() {
    let spec = robot("rover");
    let rig = Rig::new(&spec, &slope_course(15.0));
    let mut w = rig.world();
    for _ in 0..120 {
        tick(&mut w, &spec, &[1.0, 1.0]);
    }
    for _ in 0..60 {
        tick(&mut w, &spec, &[0.0, 0.0]);
    }
    let p = rig.core_pos(&w);
    for _ in 0..600 {
        tick(&mut w, &spec, &[0.0, 0.0]);
    }
    assert!(p.distance(rig.core_pos(&w)) < 5e-3, "rolled {p:?} → {:?}", rig.core_pos(&w));
}

#[test]
fn rangefinders_read_known_geometry() {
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
          { "type": "rangefinder", "id": 4, "part": 1, "origin": { "x": 0.5, "y": 0.3 }, "angle": 0.0, "range": 1.0 }
        ]
    }"#,
    )
    .unwrap();
    let cs = course_from(vec![vec![(-10.0, 0.0), (10.0, 0.0)], vec![(2.0, 0.0), (2.0, 3.0)]], (0.0, 0.0), (8.0, 0.0));
    let rig = Rig::new(&spec, &cs);
    let mut w = rig.world();
    let mut rf = Vec::new();
    rig.rangefinders(&w, &mut rf);
    let clear = spec::SPAWN_CLEARANCE;
    let down = 0.3 + clear - 0.02;
    assert!((rf[0] - (1.0 - down / 2.0)).abs() < 1e-4, "{} vs {}", rf[0], 1.0 - down / 2.0);
    assert_eq!(rf[1], 0.0);
    let fwd = 2.0 - 0.02 - 0.5;
    assert!((rf[2] - (1.0 - fwd / 3.0)).abs() < 1e-4);
    assert_eq!(rf[3], 0.0);
    for _ in 0..60 {
        w.step(DT);
    }
    rig.rangefinders(&w, &mut rf);
    assert!((rf[0] - (1.0 - 0.3 / 2.0)).abs() < 2e-3, "{}", rf[0]);
    assert!(w.touching(0));

    // Mirrored course: same canonical readings.
    let mut m = cs.clone();
    for pl in &mut m.terrain {
        for p in &mut pl.points {
            p.x = -p.x;
        }
    }
    m.goal.x = -8.0;
    let rig = Rig::new(&spec, &m);
    let w = rig.world();
    rig.rangefinders(&w, &mut rf);
    assert!((rf[2] - (1.0 - fwd / 3.0)).abs() < 1e-4);
}

#[test]
fn rays_rotate_with_the_body() {
    let t = Arc::new(Terrain::new(&[vec![Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)]], 0.02).unwrap());
    let model = Arc::new(
        RobotModel::new(
            &[BodyDef {
                shape: Shape::Circle {
                    center: Vec2::ZERO,
                    radius: 0.1,
                },
                density: 10.0,
                friction: 1.0,
                fixed: false,
            }],
            &[],
            Settings::default(),
        )
        .unwrap(),
    );
    let mut w = World::new(&model, &t, Vec2::new(0.0, 1.0));
    // Pointing along +x in the body frame, body rotated by −90°: points down.
    w.set_body_transform(0, Vec2::new(0.0, 1.0), -std::f32::consts::FRAC_PI_2);
    let d = w.body_rotation(0).rotate(Vec2::new(1.0, 0.0));
    let hit = w.ray_cast(w.body_point(0, Vec2::ZERO), d, 5.0).unwrap();
    assert!((hit - 0.98).abs() < 1e-4, "{hit}");
}

#[test]
fn closest_distance_to_a_point() {
    let spec = robot("rover");
    let rig = Rig::new(&spec, &course("flat-run"));
    let w = rig.world();
    let o = rig.offset;
    // Front wheel: centre (0.45, 0.25) + offset, radius 0.25.
    let c = o + Vec2::new(0.45, 0.25);
    let p = c + Vec2::new(1.0, 0.0);
    assert!((w.body_distance_to_point(2, p) - 0.75).abs() < 1e-5);
    assert!((w.distance_to_point(p) - 0.75).abs() < 1e-5);
    // Body capsule (−0.45..0.45 at y 0.3, r 0.1): a point 0.5 above its middle.
    let q = o + Vec2::new(0.0, 0.8);
    assert!((w.body_distance_to_point(0, q) - 0.4).abs() < 1e-5);
    assert_eq!(w.distance_to_point(o + Vec2::new(0.45, 0.25)), 0.0, "inside");
}

#[test]
fn transforms_follow_the_protocol_convention() {
    // A joint's anchor transformed with either body's transform coincides,
    // and the transform angle difference equals the joint angle (mod 2π).
    let spec = robot("biped");
    let rig = Rig::new(&spec, &course("flat-run"));
    let mut w = rig.world();
    let mut tf = vec![0.0f32; 3 * spec.parts.len()];
    w.write_transforms(&mut tf);
    for (i, p) in spec.parts.iter().enumerate() {
        assert_eq!(tf[3 * i + 2], 0.0, "rest angle is 0");
        assert!(Vec2::new(tf[3 * i], tf[3 * i + 1]).distance(rig.offset) < 1e-6);
        let c = spec::vec2(p.shape.center());
        assert!(w.body_center(i).distance(rig.offset + c) < 1e-6);
    }
    let mut pol = RandomPolicy::new(3, 12);
    let mut act = vec![0.0; rig.n_out()];
    let mut moved = false;
    for _ in 0..240 {
        pol.act(&mut act);
        tick(&mut w, &spec, &act);
        w.write_transforms(&mut tf);
        for (k, j) in spec.joints.iter().enumerate() {
            let ia = spec.part_index(j.a).unwrap();
            let ib = spec.part_index(j.b).unwrap();
            let to_world = |i: usize, p: Vec2| {
                let (s, c) = tf[3 * i + 2].sin_cos();
                Vec2::new(tf[3 * i] + c * p.x - s * p.y, tf[3 * i + 1] + s * p.x + c * p.y)
            };
            let anchor = spec::vec2(j.anchor);
            assert!(to_world(ia, anchor).distance(to_world(ib, anchor)) < 0.01);
            let rel = tf[3 * ib + 2] - tf[3 * ia + 2];
            let d = (rel - w.joint_angle(k)).rem_euclid(std::f32::consts::TAU);
            assert!(d < 1e-3 || d > std::f32::consts::TAU - 1e-3, "{rel} vs {}", w.joint_angle(k));
        }
        moved |= tf.iter().skip(2).step_by(3).any(|a| a.abs() > 0.2);
    }
    assert!(moved);
}

#[test]
fn worlds_from_one_prototype_are_independent_and_reset_works() {
    let spec = robot("dog");
    let rig = Rig::new(&spec, &course("flat-run"));
    let mut a = rig.world();
    let b = rig.world();
    for _ in 0..30 {
        tick(&mut a, &spec, &[1.0; 8]);
    }
    assert_ne!(a.body_center(0), b.body_center(0));
    let c = a.clone();
    a.reset(rig.offset);
    let mut tfa = vec![0.0; 27];
    let mut tfb = vec![0.0; 27];
    a.write_transforms(&mut tfa);
    b.write_transforms(&mut tfb);
    assert_eq!(tfa, tfb);
    assert_eq!(a.steps(), 0);
    assert_eq!(c.steps(), 30);
    // Friction overrides.
    a.set_body_friction(3, 0.5);
    assert_eq!(a.body_friction(3), 0.5);
    a.set_body_friction(3, f32::NAN);
    assert_eq!(a.body_friction(3), spec.parts[3].friction);
    a.set_body_friction(3, -1.0);
    assert_eq!(a.body_friction(3), 0.0);
}

#[test]
fn model_validation() {
    let ok = BodyDef {
        shape: Shape::Circle {
            center: Vec2::ZERO,
            radius: 0.1,
        },
        density: 1.0,
        friction: 1.0,
        fixed: false,
    };
    let s = Settings::default();
    assert!(matches!(RobotModel::new(&[], &[], s), Err(ModelError::NoBodies)));
    assert!(matches!(RobotModel::new(&[ok; 33], &[], s), Err(ModelError::TooManyBodies(33))));
    let bad = BodyDef { density: f32::NAN, ..ok };
    assert!(matches!(RobotModel::new(&[ok, bad], &[], s), Err(ModelError::BadBody(1))));
    let j = JointDef {
        a: 0,
        b: 0,
        anchor: Vec2::ZERO,
        limits: None,
        stiffness: 0.0,
        damping: 0.0,
    };
    assert!(matches!(RobotModel::new(&[ok, ok], &[j], s), Err(ModelError::BadJoint(0))));
    let j2 = JointDef { b: 1, limits: Some((1.0, -1.0)), ..j };
    assert!(matches!(RobotModel::new(&[ok, ok], &[j2], s), Err(ModelError::BadJoint(0))));
    let s0 = Settings { substeps: 0, ..s };
    assert!(matches!(RobotModel::new(&[ok], &[], s0), Err(ModelError::BadSettings(_))));
    // Mass properties.
    let m = RobotModel::new(&[ok], &[], s).unwrap();
    assert!((m.body_mass(0) - std::f32::consts::PI * 0.01).abs() < 1e-6);
    assert!((m.body_inertia(0) - 0.5 * m.body_mass(0) * 0.01).abs() < 1e-8);
}
