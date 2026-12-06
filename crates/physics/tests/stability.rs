//! Rest and stability: presets hold their pose, boxes rest on slopes below
//! the friction angle and slide above it, passive scenes never gain energy.

mod common;
use common::*;
use std::sync::Arc;
use tobor_physics::*;

#[test]
fn presets_hold_rest_pose_for_20s_without_drift_jitter_or_creep() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let rig = Rig::new(&spec, &course("flat-run"));
        let mut w = rig.world();
        let rest = vec![0.0; rig.n_out()];
        for _ in 0..60 {
            tick(&mut w, &spec, &rest);
        }
        let core = rig.core();
        let p1 = rig.core_pos(&w);
        let mut max_v = 0.0f32;
        let mut max_v_late = 0.0f32;
        for t in 0..20 * 60 {
            tick(&mut w, &spec, &rest);
            let v = w.linear_velocity(core).length().max(w.angular_velocity(core).abs());
            max_v = max_v.max(v);
            if t > 10 * 60 {
                max_v_late = max_v_late.max(v);
            }
            for i in 0..w.body_count() {
                assert!(w.linear_velocity(i).length() < 0.01, "{name} body {i} moving at {t}");
            }
        }
        let p2 = rig.core_pos(&w);
        assert!(p1.distance(p2) < 1e-3, "{name} drifted {p1:?} → {p2:?}");
        assert!(max_v < 1e-3, "{name} jitters: {max_v}");
        assert!(max_v_late <= max_v + 1e-9, "{name}: jitter grows");
        assert!(w.body_angle(core).abs() < 0.01, "{name} tilted {}", w.body_angle(core));
        for (k, j) in spec.joints.iter().enumerate() {
            if j.motor.is_driven() && j.limits.is_some() {
                assert!(w.joint_angle(k).abs() < 0.01, "{name} joint {} sags {}", j.id, w.joint_angle(k));
            }
        }
        // Resting on, not in, the ground (surface at y = 0.02).
        let low = rig.lowest_y(&w);
        assert!(low > 0.015 && low < 0.025, "{name} rests at {low}");
    }
}

#[test]
fn neutral_actions_on_every_preset_course_stay_calm() {
    for name in all_robot_names() {
        let spec = robot(&name);
        for cname in ["flat-run", "ledges", "rolling-hills", "westward"] {
            let rig = Rig::new(&spec, &course(cname));
            let mut w = rig.world();
            let zero = vec![0.0; rig.n_out()];
            for t in 0..20 * 60 {
                tick(&mut w, &spec, &zero);
                if t > 5 * 60 {
                    let v = w.linear_velocity(rig.core()).length();
                    assert!(v < 0.3, "{name} on {cname} at {t}: {v}");
                }
            }
            assert!(w.is_finite());
            let p = rig.core_pos(&w);
            assert!(p.x.abs() < 3.0 && p.y > -0.5 && p.y < 3.0, "{name} on {cname}: {p:?}");
        }
    }
}

/// A flat "box" (a horizontal capsule) on a plane inclined by `deg`.
fn box_on_slope(deg: f32, friction: f32, secs: f32) -> (Vec2, Vec2, World) {
    let th = deg.to_radians();
    let dir = Vec2::new(th.cos(), th.sin());
    let terrain = Arc::new(Terrain::new(&[vec![dir * -30.0, dir * 30.0]], 0.02).unwrap());
    let model = Arc::new(
        RobotModel::new(
            &[BodyDef {
                shape: Shape::Capsule {
                    a: Vec2::new(-0.3, 0.0),
                    b: Vec2::new(0.3, 0.0),
                    radius: 0.1,
                },
                density: 100.0,
                friction,
                fixed: false,
            }],
            &[],
            Settings::default(),
        )
        .unwrap(),
    );
    let mut w = World::new(&model, &terrain, Vec2::ZERO);
    // Lay it on the slope, 1 mm above the surface.
    let n = dir.perp();
    w.set_body_transform(0, n * (0.1 + 0.02 + 0.001), th);
    let start = w.body_center(0);
    for _ in 0..(secs * 60.0) as usize {
        w.step(DT);
    }
    (start, w.body_center(0), w)
}

#[test]
fn box_rests_on_slopes_below_the_friction_angle() {
    // μ = 0.6 (× terrain 1.0): friction angle ≈ 31°.
    for deg in [0.0f32, 10.0, 20.0, 28.0] {
        let (a, b, w) = box_on_slope(deg, 0.6, 20.0);
        assert!(a.distance(b) < 5e-3, "{deg}°: crept {}", a.distance(b));
        assert!(w.linear_velocity(0).length() < 1e-3, "{deg}°");
        assert!(w.touching(0));
    }
}

#[test]
fn box_slides_above_the_friction_angle_at_the_coulomb_rate() {
    let mu = 0.3f32;
    for deg in [25.0f32, 40.0] {
        let th = deg.to_radians();
        let secs = 1.5;
        let (a, b, w) = box_on_slope(deg, mu, secs);
        let d = a.distance(b);
        // s = ½ a t² with a = g (sin θ − μ cos θ).
        let acc = 9.81 * (th.sin() - mu * th.cos());
        let expect = 0.5 * acc * secs * secs;
        assert!((d - expect).abs() < 0.08 * expect, "{deg}°: slid {d} vs {expect}");
        assert!(b.y < a.y, "slides downhill");
        assert!(w.body_angle(0).sub_angle(th).abs() < 0.01, "slides flat, does not tumble");
    }
}

trait SubAngle {
    fn sub_angle(self, o: f32) -> f32;
}
impl SubAngle for f32 {
    fn sub_angle(self, o: f32) -> f32 {
        wrap_angle(self - o)
    }
}

/// A pendulum: a fixed pivot body and a capsule arm hanging from it.
fn pendulum(len: f32, damping: f32) -> (Arc<RobotModel>, Arc<Terrain>) {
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
                        b: Vec2::new(0.0, -len),
                        radius: 0.02,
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
                damping,
            }],
            Settings::default(),
        )
        .unwrap(),
    );
    (model, terrain)
}

fn release(w: &mut World, angle: f32) {
    // Rotate the arm about the pivot (the design-space origin).
    w.set_body_transform(1, Vec2::ZERO, angle);
}

#[test]
fn pendulum_period_matches_theory() {
    let len = 1.0;
    let (model, terrain) = pendulum(len, 0.0);
    let m = model.body_mass(1);
    let d = len / 2.0;
    let i_pivot = model.body_inertia(1) + m * d * d;
    let theory = 2.0 * std::f32::consts::PI * (i_pivot / (m * 9.81 * d)).sqrt();
    let mut w = World::new(&model, &terrain, Vec2::ZERO);
    release(&mut w, 0.1);
    let mut crossings = Vec::new();
    let mut prev = w.joint_angle(0);
    for k in 1..=(12.0 * 60.0) as usize {
        w.step(DT);
        let a = w.joint_angle(0);
        if prev > 0.0 && a <= 0.0 {
            // Linear interpolation of the downward zero crossing.
            crossings.push((k as f32 - 1.0 + prev / (prev - a)) * DT);
        }
        prev = a;
    }
    assert!(crossings.len() >= 5);
    let period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f32;
    assert!((period - theory).abs() < 0.02 * theory, "period {period} vs {theory}");
    // Amplitude barely decays (soft step damps only slightly).
    let mut max_late = 0.0f32;
    for _ in 0..120 {
        w.step(DT);
        max_late = max_late.max(w.joint_angle(0).abs());
    }
    assert!(max_late > 0.09 && max_late < 0.1 + 1e-3, "amplitude {max_late}");
}

#[test]
fn passive_pendulum_never_gains_energy() {
    for angle in [0.5f32, 1.5, 3.0] {
        let (model, terrain) = pendulum(0.8, 0.0);
        let mut w = World::new(&model, &terrain, Vec2::ZERO);
        release(&mut w, angle);
        let e0 = w.kinetic_energy() + w.potential_energy();
        let scale = model.body_mass(1) * 9.81 * 0.8;
        let mut emax = e0;
        for _ in 0..(20.0 * 60.0) as usize {
            w.step(DT);
            let e = w.kinetic_energy() + w.potential_energy();
            emax = emax.max(e);
            assert!(w.max_joint_separation() < 1e-3);
        }
        assert!(emax - e0 < 0.005 * scale, "angle {angle}: energy rose by {} J", emax - e0);
    }
}

#[test]
fn damped_pendulum_settles() {
    let (model, terrain) = pendulum(0.8, 0.5);
    let mut w = World::new(&model, &terrain, Vec2::ZERO);
    release(&mut w, 1.0);
    for _ in 0..(10.0 * 60.0) as usize {
        w.step(DT);
    }
    assert!(w.joint_angle(0).abs() < 0.01, "{}", w.joint_angle(0));
}

#[test]
fn dropped_ball_never_gains_energy_and_comes_to_rest() {
    let terrain = Arc::new(Terrain::new(&[vec![Vec2::new(-50.0, 0.0), Vec2::new(50.0, 0.0)]], 0.02).unwrap());
    for (h, r) in [(0.5f32, 0.2f32), (10.0, 0.05), (30.0, 0.3)] {
        let model = Arc::new(
            RobotModel::new(
                &[BodyDef {
                    shape: Shape::Circle {
                        center: Vec2::ZERO,
                        radius: r,
                    },
                    density: 30.0,
                    friction: 0.8,
                    fixed: false,
                }],
                &[],
                Settings::default(),
            )
            .unwrap(),
        );
        let mut w = World::new(&model, &terrain, Vec2::new(0.0, h));
        let e0 = w.kinetic_energy() + w.potential_energy();
        let mut landed = false;
        let mut max_after = f32::MIN;
        for _ in 0..(6.0 * 60.0) as usize {
            w.step(DT);
            let e = w.kinetic_energy() + w.potential_energy();
            assert!(e <= e0 + 1e-3 * e0.abs().max(1.0), "h {h}: energy {e} > {e0}");
            let y = w.body_center(0).y - r;
            assert!(y > 0.0, "h {h}: penetrated to {y}");
            if w.touching(0) {
                landed = true;
            }
            if landed {
                max_after = max_after.max(y);
            }
        }
        assert!(max_after < 0.05 + 0.01 * h, "h {h}: rebound {max_after}");
        let y = w.body_center(0).y - r;
        assert!((y - 0.02).abs() < 2e-3, "h {h}: rests at {y}");
        assert!(w.linear_velocity(0).length() < 1e-3);
    }
}
