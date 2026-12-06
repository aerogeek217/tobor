//! Contacts: drops, tunnelling, ledges, fast wheels, ghost-edge-free sliding,
//! awkward terrain (vertical faces, pits, overhangs, loops, tiny segments,
//! duplicates, thousands of points).

mod common;
use common::*;
use std::sync::Arc;
use tobor_model::MotorSpec;
use tobor_physics::*;

#[test]
fn presets_dropped_from_0_1_to_30_m_land_without_tunnelling() {
    for name in all_robot_names() {
        let spec = robot(&name);
        for h in [0.1f32, 0.5, 2.0, 5.0, 30.0] {
            let rig = Rig::new(&spec, &flat_course(-50.0, 50.0, 0.0, h, 40.0));
            let mut w = rig.world();
            let rest = vec![0.0; rig.n_out()];
            let mut low = f32::INFINITY;
            let mut landed = false;
            let mut rebound = f32::NEG_INFINITY;
            for _ in 0..6 * 60 {
                tick(&mut w, &spec, &rest);
                let l = rig.lowest_y(&w);
                low = low.min(l);
                if l < 0.05 {
                    landed = true;
                }
                if landed {
                    rebound = rebound.max(l);
                }
            }
            // Surface at y = 0.02.
            assert!(low > 0.0, "{name} from {h} m penetrated to {low}");
            assert!(rebound < 0.3 + 0.05 * h, "{name} from {h} m rebounded to {rebound}");
            let l = rig.lowest_y(&w);
            assert!(l > 0.0 && l < 0.1, "{name} from {h} m rests at {l}");
            assert!(w.max_joint_separation() < 0.005, "{name} from {h} m");
        }
    }
}

#[test]
fn thin_fast_stick_does_not_tunnel() {
    // A 2 cm stick dropped from 40 m (≈ 28 m/s), flat and tilted.
    for angle in [0.0f32, 0.7, 1.5707964] {
        let (s, c) = angle.sin_cos();
        let terrain = Arc::new(Terrain::new(&[vec![Vec2::new(-50.0, 0.0), Vec2::new(50.0, 0.0)]], 0.02).unwrap());
        let model = Arc::new(
            RobotModel::new(
                &[BodyDef {
                    shape: Shape::Capsule {
                        a: Vec2::ZERO,
                        b: Vec2::new(0.6 * c, 0.6 * s),
                        radius: 0.01,
                    },
                    density: 100.0,
                    friction: 1.0,
                    fixed: false,
                }],
                &[],
                Settings::default(),
            )
            .unwrap(),
        );
        let mut w = World::new(&model, &terrain, Vec2::new(0.0, 40.0));
        let mut low = f32::INFINITY;
        for _ in 0..5 * 60 {
            w.step(DT);
            let a = w.body_point(0, Vec2::ZERO).y;
            let b = w.body_point(0, Vec2::new(0.6 * c, 0.6 * s)).y;
            low = low.min(a.min(b) - 0.01);
        }
        assert!(low > 0.0, "angle {angle}: penetrated to {low}");
        assert!(w.touching(0));
    }
}

#[test]
fn rover_flat_out_into_a_ledge_does_not_climb_or_tunnel() {
    let cs = course_from(
        vec![vec![(-10.0, 0.0), (3.0, 0.0), (3.0, 1.0), (20.0, 1.0)]],
        (0.0, 0.0),
        (15.0, 1.0),
    );
    let spec = robot("rover");
    let rig = Rig::new(&spec, &cs);
    let mut w = rig.world();
    let mut max_x = f32::MIN;
    for _ in 0..10 * 60 {
        tick(&mut w, &spec, &[1.0, 1.0]);
        // Wheels (bodies 1, 2) are the front-most parts.
        for i in [1, 2] {
            max_x = max_x.max(w.body_center(i).x + 0.25);
        }
        assert!(rig.core_pos(&w).y < 1.6, "climbed the wall");
        // The grippy (μ 1.2) front wheel may climb the face and peek over
        // its top, but nothing passes through it (the simulator's bound).
        for i in [1, 2] {
            let c = w.body_center(i);
            if c.y < 1.0 {
                assert!(c.x + 0.25 < 3.0 - 0.02 + 0.003, "wheel {i} in the wall: {c:?}");
            }
        }
    }
    assert!(max_x < 3.3, "max_x {max_x}");
    assert!(rig.core_pos(&w).x < 3.0);
    assert!(w.is_finite());
}

#[test]
fn rover_flat_out_into_a_thin_wall_does_not_tunnel() {
    let cs = course_from(
        vec![vec![(-10.0, 0.0), (20.0, 0.0)], vec![(3.0, 0.0), (3.0, 2.0)]],
        (0.0, 0.0),
        (15.0, 0.0),
    );
    let spec = robot("rover");
    let rig = Rig::new(&spec, &cs);
    let mut w = rig.world();
    for _ in 0..8 * 60 {
        tick(&mut w, &spec, &[1.0, 1.0]);
    }
    assert!(rig.core_pos(&w).x < 3.0);
}

#[test]
fn rover_drives_off_a_drop_and_keeps_going() {
    let cs = course_from(
        vec![vec![(-10.0, 2.0), (3.0, 2.0), (3.0, 0.0), (30.0, 0.0)]],
        (0.0, 2.0),
        (25.0, 0.0),
    );
    let spec = robot("rover");
    let rig = Rig::new(&spec, &cs);
    let mut w = rig.world();
    let mut low = f32::INFINITY;
    for _ in 0..8 * 60 {
        tick(&mut w, &spec, &[1.0, 1.0]);
        low = low.min(rig.lowest_y(&w));
        assert!(w.is_finite());
    }
    assert!(low > 0.0, "penetrated the lower floor: {low}");
    assert!(rig.core_pos(&w).x > 12.0, "{:?}", rig.core_pos(&w));
    assert!(w.max_joint_separation() < 0.01);
}

#[test]
fn very_fast_spinning_wheels_stay_on_the_ground() {
    let mut spec = robot("rover");
    for j in &mut spec.joints {
        j.motor = MotorSpec::Spin {
            max_torque: 20_000.0,
            max_speed: 60.0,
        };
    }
    let rig = Rig::new(&spec, &flat_course(-100.0, 200.0, 0.0, 0.0, 190.0));
    let mut w = rig.world();
    let mut low = f32::INFINITY;
    let mut max_v = 0.0f32;
    for k in 0..6 * 60 {
        let a = if k < 4 * 60 { 1.0 } else { -1.0 };
        tick(&mut w, &spec, &[a, a]);
        low = low.min(rig.lowest_y(&w));
        max_v = max_v.max(w.linear_velocity(rig.core()).length());
        assert!(w.is_finite());
    }
    assert!(low > 0.0, "{low}");
    // 60 rad/s × 0.25 m = 15 m/s at most.
    assert!(max_v < 16.0, "{max_v}");
    assert!(w.max_joint_separation() < 0.01);
}

/// Slides a body with initial velocity over `ground` and records its
/// centre and angle every tick.
fn slide(ground: Vec<Vec2>, shape: Shape, friction: f32, v0: Vec2, w0: f32, secs: f32) -> Vec<(Vec2, f32)> {
    let terrain = Arc::new(Terrain::new(&[ground], 0.02).unwrap());
    let model = Arc::new(
        RobotModel::new(
            &[BodyDef {
                shape,
                density: 50.0,
                friction,
                fixed: false,
            }],
            &[],
            Settings::default(),
        )
        .unwrap(),
    );
    let lift = match shape {
        Shape::Capsule { radius, .. } | Shape::Circle { radius, .. } => radius + 0.02,
    };
    let mut w = World::new(&model, &terrain, Vec2::new(0.0, lift));
    // Settle, then launch.
    for _ in 0..30 {
        w.step(DT);
    }
    w.set_body_velocity(0, v0, w0);
    let mut out = Vec::new();
    for _ in 0..(secs * 60.0) as usize {
        w.step(DT);
        out.push((w.body_center(0), w.body_angle(0)));
    }
    out
}

fn chopped(x0: f32, x1: f32, n: usize, jitter: bool) -> Vec<Vec2> {
    let mut s = 3u32;
    let mut pts = vec![Vec2::new(x0, 0.0)];
    for k in 1..n {
        let mut x = x0 + (x1 - x0) * k as f32 / n as f32;
        if jitter {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x += ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * (x1 - x0) / n as f32 * 0.8;
        }
        pts.push(Vec2::new(x, 0.0));
    }
    pts.push(Vec2::new(x1, 0.0));
    pts
}

#[test]
fn sliding_over_collinear_segments_matches_a_single_segment() {
    let shapes = [
        (
            Shape::Capsule {
                a: Vec2::new(-0.3, 0.0),
                b: Vec2::new(0.3, 0.0),
                radius: 0.05,
            },
            0.3,
            Vec2::new(6.0, 0.0),
            0.0,
        ),
        (
            Shape::Circle {
                center: Vec2::ZERO,
                radius: 0.1,
            },
            0.0,
            Vec2::new(8.0, 0.0),
            0.0,
        ),
        (
            // A rolling wheel.
            Shape::Circle {
                center: Vec2::ZERO,
                radius: 0.25,
            },
            1.0,
            Vec2::new(5.0, 0.0),
            -20.0,
        ),
        (
            // A small ball at speed, the classic snag victim.
            Shape::Circle {
                center: Vec2::ZERO,
                radius: 0.01,
            },
            0.1,
            Vec2::new(20.0, 0.0),
            0.0,
        ),
    ];
    for (k, &(shape, mu, v0, w0)) in shapes.iter().enumerate() {
        let one = slide(vec![Vec2::new(-5.0, 0.0), Vec2::new(200.0, 0.0)], shape, mu, v0, w0, 4.0);
        for (n, jitter) in [(400usize, false), (2000, true), (37, true)] {
            let many = slide(chopped(-5.0, 200.0, n, jitter), shape, mu, v0, w0, 4.0);
            let y0 = one[0].0.y;
            for (t, (a, b)) in one.iter().zip(&many).enumerate() {
                assert!((a.0.x - b.0.x).abs() < 0.01, "shape {k} n {n} t {t}: x {} vs {}", a.0.x, b.0.x);
                assert!((b.0.y - y0).abs() < 1e-3, "shape {k} n {n} t {t}: hop/snag y {} vs {y0}", b.0.y);
                assert!(wrap_angle(a.1 - b.1).abs() < 0.01 || w0 != 0.0, "shape {k} n {n}: tipped");
            }
        }
    }
}

/// A ball dropped onto `terrain` at `p` with velocity `v` for `secs`; returns
/// the world and the deepest overlap seen.
fn ball_on(terrain: Arc<Terrain>, r: f32, p: Vec2, v: Vec2, secs: f32) -> (World, f32) {
    let model = Arc::new(
        RobotModel::new(
            &[BodyDef {
                shape: Shape::Circle {
                    center: Vec2::ZERO,
                    radius: r,
                },
                density: 50.0,
                friction: 0.5,
                fixed: false,
            }],
            &[],
            Settings::default(),
        )
        .unwrap(),
    );
    let mut w = World::new(&model, &terrain, p);
    w.set_body_velocity(0, v, 0.0);
    let mut deepest = 0.0f32;
    for _ in 0..(secs * 60.0) as usize {
        w.step(DT);
        assert!(w.is_finite());
        let d = terrain.distance(w.body_center(0)) - r;
        deepest = deepest.min(d);
    }
    (w, deepest)
}

#[test]
fn ball_bouncing_inside_a_closed_box_stays_inside() {
    let sq = vec![
        Vec2::new(-1.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 2.0),
        Vec2::new(-1.0, 2.0),
        Vec2::new(-1.0, 0.0),
    ];
    let t = Arc::new(Terrain::new(&[sq], 0.02).unwrap());
    for v in [Vec2::new(30.0, 17.0), Vec2::new(-80.0, 55.0)] {
        let (w, deepest) = ball_on(t.clone(), 0.1, Vec2::new(0.0, 1.0), v, 5.0);
        let c = w.body_center(0);
        assert!(c.x.abs() < 1.0 && c.y > 0.0 && c.y < 2.0, "escaped: {c:?}");
        assert!(deepest > -0.02, "overlap {deepest}");
    }
}

#[test]
fn overhangs_and_ceilings_are_solid_from_both_sides() {
    // Ground, plus an overhanging shelf: a polyline that goes right, then
    // folds back left above itself.
    let t = Arc::new(
        Terrain::new(
            &[
                vec![Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)],
                vec![Vec2::new(-2.0, 1.0), Vec2::new(2.0, 1.0), Vec2::new(2.0, 1.2), Vec2::new(-1.0, 1.2)],
            ],
            0.02,
        )
        .unwrap(),
    );
    // Dropped on top of the shelf: rests on it.
    let (w, deepest) = ball_on(t.clone(), 0.1, Vec2::new(0.5, 3.0), Vec2::ZERO, 3.0);
    assert!((w.body_center(0).y - (1.2 + 0.02 + 0.1)).abs() < 3e-3, "{:?}", w.body_center(0));
    assert!(deepest > -0.01);
    // Thrown up from below: bounces off the shelf's underside, lands on
    // the ground.
    let (w, deepest) = ball_on(t.clone(), 0.1, Vec2::new(0.0, 0.5), Vec2::new(0.0, 20.0), 3.0);
    assert!(w.body_center(0).y < 1.0, "{:?}", w.body_center(0));
    assert!(deepest > -0.02);
}

#[test]
fn rover_drives_into_a_pit_and_stays_above_its_floor() {
    let cs = course_from(
        vec![vec![(-10.0, 0.0), (3.0, 0.0), (3.0, -1.0), (4.5, -1.0), (4.5, 0.0), (20.0, 0.0)]],
        (0.0, 0.0),
        (15.0, 0.0),
    );
    let spec = robot("rover");
    let rig = Rig::new(&spec, &cs);
    let mut w = rig.world();
    let mut low = f32::INFINITY;
    for _ in 0..8 * 60 {
        tick(&mut w, &spec, &[1.0, 1.0]);
        low = low.min(rig.lowest_y(&w));
    }
    assert!(low > -1.0 + 0.0, "below the pit floor: {low}");
    let c = rig.core_pos(&w);
    assert!(c.x > 2.5 && c.x < 4.6 && c.y < 0.0, "in the pit: {c:?}");
}

#[test]
fn tiny_segments_duplicates_and_thousands_of_points_are_fine() {
    // A wavy floor of 6000 points, 1–5 mm apart in places, with duplicates.
    let mut pts = Vec::new();
    let mut x = -10.0f32;
    let mut k = 0u32;
    while x < 40.0 {
        let y = 0.05 * (x * 1.3).sin() + 0.02 * (x * 7.0).sin();
        pts.push(Vec2::new(x, y));
        if k.is_multiple_of(17) {
            pts.push(Vec2::new(x, y)); // duplicate
        }
        k += 1;
        x += if (10.0..12.0).contains(&x) { 0.001 } else { 0.012 };
    }
    assert!(pts.len() > 5000);
    let terrain = Terrain::new(&[pts.clone()], 0.02).unwrap();
    assert!(terrain.segment_count() < pts.len());
    let poly: Vec<(f32, f32)> = pts.iter().map(|p| (p.x, p.y)).collect();
    let cs = course_from(vec![poly], (0.0, 0.1), (35.0, 0.1));
    for name in ["rover", "dog"] {
        let spec = robot(name);
        let rig = Rig::new(&spec, &cs);
        let mut w = rig.world();
        let mut pol = RandomPolicy::new(1, 10);
        let mut act = vec![0.0; rig.n_out()];
        let mut deepest = 0.0f32;
        for _ in 0..10 * 60 {
            if name == "rover" {
                act.fill(1.0);
            } else {
                pol.act(&mut act);
            }
            tick(&mut w, &spec, &act);
            assert!(w.is_finite());
            for i in 0..w.body_count() {
                if let Some(s) = w.body_min_separation(i) {
                    deepest = deepest.min(s);
                }
            }
        }
        assert!(deepest > -0.02, "{name}: overlap {deepest}");
        if name == "rover" {
            assert!(rig.core_pos(&w).x > 15.0, "rover crossed the fine section: {:?}", rig.core_pos(&w));
        }
    }
}

#[test]
fn vertical_faces_and_steps_on_generated_courses() {
    // Every preset under random actions on hard generated courses (steps,
    // stairs, gaps, hurdles): never non-finite, never deep in the terrain.
    for name in all_robot_names() {
        let spec = robot(&name);
        for seed in 0..3 {
            let cs = generated_course(&spec, seed, 1.0);
            let rig = Rig::new(&spec, &cs);
            let mut w = rig.world();
            let mut pol = RandomPolicy::new(seed as u64, 4);
            let mut act = vec![0.0; rig.n_out()];
            let mut deepest = 0.0f32;
            for _ in 0..10 * 60 {
                pol.act(&mut act);
                if name == "rover" {
                    act.fill(1.0);
                }
                tick(&mut w, &spec, &act);
                assert!(w.is_finite());
                for i in 0..w.body_count() {
                    if let Some(s) = w.body_min_separation(i) {
                        deepest = deepest.min(s);
                    }
                }
            }
            assert!(deepest > -0.03, "{name} seed {seed}: overlap {deepest}");
        }
    }
}

#[test]
fn touching_flags_follow_contact() {
    let spec = robot("biped");
    let rig = Rig::new(&spec, &course("flat-run"));
    let mut w = rig.world();
    assert_eq!(w.touching_mask(), 0, "no contact before the first step");
    for _ in 0..60 {
        tick(&mut w, &spec, &[0.0; 4]);
    }
    // Shins (parts 3 and 5 → bodies 2 and 4) touch; torso and thighs do not.
    assert!(w.touching(2) && w.touching(4));
    assert!(!w.touching(0) && !w.touching(1) && !w.touching(3));
    // Lifted clear: nothing touches.
    let t = Arc::new(Terrain::new(&[vec![Vec2::new(-10.0, -5.0), Vec2::new(10.0, -5.0)]], 0.02).unwrap());
    let mut w2 = World::new(&rig.model, &t, rig.offset);
    w2.step(DT);
    assert_eq!(w2.touching_mask(), 0);
}
