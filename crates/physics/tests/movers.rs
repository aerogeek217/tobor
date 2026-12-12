//! Moving course parts at the engine level: schedules, carrying, hinges,
//! contacts between every pair of shapes, no tunnelling, queries,
//! determinism and capacity.

mod common;
use common::{DT, v};
use std::sync::Arc;
use tobor_model::{AngleLimits, Motion, MovingPart};
use tobor_physics::*;

fn terrain(points: &[(f32, f32)]) -> Arc<Terrain> {
    let pts: Vec<Vec2> = points.iter().map(|&(x, y)| v(x, y)).collect();
    Arc::new(Terrain::new(&[pts], 0.02).unwrap())
}

fn flat() -> Arc<Terrain> {
    terrain(&[(-30.0, 0.0), (30.0, 0.0)])
}

fn ball(x: f32, y: f32, r: f32, density: f32) -> BodyDef {
    BodyDef {
        shape: Shape::Circle { center: v(x, y), radius: r },
        density,
        friction: 1.0,
        fixed: false,
    }
}

fn bar(a: (f32, f32), b: (f32, f32), r: f32, density: f32) -> BodyDef {
    BodyDef {
        shape: Shape::Capsule {
            a: v(a.0, a.1),
            b: v(b.0, b.1),
            radius: r,
        },
        density,
        friction: 1.0,
        fixed: false,
    }
}

/// A robot body parked far away that touches nothing (for mover-only rigs).
fn parked() -> BodyDef {
    BodyDef {
        fixed: true,
        ..ball(-1000.0, 500.0, 0.1, 10.0)
    }
}

fn mover(shape: impl Into<MoverShape>, motion: MoverMotion) -> MoverDef {
    MoverDef {
        shape: shape.into(),
        friction: 1.0,
        motion,
    }
}

fn capsule(a: (f32, f32), b: (f32, f32), r: f32) -> Shape {
    Shape::Capsule {
        a: v(a.0, a.1),
        b: v(b.0, b.1),
        radius: r,
    }
}

fn circle(x: f32, y: f32, r: f32) -> Shape {
    Shape::Circle { center: v(x, y), radius: r }
}

fn world(bodies: &[BodyDef], movers: &[MoverDef], t: &Arc<Terrain>) -> World {
    let model = Arc::new(RobotModel::new(bodies, &[], Settings::default()).unwrap());
    let set = Arc::new(MoverSet::new(movers).unwrap());
    World::with_movers(&model, t, &set, Vec2::ZERO)
}

/// Steps on the tick clock `k / 60` (as the simulator does).
fn run(w: &mut World, from_tick: u64, ticks: u64) {
    for k in from_tick..from_tick + ticks {
        w.step_to(DT, ((k + 1) as f64 / 60.0) as f32);
    }
}

fn slide(travel: (f32, f32), period: f32) -> MoverMotion {
    MoverMotion::Slide {
        travel: v(travel.0, travel.1),
        period,
    }
}

#[test]
fn schedule_matches_the_contract_function_bit_for_bit() {
    let parts = [
        MovingPart {
            id: 1,
            shape: tobor_model::MoverShape::Capsule {
                a: tobor_model::Vec2::new(1.0, 2.0),
                b: tobor_model::Vec2::new(3.0, 2.5),
                radius: 0.1,
            },
            friction: 1.0,
            motion: Motion::Slide {
                travel: tobor_model::Vec2::new(4.0, -1.5),
                period: 3.7,
            },
        },
        MovingPart {
            id: 2,
            shape: tobor_model::MoverShape::Capsule {
                a: tobor_model::Vec2::new(10.0, 1.0),
                b: tobor_model::Vec2::new(12.0, 1.0),
                radius: 0.05,
            },
            friction: 0.8,
            motion: Motion::Turn {
                pivot: tobor_model::Vec2::new(11.0, 1.0),
                speed: -1.3,
            },
        },
    ];
    let defs: Vec<MoverDef> = parts.iter().map(spec::mover_def).collect();
    for k in 0..5000 {
        let t = (k as f64 / 60.0) as f32;
        for (p, d) in parts.iter().zip(&defs) {
            let a = p.scheduled_transform(t).unwrap();
            let b = d.motion.scheduled_transform(t).unwrap();
            assert_eq!((a.0.to_bits(), a.1.to_bits(), a.2.to_bits()), (b.0.to_bits(), b.1.to_bits(), b.2.to_bits()));
        }
    }
    // And in a world, tick by tick, with something resting on them.
    let t = flat();
    let mut w = world(&[ball(2.0, 2.8, 0.2, 50.0)], &defs, &t);
    for k in 0..600u64 {
        let time = ((k + 1) as f64 / 60.0) as f32;
        w.step_to(DT, time);
        for (m, p) in parts.iter().enumerate() {
            let (o, a) = w.mover_transform(m);
            let want = p.scheduled_transform(time).unwrap();
            assert_eq!((o.x.to_bits(), o.y.to_bits(), a.to_bits()), (want.0.to_bits(), want.1.to_bits(), want.2.to_bits()), "tick {k}");
        }
    }
    // At time 0 everything is as drawn.
    let w = world(&[parked()], &defs, &t);
    assert_eq!(w.mover_transform(0), (Vec2::ZERO, 0.0));
    assert_eq!(w.mover_transform(1), (Vec2::ZERO, 0.0));
}

#[test]
fn a_ball_rides_a_lift_up_and_back_down() {
    let t = flat();
    // A platform 1 m above ground that rises 1.5 m and comes back in 4 s.
    let lift = mover(capsule((-1.0, 1.0), (1.0, 1.0), 0.05), slide((0.0, 1.5), 4.0));
    let mut w = world(&[ball(0.0, 1.27, 0.2, 100.0)], &[lift], &t);
    run(&mut w, 0, 30);
    let rest = w.body_center(0).y - w.mover_transform(0).0.y;
    assert!((rest - 1.25).abs() < 0.01, "resting on the platform: {rest}");
    let mut tick = 30;
    let mut max_err = 0.0f32;
    while tick < 240 {
        run(&mut w, tick, 1);
        tick += 1;
        let (o, _) = w.mover_transform(0);
        max_err = max_err.max((w.body_center(0).y - (1.25 + o.y)).abs());
        assert!(w.touching(0), "still touching at tick {tick}");
    }
    assert!(max_err < 0.01, "ball height follows the platform within {max_err} m");
    assert!((w.body_center(0).y - 1.25).abs() < 0.01, "back down: {}", w.body_center(0).y);
    assert!(w.body_center(0).x.abs() < 0.01, "no drift: {}", w.body_center(0).x);
}

#[test]
fn a_foot_on_a_sliding_platform_is_carried_there_and_back() {
    let t = flat();
    // Horizontal travel of 2 m there and back in 4 s; peak speed 1.57 m/s.
    let platform = mover(capsule((-1.5, 1.0), (1.5, 1.0), 0.05), slide((2.0, 0.0), 4.0));
    let foot = bar((-0.3, 1.14), (0.3, 1.14), 0.08, 200.0);
    let mut w = world(&[foot], &[platform], &t);
    run(&mut w, 0, 120);
    let x_there = w.body_center(0).x;
    assert!((x_there - 2.0).abs() < 0.03, "carried there: {x_there}");
    // Ground velocity is the platform's (here at rest, at the turn).
    run(&mut w, 120, 60);
    let gv = w.ground_velocity(0);
    let (pv, _) = w.mover_velocity(0);
    assert!((gv - pv).length() < 1e-4 && pv.x < -1.0, "ground velocity {gv:?}, platform {pv:?}");
    run(&mut w, 180, 60);
    let x_back = w.body_center(0).x;
    assert!(x_back.abs() < 0.03, "and back: {x_back}");
    // Two contact points: the foot lies along the platform.
    let n = w.pair_contacts().filter(|c| c.a == BodyRef::Robot(0) && c.separation < 0.005).count();
    assert_eq!(n, 2, "a capsule lying on a capsule has two contacts");
}

#[test]
fn a_ball_on_a_sliding_platform_rolls_as_a_disc_should() {
    let t = flat();
    // A rolling disc on an accelerating surface gets a third of its
    // acceleration: after half a period (platform at rest, 2 m away) the
    // ball has moved 2/3 m, and it is back after a full period.
    let platform = mover(capsule((-3.0, 1.0), (3.0, 1.0), 0.05), slide((2.0, 0.0), 4.0));
    let mut w = world(&[ball(0.0, 1.26, 0.2, 100.0)], &[platform], &t);
    run(&mut w, 0, 120);
    let x = w.body_center(0).x;
    assert!((x - 2.0 / 3.0).abs() < 0.05, "half way: {x}");
    run(&mut w, 120, 120);
    let x = w.body_center(0).x;
    assert!(x.abs() < 0.05, "back: {x}");
}

#[test]
fn a_robot_part_on_a_turning_bar_turns_with_it() {
    let t = flat();
    let turner = mover(
        capsule((-1.5, 1.0), (1.5, 1.0), 0.05),
        MoverMotion::Turn {
            pivot: v(0.0, 1.0),
            speed: 0.3,
        },
    );
    let foot = bar((0.3, 1.14), (0.9, 1.14), 0.08, 200.0);
    let mut w = world(&[foot], &[turner], &t);
    run(&mut w, 0, 60);
    let angle = w.body_angle(0);
    assert!((angle - 0.3).abs() < 0.02, "the part turned with the bar: {angle}");
    // It stays where it was on the bar: the bar turned it about the pivot.
    let (s, c) = 0.3f32.sin_cos();
    let want = v(0.0, 1.0) + v(0.6 * c - 0.13 * s, 0.6 * s + 0.13 * c);
    let got = w.body_center(0);
    assert!((got - want).length() < 0.03, "{got:?} vs {want:?}");
    assert!(w.touching(0) && w.touching_movers_mask() & 1 == 1);
}

#[test]
fn a_seesaw_tips_under_a_weight_and_stops_at_its_limit() {
    let t = flat();
    let seesaw = mover(
        capsule((-1.5, 1.0), (1.5, 1.0), 0.05),
        MoverMotion::Hinge {
            pivot: v(0.0, 1.0),
            density: 50.0,
            limits: Some((-0.3, 0.3)),
            damping: 0.5,
        },
    );
    // A heavy block lying on the right arm.
    let block = mover(
        capsule((0.8, 1.2), (1.2, 1.2), 0.1),
        MoverMotion::Loose { density: 400.0 },
    );
    let mut w = world(&[parked()], &[seesaw, block], &t);
    let mut lowest = 0.0f32;
    for k in 0..180 {
        run(&mut w, k, 1);
        lowest = lowest.min(w.hinge_angle(0));
    }
    let a = w.hinge_angle(0);
    assert!((a + 0.3).abs() < 0.02, "tipped to its limit: {a}");
    assert!(lowest > -0.33, "never far past the limit: {lowest}");
    // The pivot stays put.
    let (o, ang) = w.mover_transform(0);
    let pivot = o + Rot::from_angle(ang).rotate(v(0.0, 1.0));
    assert!((pivot - v(0.0, 1.0)).length() < 0.01, "pivot {pivot:?}");
    // The block is still on the arm (friction 1 > tan 0.3).
    let bc = w.mover_center(1);
    assert!(bc.x > 0.7 && bc.y > 0.6, "block at {bc:?}");
}

#[test]
fn a_hinge_without_limits_swings_like_a_pendulum_and_damping_stops_it() {
    let t = flat();
    // A bar hanging from its end, drawn horizontal: it swings down.
    let free = mover(
        capsule((0.0, 3.0), (1.0, 3.0), 0.05),
        MoverMotion::Hinge {
            pivot: v(0.0, 3.0),
            density: 20.0,
            limits: None,
            damping: 0.0,
        },
    );
    let mut w = world(&[parked()], &[free], &t);
    let mut min_angle = 0.0f32;
    for k in 0..120 {
        run(&mut w, k, 1);
        min_angle = min_angle.min(w.hinge_angle(0));
    }
    assert!(min_angle < -2.9, "swung through the bottom to the other side: {min_angle}");
    let damped = mover(
        capsule((0.0, 3.0), (1.0, 3.0), 0.05),
        MoverMotion::Hinge {
            pivot: v(0.0, 3.0),
            density: 20.0,
            limits: None,
            damping: 2.0,
        },
    );
    let mut w = world(&[parked()], &[damped], &t);
    run(&mut w, 0, 600);
    let a = w.hinge_angle(0);
    assert!((a + std::f32::consts::FRAC_PI_2).abs() < 0.02, "hangs straight down: {a}");
    assert!(w.mover_velocity(0).1.abs() < 0.01);
}

#[test]
fn huge_hinge_damping_is_stable() {
    // A 40 m seesaw of density 100 (≈ 2.4 t, I ≈ 3·10⁵ kg·m²) with damping
    // 10⁷ N·m·s/rad and a 5.6 t block on one end: the torque (≈ 10⁶ N·m)
    // turns it at about 0.1 rad/s until it stops at its limit.
    let t = flat();
    let seesaw = |damping: f32| {
        mover(
            capsule((-20.0, 5.0), (20.0, 5.0), 0.3),
            MoverMotion::Hinge {
                pivot: v(0.0, 5.0),
                density: 100.0,
                limits: Some((-0.2, 0.2)),
                damping,
            },
        )
    };
    let block = mover(capsule((17.0, 5.8), (19.0, 5.8), 0.5), MoverMotion::Loose { density: 2000.0 });
    let mut w = world(&[parked()], &[seesaw(1.0e7), block], &t);
    run(&mut w, 0, 30);
    let early = w.hinge_angle(0);
    let mut lowest = 0.0f32;
    for k in 30..480 {
        run(&mut w, k, 1);
        lowest = lowest.min(w.hinge_angle(0));
        assert!(w.is_finite(), "tick {k}");
    }
    assert!(early < -0.005 && early > -0.1, "turning slowly at first: {early}");
    let a = w.hinge_angle(0);
    assert!((a + 0.2).abs() < 0.02, "at its limit after 8 s: {a}");
    assert!(lowest > -0.23, "{lowest}");
    let (o, ang) = w.mover_transform(0);
    let pivot = o + Rot::from_angle(ang).rotate(v(0.0, 5.0));
    assert!((pivot - v(0.0, 5.0)).length() < 0.02, "pivot {pivot:?}");
    let bc = w.mover_center(1);
    assert!(bc.x > 15.0 && bc.y > 1.0, "block still on the arm: {bc:?}");
    // At the contract's maximum (10⁸) it barely moves, and stays finite.
    let mut w = world(&[parked()], &[seesaw(1.0e8), block], &t);
    run(&mut w, 0, 120);
    assert!(w.is_finite());
    let a = w.hinge_angle(0);
    assert!(a < 0.0 && a > -0.05, "{a}");
}

#[test]
fn generated_courses_with_moving_parts_start_calm() {
    // Every kind of generated moving part, over many seeds and
    // difficulties: nothing is flung at tick 0, nothing sinks or explodes,
    // and a rover driving at random stays finite.
    let rover = common::robot("rover");
    let mut checked = [0usize; 3];
    for seed in 0..40u32 {
        let difficulty = (seed % 5) as f32 / 4.0;
        let spec = tobor_terrain::generate(&tobor_model::GenParams {
            seed,
            difficulty,
            scale: rover.scale(),
            length: 30.0 * rover.scale(),
            features: vec![
                tobor_model::TerrainFeature::Flat,
                tobor_model::TerrainFeature::Platform,
                tobor_model::TerrainFeature::Seesaw,
                tobor_model::TerrainFeature::Loose,
            ],
        });
        assert!(tobor_model::validate_course(&spec).iter().all(|i| i.severity != tobor_model::Severity::Error), "seed {seed}");
        let rig = common::Rig::new(&rover, &spec);
        let set = Arc::new(spec::movers(&rig.course).unwrap());
        let mut w = World::with_movers(&rig.model, &rig.terrain, &set, rig.offset);
        let rest = vec![0.0; rig.n_out()];
        let start: Vec<Vec2> = (0..w.mover_count()).map(|k| w.mover_center(k)).collect();
        for k in 0..60u64 {
            common::set_actions(&mut w, &rover, &rest, None);
            w.step_to(DT, ((k + 1) as f64 / 60.0) as f32);
            if k == 0 {
                for (m, part) in rig.course.movers.iter().enumerate() {
                    if !part.motion.is_scheduled() {
                        let (vel, omega) = w.mover_velocity(m);
                        assert!(vel.length() < 0.3 && omega.abs() < 1.0, "seed {seed} mover {m} flung: {vel:?} {omega}");
                    }
                }
            }
        }
        for (m, part) in rig.course.movers.iter().enumerate() {
            match part.motion {
                tobor_model::Motion::Loose { .. } => {
                    checked[2] += 1;
                    let d = w.mover_center(m).distance(start[m]);
                    // Only what the robot touches may move.
                    if w.pair_contacts().all(|c| c.b != BodyRef::Mover(m)) {
                        assert!(d < 0.05, "seed {seed} loose {m} drifted {d} m");
                    }
                }
                tobor_model::Motion::Hinge { limits, .. } => {
                    checked[1] += 1;
                    let a = w.hinge_angle(m);
                    if let Some(l) = limits {
                        assert!(a >= l.min - 0.05 && a <= l.max + 0.05, "seed {seed} hinge {m} at {a}, {l:?}");
                    }
                }
                _ => checked[0] += 1,
            }
        }
        let mut pol = common::RandomPolicy::new(seed as u64, 10);
        let mut act = vec![0.0; rig.n_out()];
        for k in 60..600u64 {
            pol.act(&mut act);
            common::set_actions(&mut w, &rover, &act, None);
            w.step_to(DT, ((k + 1) as f64 / 60.0) as f32);
        }
        assert!(w.is_finite(), "seed {seed}");
    }
    assert!(checked.iter().all(|&n| n > 0), "every kind generated: {checked:?}");
}

#[test]
fn every_pair_of_shapes_rests_stably() {
    let t = flat();
    // Robot part on mover, for capsule/circle on capsule/circle, each over
    // a static (zero-speed turner) mover, side by side.
    let cases: [(BodyDef, Shape); 4] = [
        (bar((-0.3, 0.0), (0.3, 0.0), 0.06, 100.0), capsule((-1.0, 0.0), (1.0, 0.0), 0.05)),
        (ball(0.0, 0.0, 0.15, 100.0), capsule((-1.0, 0.0), (1.0, 0.0), 0.05)),
        (bar((-0.3, 0.0), (0.3, 0.0), 0.06, 100.0), circle(0.0, 0.0, 0.5)),
        (ball(0.0, 0.0, 0.15, 100.0), circle(0.0, 0.0, 0.5)),
    ];
    for (n, (body, shape)) in cases.into_iter().enumerate() {
        let top = match shape {
            Shape::Capsule { radius, .. } => 1.0 + radius,
            Shape::Circle { radius, .. } => 1.0 + radius,
        };
        let shape = match shape {
            Shape::Capsule { a, b, radius } => Shape::Capsule {
                a: a + v(0.0, 1.0),
                b: b + v(0.0, 1.0),
                radius,
            },
            Shape::Circle { center, radius } => Shape::Circle {
                center: center + v(0.0, 1.0),
                radius,
            },
        };
        let lift = top + body.shape.radius() + 0.005;
        let body = match body.shape {
            Shape::Capsule { a, b, radius } => BodyDef {
                shape: Shape::Capsule {
                    a: a + v(0.0, lift),
                    b: b + v(0.0, lift),
                    radius,
                },
                ..body
            },
            Shape::Circle { center, radius } => BodyDef {
                shape: Shape::Circle {
                    center: center + v(0.0, lift),
                    radius,
                },
                ..body
            },
        };
        let still = mover(shape, MoverMotion::Turn { pivot: v(0.0, 1.0), speed: 0.0 });
        let mut w = world(&[body], &[still], &t);
        run(&mut w, 0, 180);
        let c = w.body_center(0);
        let want = top + body.shape.radius();
        assert!((c.y - want).abs() < 0.01, "case {n}: resting height {} vs {want}", c.y);
        assert!(c.x.abs() < 0.01, "case {n}: slid to {}", c.x);
        assert!(w.linear_velocity(0).length() < 0.01, "case {n}: still moving");
        assert!(w.touching(0), "case {n}: touching");
        let min_sep = w.pair_contacts().map(|c| c.separation).fold(f32::INFINITY, f32::min);
        assert!(min_sep > -0.01, "case {n}: overlap {min_sep}");
    }
}

#[test]
fn loose_and_hinged_parts_collide_with_terrain_and_each_other() {
    let t = terrain(&[(-10.0, 3.0), (-5.0, 0.0), (5.0, 0.0), (10.0, 3.0)]);
    // A ball dropped on a loose bar lying on the ground; a second ball on
    // a slope rolls down into the bar.
    let movers = [
        mover(capsule((-1.0, 0.1), (1.0, 0.1), 0.08), MoverMotion::Loose { density: 100.0 }),
        mover(circle(0.0, 1.0, 0.2), MoverMotion::Loose { density: 100.0 }),
        mover(circle(-7.0, 2.0, 0.2), MoverMotion::Loose { density: 100.0 }),
    ];
    let mut w = world(&[parked()], &movers, &t);
    run(&mut w, 0, 600);
    let bar_c = w.mover_center(0);
    assert!((bar_c.y - 0.1).abs() < 0.02, "bar rests on the ground: {bar_c:?}");
    for k in 1..3 {
        let c = w.mover_center(k);
        assert!(c.y > 0.19 && c.y < 3.0, "ball {k} above ground: {c:?}");
    }
    // Contacts of all three kinds exist.
    let kinds: Vec<(BodyRef, BodyRef)> = w.pair_contacts().filter(|c| c.separation < 0.01).map(|c| (c.a, c.b)).collect();
    assert!(kinds.contains(&(BodyRef::Mover(0), BodyRef::Terrain)), "{kinds:?}");
    assert!(kinds.iter().any(|&(a, b)| matches!(a, BodyRef::Mover(_)) && matches!(b, BodyRef::Mover(_))), "{kinds:?}");
}

#[test]
fn a_nudged_ball_rolls_and_comes_to_rest() {
    let t = flat();
    let movers = [mover(circle(0.0, 0.22, 0.2), MoverMotion::Loose { density: 100.0 })];
    let mut w = world(&[ball(-0.5, 0.17, 0.15, 100.0)], &movers, &t);
    run(&mut w, 0, 10);
    // Push the ball with the robot body.
    w.set_body_velocity(0, v(3.0, 0.0), 0.0);
    run(&mut w, 10, 60);
    let moving = w.mover_velocity(0).0.x;
    assert!(moving > 0.2, "pushed: {moving}");
    run(&mut w, 70, 1200);
    let (vel, omega) = w.mover_velocity(0);
    assert!(vel.length() < 0.01 && omega.abs() < 0.05, "at rest: {vel:?} {omega}");
    assert!(w.mover_center(0).x > 0.5, "rolled away first: {:?}", w.mover_center(0));
}

#[test]
fn nothing_tunnels_through_thin_parts_at_the_speed_cap() {
    let t = flat();
    // A static thin bar (2 cm thick) at y = 2.
    let wall = || mover(capsule((-3.0, 2.0), (3.0, 2.0), 0.01), MoverMotion::Turn { pivot: v(0.0, 2.0), speed: 0.0 });
    // Robot ball fired down at the cap.
    let mut w = world(&[ball(0.0, 5.0, 0.05, 100.0)], &[wall()], &t);
    w.set_body_velocity(0, v(0.0, -100.0), 0.0);
    run(&mut w, 0, 30);
    assert!(w.body_center(0).y > 2.0, "robot ball stopped by the bar: {}", w.body_center(0).y);
    // Loose ball fired at the bar and at the terrain.
    let mut w = world(
        &[parked()],
        &[wall(), mover(circle(0.0, 5.0, 0.05), MoverMotion::Loose { density: 100.0 })],
        &t,
    );
    run(&mut w, 0, 1);
    // No API to launch a mover: drop it from far higher instead.
    let mut w2 = world(
        &[parked()],
        &[mover(circle(1.0, 1500.0, 0.05), MoverMotion::Loose { density: 100.0 })],
        &t,
    );
    run(&mut w2, 0, 60 * 25);
    let y = w2.mover_center(0).y;
    assert!(y > 0.0 && y < 0.2, "a ball dropped from 1.5 km (at the speed cap) stays above ground: {y}");
    run(&mut w, 1, 120);
    assert!(w.mover_center(1).y > 2.0, "loose ball on the bar: {:?}", w.mover_center(1));
    // A fast platform (20 m/s at mid-travel) sweeps a resting robot ball.
    let sweeper = mover(
        capsule((0.0, 0.06), (0.0, 1.0), 0.02),
        slide((10.0, 0.0), std::f32::consts::PI * 10.0 / 20.0),
    );
    let mut w = world(&[ball(3.0, 0.15, 0.12, 50.0)], &[sweeper], &t);
    let half = (std::f32::consts::PI * 10.0 / 20.0 / 2.0 * 60.0) as u64;
    run(&mut w, 0, half);
    let (o, _) = w.mover_transform(0);
    assert!(w.body_center(0).x > o.x, "ball pushed ahead of the sweeper: {} vs {}", w.body_center(0).x, o.x);
}

#[test]
fn rays_see_moving_parts() {
    let t = flat();
    let movers = [
        mover(circle(0.0, 1.0, 0.2), MoverMotion::Turn { pivot: v(0.0, 1.0), speed: 0.0 }),
        mover(capsule((3.0, 0.5), (3.0, 1.5), 0.05), slide((1.0, 0.0), 2.0)),
    ];
    let mut w = world(&[parked()], &movers, &t);
    let hit = w.ray_cast(v(-2.0, 1.0), v(1.0, 0.0), 10.0).unwrap();
    assert!((hit - 1.8).abs() < 1e-4, "{hit}");
    let past = w.ray_cast(v(1.0, 1.0), v(1.0, 0.0), 10.0).unwrap();
    assert!((past - 1.95).abs() < 1e-4, "{past}");
    assert_eq!(w.ray_cast(v(0.0, 1.0), v(1.0, 0.0), 10.0), Some(0.0), "inside");
    let down = w.ray_cast(v(-1.0, 1.0), v(0.0, -1.0), 10.0).unwrap();
    assert!((down - 0.98).abs() < 1e-4, "terrain still seen: {down}");
    // The slider moves: after half a period it is 1 m further.
    run(&mut w, 0, 60);
    let moved = w.ray_cast(v(1.0, 1.0), v(1.0, 0.0), 10.0).unwrap();
    assert!((moved - 2.95).abs() < 1e-3, "{moved}");
    assert_eq!(w.ray_cast_movers(v(-2.0, 5.0), v(1.0, 0.0), 10.0), None);
}

fn mixed_world(seed: u32) -> World {
    let t = terrain(&[(-10.0, 0.0), (0.0, 0.0), (0.5, 0.3), (10.0, 0.3)]);
    let movers = [
        mover(capsule((-3.0, 0.6), (-2.0, 0.6), 0.05), slide((1.5, 0.3), 3.0)),
        mover(capsule((1.0, 1.0), (2.5, 1.0), 0.05), MoverMotion::Turn { pivot: v(1.75, 1.0), speed: 0.8 }),
        mover(
            capsule((3.0, 0.9), (5.0, 0.9), 0.05),
            MoverMotion::Hinge {
                pivot: v(4.0, 0.9),
                density: 30.0,
                limits: Some((-0.4, 0.4)),
                damping: 0.3,
            },
        ),
        mover(circle(6.0, 0.6, 0.25), MoverMotion::Loose { density: 80.0 }),
    ];
    let bodies = [
        ball(-2.5, 1.0 + seed as f32 * 0.01, 0.15, 100.0),
        bar((1.5, 1.4), (2.0, 1.4), 0.06, 100.0),
        ball(4.6, 1.5, 0.2, 200.0),
        ball(5.2, 0.8, 0.15, 100.0),
    ];
    world(&bodies, &movers, &t)
}

fn fingerprint(w: &mut World, ticks: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut tf = vec![0.0f32; 3 * (w.body_count() + w.mover_count())];
    for k in 0..ticks {
        if k == 30 {
            w.set_body_velocity(3, v(2.0, 0.0), 0.0);
        }
        w.step_to(DT, ((k + 1) as f64 / 60.0) as f32);
        let nb = 3 * w.body_count();
        w.write_transforms(&mut tf[..nb]);
        w.write_mover_transforms(&mut tf[nb..]);
        for &x in tf.iter().chain(std::iter::once(&(w.touching_mask() as f32))) {
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    assert!(w.is_finite());
    h
}

#[test]
fn worlds_with_movers_are_deterministic() {
    let a = fingerprint(&mut mixed_world(0), 400);
    let b = fingerprint(&mut mixed_world(0), 400);
    assert_eq!(a, b);
    assert_ne!(a, fingerprint(&mut mixed_world(1), 400), "the fingerprint sees the state");
    // A clone continues identically; a reset world replays from the start.
    let mut w = mixed_world(0);
    fingerprint(&mut w, 100);
    let mut c = w.clone();
    let mut tf1 = vec![0.0f32; 3 * w.mover_count()];
    let mut tf2 = tf1.clone();
    for k in 100..200u64 {
        let t = ((k + 1) as f64 / 60.0) as f32;
        w.step_to(DT, t);
        c.step_to(DT, t);
        w.write_mover_transforms(&mut tf1);
        c.write_mover_transforms(&mut tf2);
        assert_eq!(tf1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), tf2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
    w.reset(Vec2::ZERO);
    assert_eq!(w.time(), 0.0);
    assert_eq!(w.mover_transform(2), (Vec2::ZERO, 0.0));
    // Concurrent worlds are bit-identical to lone ones.
    let par: Vec<u64> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..8).map(|_| s.spawn(|| fingerprint(&mut mixed_world(0), 400))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(par.iter().all(|&h| h == a));
}

#[test]
fn an_empty_mover_set_is_the_robot_only_world() {
    let rig = common::Rig::new(&common::robot("dog"), &common::bumpy_course());
    let empty = Arc::new(MoverSet::new(&[]).unwrap());
    let mut a = World::new(&rig.model, &rig.terrain, rig.offset);
    let mut b = World::with_movers(&rig.model, &rig.terrain, &empty, rig.offset);
    assert_eq!(b.mover_count(), 0);
    let mut pol = common::RandomPolicy::new(3, 7);
    let mut act = vec![0.0; rig.n_out()];
    let mut ta = vec![0.0f32; 3 * rig.spec.parts.len()];
    let mut tb = ta.clone();
    for _ in 0..600 {
        pol.act(&mut act);
        common::tick(&mut a, &rig.spec, &act);
        common::tick(&mut b, &rig.spec, &act);
        a.write_transforms(&mut ta);
        b.write_transforms(&mut tb);
        assert_eq!(ta.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), tb.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(a.touching_mask(), b.touching_mask());
    }
}

#[test]
fn sixteen_movers_in_a_pile() {
    // A pit with 16 loose balls and bars dropped into it, plus a robot ball.
    let t = terrain(&[(-3.0, 3.0), (-2.0, 0.0), (2.0, 0.0), (3.0, 3.0)]);
    let mut movers = Vec::new();
    for k in 0..MAX_MOVERS {
        let x = -1.5 + (k % 4) as f32 * 1.0;
        let y = 0.5 + (k / 4) as f32 * 0.6;
        movers.push(if k % 2 == 0 {
            mover(circle(x, y, 0.2), MoverMotion::Loose { density: 100.0 })
        } else {
            mover(capsule((x - 0.25, y), (x + 0.25, y), 0.1), MoverMotion::Loose { density: 100.0 })
        });
    }
    let mut w = world(&[ball(0.1, 3.5, 0.2, 100.0)], &movers, &t);
    run(&mut w, 0, 600);
    assert!(w.is_finite());
    for k in 0..MAX_MOVERS {
        let c = w.mover_center(k);
        assert!(c.y > 0.05 && c.x.abs() < 3.0, "mover {k} still in the pit: {c:?}");
    }
    assert!(w.body_center(0).y > 0.1);
    let mut too_many = movers.clone();
    too_many.push(movers[0]);
    assert!(matches!(MoverSet::new(&too_many), Err(ModelError::TooManyMovers(17))));
}

#[test]
fn bad_mover_definitions_are_rejected() {
    let ok = mover(circle(0.0, 0.0, 0.2), MoverMotion::Loose { density: 10.0 });
    assert!(MoverSet::new(&[ok]).is_ok());
    let bads = [
        mover(circle(0.0, 0.0, 0.0), MoverMotion::Loose { density: 10.0 }),
        mover(circle(f32::NAN, 0.0, 0.2), MoverMotion::Loose { density: 10.0 }),
        mover(circle(0.0, 0.0, 0.2), MoverMotion::Loose { density: -1.0 }),
        mover(circle(0.0, 0.0, 0.2), slide((1.0, 0.0), 0.0)),
        mover(
            circle(0.0, 0.0, 0.2),
            MoverMotion::Hinge {
                pivot: v(0.0, 0.0),
                density: 1.0,
                limits: Some((0.5, -0.5)),
                damping: 0.0,
            },
        ),
    ];
    for (k, b) in bads.into_iter().enumerate() {
        assert!(matches!(MoverSet::new(&[ok, b]), Err(ModelError::BadMover(1))), "case {k}");
    }
    let _ = AngleLimits { min: -1.0, max: 1.0 };
}

#[test]
fn a_small_weight_hinged_far_from_its_pivot_swings_and_stays_finite() {
    // A wrecking ball on a long, weightless rod, released level: its own
    // inertia is thousands of times smaller than that of its mass about
    // the pivot, so the point constraint is far stiffer across the rod
    // than along it, and that direction turns with the rod. An effective
    // mass taken once per step made the whole world non-finite within
    // half a second.
    let t = flat();
    for (r, arm) in [(0.05f32, 3.0f32), (0.05, 8.0), (0.02, 3.0), (0.3, 3.0), (0.01, 20.0), (0.01, 100.0)] {
        let pivot = v(0.0, arm + 1.0);
        let weight = mover(
            circle(arm, pivot.y, r),
            MoverMotion::Hinge {
                pivot,
                density: 40.0,
                limits: None,
                damping: 0.0,
            },
        );
        let mut w = world(&[parked()], &[weight], &t);
        let (mut lowest, mut highest, mut leftmost) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY);
        // Two periods of a pendulum of this length (released level: 1.18 ×
        // the small-swing period).
        let ticks = (2.0 * 1.18 * std::f32::consts::TAU * (arm / 9.81).sqrt() * 60.0) as u64;
        for k in 0..ticks {
            run(&mut w, k, 1);
            assert!(w.is_finite(), "radius {r}, arm {arm}: not finite at tick {k}");
            let c = w.mover_center(0);
            let d = (c - pivot).length();
            assert!((d - arm).abs() < 0.01 * arm, "radius {r}, arm {arm}: {d} m from the pivot at tick {k}");
            lowest = lowest.min(c.y);
            highest = highest.max(c.y);
            leftmost = leftmost.min(c.x);
        }
        assert!(lowest < pivot.y - 0.99 * arm, "radius {r}, arm {arm}: swung down to {lowest}");
        assert!(leftmost < -0.9 * arm, "radius {r}, arm {arm}: and up the other side to x = {leftmost}");
        assert!(highest < pivot.y + 0.01 * arm, "radius {r}, arm {arm}: no higher than it was let go: {highest}");
    }
}
