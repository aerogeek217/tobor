//! Box-shaped moving parts: resting on and under every other shape, every
//! motion, rays, tunnelling, sizes and angles, mass properties and
//! determinism.

mod common;
use common::{DT, v};
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;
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

fn parked() -> BodyDef {
    BodyDef {
        fixed: true,
        ..ball(-1000.0, 500.0, 0.1, 10.0)
    }
}

fn boxed(cx: f32, cy: f32, hx: f32, hy: f32, angle: f32, r: f32) -> MoverShape {
    MoverShape::Box {
        center: v(cx, cy),
        half: v(hx, hy),
        angle,
        radius: r,
    }
}

fn capsule(a: (f32, f32), b: (f32, f32), r: f32) -> MoverShape {
    MoverShape::Capsule {
        a: v(a.0, a.1),
        b: v(b.0, b.1),
        radius: r,
    }
}

fn circle(x: f32, y: f32, r: f32) -> MoverShape {
    MoverShape::Circle { center: v(x, y), radius: r }
}

fn mover(shape: MoverShape, motion: MoverMotion) -> MoverDef {
    MoverDef {
        shape,
        friction: 1.0,
        motion,
    }
}

fn loose(shape: MoverShape, density: f32) -> MoverDef {
    mover(shape, MoverMotion::Loose { density })
}

/// A part that never moves (a turner at speed 0).
fn still(shape: MoverShape) -> MoverDef {
    let pivot = match shape {
        MoverShape::Capsule { a, b, .. } => (a + b) * 0.5,
        MoverShape::Circle { center, .. } | MoverShape::Box { center, .. } => center,
    };
    mover(shape, MoverMotion::Turn { pivot, speed: 0.0 })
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
        assert!(w.is_finite(), "tick {k}");
    }
}

/// Over `ticks` more ticks: the largest distance any mover's and robot
/// body's centre moves, and the largest speed seen.
fn drift(w: &mut World, from_tick: u64, ticks: u64) -> (f32, f32) {
    let start_m: Vec<Vec2> = (0..w.mover_count()).map(|k| w.mover_center(k)).collect();
    let start_b: Vec<Vec2> = (0..w.body_count()).map(|i| w.body_center(i)).collect();
    let mut top = 0.0f32;
    for k in from_tick..from_tick + ticks {
        w.step_to(DT, ((k + 1) as f64 / 60.0) as f32);
        for m in 0..w.mover_count() {
            top = top.max(w.mover_velocity(m).0.length());
        }
        for i in 0..w.body_count() {
            if !w.model().body_def(i).fixed {
                top = top.max(w.linear_velocity(i).length());
            }
        }
    }
    let dm = (0..w.mover_count()).map(|k| w.mover_center(k).distance(start_m[k])).fold(0.0, f32::max);
    let db = (0..w.body_count()).map(|i| w.body_center(i).distance(start_b[i])).fold(0.0, f32::max);
    (dm.max(db), top)
}

fn min_pair_sep(w: &World) -> f32 {
    w.pair_contacts().map(|c| c.separation).fold(f32::INFINITY, f32::min)
}

#[test]
fn box_mass_properties_match_its_rounded_outline() {
    // Numerical integration over a fine grid against the closed form.
    for &(hx, hy, r) in &[(0.5f32, 0.3f32, 0.05f32), (1.0, 1.0, 0.0), (0.4, 0.2, 0.2), (0.3, 0.3, 0.3), (2.0, 0.5, 0.25)] {
        let s = boxed(0.0, 0.0, hx, hy, 0.7, r);
        let (m, i) = s.mass_properties(10.0);
        let n = 1200;
        let (mut area, mut j) = (0.0f64, 0.0f64);
        let (dx, dy) = (2.0 * hx as f64 / n as f64, 2.0 * hy as f64 / n as f64);
        for a in 0..n {
            for b in 0..n {
                let x = -hx as f64 + (a as f64 + 0.5) * dx;
                let y = -hy as f64 + (b as f64 + 0.5) * dy;
                let qx = (x.abs() - (hx - r) as f64).max(0.0);
                let qy = (y.abs() - (hy - r) as f64).max(0.0);
                if qx * qx + qy * qy <= (r as f64) * (r as f64) {
                    area += dx * dy;
                    j += dx * dy * (x * x + y * y);
                }
            }
        }
        assert!(((m as f64) / 10.0 - area).abs() / area < 2e-3, "area {hx} {hy} {r}: {} vs {area}", m / 10.0);
        assert!(((i as f64) / 10.0 - j).abs() / j < 2e-3, "inertia {hx} {hy} {r}: {} vs {j}", i / 10.0);
        assert!((s.area() - m / 10.0).abs() < 1e-5);
    }
}

#[test]
fn a_loose_box_rests_flat_without_creeping() {
    let t = flat();
    let mut w = world(&[parked()], &[loose(boxed(0.0, 0.32, 0.5, 0.3, 0.0, 0.05), 50.0)], &t);
    run(&mut w, 0, 120);
    let c = w.mover_center(0);
    assert!((c.y - 0.32).abs() < 0.005, "resting height {c:?}");
    let (d, top) = drift(&mut w, 120, 600);
    assert!(d < 0.001 && top < 0.005, "creep {d} m, speed {top}");
    assert!(w.mover_transform(0).1.abs() < 1e-3, "flat: {}", w.mover_transform(0).1);
    // Two contacts with the ground, at the two bottom corners.
    let n = w.pair_contacts().filter(|c| c.b == BodyRef::Terrain && c.separation < 0.005).count();
    assert_eq!(n, 2);
    // On a slope gentler than its friction it stays; on a steep one it
    // slides down without tipping or sinking.
    let slope = |deg: f32| {
        let a = deg.to_radians();
        terrain(&[(-10.0 * a.cos(), -10.0 * a.sin()), (10.0 * a.cos(), 10.0 * a.sin())])
    };
    let place = |deg: f32| {
        let a = deg.to_radians();
        let n = v(-a.sin(), a.cos());
        let c = n * 0.32;
        boxed(c.x, c.y, 0.5, 0.3, a, 0.05)
    };
    let mut w = world(&[parked()], &[loose(place(20.0), 50.0)], &slope(20.0));
    run(&mut w, 0, 60);
    let (d, _) = drift(&mut w, 60, 300);
    assert!(d < 0.002, "held by friction on 20°: moved {d}");
    let mut w = world(&[parked()], &[MoverDef { friction: 0.3, ..loose(place(30.0), 50.0) }], &slope(30.0));
    run(&mut w, 0, 120);
    let c = w.mover_center(0);
    assert!(c.x < -0.5, "slid down 30° with friction 0.3: {c:?}");
    let a = 30.0f32.to_radians();
    let height = c.dot(v(-a.sin(), a.cos()));
    assert!((height - 0.32).abs() < 0.01, "on the slope, not in it: {height}");
}

#[test]
fn every_shape_rests_stably_on_a_box_and_a_box_on_every_shape() {
    let t = flat();
    // A static box as a table (top at 1.0), and things dropped on it.
    let table = || still(boxed(0.0, 0.75, 1.5, 0.25, 0.0, 0.05));
    let cases: Vec<(&str, Vec<BodyDef>, Vec<MoverDef>, f32)> = vec![
        // (name, robot bodies, extra movers, expected rest height of the
        // thing's centre)
        ("box on box", vec![parked()], vec![loose(boxed(0.2, 1.31, 0.4, 0.3, 0.0, 0.05), 50.0)], 1.3),
        ("ball on box", vec![parked()], vec![loose(circle(0.3, 1.21, 0.2), 50.0)], 1.2),
        ("bar on box", vec![parked()], vec![loose(capsule((-0.5, 1.11), (0.5, 1.11), 0.1), 50.0)], 1.1),
        ("robot foot on box", vec![bar((-0.3, 1.09), (0.3, 1.09), 0.08, 200.0)], vec![], 1.08),
        ("robot wheel on box", vec![ball(0.4, 1.16, 0.15, 100.0)], vec![], 1.15),
    ];
    for (name, bodies, extra, want) in cases {
        let mut movers = vec![table()];
        movers.extend(extra);
        let mut w = world(&bodies, &movers, &t);
        run(&mut w, 0, 180);
        let c = if w.mover_count() > 1 { w.mover_center(1) } else { w.body_center(0) };
        assert!((c.y - want).abs() < 0.01, "{name}: resting height {} vs {want}", c.y);
        let (d, top) = drift(&mut w, 180, 300);
        assert!(d < 0.002 && top < 0.01, "{name}: moved {d}, speed {top}");
        assert!(min_pair_sep(&w) > -0.01, "{name}: overlap {}", min_pair_sep(&w));
        if w.mover_count() == 1 {
            assert!(w.touching(0), "{name}: touching");
        }
    }
    // A loose box on every other shape: a static bar, a static ball's top
    // is unstable, so a static ball in a cradle of two bars instead.
    let cases: Vec<(&str, Vec<MoverDef>, f32)> = vec![
        ("box on bar", vec![still(capsule((-1.0, 1.0), (1.0, 1.0), 0.05))], 1.05 + 0.3),
        ("box on two balls", vec![still(circle(-0.4, 0.8, 0.2)), still(circle(0.4, 0.8, 0.2))], 1.0 + 0.3),
        // The lower box rests on the terrain's 2 cm skin.
        ("box on a loose box", vec![loose(boxed(0.0, 0.52, 0.8, 0.5, 0.0, 0.05), 50.0)], 1.02 + 0.3),
    ];
    for (name, mut movers, want) in cases {
        movers.push(loose(boxed(0.1, want + 0.01, 0.5, 0.3, 0.0, 0.05), 50.0));
        let top_k = movers.len() - 1;
        let mut w = world(&[parked()], &movers, &t);
        run(&mut w, 0, 180);
        let c = w.mover_center(top_k);
        assert!((c.y - want).abs() < 0.01, "{name}: resting height {} vs {want}", c.y);
        let (d, top) = drift(&mut w, 180, 300);
        assert!(d < 0.002 && top < 0.01, "{name}: moved {d}, speed {top}");
        assert!(w.mover_transform(top_k).1.abs() < 0.01, "{name}: tilted");
    }
}

#[test]
fn a_robot_can_stand_on_a_loose_box_and_push_it() {
    let t = flat();
    // A heavy foot standing on a light box off its centre: it stays put
    // on it. (A free wheel would roll: under an off-centre load the soft
    // ground contacts tilt the box by a few thousandths.)
    let crate_ = loose(boxed(0.0, 0.27, 0.5, 0.25, 0.0, 0.03), 20.0);
    let mut w = world(&[bar((-0.1, 0.62), (0.3, 0.62), 0.1, 200.0)], &[crate_], &t);
    run(&mut w, 0, 120);
    assert!((w.body_center(0).y - 0.62).abs() < 0.01, "standing on the box: {:?}", w.body_center(0));
    let (d, _) = drift(&mut w, 120, 240);
    assert!(d < 0.002, "stays: {d}");
    // A robot body driven into the box's side pushes it along, and the
    // box stops when it is no longer pushed.
    let crate_ = loose(boxed(1.0, 0.27, 0.3, 0.25, 0.0, 0.03), 20.0);
    let mut w = world(&[bar((-0.6, 0.2), (0.0, 0.2), 0.15, 100.0)], &[crate_], &t);
    run(&mut w, 0, 30);
    for k in 30..90 {
        w.set_body_velocity(0, v(2.0, w.linear_velocity(0).y), 0.0);
        run(&mut w, k, 1);
    }
    let x = w.mover_center(0).x;
    assert!(x > 2.0, "pushed along: {x}");
    run(&mut w, 90, 120);
    let (d, top) = drift(&mut w, 210, 120);
    assert!(d < 0.002 && top < 0.01, "came to rest: {d} {top}");
    assert!(w.mover_transform(0).1.abs() < 0.01, "not tipped");
    assert!((w.mover_center(0).y - 0.27).abs() < 0.01, "on the ground");
}

#[test]
fn a_box_rides_a_sliding_platform_there_and_back() {
    let t = flat();
    let platform = mover(capsule((-1.5, 1.0), (1.5, 1.0), 0.05), MoverMotion::Slide { travel: v(2.0, 0.0), period: 4.0 });
    let crate_ = loose(boxed(0.0, 1.31, 0.4, 0.25, 0.0, 0.05), 50.0);
    let mut w = world(&[parked()], &[platform, crate_], &t);
    run(&mut w, 0, 120);
    let x = w.mover_center(1).x;
    assert!((x - 2.0).abs() < 0.03, "carried there: {x}");
    run(&mut w, 120, 120);
    let c = w.mover_center(1);
    assert!(c.x.abs() < 0.03 && (c.y - 1.3).abs() < 0.01, "and back: {c:?}");
    // A box-shaped lift carries a robot foot up and back down.
    let lift = mover(boxed(0.0, 0.5, 1.0, 0.1, 0.0, 0.02), MoverMotion::Slide { travel: v(0.0, 1.5), period: 4.0 });
    let foot = bar((-0.3, 0.69), (0.3, 0.69), 0.08, 200.0);
    let mut w = world(&[foot], &[lift], &t);
    let mut err = 0.0f32;
    for k in 0..240 {
        run(&mut w, k, 1);
        if k > 20 {
            err = err.max((w.body_center(0).y - (0.68 + w.mover_transform(0).0.y)).abs());
        }
    }
    assert!(err < 0.01, "the foot follows the lift within {err}");
    assert!(w.body_center(0).x.abs() < 0.01);
}

#[test]
fn a_hinged_box_stops_at_its_limits() {
    let t = flat();
    // A trapdoor: a slab hinged at its left end, held level by nothing,
    // swings down to its limit.
    let door = mover(
        boxed(1.0, 2.0, 1.0, 0.05, 0.0, 0.02),
        MoverMotion::Hinge {
            pivot: v(0.0, 2.0),
            density: 40.0,
            limits: Some((-1.2, 0.0)),
            damping: 0.5,
        },
    );
    let mut w = world(&[parked()], &[door], &t);
    let mut lowest = 0.0f32;
    for k in 0..240 {
        run(&mut w, k, 1);
        lowest = lowest.min(w.hinge_angle(0));
    }
    assert!((w.hinge_angle(0) + 1.2).abs() < 0.02, "at its limit: {}", w.hinge_angle(0));
    assert!(lowest > -1.25, "{lowest}");
    // A box seesaw with a loose box on one arm tips to its limit and the
    // box stays on it; the pivot stays put.
    let seesaw = mover(
        boxed(0.0, 1.0, 1.5, 0.08, 0.0, 0.03),
        MoverMotion::Hinge {
            pivot: v(0.0, 1.0),
            density: 40.0,
            limits: Some((-0.3, 0.3)),
            damping: 0.5,
        },
    );
    let weight = loose(boxed(1.0, 1.29, 0.2, 0.2, 0.0, 0.03), 300.0);
    let mut w = world(&[parked()], &[seesaw, weight], &t);
    run(&mut w, 0, 240);
    assert!((w.hinge_angle(0) + 0.3).abs() < 0.02, "tipped: {}", w.hinge_angle(0));
    let (o, ang) = w.mover_transform(0);
    let pivot = o + Rot::from_angle(ang).rotate(v(0.0, 1.0));
    assert!((pivot - v(0.0, 1.0)).length() < 0.01, "pivot {pivot:?}");
    let c = w.mover_center(1);
    assert!(c.x > 0.6 && c.y > 0.7, "weight still on the arm: {c:?}");
    let (d, _) = drift(&mut w, 240, 180);
    assert!(d < 0.003, "at rest: {d}");
}

#[test]
fn a_turning_box_moves_what_touches_it() {
    let t = flat();
    // A paddle turning over a ball lying on the ground sweeps it away.
    let paddle = mover(
        boxed(0.0, 1.0, 0.1, 0.8, 0.0, 0.03),
        MoverMotion::Turn {
            pivot: v(0.0, 1.0),
            speed: 2.0,
        },
    );
    let mut w = world(&[ball(0.35, 0.17, 0.15, 50.0)], &[paddle], &t);
    run(&mut w, 0, 120);
    let x = w.body_center(0).x;
    assert!(x > 1.0, "swept away: {x}");
    assert!(w.body_center(0).y > 0.1, "not into the ground");
    // A wide turning table carries a robot foot round with it.
    let table = mover(
        boxed(0.0, 1.0, 1.5, 0.1, 0.0, 0.03),
        MoverMotion::Turn {
            pivot: v(0.0, 1.0),
            speed: 0.3,
        },
    );
    let foot = bar((0.3, 1.19), (0.9, 1.19), 0.08, 200.0);
    let mut w = world(&[foot], &[table], &t);
    run(&mut w, 0, 60);
    let angle = w.body_angle(0);
    assert!((angle - 0.3).abs() < 0.02, "turned with the table: {angle}");
    let (s, c) = 0.3f32.sin_cos();
    let want = v(0.0, 1.0) + v(0.6 * c - 0.18 * s, 0.6 * s + 0.18 * c);
    assert!((w.body_center(0) - want).length() < 0.03, "{:?} vs {want:?}", w.body_center(0));
}

#[test]
fn rays_see_boxes_at_every_angle() {
    let t = flat();
    let (cx, cy, hx, hy, r) = (2.0, 3.0, 0.6, 0.25, 0.05);
    for k in 0..24 {
        let angle = k as f32 * PI / 12.0 + 0.01;
        let w = world(&[parked()], &[still(boxed(cx, cy, hx, hy, angle, r))], &t);
        // Exact distance from a point to the rounded box.
        let dist = |p: Vec2| {
            let rel = Rot::from_angle(angle).inv_rotate(p - v(cx, cy));
            let qx = (rel.x.abs() - (hx - r)).max(0.0);
            let qy = (rel.y.abs() - (hy - r)).max(0.0);
            (qx * qx + qy * qy).sqrt() - r
        };
        for j in 0..16 {
            let dir_a = j as f32 * PI / 8.0;
            let o = v(cx, cy) - v(dir_a.cos(), dir_a.sin()) * 2.0;
            let d = v(dir_a.cos(), dir_a.sin());
            let hit = w.ray_cast_movers(o, d, 5.0).expect("every ray towards the centre hits");
            assert!(dist(o + d * hit).abs() < 1e-3, "angle {k} ray {j}: hit point {} off the surface", dist(o + d * hit));
            // Nothing earlier on the ray is inside.
            for s in 1..20 {
                assert!(dist(o + d * (hit * s as f32 / 20.0)) > -1e-4);
            }
        }
        // Inside → 0, past → nothing, and the terrain is still seen.
        assert_eq!(w.ray_cast(v(cx, cy), v(1.0, 0.0), 1.0), Some(0.0));
        assert_eq!(w.ray_cast_movers(v(cx + 3.0, cy), v(1.0, 0.0), 5.0), None);
        let down = w.ray_cast(v(-2.0, 1.0), v(0.0, -1.0), 5.0).unwrap();
        assert!((down - 0.98).abs() < 1e-4);
    }
}

#[test]
fn nothing_tunnels_through_a_box_at_the_speed_cap() {
    let t = flat();
    // The thinnest valid box with a flat core: 3 cm × 2 cm... use a long
    // slab 2 cm thick (half height = rounding = 0.01 is a bar), so 2.2 cm.
    let slab = || still(boxed(0.0, 2.0, 3.0, 0.011, 0.0, 0.01));
    let mut w = world(&[ball(0.0, 5.0, 0.05, 100.0)], &[slab()], &t);
    w.set_body_velocity(0, v(0.0, -100.0), 0.0);
    run(&mut w, 0, 30);
    assert!(w.body_center(0).y > 2.0, "robot ball stopped by the slab: {}", w.body_center(0).y);
    // Fired sideways and at an angle into a turned slab: it deflects along
    // the slab (and may leave past an end) but never crosses it.
    let ax = v(1.3f32.cos(), 1.3f32.sin());
    let mut w = world(&[ball(-3.0, 2.3, 0.05, 100.0)], &[still(boxed(0.0, 2.0, 1.0, 0.011, 1.3, 0.01))], &t);
    w.set_body_velocity(0, v(100.0, -10.0), 0.0);
    for k in 0..30 {
        run(&mut w, k, 1);
        let rel = w.body_center(0) - v(0.0, 2.0);
        if rel.dot(ax).abs() < 1.0 {
            assert!(rel.dot(ax.perp()) > 0.05, "tick {k}: crossed the turned slab at {rel:?}");
        }
    }
    // A loose box dropped from 1.5 km (at the speed cap) stays above
    // ground, and a loose box dropped on the slab stays on it.
    let mut w = world(&[parked()], &[loose(boxed(1.0, 1500.0, 0.1, 0.05, 0.3, 0.01), 100.0)], &t);
    run(&mut w, 0, 60 * 25);
    let y = w.mover_center(0).y;
    assert!(y > 0.0 && y < 0.2, "a box dropped from 1.5 km stays above ground: {y}");
    let mut w = world(&[parked()], &[slab(), loose(boxed(0.0, 900.0, 0.1, 0.05, 0.0, 0.01), 100.0)], &t);
    run(&mut w, 0, 60 * 20);
    let y = w.mover_center(1).y;
    assert!(y > 2.0, "a box dropped onto the slab at the speed cap stays on it: {y}");
}

#[test]
fn boxes_of_every_angle_and_size_settle_flat() {
    let t = flat();
    // Dropped at every angle, a box lands on one of its sides.
    for k in 0..16 {
        let angle = k as f32 * PI / 8.0 + 0.05;
        let mut w = world(&[parked()], &[loose(boxed(0.0, 1.0, 0.4, 0.2, angle, 0.03), 50.0)], &t);
        run(&mut w, 0, 360);
        // Its angle as drawn plus its turn since.
        let a = angle + w.mover_transform(0).1;
        let q = (a / FRAC_PI_2).round();
        assert!((a - q * FRAC_PI_2).abs() < 0.01, "angle {k}: rests at {a}");
        let y = w.mover_center(0).y;
        let want = if (q as i32).rem_euclid(2) == 0 { 0.22 } else { 0.42 };
        assert!((y - want).abs() < 0.01, "angle {k}: height {y} vs {want}");
        let (d, top) = drift(&mut w, 360, 240);
        assert!(d < 0.002 && top < 0.01, "angle {k}: {d} {top}");
    }
    // The smallest and largest valid boxes (the contract's 0.01–5 m half
    // sizes): a 2 cm cube is a ball, a 4 × 2 cm one a bar; a 10 m cube and
    // a 10 m × 2 cm plank.
    let sizes = [
        (0.01, 0.01, 0.01),
        (0.02, 0.01, 0.01),
        (0.03, 0.02, 0.01),
        (5.0, 5.0, 0.05),
        (5.0, 0.011, 0.01),
        (5.0, 5.0, 5.0),
    ];
    for &(hx, hy, r) in &sizes {
        let mut w = world(&[parked()], &[loose(boxed(0.0, hy + 0.03, hx, hy, 0.0, r), 50.0)], &t);
        run(&mut w, 0, 240);
        let c = w.mover_center(0);
        assert!((c.y - (hy + 0.02)).abs() < 0.005, "{hx}×{hy}: height {c:?}");
        let (d, top) = drift(&mut w, 240, 240);
        assert!(d < 0.002 && top < 0.01, "{hx}×{hy}: {d} {top}");
    }
}

fn box_world(seed: u32) -> World {
    let t = terrain(&[(-10.0, 0.0), (0.0, 0.0), (0.5, 0.3), (10.0, 0.3)]);
    let movers = [
        mover(boxed(-2.5, 0.6, 0.5, 0.06, 0.0, 0.02), MoverMotion::Slide { travel: v(1.5, 0.3), period: 3.0 }),
        mover(boxed(1.75, 1.0, 0.75, 0.05, 0.0, 0.02), MoverMotion::Turn { pivot: v(1.75, 1.0), speed: 0.8 }),
        mover(
            boxed(4.0, 0.9, 1.0, 0.06, 0.0, 0.02),
            MoverMotion::Hinge {
                pivot: v(4.0, 0.9),
                density: 30.0,
                limits: Some((-0.4, 0.4)),
                damping: 0.3,
            },
        ),
        loose(boxed(6.0, 0.6, 0.25, 0.25, 0.2, 0.03), 80.0),
        loose(boxed(6.1, 1.2, 0.2, 0.15, -0.3, 0.03), 80.0),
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
fn worlds_with_boxes_are_deterministic() {
    let a = fingerprint(&mut box_world(0), 400);
    assert_eq!(a, fingerprint(&mut box_world(0), 400));
    assert_ne!(a, fingerprint(&mut box_world(1), 400), "the fingerprint sees the state");
    let par: Vec<u64> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..8).map(|_| s.spawn(|| fingerprint(&mut box_world(0), 400))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(par.iter().all(|&h| h == a));
    let mut w = box_world(0);
    fingerprint(&mut w, 50);
    w.reset(Vec2::ZERO);
    assert_eq!(fingerprint(&mut w, 400), a, "a reset world replays from the start");
}

#[test]
fn bad_boxes_are_rejected() {
    let ok = loose(boxed(0.0, 1.0, 0.5, 0.3, 0.0, 0.05), 10.0);
    assert!(MoverSet::new(&[ok]).is_ok());
    for (k, b) in [
        boxed(0.0, 1.0, 0.5, 0.3, 0.0, 0.0),
        boxed(0.0, 1.0, 0.5, 0.3, 0.0, 0.4),
        boxed(0.0, 1.0, 0.5, 0.3, f32::NAN, 0.05),
        boxed(0.0, f32::INFINITY, 0.5, 0.3, 0.0, 0.05),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(matches!(MoverSet::new(&[ok, loose(b, 10.0)]), Err(ModelError::BadMover(1))), "case {k}");
    }
}

