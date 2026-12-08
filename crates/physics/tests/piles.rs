//! The engine's former weak spots with moving parts: bodies wedged between
//! a scheduled part and terrain, bars that deeply cross, and piles of bars,
//! balls and boxes that must come to rest and stay at rest.

mod common;
use common::{DT, v};
use std::sync::Arc;
use tobor_physics::*;

fn terrain(points: &[(f32, f32)]) -> Arc<Terrain> {
    let pts: Vec<Vec2> = points.iter().map(|&(x, y)| v(x, y)).collect();
    Arc::new(Terrain::new(&[pts], 0.02).unwrap())
}

fn terrains(lines: &[&[(f32, f32)]]) -> Arc<Terrain> {
    let pls: Vec<Vec<Vec2>> = lines.iter().map(|l| l.iter().map(|&(x, y)| v(x, y)).collect()).collect();
    Arc::new(Terrain::new(&pls, 0.02).unwrap())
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

fn slide(shape: MoverShape, travel: (f32, f32), period: f32) -> MoverDef {
    mover(
        shape,
        MoverMotion::Slide {
            travel: v(travel.0, travel.1),
            period,
        },
    )
}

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

fn step(w: &mut World, k: u64) {
    w.step_to(DT, ((k + 1) as f64 / 60.0) as f32);
    assert!(w.is_finite(), "tick {k}");
}

fn run(w: &mut World, from_tick: u64, ticks: u64) {
    for k in from_tick..from_tick + ticks {
        step(w, k);
    }
}

/// Largest speed of any body (the piles have no scheduled parts).
fn top_speed(w: &World) -> f32 {
    let mut top = 0.0f32;
    for m in 0..w.mover_count() {
        top = top.max(w.mover_velocity(m).0.length());
    }
    for i in 0..w.body_count() {
        if !w.model().body_def(i).fixed {
            top = top.max(w.linear_velocity(i).length());
        }
    }
    top
}

/// Over `ticks` more ticks: the largest distance any simulated centre
/// moves, and the largest speed seen.
fn drift(w: &mut World, from_tick: u64, ticks: u64, skip: &[usize]) -> (f32, f32) {
    let start_m: Vec<Vec2> = (0..w.mover_count()).map(|k| w.mover_center(k)).collect();
    let start_b: Vec<Vec2> = (0..w.body_count()).map(|i| w.body_center(i)).collect();
    let mut top = 0.0f32;
    for k in from_tick..from_tick + ticks {
        step(w, k);
        for m in (0..w.mover_count()).filter(|m| !skip.contains(m)) {
            top = top.max(w.mover_velocity(m).0.length());
        }
        for i in 0..w.body_count() {
            if !w.model().body_def(i).fixed {
                top = top.max(w.linear_velocity(i).length());
            }
        }
    }
    let dm = (0..w.mover_count())
        .filter(|m| !skip.contains(m))
        .map(|k| w.mover_center(k).distance(start_m[k]))
        .fold(0.0, f32::max);
    let db = (0..w.body_count()).map(|i| w.body_center(i).distance(start_b[i])).fold(0.0, f32::max);
    (dm.max(db), top)
}

// ------------------------------------------------------------------ wedging

#[test]
fn a_lift_coming_down_on_a_ball_never_pushes_it_into_the_ground() {
    let t = flat();
    // A platform that comes down from 1 m to 0.5 m below the ground (where
    // the ball is) and back up, over a robot ball and a loose ball.
    for shape in [
        capsule((-1.5, 1.0), (1.5, 1.0), 0.05),
        boxed(0.0, 1.0, 1.5, 0.1, 0.0, 0.03),
    ] {
        let lift = slide(shape, (0.0, -1.5), 4.0);
        // (A robot bar rather than a robot ball: robot bodies have no
        // rolling resistance, so a squeezed-out ball would roll for ever.)
        let robot = bar((-0.8, 0.12), (-0.4, 0.12), 0.1, 100.0);
        let mut w = world(&[robot], &[lift, loose(circle(0.5, 0.22, 0.2), 50.0)], &t);
        let mut lowest = [f32::INFINITY; 2];
        let mut fastest = 0.0f32;
        for k in 0..480 {
            step(&mut w, k);
            let low = w.body_point(0, v(-0.8, 0.12)).y.min(w.body_point(0, v(-0.4, 0.12)).y);
            lowest[0] = lowest[0].min(low - 0.1);
            lowest[1] = lowest[1].min(w.mover_center(1).y - 0.2);
            fastest = fastest.max(w.linear_velocity(0).length()).max(w.mover_velocity(1).0.length());
        }
        // The bottom of each ball stays out of the terrain (its surface is
        // at 0.02), give or take a small contact overlap.
        assert!(lowest[0] > 0.0 && lowest[1] > 0.0, "{shape:?}: pushed into the ground: {lowest:?}");
        // Speeds stay bounded: the lift's own speed (≤ 1.2 m/s) plus the
        // contact push-out speed (3 m/s).
        assert!(fastest < 5.0, "{shape:?}: flung at {fastest} m/s");
        // Both end up above the ground (the squeezed-out ball may still be
        // rolling away).
        assert!(w.body_center(0).y > 0.1 && w.mover_center(1).y > 0.15);
    }
}

#[test]
fn a_platform_never_pushes_a_body_through_a_wall() {
    // A floor ending in a wall at x = 2; a tall pusher slides 3 m into it
    // and back, with a robot bar and a loose box in front of it.
    let t = terrain(&[(-10.0, 0.0), (2.0, 0.0), (2.0, 3.0)]);
    let pusher = slide(boxed(-0.5, 0.6, 0.2, 0.55, 0.0, 0.03), (3.5, 0.0), 4.0);
    let robot = bar((0.2, 0.12), (0.6, 0.12), 0.1, 100.0);
    let crate_ = loose(boxed(1.2, 0.27, 0.25, 0.25, 0.0, 0.03), 40.0);
    let mut w = world(&[robot], &[pusher, crate_], &t);
    let mut far = f32::NEG_INFINITY;
    let mut fastest = 0.0f32;
    for k in 0..480 {
        step(&mut w, k);
        // Farthest right surface point of either (the wall's face is at
        // x = 1.98).
        let rb = w.body_point(0, v(0.6, 0.12)).x.max(w.body_point(0, v(0.2, 0.12)).x) + 0.1;
        far = far.max(rb).max(w.mover_center(1).x + 0.25);
        fastest = fastest.max(w.linear_velocity(0).length()).max(w.mover_velocity(1).0.length());
    }
    assert!(far < 2.01, "pushed into the wall: {far}");
    assert!(fastest < 7.0, "flung at {fastest} m/s");
    // Nothing went below the floor either.
    assert!(w.body_center(0).y > 0.0 && w.mover_center(1).y > 0.1, "{:?} {:?}", w.body_center(0), w.mover_center(1));
}

#[test]
fn a_turning_bar_pressing_a_box_into_the_ground_gives_way() {
    let t = flat();
    // A long bar turning about a pivot 0.9 m up sweeps down through a
    // loose box lying under it, and through a robot ball.
    let bar_ = mover(
        capsule((-2.0, 0.9), (2.0, 0.9), 0.05),
        MoverMotion::Turn {
            pivot: v(0.0, 0.9),
            speed: -1.5,
        },
    );
    let crate_ = loose(boxed(1.3, 0.22, 0.2, 0.2, 0.0, 0.03), 40.0);
    let mut w = world(&[ball(-1.3, 0.17, 0.15, 100.0)], &[bar_, crate_], &t);
    let mut lowest = [f32::INFINITY; 2];
    let mut fastest = 0.0f32;
    for k in 0..600 {
        step(&mut w, k);
        lowest[0] = lowest[0].min(w.body_center(0).y - 0.15);
        lowest[1] = lowest[1].min(w.mover_center(1).y - 0.2);
        fastest = fastest.max(w.linear_velocity(0).length()).max(w.mover_velocity(1).0.length());
    }
    assert!(lowest[0] > 0.0 && lowest[1] > 0.0, "pushed into the ground: {lowest:?}");
    // The bar's tip moves at 3 m/s.
    assert!(fastest < 8.0, "flung at {fastest} m/s");
}

#[test]
fn a_chain_of_boxes_pushed_into_a_wall_stays_out_of_it() {
    let t = terrain(&[(-10.0, 0.0), (3.0, 0.0), (3.0, 3.0)]);
    let pusher = slide(boxed(-0.5, 0.5, 0.2, 0.45, 0.0, 0.03), (3.0, 0.0), 5.0);
    let a = loose(boxed(0.5, 0.27, 0.25, 0.25, 0.0, 0.03), 60.0);
    let b = loose(boxed(1.5, 0.22, 0.2, 0.2, 0.0, 0.03), 10.0);
    let mut w = world(&[parked()], &[pusher, a, b], &t);
    let mut far = f32::NEG_INFINITY;
    let mut fastest = 0.0f32;
    for k in 0..600 {
        step(&mut w, k);
        far = far.max(w.mover_center(1).x + 0.25).max(w.mover_center(2).x + 0.2);
        fastest = fastest.max(w.mover_velocity(1).0.length()).max(w.mover_velocity(2).0.length());
    }
    assert!(far < 3.0, "pushed into the wall: {far}");
    assert!(fastest < 7.0, "flung at {fastest} m/s");
    assert!(w.mover_center(1).y > 0.1 && w.mover_center(2).y > 0.1);
}

#[test]
fn a_lift_rising_into_a_ceiling_does_not_push_its_load_through() {
    // A ceiling at 2.5 m; a lift carries a loose ball and a robot ball up
    // into it (and past it, then back).
    let t = terrains(&[&[(-10.0, 0.0), (10.0, 0.0)], &[(-10.0, 2.5), (10.0, 2.5)]]);
    let lift = slide(capsule((-1.5, 1.0), (1.5, 1.0), 0.05), (0.0, 2.0), 6.0);
    let mut w = world(&[ball(-0.5, 1.21, 0.15, 100.0)], &[lift, loose(circle(0.5, 1.26, 0.2), 50.0)], &t);
    let mut highest = [f32::NEG_INFINITY; 2];
    let mut rising = 0.0f32;
    for k in 0..720 {
        step(&mut w, k);
        highest[0] = highest[0].max(w.body_center(0).y + 0.15);
        highest[1] = highest[1].max(w.mover_center(1).y + 0.2);
        rising = rising.max(w.linear_velocity(0).y).max(w.mover_velocity(1).0.y);
    }
    // The ceiling's underside is at 2.48.
    assert!(highest[0] < 2.5 && highest[1] < 2.5, "pushed into the ceiling: {highest:?}");
    // Never thrown upwards faster than the lift (≤ 1.05 m/s) plus the
    // contact push-out speed; falling back down is free fall.
    assert!(rising < 4.5, "flung up at {rising} m/s");
    // The lift passed through them on the way up and they fell back to
    // it on the way down, or to the floor: either way, below the ceiling.
    assert!(w.body_center(0).y < 2.4 && w.mover_center(1).y < 2.4);
}

#[test]
fn carrying_is_not_capped_by_the_wedge_rule() {
    // A lift under a low ceiling carries a heavy robot body up to just
    // under it, and the body follows the lift closely all the way (the
    // wedge cap of 2 × its weight is plenty to lift it).
    let t = terrains(&[&[(-10.0, 0.0), (10.0, 0.0)], &[(-10.0, 2.2), (10.0, 2.2)]]);
    let lift = slide(capsule((-1.5, 1.0), (1.5, 1.0), 0.05), (0.0, 0.6), 4.0);
    let foot = bar((-0.3, 1.14), (0.3, 1.14), 0.08, 400.0);
    let mut w = world(&[foot], &[lift], &t);
    let mut err = 0.0f32;
    for k in 0..240 {
        step(&mut w, k);
        if k > 10 {
            err = err.max((w.body_center(0).y - (1.13 + w.mover_transform(0).0.y)).abs());
        }
    }
    assert!(err < 0.01, "follows the lift within {err}");
}

// ------------------------------------------------------------ crossed bars

#[test]
fn deeply_crossed_bars_are_pushed_apart() {
    let t = flat();
    // A loose bar drawn right across a still one, crossing it in an X
    // (centre a little above): it is pushed out upwards, the short way, and
    // comes to rest lying on it.
    let fixed_bar = still(capsule((-1.0, 1.0), (1.0, 1.0), 0.05));
    let crossed = loose(capsule((-0.35, 0.75), (0.35, 1.45), 0.05), 50.0);
    let mut w = world(&[parked()], &[fixed_bar, crossed], &t);
    let mut fastest = 0.0f32;
    for k in 0..240 {
        step(&mut w, k);
        fastest = fastest.max(w.mover_velocity(1).0.length());
    }
    assert!(fastest < 5.0, "pushed out at {fastest} m/s");
    let c = w.mover_center(1);
    assert!(c.y > 1.0, "lying on the bar, not fallen through: {c:?}");
    let overlap = w.pair_contacts().map(|c| c.separation).fold(f32::INFINITY, f32::min);
    assert!(overlap > -0.01, "overlap {overlap}");
    // The same with a robot bar, and with two loose bars crossed in the air
    // (they push apart, then both fall to the ground and rest).
    let mut w = world(&[bar((-0.35, 0.75), (0.35, 1.45), 0.05, 50.0)], &[still(capsule((-1.0, 1.0), (1.0, 1.0), 0.05))], &t);
    run(&mut w, 0, 240);
    assert!(w.body_center(0).y > 1.0, "robot bar lying on the bar: {:?}", w.body_center(0));
    let mut w = world(
        &[parked()],
        &[loose(capsule((-1.0, 2.0), (1.0, 2.0), 0.05), 50.0), loose(capsule((-0.5, 1.5), (0.5, 2.5), 0.05), 50.0)],
        &t,
    );
    let mut fastest = 0.0f32;
    for k in 0..300 {
        step(&mut w, k);
        fastest = fastest.max(w.mover_velocity(0).0.length()).max(w.mover_velocity(1).0.length());
    }
    assert!(fastest < 8.0, "{fastest}");
    let (_, top) = drift(&mut w, 300, 120, &[]);
    assert!(top < 0.02, "at rest: {top}");
    let overlap = w.pair_contacts().map(|c| c.separation).fold(f32::INFINITY, f32::min);
    assert!(overlap > -0.01, "overlap {overlap}");
}

// -------------------------------------------------------------------- piles

/// Runs a pile for `settle` ticks, then checks it stays at rest for 5 s.
fn assert_comes_to_rest(name: &str, w: &mut World, settle: u64) {
    run(w, 0, settle);
    let speed = top_speed(w);
    assert!(speed < 0.05, "{name}: still moving at {speed} m/s after {} s", settle / 60);
    let (d, top) = drift(w, settle, 300, &[]);
    assert!(d < 0.005 && top < 0.02, "{name}: drifted {d} m, speed {top}");
    let overlap = w.pair_contacts().map(|c| c.separation).fold(f32::INFINITY, f32::min);
    assert!(overlap > -0.015, "{name}: overlap {overlap}");
}

#[test]
fn a_tower_of_boxes_stays_stacked() {
    let t = flat();
    let mut movers = Vec::new();
    let mut y = 0.02;
    for k in 0..8 {
        let (hx, hy) = if k % 2 == 0 { (0.5, 0.2) } else { (0.35, 0.25) };
        movers.push(loose(boxed(0.03 * (k % 3) as f32, y + hy + 0.002, hx, hy, 0.0, 0.03), 50.0));
        y += 2.0 * hy + 0.002;
    }
    let top = y;
    let mut w = world(&[bar((-0.2, top + 0.11), (0.2, top + 0.11), 0.1, 100.0)], &movers, &t);
    assert_comes_to_rest("tower", &mut w, 600);

    for k in 0..8 {
        let c = w.mover_center(k);
        assert!((c.x - 0.03 * (k % 3) as f32).abs() < 0.02, "box {k} slid to {c:?}");
        assert!(w.mover_transform(k).1.abs() < 0.01, "box {k} tilted");
    }
    // Soft contacts overlap a little under load (about 0.6 mm per box
    // above), so the tower stands about 3 cm lower than drawn.
    let sag = top + 0.1 - w.body_center(0).y;
    assert!(sag > 0.0 && sag < 0.05, "the robot bar lies on top, {sag} m lower than drawn");
}

#[test]
fn a_pyramid_of_boxes_stands() {
    let t = flat();
    let mut movers = Vec::new();
    for (row, n) in [4, 3, 2, 1].into_iter().enumerate() {
        for i in 0..n {
            let x = (i as f32 - (n - 1) as f32 * 0.5) * 0.62;
            let y = 0.02 + 0.25 + row as f32 * 0.502;
            movers.push(loose(boxed(x, y + 0.001, 0.3, 0.25, 0.0, 0.03), 40.0));
        }
    }
    let start: Vec<Vec2> = movers
        .iter()
        .map(|m| match m.shape {
            MoverShape::Box { center, .. } => center,
            _ => unreachable!(),
        })
        .collect();
    let mut w = world(&[parked()], &movers, &t);
    assert_comes_to_rest("pyramid", &mut w, 600);
    for (k, s) in start.iter().enumerate() {
        assert!(w.mover_center(k).distance(*s) < 0.02, "box {k} moved from {s:?} to {:?}", w.mover_center(k));
    }
}

#[test]
fn piles_dropped_into_a_pit_come_to_rest() {
    let pit = || terrain(&[(-4.0, 3.0), (-2.0, 0.0), (2.0, 0.0), (4.0, 3.0)]);
    let grid = |k: usize| (-1.2 + (k % 4) as f32 * 0.8, 0.5 + (k / 4) as f32 * 0.7);
    // Sixteen balls.
    let balls: Vec<MoverDef> = (0..16)
        .map(|k| {
            let (x, y) = grid(k);
            loose(circle(x, y, 0.2), 60.0)
        })
        .collect();
    let mut w = world(&[parked()], &balls, &pit());
    assert_comes_to_rest("balls", &mut w, 900);
    // Sixteen bars, at assorted angles.
    let bars: Vec<MoverDef> = (0..16)
        .map(|k| {
            let (x, y) = grid(k);
            let a = (k as f32 * 0.7).sin() * 0.6;
            let (s, c) = a.sin_cos();
            loose(capsule((x - 0.3 * c, y - 0.3 * s), (x + 0.3 * c, y + 0.3 * s), 0.08), 60.0)
        })
        .collect();
    let mut w = world(&[parked()], &bars, &pit());
    assert_comes_to_rest("bars", &mut w, 900);
    // Sixteen boxes, at assorted angles and sizes.
    let boxes: Vec<MoverDef> = (0..16)
        .map(|k| {
            let (x, y) = grid(k);
            let a = (k as f32 * 1.3).sin() * 0.8;
            let (hx, hy) = [(0.25, 0.2), (0.3, 0.12), (0.2, 0.2), (0.35, 0.15)][k % 4];
            loose(boxed(x, y, hx, hy, a, 0.03), 60.0)
        })
        .collect();
    let mut w = world(&[parked()], &boxes, &pit());
    assert_comes_to_rest("boxes", &mut w, 900);
    // All three mixed, with a robot ball dropped on top.
    let mixed: Vec<MoverDef> = (0..16).map(|k| [&balls, &bars, &boxes][k % 3][k]).collect();
    let mut w = world(&[ball(0.1, 4.0, 0.2, 100.0)], &mixed, &pit());
    assert_comes_to_rest("mixed", &mut w, 900);
    for k in 0..16 {
        let c = w.mover_center(k);
        assert!(c.y > 0.05 && c.x.abs() < 3.0, "mover {k} still in the pit: {c:?}");
    }
}

#[test]
fn a_pile_on_a_seesaw_and_on_a_platform() {
    // Three boxes stacked on a box seesaw resting at its limit, and three
    // on a sliding platform that carries them there and back.
    let t = flat();
    let seesaw = mover(
        boxed(0.0, 1.0, 1.5, 0.08, 0.0, 0.03),
        MoverMotion::Hinge {
            pivot: v(0.0, 1.0),
            density: 40.0,
            limits: Some((-0.15, 0.15)),
            // Damped so that it tips slowly: slammed into its stop, a 1.2 m
            // stack keeps turning and topples, as it would.
            damping: 300.0,
        },
    );
    let mut movers = vec![seesaw];
    for k in 0..3 {
        movers.push(loose(boxed(0.9, 1.08 + 0.2 + 0.401 * k as f32, 0.3, 0.2, 0.0, 0.03), 40.0));
    }
    let mut w = world(&[parked()], &movers, &t);
    run(&mut w, 0, 600);
    assert!((w.hinge_angle(0) + 0.15).abs() < 0.02, "tipped to its limit: {}", w.hinge_angle(0));
    let (d, top) = drift(&mut w, 600, 300, &[]);
    assert!(d < 0.005 && top < 0.02, "pile on the seesaw: {d} {top}");
    for k in 1..4 {
        assert!(w.mover_center(k).y > 0.7, "box {k} fell off: {:?}", w.mover_center(k));
    }
    let platform = slide(capsule((-1.5, 1.0), (1.5, 1.0), 0.05), (2.0, 0.0), 6.0);
    let mut movers = vec![platform];
    for k in 0..3 {
        movers.push(loose(boxed(0.0, 1.05 + 0.2 + 0.401 * k as f32 + 0.001, 0.3, 0.2, 0.0, 0.03), 40.0));
    }
    let mut w = world(&[parked()], &movers, &t);
    run(&mut w, 0, 180);
    for k in 1..4 {
        assert!((w.mover_center(k).x - 2.0).abs() < 0.05, "box {k} carried there: {:?}", w.mover_center(k));
    }
    run(&mut w, 180, 180);
    for k in 1..4 {
        assert!(w.mover_center(k).x.abs() < 0.05, "box {k} and back: {:?}", w.mover_center(k));
    }
}

#[test]
fn a_turning_bar_sweeping_through_a_seesaw_pivot_stays_bounded() {
    // The pivot, not terrain, holds the seesaw against the bar here: the
    // bar cannot be stopped and the pivot cannot give, so the seesaw is
    // squeezed. It must stay finite, near its pivot, and not be flung.
    let t = flat();
    let seesaw = mover(
        boxed(0.0, 1.0, 1.5, 0.08, 0.0, 0.03),
        MoverMotion::Hinge {
            pivot: v(0.0, 1.0),
            density: 40.0,
            limits: Some((-0.3, 0.3)),
            damping: 1.0,
        },
    );
    let sweeper = mover(
        capsule((-0.2, 2.5), (-0.2, 0.3), 0.05),
        MoverMotion::Slide {
            travel: v(0.4, 0.0),
            period: 3.0,
        },
    );
    let turner = mover(
        capsule((0.3, 1.6), (0.3, 0.4), 0.05),
        MoverMotion::Turn {
            pivot: v(0.3, 1.0),
            speed: 3.0,
        },
    );
    for movers in [[seesaw, turner], [seesaw, sweeper]] {
        let mut w = world(&[parked()], &movers, &t);
        let mut fastest = 0.0f32;
        let mut stretch = 0.0f32;
        for k in 0..600 {
            step(&mut w, k);
            fastest = fastest.max(w.mover_velocity(0).0.length()).max(w.mover_velocity(0).1.abs() * 1.5);
            let (o, a) = w.mover_transform(0);
            stretch = stretch.max((o + Rot::from_angle(a).rotate(v(0.0, 1.0)) - v(0.0, 1.0)).length());
        }
        // Arm-tip speeds up to about 10 m/s (the seesaw is driven between
        // its limits while the bar is inside it), the pivot within 1 cm.
        assert!(fastest < 15.0, "flung at {fastest} m/s");
        assert!(stretch < 0.01, "pivot pulled {stretch} m away");
    }
}
