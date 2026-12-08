//! Moving course parts through `Episode`: sensors, falls, slip, pushing,
//! schedules, determinism, mirroring and capacity.

mod common;
use common::*;
use tobor_model::*;
use tobor_sim::*;

fn v(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

fn capsule(a: (f32, f32), b: (f32, f32), radius: f32) -> PartShape {
    PartShape::Capsule {
        a: v(a.0, a.1),
        b: v(b.0, b.1),
        radius,
    }
}

fn circle(x: f32, y: f32, radius: f32) -> PartShape {
    PartShape::Circle { center: v(x, y), radius }
}

fn part(id: u32, shape: PartShape, motion: Motion) -> MovingPart {
    MovingPart {
        id,
        shape: shape.into(),
        friction: 1.0,
        motion,
    }
}

/// A part that never moves (a turner at speed 0).
fn fixed(id: u32, shape: PartShape) -> MovingPart {
    let pivot = shape.center();
    part(id, shape, Motion::Turn { pivot, speed: 0.0 })
}

fn with_movers(mut c: CourseSpec, movers: Vec<MovingPart>) -> CourseSpec {
    c.movers = movers;
    c
}

fn input_index(rb: &RobotBlueprint, group: IoGroup, target: u32) -> usize {
    rb.layout()
        .inputs
        .iter()
        .position(|l| l.group == group && l.target == Some(target))
        .unwrap()
}

/// Runs `ticks` ticks with constant actions; returns the episode.
fn drive(rb: &RobotBlueprint, cb: &CourseBlueprint, o: &EpisodeOptions, act: &[f32], ticks: u64) -> Episode {
    let mut ep = Episode::new(rb, cb, o);
    for _ in 0..ticks {
        if ep.step(act).is_some() {
            break;
        }
    }
    ep
}

#[test]
fn rangefinders_see_moving_parts() {
    let rover = robot("rover");
    let rb = rb(&rover);
    let flat = flat_course(-10.0, 40.0, 0.0, 0.0, 30.0);
    // A post 2.5 m ahead, standing still; and a platform that slides into
    // the beam later.
    let post = with_movers(flat.clone(), vec![fixed(1, capsule((2.5, 0.1), (2.5, 1.0), 0.05))]);
    let k = input_index(&rb, IoGroup::Rangefinder, 1);
    let mut obs = vec![0.0; rb.n_inputs()];
    Episode::new(&rb, &cb(&flat), &opts(5.0)).observe(&mut obs);
    assert_eq!(obs[k], 0.0, "nothing ahead on flat ground");
    let mut ep = Episode::new(&rb, &cb(&post), &opts(5.0));
    ep.observe(&mut obs);
    // Sensor origin at x = 0.55, post surface at 2.45: 1 − 1.9 / 3.
    assert!((obs[k] - (1.0 - 1.9 / 3.0)).abs() < 1e-3, "post seen: {}", obs[k]);
    let slider = with_movers(
        flat,
        vec![part(
            1,
            capsule((6.0, 0.1), (6.0, 1.0), 0.05),
            Motion::Slide {
                travel: v(-3.0, 0.0),
                period: 4.0,
            },
        )],
    );
    let mut ep = Episode::new(&rb, &cb(&slider), &opts(5.0));
    ep.observe(&mut obs);
    assert_eq!(obs[k], 0.0, "slider out of range at first");
    let rest = rest_actions(&rover);
    for _ in 0..120 {
        ep.step(&rest);
    }
    ep.observe(&mut obs);
    // At t = 2 s the slider is at x = 3: surface at 2.95.
    assert!((obs[k] - (1.0 - 2.4 / 3.0)).abs() < 2e-3, "slider seen: {}", obs[k]);
}

#[test]
fn contact_sensors_and_falls_count_moving_parts() {
    // The rover with a contact sensor on its front wheel, landing on a
    // still platform high above the ground.
    let mut rover = robot("rover");
    rover.sensors.push(SensorSpec::Contact { id: 9, part: 3 });
    let rb_ = rb(&rover);
    let low = flat_course(-10.0, 40.0, -1.0, 0.0, 30.0);
    let shelf = with_movers(low.clone(), vec![fixed(1, capsule((-2.0, -0.06), (2.0, -0.06), 0.06))]);
    let k = input_index(&rb_, IoGroup::Contact, 9);
    let rest = rest_actions(&rover);
    let mut obs = vec![0.0; rb_.n_inputs()];
    let ep = drive(&rb_, &cb(&shelf), &opts(5.0), &rest, 30);
    let mut ep = ep;
    ep.observe(&mut obs);
    assert_eq!(obs[k], 1.0, "contact sensor reads the platform");
    assert!(ep.part_contacts()[2], "front wheel touching");
    assert!(ep.core_position().y > -0.1, "resting on the shelf: {:?}", ep.core_position());

    // Every part fragile: touching the shelf is a fall at once, touching
    // the ground below takes a 1 m drop.
    let mut fragile = robot("rover");
    for p in &mut fragile.parts {
        p.fragile = true;
    }
    let rbf = rb(&fragile);
    let on_shelf = drive(&rbf, &cb(&shelf), &opts(5.0), &rest, 300);
    assert_eq!(on_shelf.ended(), Some(EndReason::Fell));
    assert!(on_shelf.time() < 0.2, "fell on the moving part at {}", on_shelf.time());
    let on_ground = drive(&rbf, &cb(&low), &opts(5.0), &rest, 300);
    assert_eq!(on_ground.ended(), Some(EndReason::Fell));
    assert!(on_ground.time() > 0.4, "fell on the ground at {}", on_ground.time());
}

#[test]
fn riding_a_platform_is_not_slip() {
    // The rover parked on a long platform that carries it 3 m forward and
    // back; its wheels move with the platform, which is not skating.
    let rover = robot("rover");
    let rb = rb(&rover);
    let pit = CourseSpec {
        terrain: vec![Polyline {
            points: vec![v(-10.0, -1.0), v(40.0, -1.0)],
        }],
        ..flat_course(-10.0, 40.0, 0.0, 0.0, 30.0)
    };
    let carrier = with_movers(
        pit,
        vec![part(
            1,
            capsule((-2.0, -0.06), (2.0, -0.06), 0.06),
            Motion::Slide {
                travel: v(3.0, 0.0),
                period: 6.0,
            },
        )],
    );
    let o = playground(6.0);
    let mut ep = Episode::new(&rb, &cb(&carrier), &o);
    let rest = rest_actions(&rover);
    let mut max_x = f32::NEG_INFINITY;
    for _ in 0..360 {
        ep.step(&rest);
        max_x = max_x.max(ep.core_position().x);
    }
    assert!(max_x > 2.8, "carried forward: {max_x}");
    assert!(ep.core_position().x.abs() < 0.1, "and back: {:?}", ep.core_position());
    let slip = ep.result().slip;
    assert!(slip < 0.02, "slip while riding: {slip}");
}

#[test]
fn a_driving_rover_pushes_a_loose_ball_that_comes_to_rest() {
    let rover = robot("rover");
    let rb = rb(&rover);
    let ball = MovingPart {
        friction: 0.8,
        ..part(1, circle(2.0, 0.37, 0.35), Motion::Loose { density: 20.0 })
    };
    let c = cb(&with_movers(flat_course(-10.0, 60.0, 0.0, 0.0, 50.0), vec![ball]));
    let o = playground(20.0);
    let mut ep = Episode::new(&rb, &c, &o);
    let go = vec![0.6; rb.n_outputs()];
    let stop = rest_actions(&rover);
    let mut tf = vec![0.0; 3];
    // The ball's centre: its drawn centre (2, 0.37) under the transform.
    let centre = |tf: &[f32]| to_world(tf, 0, v(2.0, 0.37));
    let mut prev = centre(&tf);
    let mut now = prev;
    let mut pushed = 0.0f32;
    for t in 0..1200 {
        ep.step(if t < 150 { &go } else { &stop });
        ep.write_mover_transforms(&mut tf);
        prev = now;
        now = centre(&tf);
        pushed = pushed.max(now.x - 2.0);    }
    assert!(ep.core_position().x > 1.0, "the rover drove forward: {:?}", ep.core_position());
    assert!(pushed > 1.5, "the ball was pushed {pushed} m");
    let speed = now.distance(prev) * TICK_HZ;
    assert!(speed < 0.01, "the ball came to rest: {speed} m/s");
    // It rests on the ground, not inside it.
    assert!((now.y - 0.37).abs() < 0.01, "ball centre height {}", now.y);
}

#[test]
fn scheduled_parts_follow_the_contract_tick_by_tick() {
    let movers = vec![
        part(
            1,
            capsule((3.0, 0.5), (4.0, 0.5), 0.05),
            Motion::Slide {
                travel: v(2.0, 0.7),
                period: 2.3,
            },
        ),
        part(
            2,
            capsule((6.0, 1.5), (8.0, 1.5), 0.05),
            Motion::Turn {
                pivot: v(7.0, 1.5),
                speed: 1.7,
            },
        ),
    ];
    let rover = robot("rover");
    let rb = rb(&rover);
    for leftward in [false, true] {
        let mut spec = with_movers(flat_course(-10.0, 40.0, 0.0, 0.0, 30.0), movers.clone());
        if leftward {
            spec = spec.mirrored();
        }
        let c = cb(&spec);
        assert_eq!(c.mirrored(), leftward);
        assert_eq!(c.n_movers(), 2);
        // The convention: transforms apply to the part as drawn in the
        // canonical course (mirrored for a leftward one).
        let canon = if leftward { spec.mirrored() } else { spec.clone() };
        let mut ep = Episode::new(&rb, &c, &playground(10.0));
        let mut pol = RandomPolicy::new(3, 10);
        pol.reset();
        let mut tf = vec![0.0f32; 6];
        let mut obs = vec![0.0; rb.n_inputs()];
        let mut act = vec![0.0; rb.n_outputs()];
        for _ in 0..600 {
            ep.observe(&mut obs);
            pol.act(&obs, &mut act);
            ep.step(&act);
            ep.write_mover_transforms(&mut tf);
            for (k, m) in canon.movers.iter().enumerate() {
                let (x, y, a) = m.scheduled_transform(ep.time()).unwrap();
                assert_eq!(
                    [tf[3 * k].to_bits(), tf[3 * k + 1].to_bits(), tf[3 * k + 2].to_bits()],
                    [x.to_bits(), y.to_bits(), a.to_bits()],
                    "mover {k} at tick {}",
                    ep.ticks()
                );
            }
        }
    }
}

fn frames(rb: &RobotBlueprint, c: &CourseBlueprint, seed: u64, ticks: u64) -> Vec<u32> {
    let mut ep = Episode::new(rb, c, &playground(100.0));
    let mut pol = RandomPolicy::new(seed, 8);
    pol.reset();
    let mut obs = vec![0.0; rb.n_inputs()];
    let mut act = vec![0.0; rb.n_outputs()];
    let stride = 3 * (ep.n_parts() + ep.n_movers());
    let mut out = Vec::new();
    let mut f = vec![0.0f32; stride];
    ep.write_frame(&mut f);
    out.extend(f.iter().map(|x| x.to_bits()));
    for _ in 0..ticks {
        ep.observe(&mut obs);
        pol.act(&obs, &mut act);
        ep.step(&act);
        ep.write_frame(&mut f);
        out.extend(f.iter().chain(&obs).map(|x| x.to_bits()));
    }
    out
}

#[test]
fn the_starter_course_is_valid_and_deterministic() {
    let spec = course("moving-parts");
    assert_eq!(spec.name, "Moving parts");
    assert_eq!(spec.role, CourseRole::Test);
    assert!(validate_course(&spec).iter().all(|i| i.severity != Severity::Error));
    let kinds: Vec<&str> = spec
        .movers
        .iter()
        .map(|m| match m.motion {
            Motion::Slide { .. } => "slide",
            Motion::Turn { .. } => "turn",
            Motion::Hinge { .. } => "hinge",
            Motion::Loose { .. } => "loose",
        })
        .collect();
    // One of each motion, plus a second loose part: a box.
    for k in ["slide", "turn", "hinge"] {
        assert_eq!(kinds.iter().filter(|&&x| x == k).count(), 1, "one {k}");
    }
    assert_eq!(kinds.iter().filter(|&&x| x == "loose").count(), 2, "a loose ball and a loose box");
    assert!(spec.movers.iter().any(|m| m.shape.corners().is_some()), "the course has a box");
    let rb = rb(&robot("rover"));
    let c = cb(&spec);
    let a = frames(&rb, &c, 5, 900);
    assert_eq!(a, frames(&rb, &c, 5, 900), "same episode, same frames");
    // Bit-identical when run concurrently.
    let par: Vec<Vec<u32>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..6).map(|_| s.spawn(|| frames(&rb, &c, 5, 900))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(par.iter().all(|f| *f == a));
    // Episodes start with every part as drawn: frame 0's mover transforms
    // are all zero.
    let n_parts = 3 * rb.n_parts();
    assert!(a[n_parts..n_parts + 12].iter().all(|&b| f32::from_bits(b) == 0.0));
}

#[test]
fn mirrored_courses_mirror_the_motion() {
    // A course and its mirror image simulate identically in the canonical
    // frame: same frames, bit for bit, with the mirrored flag set.
    let spec = course("moving-parts");
    let mirror = spec.mirrored();
    assert!(mirror.is_leftward());
    let rb = rb(&robot("rover"));
    let a = cb(&spec);
    let b = cb(&mirror);
    assert!(!a.mirrored() && b.mirrored());
    assert_eq!(frames(&rb, &a, 9, 600), frames(&rb, &b, 9, 600));
    // A hinge's limits and a turner's direction are mirrored too: the
    // mirrored seesaw tips the other way in the authored frame.
    let m = &mirror.movers[0];
    let Motion::Hinge { limits: Some(l), .. } = m.motion else { panic!() };
    assert!(l.min >= 0.0 && l.max > 0.0, "{l:?}");
}

#[test]
fn courses_with_sixteen_moving_parts_work() {
    let mut movers = Vec::new();
    for k in 0..tobor_model::limits::MAX_MOVING_PARTS as u32 {
        let x = 2.0 + 1.5 * k as f32;
        movers.push(match k % 4 {
            0 => part(
                k + 1,
                capsule((x, 0.04), (x + 1.0, 0.04), 0.04),
                Motion::Slide {
                    travel: v(0.5, 0.0),
                    period: 2.0,
                },
            ),
            1 => part(
                k + 1,
                capsule((x, 1.2), (x + 1.0, 1.2), 0.04),
                Motion::Turn {
                    pivot: v(x + 0.5, 1.2),
                    speed: 1.0,
                },
            ),
            2 => part(
                k + 1,
                capsule((x, 0.4), (x + 1.2, 0.4), 0.05),
                Motion::Hinge {
                    pivot: v(x + 0.6, 0.4),
                    density: 20.0,
                    limits: Some(AngleLimits { min: -0.3, max: 0.3 }),
                    damping: 1.0,
                },
            ),
            _ => part(k + 1, circle(x + 0.5, 0.2, 0.18), Motion::Loose { density: 30.0 }),
        });
    }
    let spec = with_movers(flat_course(-10.0, 60.0, 0.0, 0.0, 30.0), movers);
    assert!(validate_course(&spec).iter().all(|i| i.severity != Severity::Error));
    let c = cb(&spec);
    assert_eq!(c.n_movers(), 16);
    let rb = rb(&robot("rover"));
    let f = frames(&rb, &c, 1, 900);
    let stride = 3 * (3 + 16) + rb.n_inputs();
    assert_eq!(f.len(), 3 * (3 + 16) + 900 * stride);
    assert!(f.iter().all(|&b| f32::from_bits(b).is_finite()));
    let mut too_many = spec.clone();
    too_many.movers.push(part(99, circle(50.0, 0.2, 0.1), Motion::Loose { density: 10.0 }));
    assert!(matches!(CourseBlueprint::new(&too_many), Err(SimError::InvalidCourse(_))));
}

#[test]
fn out_of_bounds_covers_where_moving_parts_reach() {
    // A platform carries the parked rover 30 m past the end of a short
    // course: it is still in bounds, because the box holds the platform's
    // reach.
    let rover = robot("rover");
    let rb = rb(&rover);
    let short = flat_course(-2.0, 2.0, -5.0, 0.0, 1.5);
    let carrier = with_movers(
        short,
        vec![part(
            1,
            capsule((-1.0, -0.06), (1.0, -0.06), 0.06),
            Motion::Slide {
                travel: v(30.0, 0.0),
                period: 40.0,
            },
        )],
    );
    let mut ep = Episode::new(&rb, &cb(&carrier), &playground(20.0));
    let rest = rest_actions(&rover);
    for _ in 0..1200 {
        ep.step(&rest);
        assert!(!ep.out_of_bounds(), "out of bounds at {:?}", ep.core_position());
    }
    assert!(ep.core_position().x > 25.0, "{:?}", ep.core_position());
}

fn crate_shape(cx: f32, cy: f32, hx: f32, hy: f32, angle: f32, radius: f32) -> MoverShape {
    MoverShape::Box {
        center: v(cx, cy),
        half: v(hx, hy),
        angle,
        radius,
    }
}

fn box_part(id: u32, shape: MoverShape, motion: Motion) -> MovingPart {
    MovingPart {
        id,
        shape,
        friction: 1.0,
        motion,
    }
}

#[test]
fn sensors_see_boxes() {
    let rover = robot("rover");
    let rb_ = rb(&rover);
    let flat = flat_course(-10.0, 40.0, 0.0, 0.0, 30.0);
    // A still box whose near face is 2.45 m ahead.
    let pillar = crate_shape(2.75, 0.6, 0.3, 0.5, 0.0, 0.05);
    let ahead = with_movers(
        flat,
        vec![box_part(1, pillar, Motion::Turn { pivot: v(2.75, 0.6), speed: 0.0 })],
    );
    let k = input_index(&rb_, IoGroup::Rangefinder, 1);
    let mut obs = vec![0.0; rb_.n_inputs()];
    Episode::new(&rb_, &cb(&ahead), &opts(5.0)).observe(&mut obs);
    assert!((obs[k] - (1.0 - 1.9 / 3.0)).abs() < 1e-3, "box seen: {}", obs[k]);
    // A box shelf under the rover: contact sensors read it, and fragile
    // parts touching it fall.
    let mut sensing = robot("rover");
    sensing.sensors.push(SensorSpec::Contact { id: 9, part: 3 });
    let rbs = rb(&sensing);
    let low = flat_course(-10.0, 40.0, -1.0, 0.0, 30.0);
    let shelf = with_movers(
        low,
        vec![box_part(1, crate_shape(0.0, -0.1, 2.0, 0.1, 0.0, 0.02), Motion::Turn { pivot: v(0.0, -0.1), speed: 0.0 })],
    );
    let rest = rest_actions(&sensing);
    let mut ep = drive(&rbs, &cb(&shelf), &opts(5.0), &rest, 30);
    let mut obs = vec![0.0; rbs.n_inputs()];
    ep.observe(&mut obs);
    assert_eq!(obs[input_index(&rbs, IoGroup::Contact, 9)], 1.0, "contact sensor reads the box");
    assert!(ep.core_position().y > -0.1, "resting on the box: {:?}", ep.core_position());
    ep.step(&rest);
    let mut fragile = robot("rover");
    for p in &mut fragile.parts {
        p.fragile = true;
    }
    let on_shelf = drive(&rb(&fragile), &cb(&shelf), &opts(5.0), &rest, 300);
    assert_eq!(on_shelf.ended(), Some(EndReason::Fell));
    assert!(on_shelf.time() < 0.2, "fell on the box at {}", on_shelf.time());
}

#[test]
fn a_driving_rover_pushes_a_loose_box_that_comes_to_rest() {
    let rover = robot("rover");
    let rb = rb(&rover);
    let crate_ = MovingPart {
        friction: 0.8,
        ..box_part(1, crate_shape(2.0, 0.27, 0.25, 0.25, 0.0, 0.03), Motion::Loose { density: 20.0 })
    };
    let c = cb(&with_movers(flat_course(-10.0, 60.0, 0.0, 0.0, 50.0), vec![crate_]));
    let mut ep = Episode::new(&rb, &c, &playground(20.0));
    let go = vec![0.6; rb.n_outputs()];
    let stop = rest_actions(&rover);
    let mut tf = vec![0.0; 3];
    let centre = |tf: &[f32]| to_world(tf, 0, v(2.0, 0.27));
    let mut prev = centre(&tf);
    let mut now = prev;
    let mut pushed = 0.0f32;
    for t in 0..900 {
        ep.step(if t < 150 { &go } else { &stop });
        ep.write_mover_transforms(&mut tf);
        prev = now;
        now = centre(&tf);
        pushed = pushed.max(now.x - 2.0);
    }
    assert!(pushed > 0.5, "the box was pushed {pushed} m");
    let speed = now.distance(prev) * TICK_HZ;
    assert!(speed < 0.01, "the box came to rest: {speed} m/s");
    // It rests flat on one of its sides, on the ground.
    let turn = tf[2];
    let q = (turn / std::f32::consts::FRAC_PI_2).round();
    assert!((turn - q * std::f32::consts::FRAC_PI_2).abs() < 0.01, "lying flat: {turn}");
    assert!((now.y - 0.27).abs() < 0.01, "box centre height {}", now.y);
}

#[test]
fn a_rover_under_a_descending_lift_stays_out_of_the_ground() {
    // The wedging rule through `Episode`: a heavy box-shaped lift comes
    // down over a parked rover to below ground level and back up. The rover
    // is never pushed into the ground, nor flung.
    let rover = robot("rover");
    let rb = rb(&rover);
    let lift = box_part(
        1,
        crate_shape(0.0, 1.5, 1.5, 0.1, 0.0, 0.03),
        Motion::Slide {
            travel: v(0.0, -2.2),
            period: 4.0,
        },
    );
    let c = cb(&with_movers(flat_course(-10.0, 40.0, 0.0, 0.0, 30.0), vec![lift]));
    let mut ep = Episode::new(&rb, &c, &playground(10.0));
    let rest = rest_actions(&rover);
    let n = rb.n_parts();
    let mut f = vec![0.0f32; 3 * (n + 1)];
    let mut lowest = f32::INFINITY;
    let mut prev = ep.core_position();
    let mut fastest = 0.0f32;
    for _ in 0..480 {
        ep.step(&rest);
        ep.write_frame(&mut f);
        for (i, p) in rover.parts.iter().enumerate() {
            lowest = lowest.min(part_lowest_y(&p.shape, f[3 * i], f[3 * i + 1], f[3 * i + 2]));
        }
        let now = ep.core_position();
        fastest = fastest.max(now.distance(prev) * TICK_HZ);
        prev = now;
    }
    // The ground's surface is at 0.02.
    assert!(lowest > 0.0, "pushed into the ground: lowest point {lowest}");
    assert!(fastest < 6.0, "flung at {fastest} m/s");
    assert!(f.iter().all(|x| x.is_finite()));
}

#[test]
fn courses_with_boxes_are_deterministic_and_mirror() {
    let mut spec = course("moving-parts");
    spec.movers.push(box_part(10, crate_shape(21.0, 0.27, 0.25, 0.25, 0.3, 0.03), Motion::Loose { density: 20.0 }));
    spec.movers.push(box_part(
        11,
        crate_shape(9.0, 1.2, 0.6, 0.06, 0.0, 0.02),
        Motion::Hinge {
            pivot: v(8.5, 1.2),
            density: 30.0,
            limits: Some(AngleLimits { min: -1.0, max: 0.0 }),
            damping: 2.0,
        },
    ));
    assert!(validate_course(&spec).iter().all(|i| i.severity != Severity::Error));
    let rb = rb(&robot("rover"));
    let a = cb(&spec);
    let b = cb(&spec.mirrored());
    let fa = frames(&rb, &a, 4, 600);
    assert_eq!(fa, frames(&rb, &a, 4, 600));
    assert_eq!(fa, frames(&rb, &b, 4, 600), "mirrored course, same frames");
    assert!(fa.iter().all(|&x| f32::from_bits(x).is_finite()));
}
