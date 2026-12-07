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
        shape,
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
    for k in ["slide", "turn", "hinge", "loose"] {
        assert_eq!(kinds.iter().filter(|&&x| x == k).count(), 1, "one {k}");
    }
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
