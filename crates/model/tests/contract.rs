//! Tests that pin the contract: presets parse and validate, the I/O layout has
//! the documented shape, and the JSON wire format is what the web expects.

use std::path::PathBuf;
use tobor_model::*;

fn presets_dir(kind: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(kind)
}

fn load_all<T: serde::de::DeserializeOwned>(kind: &str) -> Vec<(String, T)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(presets_dir(kind)).expect("presets dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let value: T = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("{} does not parse: {e}", path.display()));
        out.push((path.file_stem().unwrap().to_string_lossy().into_owned(), value));
    }
    assert!(!out.is_empty(), "no presets found in {kind}");
    out
}

fn robot(name: &str) -> RobotSpec {
    load_all::<RobotSpec>("robots")
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("preset robot {name} missing"))
        .1
}

#[test]
fn preset_robots_are_valid() {
    for (name, r) in load_all::<RobotSpec>("robots") {
        let issues = validate_robot(&r);
        assert!(!has_errors(&issues), "{name}: {issues:?}");
        assert_eq!(r.id, name, "preset id must match its file name");
    }
}

#[test]
fn preset_courses_are_valid() {
    for (name, c) in load_all::<CourseSpec>("courses") {
        let issues = validate_course(&c);
        assert!(!has_errors(&issues), "{name}: {issues:?}");
        assert_eq!(c.id, name, "preset id must match its file name");
    }
}

#[test]
fn the_start_has_to_be_outside_the_goal() {
    let (_, flat) = load_all::<CourseSpec>("courses").into_iter().find(|(n, _)| n == "flat-run").unwrap();
    let errors = |goal: Vec2, radius: f32| -> Vec<String> {
        let c = CourseSpec {
            goal,
            goal_radius: radius,
            ..flat.clone()
        };
        validate_course(&c).into_iter().filter(|i| i.severity == Severity::Error).map(|i| i.message).collect()
    };
    let at = |d: f32| Vec2::new(flat.start.x + d, flat.start.y);
    let inside = "The start is inside the goal or within 0.5 m of it.";
    // The goal is a disc: what counts is the way to its edge.
    assert_eq!(errors(at(0.5), 10.0), [inside], "the start is inside the goal");
    assert_eq!(errors(at(10.0), 10.0), [inside], "on its edge");
    assert_eq!(errors(at(10.4), 10.0), [inside], "just outside it");
    assert_eq!(errors(at(10.5), 10.0), [] as [&str; 0]);
    assert_eq!(errors(at(0.55), 0.05), [] as [&str; 0]);
    assert_eq!(errors(at(0.4), 0.05), ["The start and goal are too close together."]);
    // A radius that is not a number is reported as that, once.
    assert_eq!(errors(at(5.0), f32::NAN), ["Goal radius must be between 0.05 and 10 m."]);
}

#[test]
fn layout_matches_documented_shape() {
    let brain = BrainSpec::default();

    // Rover: 5 core + 3 goal + 2 clock + 2 free joints × 3 + 3 rangefinders.
    let rover = robot("rover");
    let l = io_layout(&rover, &brain);
    assert_eq!(l.n_inputs(), 5 + 3 + 2 + 6 + 3);
    assert_eq!(l.n_outputs(), 2);
    assert!(l.outputs.iter().all(|o| o.name == "target_speed"));

    // Biped: 5 core + 3 goal + 2 clock + 4 limited joints × 2 + 3 rangefinders + 2 contacts.
    let biped = robot("biped");
    let l = io_layout(&biped, &brain);
    assert_eq!(l.n_inputs(), 5 + 3 + 2 + 8 + 3 + 2);
    assert_eq!(l.n_outputs(), 4);
    assert!(l.outputs.iter().all(|o| o.name == "target_angle"));

    // No clock inputs when the clock is off.
    let no_clock = BrainSpec {
        hidden: vec![8],
        clock_hz: 0.0,
    };
    assert_eq!(io_layout(&biped, &no_clock).n_inputs(), 5 + 3 + 8 + 3 + 2);
}

#[test]
fn param_count_matches_layer_sizes() {
    let spec = BrainSpec {
        hidden: vec![32, 32],
        clock_hz: 1.5,
    };
    assert_eq!(spec.layer_sizes(23, 4), vec![23, 32, 32, 4]);
    assert_eq!(
        spec.param_count(23, 4),
        23 * 32 + 32 + 32 * 32 + 32 + 32 * 4 + 4
    );
    let linear = BrainSpec {
        hidden: vec![],
        clock_hz: 0.0,
    };
    assert_eq!(linear.param_count(10, 3), 33);
}

#[test]
fn scale_and_mass_are_sensible() {
    let rover = robot("rover");
    assert!((rover.scale() - 0.5).abs() < 1e-4, "{}", rover.scale());
    let biped = robot("biped");
    assert!((biped.scale() - 1.55).abs() < 1e-3, "{}", biped.scale());
    assert!(biped.mass() > 15.0 && biped.mass() < 35.0, "{}", biped.mass());
}

#[test]
fn default_train_config_is_valid() {
    let issues = validate_train_config(&TrainConfig::default());
    assert!(issues.is_empty(), "{issues:?}");
}

#[test]
fn validation_catches_broken_robots() {
    let mut r = robot("biped");
    r.joints.retain(|j| j.id != 2); // disconnect the left shin
    let issues = validate_robot(&r);
    assert!(issues.iter().any(|i| i.severity == Severity::Error
        && i.target == IssueTarget::Part { id: 3 }));

    let mut r = robot("biped");
    r.joints[0].limits = None; // servo without limits
    assert!(has_errors(&validate_robot(&r)));

    let mut r = robot("rover");
    r.core = 99;
    assert!(has_errors(&validate_robot(&r)));
}

#[test]
fn mirroring_is_an_involution() {
    for (_, c) in load_all::<CourseSpec>("courses") {
        assert_eq!(c.mirrored().mirrored(), c);
        assert_ne!(c.mirrored().is_leftward(), c.is_leftward());
    }
    let west = load_all::<CourseSpec>("courses")
        .into_iter()
        .find(|(n, _)| n == "westward")
        .unwrap()
        .1;
    assert!(west.is_leftward());
}

#[test]
fn wire_format_is_tagged_snake_case() {
    let msg: ClientMsg =
        serde_json::from_str(r#"{"type":"playground_input","actions":[0.5,-1.0]}"#).unwrap();
    assert_eq!(
        msg,
        ClientMsg::PlaygroundInput {
            actions: vec![0.5, -1.0]
        }
    );

    let json = serde_json::to_value(ClientMsg::ReplayRequest {
        request_id: 7,
        run_id: "r1".into(),
        generation: None,
        course: CourseRef::Library { id: "ledges".into() },
        who: ReplayWho::Swarm { count: 64 },
    })
    .unwrap();
    assert_eq!(json["type"], "replay_request");
    assert_eq!(json["generation"], serde_json::Value::Null);
    assert_eq!(json["course"]["type"], "library");
    assert_eq!(json["who"]["type"], "swarm");
    assert_eq!(json["who"]["count"], 64);

    let json = serde_json::to_value(ServerMsg::PlaygroundStopped).unwrap();
    assert_eq!(json["type"], "playground_stopped");

    let json = serde_json::to_value(MotorSpec::Servo {
        max_torque: 10.0,
        max_speed: 5.0,
    })
    .unwrap();
    assert_eq!(json["type"], "servo");

    assert_eq!(TRAJ_MAGIC.to_le_bytes(), *b"TRJ2");
}

#[test]
fn trajectory_header_carries_moving_parts() {
    let h = TrajHeader {
        id: 7,
        n_robots: 3,
        n_parts: 5,
        n_frames: 11,
        extra: 4,
        fps: TRAJ_FPS,
        kind: TRAJ_KIND_REPLAY,
        n_movers: 2,
    };
    assert_eq!(h.stride(), 3 * 5 + 3 * 2 + 4);
    assert_eq!(h.movers_offset(), 15);
    assert_eq!(h.extra_offset(), 21);
    assert_eq!(h.data_len(), 3 * 11 * 25);
    let bytes = h.to_bytes();
    assert_eq!(bytes.len(), TRAJ_HEADER_BYTES);
    assert_eq!(TRAJ_HEADER_BYTES, 40);
    assert_eq!(&bytes[32..36], &2u32.to_le_bytes());
    assert_eq!(&bytes[36..40], &[0u8; 4]);
    assert_eq!(TrajHeader::from_bytes(&bytes), Some(h));
    assert_eq!(TrajHeader::from_bytes(&bytes[..39]), None);
    let data = vec![0.5f32; h.data_len()];
    assert_eq!(encode_trajectory(&h, &data).len(), 40 + 4 * data.len());
}

#[test]
fn hinges_and_rangefinders_have_to_be_within_the_robots_extent() {
    let errors = |f: &dyn Fn(&mut RobotSpec)| -> Vec<(IssueTarget, String)> {
        let mut r = robot("rover");
        f(&mut r);
        validate_robot(&r).into_iter().filter(|i| i.severity == Severity::Error).map(|i| (i.target, i.message)).collect()
    };
    let set_origin = |r: &mut RobotSpec, at: Vec2| {
        if let SensorSpec::Rangefinder { origin, .. } = &mut r.sensors[0] {
            *origin = at;
        }
    };
    let joint = (IssueTarget::Joint { id: 1 }, "Joint anchor is not a valid position.".to_string());
    let sensor = (IssueTarget::Sensor { id: 1 }, "Rangefinder position or direction is not valid.".to_string());
    assert_eq!(errors(&|_| {}), []);
    // As far as a part may be: fine.
    assert_eq!(errors(&|r| r.joints[0].anchor = Vec2::new(-20.0, 20.0)), []);
    assert_eq!(errors(&|r| set_origin(r, Vec2::new(20.0, -20.0))), []);
    // Farther is not a place on the robot.
    assert_eq!(errors(&|r| r.joints[0].anchor = Vec2::new(1e30, 0.0)), [joint.clone()]);
    assert_eq!(errors(&|r| r.joints[0].anchor = Vec2::new(0.0, -20.5)), [joint.clone()]);
    assert_eq!(errors(&|r| r.joints[0].anchor = Vec2::new(f32::NAN, 0.0)), [joint]);
    assert_eq!(errors(&|r| set_origin(r, Vec2::new(0.0, 1e30))), [sensor.clone()]);
    assert_eq!(errors(&|r| set_origin(r, Vec2::new(-20.5, 0.0))), [sensor]);
}

#[test]
fn a_moving_part_has_to_stay_in_range_wherever_it_goes() {
    let errors = |shape: MoverShape, motion: Motion| -> Vec<String> {
        let mut c = course_with_movers();
        c.movers.truncate(1);
        c.movers[0].shape = shape;
        c.movers[0].motion = motion;
        validate_course(&c).into_iter().filter(|i| i.severity == Severity::Error).map(|i| i.message).collect()
    };
    let bar = |x0: f32, x1: f32| MoverShape::Capsule {
        a: Vec2::new(x0, 1.0),
        b: Vec2::new(x1, 1.0),
        radius: 0.05,
    };
    let slide = |dx: f32| Motion::Slide {
        travel: Vec2::new(dx, 0.0),
        period: 60.0,
    };
    let turn = |x: f32| Motion::Turn {
        pivot: Vec2::new(x, 1.0),
        speed: 0.01,
    };
    let hinge = |x: f32| Motion::Hinge {
        pivot: Vec2::new(x, 1.0),
        density: 100.0,
        limits: None,
        damping: 0.0,
    };
    let none: [&str; 0] = [];
    // A slide takes all of the part along, not only its first point.
    assert_eq!(errors(bar(1990.0, 1999.0), slide(1.0)), none);
    assert_eq!(errors(bar(1990.0, 1999.0), slide(5.0)), ["Moving part 1: where it travels to is out of range."]);
    assert_eq!(errors(bar(-1999.0, -1990.0), slide(-5.0)), ["Moving part 1: where it travels to is out of range."]);
    // A part on a pivot goes all the way round it.
    assert_eq!(errors(bar(0.0, 2.0), turn(1000.0)), none);
    assert_eq!(errors(bar(0.0, 2.0), turn(1498.0)), ["Moving part 1: where it turns to is out of range."]);
    assert_eq!(errors(bar(0.0, 2.0), hinge(1000.0)), none);
    assert_eq!(errors(bar(0.0, 2.0), hinge(1498.0)), ["Moving part 1: where it swings to is out of range."]);
    let ball = MoverShape::Circle {
        center: Vec2::new(-500.0, 1.0),
        radius: 0.25,
    };
    assert_eq!(errors(ball, turn(800.0)), ["Moving part 1: where it turns to is out of range."]);
    let crate_ = MoverShape::Box {
        center: Vec2::new(0.0, 1.0),
        half: Vec2::new(1.0, 1.0),
        radius: 0.05,
        angle: 0.0,
    };
    assert_eq!(errors(crate_, hinge(1000.0)), ["Moving part 1: where it swings to is out of range."]);
    assert_eq!(errors(crate_, hinge(999.0)), none);
    // A pivot that is itself out of range is reported as that, once.
    assert_eq!(errors(bar(0.0, 2.0), turn(2500.0)), ["Moving part 1: its pivot is out of range."]);
}

fn course_with_movers() -> CourseSpec {
    let bar = |x0: f32, x1: f32, y: f32| MoverShape::Capsule {
        a: Vec2::new(x0, y),
        b: Vec2::new(x1, y),
        radius: 0.05,
    };
    CourseSpec {
        id: "movers".into(),
        name: "Movers".into(),
        terrain: vec![Polyline {
            points: vec![Vec2::new(-5.0, 0.0), Vec2::new(30.0, 0.0)],
        }],
        start: Vec2::new(0.0, 0.0),
        goal: Vec2::new(25.0, 0.0),
        goal_radius: 0.5,
        role: CourseRole::Test,
        movers: vec![
            MovingPart {
                id: 1,
                shape: bar(4.0, 6.0, 1.0),
                friction: 1.0,
                motion: Motion::Slide {
                    travel: Vec2::new(3.0, 0.5),
                    period: 6.0,
                },
            },
            MovingPart {
                id: 2,
                shape: bar(10.0, 12.0, 1.0),
                friction: 1.0,
                motion: Motion::Turn {
                    pivot: Vec2::new(11.0, 1.0),
                    speed: 0.5,
                },
            },
            MovingPart {
                id: 3,
                shape: bar(14.0, 18.0, 0.6),
                friction: 1.0,
                motion: Motion::Hinge {
                    pivot: Vec2::new(16.0, 0.6),
                    density: 100.0,
                    limits: Some(AngleLimits { min: -0.2, max: 0.4 }),
                    damping: 5.0,
                },
            },
            MovingPart {
                id: 4,
                shape: MoverShape::Circle {
                    center: Vec2::new(20.0, 0.3),
                    radius: 0.25,
                },
                friction: 0.8,
                motion: Motion::Loose { density: 50.0 },
            },
        ],
    }
}

#[test]
fn moving_parts_validate_mirror_and_round_trip() {
    let c = course_with_movers();
    assert_eq!(validate_course(&c), vec![], "a sensible course with one of each motion is valid");

    // JSON: motions are tagged by `type`; a course saved before moving parts
    // existed (no `movers` key) still loads, with none.
    let json = serde_json::to_value(&c).unwrap();
    let kinds: Vec<_> = json["movers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["motion"]["type"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(kinds, ["slide", "turn", "hinge", "loose"]);
    assert_eq!(serde_json::from_value::<CourseSpec>(json.clone()).unwrap(), c);
    let mut old = json;
    old.as_object_mut().unwrap().remove("movers");
    assert!(serde_json::from_value::<CourseSpec>(old).unwrap().movers.is_empty());

    // Mirroring twice gives the course back; once flips what must flip.
    let m = c.mirrored();
    assert_eq!(m.mirrored(), c);
    assert_eq!(
        m.movers[0].motion,
        Motion::Slide {
            travel: Vec2::new(-3.0, 0.5),
            period: 6.0
        }
    );
    assert_eq!(
        m.movers[1].motion,
        Motion::Turn {
            pivot: Vec2::new(-11.0, 1.0),
            speed: -0.5
        }
    );
    match m.movers[2].motion {
        Motion::Hinge { limits: Some(l), .. } => assert_eq!((l.min, l.max), (-0.4, 0.2)),
        other => panic!("{other:?}"),
    }

    // Bounds: the plain bounds ignore moving parts.
    assert_eq!(c.bounds().max.y, 0.0);
    assert!(c.bounds_with_movers().max.y > 1.0);
}

#[test]
fn scheduled_motion_is_a_function_of_time() {
    let c = course_with_movers();
    let slide = &c.movers[0];
    assert_eq!(slide.scheduled_transform(0.0), Some((0.0, 0.0, 0.0)));
    let (x, y, a) = slide.scheduled_transform(3.0).unwrap(); // half a period: fully travelled
    assert!((x - 3.0).abs() < 1e-5 && (y - 0.5).abs() < 1e-5 && a == 0.0);
    let (x, y, _) = slide.scheduled_transform(6.0).unwrap(); // back where it was drawn
    assert!(x.abs() < 1e-4 && y.abs() < 1e-4);

    // A turning bar keeps its pivot in place.
    let turn = &c.movers[1];
    assert_eq!(turn.scheduled_transform(0.0), Some((0.0, 0.0, 0.0)));
    let (x, y, a) = turn.scheduled_transform(2.0).unwrap();
    assert!((a - 1.0).abs() < 1e-6);
    let pivot = Vec2::new(11.0, 1.0);
    let moved = Vec2::new(
        x + pivot.x * a.cos() - pivot.y * a.sin(),
        y + pivot.x * a.sin() + pivot.y * a.cos(),
    );
    assert!(moved.distance(pivot) < 1e-4);

    assert!(c.movers[2].scheduled_transform(1.0).is_none());
    assert!(c.movers[3].scheduled_transform(1.0).is_none());
    assert!(c.movers[0].motion.is_scheduled() && !c.movers[3].motion.is_scheduled());
}

#[test]
fn bad_moving_parts_are_rejected() {
    let errors = |f: &dyn Fn(&mut CourseSpec)| {
        let mut c = course_with_movers();
        f(&mut c);
        validate_course(&c).iter().filter(|i| i.severity == Severity::Error).count()
    };
    assert_eq!(errors(&|_| {}), 0);
    assert!(errors(&|c| c.movers[1].id = 1) > 0, "duplicate id");
    assert!(errors(&|c| c.movers[0].friction = -1.0) > 0);
    assert!(
        errors(&|c| c.movers[0].motion = Motion::Slide {
            travel: Vec2::new(3.0, 0.0),
            period: 0.1
        }) > 0,
        "period too short"
    );
    assert!(
        errors(&|c| c.movers[0].motion = Motion::Slide {
            travel: Vec2::new(300.0, 0.0),
            period: 1.0
        }) > 0,
        "too fast"
    );
    assert!(
        errors(&|c| c.movers[1].motion = Motion::Turn {
            pivot: Vec2::new(11.0, 1.0),
            speed: 99.0
        }) > 0
    );
    assert!(errors(&|c| c.movers[3].motion = Motion::Loose { density: 0.0 }) > 0);
    // A problem with one moving part points at it; too many is a course problem.
    let mut c = course_with_movers();
    c.movers[3].motion = Motion::Loose { density: 0.0 };
    assert_eq!(validate_course(&c)[0].target, IssueTarget::Mover { id: 4 });
    let json = serde_json::to_value(validate_course(&c)[0].target).unwrap();
    assert_eq!(json["type"], "mover");
    assert_eq!(json["id"], 4);
    assert!(
        errors(&|c| {
            let m = c.movers[3].clone();
            c.movers = (0..17).map(|i| MovingPart { id: i, ..m.clone() }).collect();
        }) > 0,
        "too many"
    );
    assert_eq!(TerrainFeature::ALL.len(), TerrainFeature::STATIC.len() + TerrainFeature::MOVING.len());
    assert_eq!(TrainConfig::default().terrain.features, TerrainFeature::STATIC.to_vec());
    assert!(TerrainFeature::Seesaw.is_moving() && !TerrainFeature::Gap.is_moving());
}

#[test]
fn box_shaped_moving_parts() {
    let crate_ = MoverShape::Box {
        center: Vec2::new(22.0, 0.42),
        half: Vec2::new(0.5, 0.4),
        angle: 0.0,
        radius: 0.05,
    };
    let mut c = course_with_movers();
    c.movers.push(MovingPart {
        id: 5,
        shape: crate_,
        friction: 0.8,
        motion: Motion::Loose { density: 40.0 },
    });
    assert_eq!(validate_course(&c), vec![]);

    // JSON: tagged like the other shapes; older shapes are unchanged.
    let json = serde_json::to_value(&c.movers[4].shape).unwrap();
    assert_eq!(json["type"], "box");
    assert_eq!(json["half"]["x"], 0.5);
    assert_eq!(serde_json::to_value(&c.movers[0].shape).unwrap()["type"], "capsule");
    assert_eq!(serde_json::to_value(&c.movers[3].shape).unwrap()["type"], "circle");
    assert_eq!(serde_json::from_value::<MoverShape>(json).unwrap(), crate_);
    // A robot part's shape converts to the same moving-part shape.
    let p = PartShape::Circle {
        center: Vec2::new(1.0, 2.0),
        radius: 0.3,
    };
    assert_eq!(
        MoverShape::from(p),
        MoverShape::Circle {
            center: Vec2::new(1.0, 2.0),
            radius: 0.3
        }
    );

    // Geometry.
    let bb = crate_.bounds();
    assert!((bb.width() - 1.0).abs() < 1e-6 && (bb.height() - 0.8).abs() < 1e-6);
    assert_eq!(crate_.center(), Vec2::new(22.0, 0.42));
    let rounded = (4.0 - std::f32::consts::PI) * 0.05 * 0.05;
    assert!((crate_.area() - (0.8 - rounded)).abs() < 1e-6);
    let turned = MoverShape::Box {
        center: Vec2::ZERO,
        half: Vec2::new(2.0, 1.0),
        angle: std::f32::consts::FRAC_PI_2,
        radius: 0.1,
    };
    let bb = turned.bounds();
    assert!((bb.width() - 2.0).abs() < 1e-5 && (bb.height() - 4.0).abs() < 1e-5);
    assert!((turned.farthest_from(Vec2::ZERO) - 5.0f32.sqrt()).abs() < 1e-5);
    let m = turned.mirrored_x();
    assert_eq!(m.mirrored_x(), turned);
    match m {
        MoverShape::Box { angle, .. } => assert_eq!(angle, -std::f32::consts::FRAC_PI_2),
        other => panic!("{other:?}"),
    }
    assert_eq!(turned.corners().unwrap().len(), 4);
    assert!(c.movers[0].shape.corners().is_none());

    // Bad boxes are rejected, and the problem points at the part.
    let bad = |f: &dyn Fn(&mut MoverShape)| {
        let mut c = c.clone();
        f(&mut c.movers[4].shape);
        validate_course(&c)
            .iter()
            .filter(|i| i.severity == Severity::Error && i.target == IssueTarget::Mover { id: 5 })
            .count()
    };
    let set = |half: Vec2, radius: f32, angle: f32| {
        move |s: &mut MoverShape| {
            *s = MoverShape::Box {
                center: Vec2::new(22.0, 0.42),
                half,
                angle,
                radius,
            }
        }
    };
    assert_eq!(bad(&|_| {}), 0);
    assert!(bad(&set(Vec2::new(0.0, 0.4), 0.05, 0.0)) > 0, "no width");
    assert!(bad(&set(Vec2::new(0.5, 0.4), 0.45, 0.0)) > 0, "rounding larger than the smaller half side");
    assert!(bad(&set(Vec2::new(0.5, 0.4), 0.001, 0.0)) > 0, "rounding too small");
    assert!(bad(&set(Vec2::new(0.5, 0.4), 0.05, f32::NAN)) > 0, "bad angle");
    // The message about rounding names the corners, not a radius.
    let mut small = c.clone();
    set(Vec2::new(0.5, 0.4), 0.001, 0.0)(&mut small.movers[4].shape);
    assert!(validate_course(&small)[0].message.contains("corner rounding"));
    // A box is out of range when any corner is, not only its centre.
    let mut far = c.clone();
    far.movers[4].shape = MoverShape::Box {
        center: Vec2::new(tobor_model::limits::MAX_COURSE_EXTENT - 1.0, 0.42),
        half: Vec2::new(3.0, 0.4),
        angle: 0.0,
        radius: 0.05,
    };
    assert!(validate_course(&far).iter().any(|i| i.message.contains("out of range")));
}

#[test]
fn the_second_learner_is_optional_and_validated() {
    // Configs written before the field existed are evolution.
    let mut json = serde_json::to_value(TrainConfig::default()).unwrap();
    assert_eq!(json["learner"]["type"], "evolution");
    json.as_object_mut().unwrap().remove("learner");
    let old: TrainConfig = serde_json::from_value(json).unwrap();
    assert_eq!(old.learner, Learner::Evolution);
    assert_eq!(old.learner.kind(), LearnerKind::Evolution);

    let mut c = TrainConfig::default();
    c.learner = Learner::Reinforcement {
        settings: ReinforcementConfig::default(),
    };
    assert_eq!(validate_train_config(&c), vec![], "the defaults are valid");
    assert_eq!(c.learner.kind(), LearnerKind::Reinforcement);
    let json = serde_json::to_value(&c).unwrap();
    assert_eq!(json["learner"]["type"], "reinforcement");
    assert_eq!(json["learner"]["settings"]["attempts"], 128);
    assert_eq!(serde_json::from_value::<TrainConfig>(json).unwrap(), c);
    assert_eq!(serde_json::to_value(LearnerKind::Reinforcement).unwrap(), "reinforcement");

    let errors = |f: &dyn Fn(&mut TrainConfig, &mut ReinforcementConfig)| {
        let mut c = TrainConfig::default();
        let mut s = ReinforcementConfig::default();
        f(&mut c, &mut s);
        c.learner = Learner::Reinforcement { settings: s };
        validate_train_config(&c).len()
    };
    assert_eq!(errors(&|_, _| {}), 0);
    assert!(errors(&|c, _| c.body = Some(BodyTuning::default())) > 0, "body tuning needs evolution");
    assert!(errors(&|_, s| s.attempts = 2) > 0);
    assert!(errors(&|_, s| s.learning_rate = 0.0) > 0);
    assert!(errors(&|_, s| s.action_noise = -1.0) > 0);
    assert!(errors(&|_, s| s.horizon_secs = 0.0) > 0);
    assert!(errors(&|_, s| s.gae_lambda = 1.5) > 0);
    assert!(errors(&|_, s| s.clip = 0.0) > 0);
    assert!(errors(&|_, s| s.epochs = 0) > 0);
    assert!(errors(&|_, s| s.minibatch = 1) > 0);
    assert!(errors(&|_, s| s.value_hidden = vec![0]) > 0);
    // Evolution with body tuning is still fine.
    let mut e = TrainConfig::default();
    e.body = Some(BodyTuning::default());
    assert_eq!(validate_train_config(&e), vec![]);
}

#[test]
fn evaluation_tries_are_optional_and_validated() {
    // A new run tries each test course several times; a run written before
    // the field existed keeps its single plain try.
    let c = TrainConfig::default();
    assert_eq!(c.eval_tries, DEFAULT_EVAL_TRIES);
    assert!(DEFAULT_EVAL_TRIES > 1 && DEFAULT_EVAL_TRIES <= MAX_EVAL_TRIES);
    let mut json = serde_json::to_value(&c).unwrap();
    json.as_object_mut().unwrap().remove("eval_tries");
    let old: TrainConfig = serde_json::from_value(json).unwrap();
    assert_eq!(old.eval_tries, 1);
    assert_eq!(validate_train_config(&old), vec![]);

    for (tries, ok) in [(0, false), (1, true), (MAX_EVAL_TRIES, true), (MAX_EVAL_TRIES + 1, false)] {
        let mut c = TrainConfig::default();
        c.eval_tries = tries;
        assert_eq!(validate_train_config(&c).is_empty(), ok, "eval_tries {tries}");
    }

    // The variation of the further tries is real, and no larger than what a
    // default run trains under.
    let (v, d) = (EVAL_VARIATION, c.randomization);
    assert!(v.motor_strength > 0.0 && v.friction > 0.0 && v.sensor_noise > 0.0);
    assert!(v.motor_strength <= d.motor_strength && v.friction <= d.friction && v.sensor_noise <= d.sensor_noise);

    // Scores written before tries existed read as one try.
    let old: SetScore = serde_json::from_str(r#"{"n":32,"completion":0.5,"progress":0.7}"#).unwrap();
    assert_eq!(old.tries, 0);
    assert_eq!((old.always_completion(), old.ever_completion()), (0.5, 0.5));
    let new = SetScore {
        n: 32,
        completion: 0.5,
        progress: 0.7,
        tries: 5,
        always: 0.25,
        ever: 0.75,
    };
    assert_eq!((new.always_completion(), new.ever_completion()), (0.25, 0.75));
    assert_eq!(serde_json::from_value::<SetScore>(serde_json::to_value(new).unwrap()).unwrap(), new);

    let result = EpisodeResult {
        end: EndReason::Reached,
        reached: true,
        progress: 1.0,
        secs: 9.0,
        effort: 0.1,
        final_x: 20.0,
        final_y: 1.0,
        posture: 0.0,
        slip: 0.0,
        action_change: 0.0,
    };
    let mut json = serde_json::to_value(CourseScore {
        course_id: Some("ledges".into()),
        name: "Ledges".into(),
        difficulty: None,
        result,
        tries: 5,
        finished: 3,
    })
    .unwrap();
    assert_eq!(serde_json::from_value::<CourseScore>(json.clone()).unwrap().tally(), (3, 5));
    json.as_object_mut().unwrap().remove("tries");
    json.as_object_mut().unwrap().remove("finished");
    assert_eq!(serde_json::from_value::<CourseScore>(json).unwrap().tally(), (1, 1));
}

#[test]
fn body_search_settings_are_validated_and_round_trip() {
    let train = TrainConfig::default();
    let c = BodySearchConfig::default();
    assert_eq!(validate_body_search(&c, &train), vec![], "the defaults are valid");
    assert!(c.changes.any() && !c.changes.wheels, "wheels are opt-in");
    let json = serde_json::to_value(&c).unwrap();
    assert_eq!(serde_json::from_value::<BodySearchConfig>(json).unwrap(), c);

    let bad = |f: &dyn Fn(&mut BodySearchConfig)| {
        let mut c = BodySearchConfig::default();
        f(&mut c);
        !validate_body_search(&c, &train).is_empty()
    };
    assert!(bad(&|c| c.variants = 1));
    assert!(bad(&|c| c.variants = MAX_SEARCH_VARIANTS + 1));
    assert!(bad(&|c| c.stage_generations = 0));
    assert!(bad(&|c| c.grace = MAX_SEARCH_GRACE + 1));
    assert!(bad(&|c| c.tries = 0));
    assert!(bad(&|c| c.tries = MAX_EVAL_TRIES + 1));
    assert!(bad(&|c| c.budget.mass = 0.5));
    assert!(bad(&|c| c.budget.power = f32::NAN));
    assert!(bad(&|c| {
        c.changes = StructureChanges {
            grow: false,
            remove: false,
            split: false,
            copy_limb: false,
            wheels: false,
            sensors: false,
            resize: false,
        }
    }));
    // A search changes structure; tuning proportions as well is not allowed.
    let mut tuned = TrainConfig::default();
    tuned.body = Some(BodyTuning::default());
    assert!(!validate_body_search(&c, &tuned).is_empty());

    // Changes are tagged like every other enum on the wire.
    let change = BodyChange::Split {
        part: 3,
        new_part: 9,
        joint: 7,
    };
    let json = serde_json::to_value(&change).unwrap();
    assert_eq!(json["type"], "split");
    assert_eq!(serde_json::from_value::<BodyChange>(json).unwrap(), change);
    assert_eq!(serde_json::to_value(BodyChange::CopyLimb { from: 1, part: 8 }).unwrap()["type"], "copy_limb");
}

#[test]
fn search_messages_are_tagged_and_old_messages_still_read() {
    let start = ClientMsg::SearchStart {
        robot_id: "dog".into(),
        config: Some(TrainConfig::default()),
        search: BodySearchConfig::default(),
        rounds: Some(10),
    };
    let json = serde_json::to_value(&start).unwrap();
    assert_eq!(json["type"], "search_start");
    assert_eq!(json["search"]["variants"], 6);
    assert_eq!(serde_json::from_value::<ClientMsg>(json).unwrap(), start);
    // `config` is left out for a robot that has a brain: the search uses the brain's settings.
    let from_brain: ClientMsg = serde_json::from_str(&format!(
        r#"{{"type":"search_start","robot_id":"dog","search":{}}}"#,
        serde_json::to_string(&BodySearchConfig::default()).unwrap()
    ))
    .unwrap();
    assert_eq!(
        from_brain,
        ClientMsg::SearchStart {
            robot_id: "dog".into(),
            config: None,
            search: BodySearchConfig::default(),
            rounds: None
        }
    );
    // A search saved before `start_generation` reads as one that began at 0.
    let old: BodySearchSummary = serde_json::from_str(&format!(
        r#"{{"config":{},"round":2,"variants":[],"best":0}}"#,
        serde_json::to_string(&BodySearchConfig::default()).unwrap()
    ))
    .unwrap();
    assert_eq!(old.start_generation, 0);
    // ... and before `round_end`: 0, which the server replaces.
    assert_eq!(old.round_end, 0);
    // `rounds` may be left out: until stopped.
    let resume: ClientMsg = serde_json::from_str(r#"{"type":"search_resume","search_id":"s1"}"#).unwrap();
    assert_eq!(
        resume,
        ClientMsg::SearchResume {
            search_id: "s1".into(),
            rounds: None
        }
    );

    let info = SearchInfo {
        id: "s1".into(),
        robot_id: "dog".into(),
        robot_name: "Dog".into(),
        status: RunStatus::Running,
        created_at: 1.0,
        learner: LearnerKind::Reinforcement,
        round: 3,
        training: Some(5),
        bodies: 9,
        living: 6,
        best: Some(5),
        best_completion: Some(0.76),
        design_completion: Some(0.61),
        courses: 32,
        stop_at_round: Some(10),
        robot_current: true,
        evolving: false,
    };
    let msg = ServerMsg::SearchUpdate { search: info.clone() };
    let json = serde_json::to_value(&msg).unwrap();
    assert_eq!(json["type"], "search_update");
    assert_eq!(json["search"]["evolving"], false);
    assert_eq!(serde_json::from_value::<ServerMsg>(json.clone()).unwrap(), msg);
    // A search listed before `evolving` existed changes its bodies.
    let mut old = json;
    old["search"].as_object_mut().unwrap().remove("evolving");
    let ServerMsg::SearchUpdate { search: read } = serde_json::from_value::<ServerMsg>(old).unwrap() else {
        panic!("not a search update");
    };
    assert!(read.evolving);

    let evolve: ClientMsg = serde_json::from_str(r#"{"type":"search_evolve","search_id":"s1","on":false}"#).unwrap();
    assert_eq!(
        evolve,
        ClientMsg::SearchEvolve {
            search_id: "s1".into(),
            on: false
        }
    );

    // A Hello and a run summary written before searches existed still read.
    let hello: ServerMsg = serde_json::from_str(r#"{"type":"hello","protocol_version":2,"threads":8,"active_run":null}"#).unwrap();
    assert!(matches!(hello, ServerMsg::Hello { active_search: None, .. }));
    let mut run = serde_json::json!({
        "id": "r1", "robot_id": "dog", "robot_name": "Dog", "status": "stopped", "generation": 3,
        "created_at": 1.0, "elapsed_secs": 2.0, "difficulty": 0.1, "last_checkpoint": 3,
        "validation_completion": null, "test_completion": null
    });
    let old: RunSummary = serde_json::from_value(run.clone()).unwrap();
    assert_eq!(old.search, None);
    run["search"] = serde_json::json!({ "search": "s1", "body": 4 });
    let body: RunSummary = serde_json::from_value(run).unwrap();
    assert_eq!(
        body.search,
        Some(SearchRef {
            search: "s1".into(),
            body: 4
        })
    );
}

#[test]
fn the_standard_test_is_the_default_setup_and_old_data_reads() {
    // A new run is tested on the fixed courses; with the default settings
    // its validation set is the standard test itself.
    let c = TrainConfig::default();
    assert!(c.fixed_test_courses);
    assert_eq!(c.terrain, TerrainConfig::benchmark());
    assert_eq!(c.eval_tries, BENCHMARK_TRIES);
    assert_eq!(BENCHMARK_COURSES, 32);

    // A config, an evaluation and a summary from before the standard test.
    let mut json = serde_json::to_value(&c).unwrap();
    json.as_object_mut().unwrap().remove("fixed_test_courses");
    let old: TrainConfig = serde_json::from_value(json).unwrap();
    assert!(!old.fixed_test_courses);

    // Which saved courses are tested: every held-out one unless the config
    // names them; a config from before the field reads as "every one", and
    // naming them is a change of settings like any other.
    assert_eq!(c.test_courses, None);
    let mut json = serde_json::to_value(&c).unwrap();
    assert!(json.as_object_mut().unwrap().remove("test_courses").is_some());
    let old: TrainConfig = serde_json::from_value(json).unwrap();
    assert_eq!(old.test_courses, None);
    let mut named = c.clone();
    named.test_courses = Some(vec!["ledges".into()]);
    assert!(!has_errors(&validate_train_config(&named)));
    assert!(!has_errors(&validate_train_config_change(&c, &named)));
    let back: TrainConfig = serde_json::from_str(&serde_json::to_string(&named).unwrap()).unwrap();
    assert_eq!(back.test_courses, Some(vec!["ledges".to_string()]));
    named.test_courses = Some(vec![String::new()]);
    assert!(has_errors(&validate_train_config(&named)));
    named.test_courses = Some(vec!["x".to_string(); tobor_model::limits::MAX_TEST_COURSES + 1]);
    assert!(has_errors(&validate_train_config(&named)));
    let run: RunSummary = serde_json::from_value(serde_json::json!({
        "id": "r1", "robot_id": "dog", "robot_name": "Dog", "status": "stopped", "generation": 3,
        "created_at": 1.0, "elapsed_secs": 2.0, "difficulty": 0.1, "last_checkpoint": 3,
        "validation_completion": 0.5, "test_completion": null
    }))
    .unwrap();
    assert_eq!(run.benchmark, None);
    assert_eq!(run.settings_changes, 0);
    let eval: EvalStats = serde_json::from_value(serde_json::json!({
        "run_id": "r1", "generation": 3,
        "validation": { "n": 32, "completion": 0.5, "progress": 0.7 },
        "test": null, "test_courses": []
    }))
    .unwrap();
    assert_eq!(eval.benchmark, None);
}

#[test]
fn settings_can_change_after_the_start_except_what_the_brain_is() {
    let errors = |old: &TrainConfig, new: &TrainConfig| {
        validate_train_config_change(old, new)
            .into_iter()
            .filter(|i| i.severity == Severity::Error)
            .map(|i| i.message)
            .collect::<Vec<_>>()
    };
    let old = TrainConfig::default();
    assert!(errors(&old, &old).is_empty());

    // Everything that is not fixed may differ.
    let mut new = old.clone();
    new.population = 64;
    new.sigma *= 0.5;
    new.learning_rate *= 0.5;
    new.weight_decay = 0.001;
    new.courses_per_gen += 1;
    new.terrain.features.pop();
    new.terrain.course_length_scales += 1.0;
    new.terrain.start_difficulty = 0.1;
    new.terrain.max_difficulty = 0.8;
    new.terrain.auto_curriculum = !old.terrain.auto_curriculum;
    new.use_library_courses = !old.use_library_courses;
    new.practice_courses = Some(vec!["flat-run".into()]);
    new.max_episode_secs += 1.0;
    new.min_avg_speed = 0.1;
    new.fitness.finish_bonus += 1.0;
    new.randomization.friction = 0.2;
    new.eval_every += 1;
    new.eval_tries = 3;
    new.checkpoint_every += 1;
    assert_eq!(errors(&old, &new), Vec::<String>::new());

    // ... but it is still checked as any settings are.
    let mut bad = old.clone();
    bad.eval_every = 0;
    assert!(!errors(&old, &bad).is_empty());

    // The fixed ones, one at a time.
    let one = |f: &dyn Fn(&mut TrainConfig)| {
        let mut c = old.clone();
        f(&mut c);
        errors(&old, &c).len()
    };
    assert_eq!(one(&|c| c.seed += 1), 1);
    assert_eq!(one(&|c| c.brain.hidden = vec![8]), 1);
    assert_eq!(one(&|c| c.brain.clock_hz += 0.5), 1);
    assert_eq!(one(&|c| c.fixed_test_courses = !c.fixed_test_courses), 1);
    assert_eq!(one(&|c| c.body = Some(BodyTuning::default())), 1);
    assert_eq!(
        one(&|c| {
            c.learner = Learner::Reinforcement {
                settings: ReinforcementConfig::default(),
            }
        }),
        1
    );

    // The step-by-step learner: its two starting values and its second
    // network are fixed, the rest is not.
    let mut old = TrainConfig::default();
    old.learner = Learner::Reinforcement {
        settings: ReinforcementConfig::default(),
    };
    let with = |f: &dyn Fn(&mut ReinforcementConfig)| {
        let mut c = old.clone();
        if let Learner::Reinforcement { settings } = &mut c.learner {
            f(settings);
        }
        errors(&old, &c).len()
    };
    assert_eq!(
        with(&|s| {
            s.attempts = MIN_ATTEMPTS;
            s.horizon_secs += 1.0;
            s.gae_lambda = 0.9;
            s.clip = 0.1;
            s.epochs += 1;
            s.minibatch *= 2;
        }),
        0
    );
    assert_eq!(with(&|s| s.learning_rate *= 0.5), 1);
    assert_eq!(with(&|s| s.action_noise *= 0.5), 1);
    assert_eq!(with(&|s| s.value_hidden = vec![8]), 1);
    let mut evo = old.clone();
    evo.learner = Learner::Evolution;
    assert_eq!(errors(&old, &evo).len(), 1);
}

#[test]
fn changed_settings_are_reported_and_old_data_reads() {
    // A run saved before settings could change has no changes.
    let c = TrainConfig::default();
    let rover = robot("rover");
    let layout = io_layout(&rover, &c.brain);
    let mut json = serde_json::json!({
        "summary": {
            "id": "r1", "robot_id": "rover", "robot_name": "Rover", "status": "stopped", "generation": 3,
            "created_at": 1.0, "elapsed_secs": 2.0, "difficulty": 0.1, "last_checkpoint": 3,
            "validation_completion": null, "test_completion": null
        },
        "config": c, "robot": rover, "layout": layout, "gens": [], "evals": [], "checkpoints": [3]
    });
    let old: RunDetail = serde_json::from_value(json.clone()).unwrap();
    assert!(old.config_changes.is_empty());
    json["config_changes"] = serde_json::json!([40, 120]);
    let new: RunDetail = serde_json::from_value(json).unwrap();
    assert_eq!(new.config_changes, vec![40, 120]);

    // The body of `PUT /searches/{id}/config`.
    let s = SearchSettings {
        train: c,
        search: BodySearchConfig::default(),
    };
    let back: SearchSettings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    assert_eq!(back, s);
}
