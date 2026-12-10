//! Property tests of structure changes (`tobor_morph::structure::mutate`)
//! over every starter robot (plus two synthetic ones with a closed loop,
//! wheels and reflected pairs), many seeds and chains of successive changes.
//!
//! Run with `-- --nocapture` to see how often each kind occurred and how
//! often no change fitted.

use std::collections::{BTreeMap, HashSet};
use tobor_model::limits::MAX_PARTS;
use tobor_model::{
    AngleLimits, BodyBudget, BodyChange, BodySearchConfig, BodyTuning, BrainSpec, CourseRole, CourseSpec, JointSpec,
    MotorSpec, PartShape, PartSpec, Polyline, Randomization, RobotSpec, SensorSpec, StructureChanges, Vec2,
    has_errors, io_layout, validate_robot,
};
use tobor_morph::structure::{Kind, Mutation, mutate};
use tobor_morph::{Morph, robot_stats};
use tobor_sim::{CourseBlueprint, EpisodeOptions, RobotBlueprint, run_episode_with};

const CHAIN: usize = 25;

fn presets() -> Vec<RobotSpec> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets/robots");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("presets/robots")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    assert!(paths.len() >= 5, "expected the starter robots");
    paths
        .iter()
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
        .collect()
}

fn capsule(id: u32, a: (f32, f32), b: (f32, f32), r: f32) -> PartSpec {
    PartSpec {
        id,
        shape: PartShape::Capsule { a: Vec2::new(a.0, a.1), b: Vec2::new(b.0, b.1), radius: r },
        density: 40.0,
        friction: 0.8,
        fragile: false,
    }
}

fn servo(id: u32, a: u32, b: u32, at: (f32, f32), lim: (f32, f32)) -> JointSpec {
    JointSpec {
        id,
        a,
        b,
        anchor: Vec2::new(at.0, at.1),
        limits: Some(AngleLimits { min: lim.0, max: lim.1 }),
        motor: MotorSpec::Servo { max_torque: 80.0, max_speed: 9.0 },
    }
}

/// A four-bar linkage (a closed loop) with mirrored legs below it
/// (reflected limits), mirrored rangefinders and a passive tail.
fn loop_robot() -> RobotSpec {
    RobotSpec {
        id: "loop".into(),
        name: "Loop".into(),
        parts: vec![
            capsule(1, (-0.4, 1.0), (0.4, 1.0), 0.08),
            capsule(2, (-0.3, 1.0), (-0.3, 0.6), 0.05),
            capsule(3, (0.3, 1.0), (0.3, 0.6), 0.05),
            capsule(4, (-0.3, 0.6), (0.3, 0.6), 0.05),
            capsule(5, (-0.3, 0.6), (-0.4, 0.1), 0.04),
            capsule(6, (0.3, 0.6), (0.4, 0.1), 0.04),
            capsule(7, (-0.4, 1.0), (-0.8, 1.2), 0.03),
        ],
        joints: vec![
            servo(1, 1, 2, (-0.3, 1.0), (-0.5, 0.5)),
            servo(2, 1, 3, (0.3, 1.0), (-0.5, 0.5)),
            servo(3, 2, 4, (-0.3, 0.6), (-0.5, 0.5)),
            servo(4, 3, 4, (0.3, 0.6), (-0.5, 0.5)),
            servo(5, 4, 5, (-0.3, 0.6), (-1.2, 0.3)),
            servo(6, 4, 6, (0.3, 0.6), (-0.3, 1.2)),
            JointSpec {
                id: 7,
                a: 1,
                b: 7,
                anchor: Vec2::new(-0.4, 1.0),
                limits: None,
                motor: MotorSpec::Passive { stiffness: 5.0, damping: 0.5 },
            },
        ],
        sensors: vec![
            SensorSpec::Rangefinder { id: 1, part: 1, origin: Vec2::new(0.35, 1.05), angle: -0.4, range: 2.0 },
            SensorSpec::Rangefinder {
                id: 2,
                part: 1,
                origin: Vec2::new(-0.35, 1.05),
                angle: std::f32::consts::PI + 0.4,
                range: 2.0,
            },
            SensorSpec::Contact { id: 3, part: 5 },
        ],
        core: 1,
    }
}

/// A wheeled cart whose core is in a loop with a second chassis bone and a
/// mast with a rangefinder.
fn cart() -> RobotSpec {
    let wheel = |id, x: f32| PartSpec {
        id,
        shape: PartShape::Circle { center: Vec2::new(x, 0.2), radius: 0.2 },
        density: 30.0,
        friction: 1.0,
        fragile: false,
    };
    let spin = |id, b, x: f32| JointSpec {
        id,
        a: 2,
        b,
        anchor: Vec2::new(x, 0.22),
        limits: None,
        motor: MotorSpec::Spin { max_torque: 30.0, max_speed: 15.0 },
    };
    RobotSpec {
        id: "cart".into(),
        name: "Cart".into(),
        parts: vec![
            capsule(1, (-0.5, 0.35), (0.5, 0.35), 0.1),
            capsule(2, (-0.5, 0.25), (0.5, 0.25), 0.06),
            wheel(3, -0.5),
            wheel(4, 0.5),
            capsule(5, (0.2, 0.42), (0.2, 0.9), 0.04),
        ],
        joints: vec![
            servo(1, 1, 2, (-0.45, 0.3), (-0.1, 0.1)),
            servo(2, 1, 2, (0.45, 0.3), (-0.1, 0.1)),
            spin(3, 3, -0.5),
            spin(4, 4, 0.5),
            servo(5, 1, 5, (0.2, 0.43), (-1.0, 1.0)),
        ],
        sensors: vec![SensorSpec::Rangefinder {
            id: 1,
            part: 5,
            origin: Vec2::new(0.22, 0.85),
            angle: -0.7,
            range: 4.0,
        }],
        core: 1,
    }
}

fn all_robots() -> Vec<RobotSpec> {
    let mut r = presets();
    r.push(loop_robot());
    r.push(cart());
    r
}

fn mirror_tuning() -> BodyTuning {
    BodyTuning { mirror: true, ..BodyTuning::default() }
}

fn pairs(robot: &RobotSpec) -> Vec<[u32; 2]> {
    Morph::new(robot, &mirror_tuning()).pairs().to_vec()
}

fn seed_of(chain: u64, step: usize, retry: u64) -> u64 {
    chain.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (step as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ retry << 48
}

fn hinge_on(robot: &RobotSpec, j: &JointSpec) -> bool {
    [j.a, j.b].iter().all(|&id| {
        robot.part(id).is_some_and(|p| {
            let d = match p.shape {
                PartShape::Capsule { a, b, .. } => {
                    let ab = b - a;
                    let l2 = ab.dot(ab);
                    let t = if l2 > 0.0 { ((j.anchor - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
                    j.anchor.distance(a + ab * t)
                }
                PartShape::Circle { center, .. } => j.anchor.distance(center),
            };
            d <= p.shape.radius() * 1.001 + 1e-4
        })
    })
}

/// Ids survive in relative order and new ids come after, larger than every
/// old id.
fn check_ids(what: &str, old: &[u32], new: &[u32]) {
    let old_set: HashSet<u32> = old.iter().copied().collect();
    let max_old = old.iter().copied().max().unwrap_or(0);
    let survivors_new: Vec<u32> = new.iter().copied().filter(|id| old_set.contains(id)).collect();
    let new_set: HashSet<u32> = new.iter().copied().collect();
    let survivors_old: Vec<u32> = old.iter().copied().filter(|id| new_set.contains(id)).collect();
    assert_eq!(survivors_old, survivors_new, "{what}: survivors reordered");
    let first_new = new.iter().position(|id| !old_set.contains(id)).unwrap_or(new.len());
    for &id in &new[first_new..] {
        assert!(!old_set.contains(&id), "{what}: a survivor after a new one");
        assert!(id > max_old, "{what}: new id {id} not above {max_old}");
    }
}

/// Every check on one change.
fn check_step(design: &RobotSpec, parent: &RobotSpec, cfg: &BodySearchConfig, seed: u64, m: &Mutation) {
    let child = &m.robot;
    let issues = validate_robot(child);
    assert!(!has_errors(&issues), "{}: invalid child: {issues:?}\n{:?}", design.id, m.changes);
    assert_ne!(child, parent, "child equals parent");
    assert_eq!((&child.id, &child.name, child.core), (&parent.id, &parent.name, parent.core));
    assert!(!m.changes.is_empty() && m.changes.len() <= 2, "{:?}", m.changes);

    // Same arguments, same result.
    assert_eq!(mutate(design, parent, cfg, seed).as_ref(), Some(m), "not deterministic");

    // Ids and order.
    let ids = |r: &RobotSpec| -> [Vec<u32>; 3] {
        [
            r.parts.iter().map(|p| p.id).collect(),
            r.joints.iter().map(|j| j.id).collect(),
            r.sensors.iter().map(|s| s.id()).collect(),
        ]
    };
    let (po, co) = (ids(parent), ids(child));
    check_ids("parts", &po[0], &co[0]);
    check_ids("joints", &po[1], &co[1]);
    check_ids("sensors", &po[2], &co[2]);

    // The brain layout keeps every surviving label in its relative order.
    for clock in [0.0, 1.0] {
        let brain = BrainSpec { clock_hz: clock, ..BrainSpec::default() };
        let (lp, lc) = (io_layout(parent, &brain), io_layout(child, &brain));
        for (old, new) in [(&lp.inputs, &lc.inputs), (&lp.outputs, &lc.outputs)] {
            let in_new: Vec<_> = old.iter().filter(|l| new.contains(l)).collect();
            let in_old: Vec<_> = new.iter().filter(|l| old.contains(l)).collect();
            assert_eq!(in_new, in_old, "brain labels reordered");
            // A label is lost only with its joint or sensor.
            for l in old.iter().filter(|l| !new.contains(l)) {
                let t = l.target.expect("core labels survive");
                let gone = !co[1].contains(&t) && !co[2].contains(&t)
                    || (matches!(l.group, tobor_model::IoGroup::Joint | tobor_model::IoGroup::Motor)
                        && !co[1].contains(&t))
                    || (matches!(l.group, tobor_model::IoGroup::Rangefinder | tobor_model::IoGroup::Contact)
                        && !co[2].contains(&t));
                assert!(gone, "label {l:?} lost though its target survives");
            }
        }
    }

    // Kinds, and the ids named by the changes.
    for c in &m.changes {
        let k = Kind::of(c);
        let on = match k {
            Kind::Grow => cfg.changes.grow,
            Kind::Remove => cfg.changes.remove,
            Kind::Split => cfg.changes.split,
            Kind::CopyLimb => cfg.changes.copy_limb,
            Kind::Wheel => cfg.changes.wheels,
            Kind::Sensor => cfg.changes.sensors,
            Kind::Resize => cfg.changes.resize,
        };
        assert!(on, "kind {k:?} is switched off");
        let part = |id| child.part(id).is_some();
        let joint = |id| child.joint(id).is_some();
        match *c {
            BodyChange::Grow { part: p, onto, joint: j } | BodyChange::Wheel { part: p, onto, joint: j } => {
                assert!(part(p) && part(onto) && joint(j) && parent.part(p).is_none());
            }
            BodyChange::Remove { part: p } => assert!(!part(p) && parent.part(p).is_some()),
            BodyChange::Split { part: p, new_part, joint: j } => {
                assert!(part(p) && part(new_part) && joint(j) && parent.part(new_part).is_none())
            }
            BodyChange::CopyLimb { from, part: p } => assert!(part(from) && part(p) && parent.part(p).is_none()),
            BodyChange::AddSensor { sensor, part: p } => {
                assert!(part(p) && child.sensors.iter().any(|s| s.id() == sensor && s.part() == p))
            }
            BodyChange::RemoveSensor { sensor } => assert!(
                !child.sensors.iter().any(|s| s.id() == sensor) && parent.sensors.iter().any(|s| s.id() == sensor)
            ),
            BodyChange::Resize { part: p, length, radius } => {
                assert!(part(p) && (length != 1.0 || radius != 1.0));
                assert!((1.0 / 1.36..=1.36).contains(&length) && (1.0 / 1.36..=1.36).contains(&radius));
            }
        }
    }

    // Budgets and part count, against the design.
    let (ds, s) = (robot_stats(design), robot_stats(child));
    let b = cfg.budget;
    let tol = 1.0 + 1e-5;
    assert!(s.width <= b.size * ds.width * tol && s.height <= b.size * ds.height * tol, "size budget");
    assert!(s.mass <= ds.mass * b.mass * tol && s.mass * tol >= ds.mass / b.mass, "mass budget");
    assert!(s.power <= ds.power * b.power * tol, "power budget {} > {}", s.power, ds.power * b.power);
    assert!(child.parts.len() <= (design.parts.len() + cfg.max_new_parts as usize).min(MAX_PARTS));
    assert!(child.driven_joint_count() > 0);
    assert!(child.sensors.iter().any(|s| matches!(s, SensorSpec::Rangefinder { .. })));

    // Hinges stay on their parts; no zero-length or absurd bones among the
    // parts the change made or reshaped.
    for j in &child.joints {
        let was_on = parent.joint(j.id).map(|pj| hinge_on(parent, pj));
        if was_on != Some(false) {
            assert!(hinge_on(child, j), "hinge {} came off: {:?}", j.id, m.changes);
        }
    }
    let dmax = ds.width.max(ds.height);
    for p in &child.parts {
        if parent.part(p.id).is_some_and(|q| q.shape == p.shape) {
            continue;
        }
        if let PartShape::Capsule { a, b, radius } = p.shape {
            let l = a.distance(b);
            assert!(l > 0.0 && l <= dmax * 1.001, "bone {} length {l}", p.id);
            assert!(radius >= 0.004, "hair-thin bone {}", p.id);
        }
    }

    // Locked parts.
    for id in &cfg.locked_parts {
        let Some(old) = parent.part(*id) else { continue };
        let new = child.part(*id).expect("locked part removed");
        assert_eq!((old.density, old.friction, old.fragile), (new.density, new.friction, new.fragile));
        assert!((old.shape.radius() - new.shape.radius()).abs() < 1e-6, "locked part resized");
        let len = |s: &PartShape| match *s {
            PartShape::Capsule { a, b, .. } => a.distance(b),
            PartShape::Circle { .. } => 0.0,
        };
        assert!((len(&old.shape) - len(&new.shape)).abs() < 1e-5, "locked part stretched");
        let on = |r: &RobotSpec| -> Vec<(u32, Option<AngleLimits>, MotorSpec)> {
            r.joints.iter().filter(|j| j.a == *id || j.b == *id).map(|j| (j.id, j.limits, j.motor)).collect()
        };
        assert_eq!(on(parent), on(child), "locked part's hinges changed");
        let sn = |r: &RobotSpec| -> Vec<u32> { r.sensors.iter().filter(|s| s.part() == *id).map(|s| s.id()).collect() };
        assert_eq!(sn(parent), sn(child), "locked part's sensors changed");
    }

    // Mirror pairs stay pairs.
    if cfg.mirror {
        let after = pairs(child);
        for [a, b] in pairs(parent) {
            if child.part(a).is_some() && child.part(b).is_some() {
                assert!(
                    after.iter().any(|p| *p == [a, b] || *p == [b, a]),
                    "{}: pair {a}+{b} lost by {:?}",
                    design.id,
                    m.changes
                );
            }
        }
    }
}

#[derive(Default)]
struct Tally {
    /// Changes per kind (a mirrored pair counts twice).
    kinds: BTreeMap<&'static str, usize>,
    /// Bodies made per kind.
    bodies: BTreeMap<&'static str, usize>,
    calls: usize,
    nones: usize,
    doubles: usize,
}

/// Runs `chains` chains of `CHAIN` changes, checking every step; calls
/// `each` on every body made.
fn run_chains(
    design: &RobotSpec,
    cfg: &BodySearchConfig,
    chains: u64,
    tally: &mut Tally,
    each: &mut dyn FnMut(&RobotSpec),
) {
    for c in 0..chains {
        let mut body = design.clone();
        for step in 0..CHAIN {
            let mut made = None;
            for retry in 0..4 {
                let seed = seed_of(c + 1000 * cfg.max_new_parts as u64, step, retry);
                tally.calls += 1;
                match mutate(design, &body, cfg, seed) {
                    Some(m) => {
                        check_step(design, &body, cfg, seed, &m);
                        made = Some(m);
                        break;
                    }
                    None => tally.nones += 1,
                }
            }
            let Some(m) = made else { break };
            for ch in &m.changes {
                *tally.kinds.entry(Kind::of(ch).name()).or_default() += 1;
            }
            *tally.bodies.entry(Kind::of(&m.changes[0]).name()).or_default() += 1;
            if m.changes.len() == 2 {
                tally.doubles += 1;
            }
            each(&m.robot);
            body = m.robot;
        }
    }
}

fn report(title: &str, rows: &[(String, Tally)]) {
    eprintln!("\n== {title}");
    for (name, t) in rows {
        let share = 100.0 * t.nones as f64 / t.calls.max(1) as f64;
        eprintln!(
            "{name:8} calls {:5}  none {:4} ({share:5.2} %)  mirrored {:4}  bodies {:?}",
            t.calls, t.nones, t.doubles, t.bodies
        );
    }
}

fn all_kinds() -> StructureChanges {
    StructureChanges {
        grow: true,
        remove: true,
        split: true,
        copy_limb: true,
        wheels: true,
        sensors: true,
        resize: true,
    }
}

#[test]
fn default_settings_on_every_starter_robot() {
    let cfg = BodySearchConfig::default();
    let mut rows = Vec::new();
    for design in presets() {
        let mut t = Tally::default();
        run_chains(&design, &cfg, 24, &mut t, &mut |_| {});
        rows.push((design.id.clone(), t));
    }
    report("default settings (mirror on, wheels off)", &rows);
    for (name, t) in &rows {
        // `None` is rare.
        assert!((t.nones as f64) < 0.03 * t.calls as f64, "{name}: {} of {} calls gave None", t.nones, t.calls);
    }
    // Every switched-on kind occurs (remove cannot happen on the rover: one
    // wheel is half its mass, both are all its motors; split needs a bone
    // that is not the core).
    for kind in ["grow", "remove", "split", "copy_limb", "sensors", "resize"] {
        let n: usize = rows.iter().map(|(_, t)| t.kinds.get(kind).copied().unwrap_or(0)).sum();
        assert!(n > 0, "{kind} never occurred");
    }
    for (name, t) in &rows {
        for kind in ["grow", "sensors", "resize"] {
            assert!(t.kinds.get(kind).copied().unwrap_or(0) > 0, "{name}: {kind} never occurred");
        }
        if name != "rover" {
            for kind in ["remove", "split", "copy_limb"] {
                assert!(t.kinds.get(kind).copied().unwrap_or(0) > 0, "{name}: {kind} never occurred");
            }
        }
    }
    assert!(rows.iter().any(|(_, t)| t.doubles > 0), "no mirrored double change");
}

#[test]
fn every_kind_without_mirroring_and_wide_budgets() {
    let cfg = BodySearchConfig {
        changes: all_kinds(),
        mirror: false,
        budget: BodyBudget { size: 2.0, mass: 2.0, power: 1.5 },
        max_new_parts: 10,
        ..BodySearchConfig::default()
    };
    let mut rows = Vec::new();
    for design in all_robots() {
        let mut t = Tally::default();
        run_chains(&design, &cfg, 12, &mut t, &mut |_| {});
        assert_eq!(t.doubles, 0, "{}: double change without mirroring", design.id);
        rows.push((design.id.clone(), t));
    }
    report("all kinds, mirror off, wide budgets", &rows);
    for kind in ["grow", "remove", "split", "copy_limb", "wheels", "sensors", "resize"] {
        for (name, t) in &rows {
            assert!(t.kinds.get(kind).copied().unwrap_or(0) > 0, "{name}: {kind} never occurred");
        }
    }
}

#[test]
fn every_kind_with_mirroring() {
    let cfg = BodySearchConfig {
        changes: all_kinds(),
        budget: BodyBudget { size: 1.5, mass: 1.6, power: 1.2 },
        max_new_parts: 8,
        ..BodySearchConfig::default()
    };
    let mut rows = Vec::new();
    for design in all_robots() {
        let mut t = Tally::default();
        run_chains(&design, &cfg, 12, &mut t, &mut |_| {});
        rows.push((design.id.clone(), t));
    }
    report("all kinds, mirror on", &rows);
    for kind in ["grow", "remove", "split", "copy_limb", "wheels", "sensors", "resize"] {
        let n: usize = rows.iter().map(|(_, t)| t.kinds.get(kind).copied().unwrap_or(0)).sum();
        assert!(n > 0, "{kind} never occurred");
    }
}

#[test]
fn one_kind_at_a_time() {
    let none = StructureChanges {
        grow: false,
        remove: false,
        split: false,
        copy_limb: false,
        wheels: false,
        sensors: false,
        resize: false,
    };
    let kinds: [(&str, StructureChanges); 7] = [
        ("grow", StructureChanges { grow: true, ..none }),
        ("remove", StructureChanges { remove: true, ..none }),
        ("split", StructureChanges { split: true, ..none }),
        ("copy_limb", StructureChanges { copy_limb: true, ..none }),
        ("wheels", StructureChanges { wheels: true, ..none }),
        ("sensors", StructureChanges { sensors: true, ..none }),
        ("resize", StructureChanges { resize: true, ..none }),
    ];
    for (name, changes) in kinds {
        for mirror in [true, false] {
            let cfg = BodySearchConfig {
                changes,
                mirror,
                budget: BodyBudget { size: 1.5, mass: 1.5, power: 1.2 },
                max_new_parts: 6,
                ..BodySearchConfig::default()
            };
            let mut total = 0;
            for design in all_robots() {
                let mut t = Tally::default();
                run_chains(&design, &cfg, 3, &mut t, &mut |_| {});
                for (k, n) in &t.kinds {
                    assert_eq!(*k, name, "{name} alone made a {k}");
                    total += n;
                }
            }
            assert!(total > 0, "{name} (mirror {mirror}) never occurred");
        }
    }
}

#[test]
fn locks_and_tight_budgets() {
    let (mut locked_rows, mut tight_rows) = (Vec::new(), Vec::new());
    for design in all_robots() {
        // Lock the core and the second part.
        let locked = vec![design.core, design.parts[1].id, 999];
        let cfg = BodySearchConfig { locked_parts: locked, changes: all_kinds(), ..BodySearchConfig::default() };
        let mut t = Tally::default();
        run_chains(&design, &cfg, 6, &mut t, &mut |_| {});
        locked_rows.push((design.id.clone(), t));

        // Budgets at the design and no new parts.
        let cfg = BodySearchConfig {
            budget: BodyBudget { size: 1.0, mass: 1.0, power: 1.0 },
            max_new_parts: 0,
            changes: all_kinds(),
            ..BodySearchConfig::default()
        };
        let mut t = Tally::default();
        run_chains(&design, &cfg, 4, &mut t, &mut |b| {
            assert!(b.parts.len() <= design.parts.len());
        });
        tight_rows.push((design.id.clone(), t));
    }
    report("core and second part locked, all kinds, mirror on", &locked_rows);
    report("budgets 1.0 and no new parts, all kinds, mirror on", &tight_rows);
}

#[test]
fn nothing_allowed_gives_none() {
    let design = presets().remove(0);
    let cfg = BodySearchConfig {
        changes: StructureChanges {
            grow: false,
            remove: false,
            split: false,
            copy_limb: false,
            wheels: false,
            sensors: false,
            resize: false,
        },
        ..BodySearchConfig::default()
    };
    assert_eq!(mutate(&design, &design, &cfg, 1), None);
    // Everything locked: nothing can change.
    let cfg = BodySearchConfig {
        locked_parts: design.parts.iter().map(|p| p.id).collect(),
        ..BodySearchConfig::default()
    };
    assert_eq!(mutate(&design, &design, &cfg, 1), None);
}

fn flat_course() -> CourseSpec {
    CourseSpec {
        movers: Vec::new(),
        id: "flat".into(),
        name: "flat".into(),
        terrain: vec![Polyline { points: vec![Vec2::new(-20.0, 0.0), Vec2::new(60.0, 0.0)] }],
        start: Vec2::new(0.0, 0.0),
        goal: Vec2::new(40.0, 0.0),
        goal_radius: 0.5,
        role: CourseRole::Train,
    }
}

#[test]
fn every_body_simulates() {
    let course = CourseBlueprint::new(&flat_course()).unwrap();
    let opts = EpisodeOptions { seed: 1, randomization: Randomization::NONE, max_secs: 2.0, terminate: false };
    let mut simulated = 0;
    for (cfg, chains) in [
        (BodySearchConfig::default(), 4),
        (
            BodySearchConfig {
                changes: all_kinds(),
                mirror: false,
                budget: BodyBudget { size: 2.0, mass: 2.0, power: 1.5 },
                max_new_parts: 10,
                ..BodySearchConfig::default()
            },
            3,
        ),
    ] {
        for design in all_robots() {
            let mut t = Tally::default();
            run_chains(&design, &cfg, chains, &mut t, &mut |body| {
                let bp = RobotBlueprint::new(body, &BrainSpec::default()).expect("blueprint");
                let mut tf = vec![0.0f32; 3 * bp.n_parts()];
                let mut zero = |_: &[f32], a: &mut [f32]| a.fill(0.0);
                let r = run_episode_with(&bp, &course, &opts, &mut zero, &mut |ep, obs, _| {
                    ep.write_transforms(&mut tf);
                    assert!(tf.iter().all(|v| v.is_finite()), "non-finite transform");
                    assert!(obs.iter().all(|v| v.is_finite()), "non-finite observation");
                });
                assert!(r.final_x.is_finite() && r.final_y.is_finite() && r.progress.is_finite());
                simulated += 1;
            });
        }
    }
    assert!(simulated > 300, "only {simulated} bodies simulated");
}

/// Long chains with the default settings, to see how often `None` comes up
/// once bodies have drifted far from the design. Slow; run with
/// `cargo test -p tobor-morph --test structure -- --ignored --nocapture`.
#[test]
#[ignore]
fn long_chains_report() {
    let cfg = BodySearchConfig::default();
    let mut rows = Vec::new();
    for design in presets() {
        let mut t = Tally::default();
        for c in 0..8u64 {
            let mut body = design.clone();
            for step in 0..100 {
                let seed = seed_of(c + 77, step, 0);
                t.calls += 1;
                match mutate(&design, &body, &cfg, seed) {
                    Some(m) => {
                        check_step(&design, &body, &cfg, seed, &m);
                        *t.bodies.entry(Kind::of(&m.changes[0]).name()).or_default() += 1;
                        t.doubles += usize::from(m.changes.len() == 2);
                        body = m.robot;
                    }
                    None => t.nones += 1,
                }
            }
        }
        rows.push((design.id.clone(), t));
    }
    report("default settings, 8 chains of 100", &rows);
}
