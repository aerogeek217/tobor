//! Fuzz of the body mapping over every preset robot (plus a few synthetic
//! ones that exercise closed loops, wheels and reflected pairs) × many
//! random and extreme value vectors × several tunings.

use std::f32::consts::PI;
use tobor_model::limits::{MAX_DENSITY, MIN_DENSITY};
use tobor_model::{
    AngleLimits, BodyBudget, BodyTuning, JointSpec, MotorSpec, PartShape, PartSpec, RobotSpec, SensorSpec, Vec2,
    has_errors, validate_robot,
};
use tobor_morph::{Morph, ValueKind, motor_power, robot_stats};

const HINGE_SLACK: f32 = 0.005;

fn presets() -> Vec<RobotSpec> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets/robots");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("presets/robots")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    assert!(paths.len() >= 5, "expected the preset robots");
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

/// A four-bar linkage (a closed loop) with a leg below it, mirrored legs
/// with reflected limits, mirrored rangefinders and a passive tail.
fn loop_robot() -> RobotSpec {
    RobotSpec {
        id: "loop".into(),
        name: "Loop".into(),
        parts: vec![
            capsule(1, (-0.4, 1.0), (0.4, 1.0), 0.08),  // core
            capsule(2, (-0.3, 1.0), (-0.3, 0.6), 0.05), // loop
            capsule(3, (0.3, 1.0), (0.3, 0.6), 0.05),   // loop
            capsule(4, (-0.3, 0.6), (0.3, 0.6), 0.05),  // loop
            capsule(5, (-0.3, 0.6), (-0.4, 0.1), 0.04), // left leg
            capsule(6, (0.3, 0.6), (0.4, 0.1), 0.04),   // right leg
            capsule(7, (-0.4, 1.0), (-0.8, 1.2), 0.03), // tail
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
            SensorSpec::Rangefinder { id: 2, part: 1, origin: Vec2::new(-0.35, 1.05), angle: PI + 0.4, range: 2.0 },
            SensorSpec::Contact { id: 3, part: 5 },
        ],
        core: 1,
    }
}

/// A wheeled cart whose core is in a loop with a second chassis bone (two
/// joints between the same two parts) and a mast with a rangefinder.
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

fn robots() -> Vec<RobotSpec> {
    let mut r = presets();
    r.push(loop_robot());
    r.push(cart());
    r
}

fn tunings(robot: &RobotSpec) -> Vec<(String, BodyTuning)> {
    let d = BodyTuning::default();
    let first_part = robot.parts.get(1).map(|p| p.id).unwrap_or(robot.core);
    let last_part = robot.parts.last().map(|p| p.id).unwrap_or(robot.core);
    vec![
        ("default".into(), d.clone()),
        (
            "wide".into(),
            BodyTuning { range: 1.0, budget: BodyBudget { size: 4.0, mass: 4.0, power: 4.0 }, ..d.clone() },
        ),
        (
            "tight".into(),
            BodyTuning { range: 1.0, budget: BodyBudget { size: 1.0, mass: 1.0, power: 1.0 }, ..d.clone() },
        ),
        (
            "lengths-only".into(),
            BodyTuning {
                radii: false,
                densities: false,
                motors: false,
                joint_limits: false,
                sensors: false,
                ..d.clone()
            },
        ),
        ("no-geometry".into(), BodyTuning { lengths: false, radii: false, range: 0.8, ..d.clone() }),
        (
            "no-density".into(),
            BodyTuning {
                densities: false,
                range: 1.0,
                budget: BodyBudget { size: 4.0, mass: 1.0, power: 1.0 },
                ..d.clone()
            },
        ),
        ("no-mirror".into(), BodyTuning { mirror: false, range: 0.6, ..d.clone() }),
        (
            "locked".into(),
            BodyTuning {
                locked_parts: vec![robot.core, first_part, last_part, 999],
                locked_joints: robot.joints.iter().step_by(2).map(|j| j.id).chain([999]).collect(),
                locked_sensors: robot.sensors.iter().step_by(2).map(|s| s.id()).collect(),
                range: 0.9,
                ..d.clone()
            },
        ),
    ]
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

fn vectors(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng(seed | 1);
    let mut out: Vec<Vec<f32>> = Vec::new();
    for &c in &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e30, -1e30, f32::MAX, -f32::MAX, 50.0, -50.0, 3.0] {
        out.push(vec![c; n]);
    }
    out.push((0..n).map(|i| if i % 2 == 0 { 1e9 } else { -1e9 }).collect());
    out.push((0..n).map(|i| if i % 2 == 0 { -1e9 } else { 1e9 }).collect());
    out.push((0..n).map(|i| [f32::NAN, 7.0, -7.0, f32::INFINITY][i % 4]).collect());
    for _ in 0..60 {
        let s = [0.05, 0.3, 1.0, 3.0, 30.0][(rng.next() % 5) as usize];
        out.push((0..n).map(|_| s * rng.normal()).collect());
    }
    // Saturated at random corners.
    for _ in 0..20 {
        out.push((0..n).map(|_| if rng.next() % 2 == 0 { 20.0 } else { -20.0 }).collect());
    }
    // A short vector (missing values count as 0).
    out.push(vec![5.0; n / 2]);
    out
}

fn axis_distance(shape: &PartShape, p: Vec2) -> f32 {
    match *shape {
        PartShape::Capsule { a, b, .. } => {
            let ab = b - a;
            let l2 = ab.dot(ab);
            let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
            p.distance(a + ab * t)
        }
        PartShape::Circle { center, .. } => p.distance(center),
    }
}

/// The hint rule of `web/src/model/validate.ts`: the hinge is inside both
/// parts it connects (signed distance to the surface ≤ 5 mm).
fn hinges_outside(r: &RobotSpec) -> Vec<u32> {
    r.joints
        .iter()
        .filter(|j| {
            let (Some(a), Some(b)) = (r.part(j.a), r.part(j.b)) else { return false };
            [a, b].iter().any(|p| axis_distance(&p.shape, j.anchor) - p.shape.radius() > HINGE_SLACK)
        })
        .map(|j| j.id)
        .collect()
}

fn length(s: &PartShape) -> Option<f32> {
    match *s {
        PartShape::Capsule { a, b, .. } => Some(a.distance(b)),
        _ => None,
    }
}

fn reflect(p: Vec2, xc: f32) -> Vec2 {
    Vec2::new(2.0 * xc - p.x, p.y)
}

fn approx(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn motor(m: &MotorSpec) -> (f32, f32) {
    match *m {
        MotorSpec::Servo { max_torque, max_speed } | MotorSpec::Spin { max_torque, max_speed } => {
            (max_torque, max_speed)
        }
        MotorSpec::Passive { .. } => (0.0, 0.0),
    }
}

#[test]
fn designs_are_valid_with_hinges_inside() {
    for r in robots() {
        assert!(!has_errors(&validate_robot(&r)), "{}", r.id);
        assert!(hinges_outside(&r).is_empty(), "{}: design hinges outside {:?}", r.id, hinges_outside(&r));
    }
}

#[test]
fn zero_values_give_back_the_design_exactly() {
    for r in robots() {
        for (name, t) in tunings(&r) {
            let m = Morph::new(&r, &t);
            assert_eq!(m.body(&vec![0.0; m.n_values()]), r, "{} {name}", r.id);
            assert_eq!(m.body(&[]), r, "{} {name}: empty vector", r.id);
            assert_eq!(m.body(&vec![f32::NAN; m.n_values()]), r, "{} {name}: NaN = 0", r.id);
            let s = m.stats(&r);
            assert_eq!(s.change, 0.0);
            assert_eq!(s, robot_stats(&r));
        }
    }
}

#[test]
fn value_counts_are_as_documented() {
    let presets = presets();
    let walker = presets.iter().find(|r| r.id == "walker").unwrap();
    let m = Morph::new(walker, &BodyTuning::default());
    // Pairs: thighs 2+4 and shins 3+5; the feet differ (both point forward).
    assert_eq!(m.pairs(), &[[2, 4], [3, 5]]);
    assert!(m.loop_parts().is_empty());
    // 5 part groups × (length, radius, density) = 15; joints: hips pair,
    // knees pair, ankles 5 and 6 alone (their feet are not a pair) = 4
    // groups × (torque, speed, min, max) = 16; 6 rangefinders × 2 = 12.
    assert_eq!(m.n_values(), 15 + 16 + 12);
    let kinds: Vec<ValueKind> = m.values().iter().map(|v| v.kind).collect();
    let order = [
        ValueKind::Length,
        ValueKind::Radius,
        ValueKind::Density,
        ValueKind::Torque,
        ValueKind::LimitMin,
        ValueKind::Direction,
    ];
    let pos: Vec<usize> = order.iter().map(|k| kinds.iter().position(|x| x == k).unwrap()).collect();
    assert!(pos.windows(2).all(|w| w[0] < w[1]), "kinds in the documented order");
    assert_eq!(m.label(0), "part 1 length");
    assert_eq!(m.label(1), "part 2+4 length");

    let lr = loop_robot();
    let m = Morph::new(&lr, &BodyTuning::default());
    assert_eq!(m.loop_parts(), &[1, 2, 3, 4]);
    assert_eq!(m.pairs(), &[[2, 3], [5, 6]]);
    // Lengths: legs (pair) and the tail; the loop keeps its lengths.
    assert_eq!(m.values().iter().filter(|v| v.kind == ValueKind::Length).count(), 2);
    let plan = m.plan();
    assert_eq!(plan.values as usize, m.n_values());
    assert_eq!(plan.design, robot_stats(&lr));

    let cart = cart();
    let m = Morph::new(&cart, &BodyTuning::default());
    assert_eq!(m.loop_parts(), &[1, 2], "two joints between the same parts form a loop");
    assert_eq!(m.pairs(), &[[3, 4]]);

    // Everything off but sensors, every sensor locked: no values.
    let none = BodyTuning {
        lengths: false,
        radii: false,
        densities: false,
        motors: false,
        joint_limits: false,
        locked_sensors: walker.sensors.iter().map(|s| s.id()).collect(),
        ..BodyTuning::default()
    };
    assert_eq!(Morph::new(walker, &none).n_values(), 0);
}

#[test]
fn fuzz_bodies_are_valid_and_honest() {
    let mut checked = 0usize;
    for r in robots() {
        let design = robot_stats(&r);
        for (name, t) in tunings(&r) {
            let m = Morph::new(&r, &t);
            let n = m.n_values();
            let tuned_density: Vec<bool> = (0..r.parts.len())
                .map(|i| {
                    m.values().iter().any(|v| v.kind == ValueKind::Density && v.members.iter().any(|x| x.0 == i))
                })
                .collect();
            for (vi, v) in vectors(n, 0x9E37_79B9 ^ (n as u64) ^ ((name.len() as u64) << 20)).iter().enumerate() {
                let b = m.body(v);
                let ctx = format!("{} {name} vector {vi}", r.id);
                checked += 1;

                // Same structure.
                assert_eq!(b.parts.len(), r.parts.len(), "{ctx}");
                assert_eq!(b.core, r.core);
                for (p, q) in b.parts.iter().zip(&r.parts) {
                    assert_eq!((p.id, p.friction, p.fragile), (q.id, q.friction, q.fragile), "{ctx}");
                }
                for (j, k) in b.joints.iter().zip(&r.joints) {
                    assert_eq!((j.id, j.a, j.b, j.limits.is_some()), (k.id, k.a, k.b, k.limits.is_some()), "{ctx}");
                    assert_eq!(std::mem::discriminant(&j.motor), std::mem::discriminant(&k.motor), "{ctx}");
                }

                // Valid, hinges inside.
                let issues = validate_robot(&b);
                assert!(!has_errors(&issues), "{ctx}: {issues:?}\n{b:?}");
                assert!(hinges_outside(&b).is_empty(), "{ctx}: hinges outside {:?}", hinges_outside(&b));

                // Budgets.
                let s = robot_stats(&b);
                let bt = t.budget;
                assert!(
                    s.width <= bt.size * design.width * 1.002 + 1e-4,
                    "{ctx}: width {} > {}",
                    s.width,
                    bt.size * design.width
                );
                assert!(
                    s.height <= bt.size * design.height * 1.002 + 1e-4,
                    "{ctx}: height {} > {}",
                    s.height,
                    bt.size * design.height
                );
                let at_limit = b
                    .parts
                    .iter()
                    .zip(&tuned_density)
                    .filter(|(_, t)| **t)
                    .all(|(p, _)| p.density <= MIN_DENSITY * 1.0001 || p.density >= MAX_DENSITY * 0.9999);
                let mass_tunable = tuned_density.iter().any(|&x| x);
                // The upper mass limit always holds; the lower one whenever
                // a density is tuned and no density limit is in the way.
                assert!(s.mass <= bt.mass * design.mass * 1.001, "{ctx}: mass {} > {}", s.mass, bt.mass * design.mass);
                if mass_tunable && !at_limit {
                    assert!(
                        s.mass >= design.mass / bt.mass * 0.999,
                        "{ctx}: mass {} < {}",
                        s.mass,
                        design.mass / bt.mass
                    );
                }
                assert!(
                    s.power <= bt.power * design.power * (1.0 + 1e-5),
                    "{ctx}: power {} > {}",
                    s.power,
                    bt.power * design.power
                );
                assert_eq!(motor_power(&b), s.power);

                // Change is in [0, 1].
                let st = m.stats(&b);
                assert!((0.0..=1.0).contains(&st.change), "{ctx}: change {}", st.change);

                // Locked things and switched-off kinds are untouched.
                // Locking either half of a mirror pair locks both.
                let partner = |id: u32| m.pairs().iter().find_map(|&[x, y]| if x == id { Some(y) } else if y == id { Some(x) } else { None });
                for (p, q) in b.parts.iter().zip(&r.parts) {
                    let locked = t.locked_parts.contains(&q.id)
                        || partner(q.id).is_some_and(|o| t.locked_parts.contains(&o));
                    let in_loop = m.loop_parts().contains(&q.id);
                    if (locked || !t.lengths || in_loop)
                        && let (Some(x), Some(y)) = (length(&p.shape), length(&q.shape))
                    {
                        assert!(approx(x, y, 1e-5), "{ctx}: part {} length {x} vs {y}", q.id);
                    }
                    if locked || !t.radii {
                        assert_eq!(p.shape.radius(), q.shape.radius(), "{ctx}: part {} radius", q.id);
                    }
                    if locked || !t.densities {
                        assert_eq!(p.density, q.density, "{ctx}: part {} density", q.id);
                    }
                }
                for (j, k) in b.joints.iter().zip(&r.joints) {
                    let locked = t.locked_joints.contains(&k.id);
                    if locked || !t.joint_limits {
                        assert_eq!(j.limits, k.limits, "{ctx}: joint {} limits", k.id);
                    }
                    if locked || !t.motors {
                        assert_eq!(j.motor, k.motor, "{ctx}: joint {} motor", k.id);
                    }
                    if let (Some(l), Some(dl)) = (j.limits, k.limits) {
                        assert_eq!(l.min == 0.0, dl.min == 0.0, "{ctx}: 0 stays 0");
                        assert_eq!(l.max == 0.0, dl.max == 0.0, "{ctx}: 0 stays 0");
                    }
                    // Speed never moves beyond the range (no budget acts on it).
                    let (_, sp) = motor(&j.motor);
                    let (_, dsp) = motor(&k.motor);
                    if dsp > 0.0 {
                        let ratio = sp / dsp;
                        assert!(
                            ratio <= (1.0 + t.range) * 1.0001 && ratio >= 1.0 / (1.0 + t.range) * 0.9999,
                            "{ctx}"
                        );
                    }
                }
                for (s, ds) in b.sensors.iter().zip(&r.sensors) {
                    let locked = t.locked_sensors.contains(&ds.id());
                    if let (
                        SensorSpec::Rangefinder { angle, range, .. },
                        SensorSpec::Rangefinder { angle: da, range: dr, .. },
                    ) = (*s, *ds)
                    {
                        if locked || !t.sensors {
                            assert_eq!((angle, range), (da, dr), "{ctx}: sensor {}", ds.id());
                        } else {
                            assert!((angle - da).abs() <= t.range * 1.0001, "{ctx}: turn {}", angle - da);
                            let ratio = range / dr;
                            assert!(
                                ratio <= (1.0 + t.range) * 1.0001 && ratio >= 1.0 / (1.0 + t.range) * 0.9999,
                                "{ctx}"
                            );
                        }
                    } else {
                        assert_eq!(s, ds);
                    }
                }

                // Mirror pairs stay mirror images.
                let bxc = b.part(b.core).unwrap().shape.center().x;
                for &[p, q] in m.pairs() {
                    let (pp, qq) = (b.part(p).unwrap(), b.part(q).unwrap());
                    assert_eq!(pp.shape.radius(), qq.shape.radius(), "{ctx}: pair {p}/{q} radius");
                    assert_eq!(pp.density, qq.density, "{ctx}: pair {p}/{q} density");
                    if let (Some(x), Some(y)) = (length(&pp.shape), length(&qq.shape)) {
                        assert!(approx(x, y, 1e-5), "{ctx}: pair {p}/{q} length {x} vs {y}");
                    }
                    // Mirror images: up to a translation always; about the
                    // vertical through the (tuned) core centre too when
                    // nothing is locked (a locked part above a pair, or a
                    // dissolved pair, may move the two members differently).
                    let absolute = true;
                    let (cp, cq) = (pp.shape.center(), qq.shape.center());
                    let rel = |u: Vec2, c: Vec2| if absolute { u } else { u - c };
                    let axis = if absolute { bxc } else { 0.0 };
                    let ok = match (pp.shape, qq.shape) {
                        (PartShape::Capsule { a, b: e, .. }, PartShape::Capsule { a: a2, b: e2, .. }) => {
                            let (ra, re) = (reflect(rel(a, cp), axis), reflect(rel(e, cp), axis));
                            let (a2, e2) = (rel(a2, cq), rel(e2, cq));
                            let n = |u: Vec2, v: Vec2| u.distance(v) < 2e-4;
                            (n(ra, a2) && n(re, e2)) || (n(ra, e2) && n(re, a2))
                        }
                        (PartShape::Circle { center: c, .. }, PartShape::Circle { center: c2, .. }) => {
                            reflect(rel(c, cp), axis).distance(rel(c2, cq)) < 2e-4
                        }
                        _ => false,
                    };
                    assert!(ok, "{ctx}: pair {p}/{q} not mirror images: {:?} {:?}", pp.shape, qq.shape);
                }
            }
        }
    }
    assert!(checked > 3000, "{checked}");
}

#[test]
fn mirror_sensors_and_reflected_limits_stay_mirrored() {
    let r = loop_robot();
    let m = Morph::new(&r, &BodyTuning::default());
    for v in vectors(m.n_values(), 7) {
        let b = m.body(&v);
        let (l5, l6) = (b.joint(5).unwrap().limits.unwrap(), b.joint(6).unwrap().limits.unwrap());
        assert!(approx(l5.min, -l6.max, 1e-6) && approx(l5.max, -l6.min, 1e-6), "{l5:?} {l6:?}");
        let (
            SensorSpec::Rangefinder { angle: a1, range: r1, .. },
            SensorSpec::Rangefinder { angle: a2, range: r2, .. },
        ) = (b.sensors[0], b.sensors[1])
        else {
            panic!()
        };
        assert!(approx(a1 + a2, PI, 1e-5), "{a1} {a2}");
        assert_eq!(r1, r2);
    }
}

#[test]
fn lengths_move_hinges_and_children() {
    // The Walker's thighs stretched to the limit: knees and everything
    // below move down, the torso stays.
    let presets = presets();
    let walker = presets.iter().find(|r| r.id == "walker").unwrap();
    let t = BodyTuning {
        radii: false,
        densities: false,
        motors: false,
        joint_limits: false,
        sensors: false,
        budget: BodyBudget { size: 4.0, mass: 4.0, power: 1.0 },
        ..BodyTuning::default()
    };
    let m = Morph::new(walker, &t);
    let k = (0..m.n_values()).find(|&k| m.label(k) == "part 2+4 length").unwrap();
    let mut v = vec![0.0; m.n_values()];
    v[k] = 100.0;
    let b = m.body(&v);
    assert_eq!(b.parts[0], walker.parts[0], "torso unchanged");
    let thigh = |r: &RobotSpec| length(&r.part(2).unwrap().shape).unwrap();
    assert!(approx(thigh(&b), thigh(walker) * 1.3, 1e-5));
    let knee = b.joint(2).unwrap().anchor;
    let dk = walker.joint(2).unwrap().anchor;
    assert!(knee.y < dk.y - 0.1, "knee moved down: {knee:?}");
    // The shin moved rigidly with the knee.
    let shift = knee - dk;
    let (PartShape::Capsule { a, b: e, .. }, PartShape::Capsule { a: da, b: de, .. }) =
        (b.part(3).unwrap().shape, walker.part(3).unwrap().shape)
    else {
        panic!()
    };
    assert!((a - (da + shift)).length() < 1e-5 && (e - (de + shift)).length() < 1e-5);
    // The changes report names it.
    let ch = m.changes(&b);
    assert!((ch[k].change - 1.0).abs() < 1e-4);
    assert!(m.stats(&b).change > 0.0);
}

#[test]
fn locking_either_half_of_a_pair_locks_both() {
    let presets = presets();
    let walker = presets.iter().find(|r| r.id == "walker").unwrap();
    let all = Morph::new(walker, &BodyTuning::default()).n_values();
    // Part 2 (left thigh) locked: part 4 too, so the pair loses its length,
    // radius and density values; joint 1 locked: joint 3 too (torque,
    // speed, min, max).
    let t = BodyTuning { locked_parts: vec![2], locked_joints: vec![1], ..BodyTuning::default() };
    let m = Morph::new(walker, &t);
    assert_eq!(m.n_values(), all - 3 - 4);
    assert_eq!(m.pairs(), &[[2, 4], [3, 5]], "a locked pair is still a pair");
    let swapped = BodyTuning { locked_parts: vec![4], locked_joints: vec![3], ..BodyTuning::default() };
    assert_eq!(Morph::new(walker, &swapped).values(), m.values());
    for v in vectors(m.n_values(), 11) {
        let b = m.body(&v);
        for id in [2, 4] {
            let (p, q) = (b.part(id).unwrap(), walker.part(id).unwrap());
            assert_eq!(p.shape.radius(), q.shape.radius());
            assert_eq!(p.density, q.density);
            assert!(approx(length(&p.shape).unwrap(), length(&q.shape).unwrap(), 1e-5));
        }
        for id in [1, 3] {
            let (j, k) = (b.joint(id).unwrap(), walker.joint(id).unwrap());
            assert_eq!((j.limits, j.motor), (k.limits, k.motor));
        }
    }
    // Sensors: the loop robot's mirrored rangefinders.
    let lr = loop_robot();
    let all = Morph::new(&lr, &BodyTuning::default()).n_values();
    let t = BodyTuning { locked_sensors: vec![2], ..BodyTuning::default() };
    let m = Morph::new(&lr, &t);
    assert_eq!(m.n_values(), all - 2);
    for v in vectors(m.n_values(), 12) {
        let b = m.body(&v);
        assert_eq!(b.sensors[0], {
            let mut s = lr.sensors[0];
            if let (SensorSpec::Rangefinder { origin, .. }, SensorSpec::Rangefinder { origin: o, .. }) = (&mut s, b.sensors[0]) {
                *origin = o;
            }
            s
        });
    }
}

#[test]
fn preset_value_counts() {
    let presets = presets();
    let count = |id: &str| Morph::new(presets.iter().find(|r| r.id == id).unwrap(), &BodyTuning::default()).n_values();
    // Biped: parts 1, 2+4, 3+5 = 3 groups x 3; joints 1+3, 2+4 = 2 groups x
    // (torque, speed, min, max); 3 rangefinders x 2.
    assert_eq!(count("biped"), 9 + 8 + 6);
    assert_eq!(count("walker"), 43);
}

#[test]
fn too_heavy_without_density_values_shrinks_lengths_and_radii() {
    let presets = presets();
    let walker = presets.iter().find(|r| r.id == "walker").unwrap();
    let t = BodyTuning {
        densities: false,
        motors: false,
        joint_limits: false,
        sensors: false,
        range: 1.0,
        budget: BodyBudget { size: 4.0, mass: 1.1, power: 1.0 },
        ..BodyTuning::default()
    };
    let m = Morph::new(walker, &t);
    // Everything at its largest: twice as long and thick, so about four
    // times as heavy before the mass budget.
    let b = m.body(&vec![20.0; m.n_values()]);
    let (s, d) = (robot_stats(&b), robot_stats(walker));
    assert!(s.mass <= 1.1 * d.mass * 1.001 && s.mass >= 1.1 * d.mass * 0.99, "{} vs {}", s.mass, d.mass);
    // The common factor keeps the proportions: every tuned length moved by
    // the same ratio.
    let ratios: Vec<f32> = b
        .parts
        .iter()
        .zip(&walker.parts)
        .map(|(p, q)| length(&p.shape).unwrap() / length(&q.shape).unwrap())
        .collect();
    assert!(ratios.iter().all(|r| (r - ratios[0]).abs() < 1e-3), "{ratios:?}");
    assert!(b.parts.iter().zip(&walker.parts).all(|(p, q)| p.density == q.density));
}
