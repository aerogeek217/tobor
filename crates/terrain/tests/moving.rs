//! Property tests for the moving kinds: platform, seesaw and loose.

use std::collections::HashSet;
use tobor_model::limits::{MAX_MOVING_PARTS, MIN_RADIUS};
use tobor_model::{
    CourseSpec, GRAVITY, GenParams, Motion, MovingPart, MoverShape, TERRAIN_HALF_THICKNESS, TerrainFeature as F, Vec2,
    has_errors, validate_course,
};
use tobor_terrain::{Layout, Tuning, generate, generate_layout, generate_with, ground_height, normalize};

const SCALES: [f32; 5] = [0.1, 0.5, 1.0, 1.55, 10.0];
const LIFT: f32 = TERRAIN_HALF_THICKNESS;

fn gp(seed: u32, difficulty: f32, scale: f32, length_scales: f32, features: Vec<F>) -> GenParams {
    GenParams { seed, difficulty, scale, length: length_scales * scale, features }
}

fn layout(p: &GenParams) -> Layout {
    generate_layout(p, &Tuning::default())
}

fn feature_sets(seed: u32) -> Vec<Vec<F>> {
    let mixed = [F::Gap, F::Step, F::Hurdle, F::Slope, F::Platform, F::Seesaw, F::Loose];
    let pick: Vec<F> = mixed.iter().enumerate().filter(|(i, _)| (seed >> i) & 1 == 1).map(|(_, f)| *f).collect();
    vec![vec![F::Platform], vec![F::Seesaw], vec![F::Loose], F::MOVING.to_vec(), F::ALL.to_vec(), pick]
}

/// Tolerance for comparing a moving part's metres with the plan: the
/// terrain's half-thickness and raised radii enter in absolute millimetres.
fn tol(v: f32) -> f32 {
    2e-3 + 2e-6 * v.abs()
}

fn radius(m: &MovingPart) -> f32 {
    m.shape.radius()
}

/// Lowest point of a shape at rest.
fn bottom(shape: &MoverShape) -> f32 {
    match *shape {
        MoverShape::Capsule { a, b, radius } => a.y.min(b.y) - radius,
        MoverShape::Circle { center, radius } => center.y - radius,
        MoverShape::Box { .. } => shape.bounds().min.y,
    }
}

/// Every property a course with moving parts must have.
fn check(p: &GenParams, l: &Layout) {
    let c = &l.course;
    let n = normalize(p);
    let s = n.scale;
    let ctx = format!("{p:?}");
    let issues = validate_course(c);
    assert!(!has_errors(&issues), "validation errors {issues:?} for {ctx}");
    let pts = &c.terrain[0].points;
    assert!(pts.windows(2).all(|w| w[1].x >= w[0].x), "{ctx}");

    // Start and goal on solid, flat ground.
    assert_eq!(ground_height(c, c.start.x), Some(c.start.y), "{ctx}");
    assert_eq!(ground_height(c, c.goal.x), Some(c.goal.y), "{ctx}");
    for i in 0..=40 {
        let f = i as f32 / 40.0;
        let xs = -5.0 * s + f * 8.0 * s;
        assert_eq!(ground_height(c, xs), Some(c.start.y), "start pad not flat at {xs} {ctx}");
        let xg = c.goal.x - 1.5 * s + f * 6.5 * s;
        assert_eq!(ground_height(c, xg), Some(c.goal.y), "goal pad not flat at {xg} {ctx}");
    }

    // The moving-part limit and unique ids 1..=n in course order.
    assert!(c.movers.len() <= MAX_MOVING_PARTS, "{} movers {ctx}", c.movers.len());
    let ids: Vec<u32> = c.movers.iter().map(|m| m.id).collect();
    assert_eq!(ids, (1..=c.movers.len() as u32).collect::<Vec<_>>(), "{ctx}");

    // Every moving part belongs to exactly one moving obstacle of the right
    // motion, and lies and moves within it: never over the start or goal pads.
    let mut owned = HashSet::new();
    for o in &l.obstacles {
        assert_eq!(o.feature.is_moving(), !o.movers.is_empty(), "{o:?} {ctx}");
        for &id in &o.movers {
            assert!(owned.insert(id), "mover {id} in two obstacles {ctx}");
            let m = &c.movers[id as usize - 1];
            let ok = matches!(
                (o.feature, m.motion),
                (F::Platform, Motion::Slide { .. }) | (F::Seesaw, Motion::Hinge { .. }) | (F::Loose, Motion::Loose { .. })
            );
            assert!(ok, "{:?} made a {:?} {ctx}", o.feature, m.motion);
            let reach = m.reach();
            assert!(reach.min.x >= o.x_start - tol(o.x_start), "{m:?} reaches before {o:?} {ctx}");
            assert!(reach.max.x <= o.x_end + tol(o.x_end), "{m:?} reaches beyond {o:?} {ctx}");
            assert!(reach.min.x > 3.0 * s - tol(3.0 * s), "{m:?} over the start pad {ctx}");
            assert!(reach.max.x < c.goal.x - 1.5 * s, "{m:?} over the goal pad {ctx}");
            check_part(c, o.x_start, o.x_end, m, s, &ctx);
        }
    }
    assert_eq!(owned.len(), c.movers.len(), "orphan movers {ctx}");
}

/// How each kind of part sits on the terrain.
fn check_part(c: &CourseSpec, x0: f32, x1: f32, m: &MovingPart, s: f32, ctx: &str) {
    let r = radius(m);
    assert!(r >= MIN_RADIUS, "{ctx}");
    match (m.shape, m.motion) {
        (MoverShape::Capsule { a, b, radius }, Motion::Slide { travel, period }) => {
            // A level deck, its top flush with the near rim, clear of both
            // pit walls at both ends of its run, top flush with the far rim
            // at the far end.
            assert_eq!(a.y, b.y);
            let near = ground_height(c, x0).unwrap();
            let far = ground_height(c, x1).unwrap();
            assert!((a.y + radius - (near + LIFT)).abs() <= tol(a.y), "deck top {} vs rim {near} {ctx}", a.y + radius);
            assert!((a.y + radius + travel.y - (far + LIFT)).abs() <= tol(a.y), "deck end vs far rim {ctx}");
            assert!(a.x - radius > x0 + LIFT, "deck in the near wall {ctx}");
            assert!(b.x + radius + travel.x < x1 - LIFT, "deck in the far wall {ctx}");
            assert!(travel.x > 0.0, "{ctx}");
            // It starts over the pit, with the pit floor below it: clear of
            // the deck, and the full pit depth once the deck travels at least
            // half a scale (a narrow open stretch needs only a shallow pit).
            let floor = ground_height(c, 0.5 * (a.x + b.x)).unwrap();
            let rim = near.min(far) + LIFT;
            assert!(floor < a.y - radius - 0.1 * s, "pit floor touches the deck {ctx}");
            assert!(floor <= rim - 0.35 * s + tol(rim), "pit shallower than 0.35 scales {ctx}");
            if travel.x >= 0.5 * s {
                assert!(floor <= rim - 2.0 * s + tol(rim), "pit floor {floor} with travel {} {ctx}", travel.x);
            }
            // Long enough to stand on.
            assert!(b.x - a.x + 2.0 * radius >= 1.75 * s - 0.05, "deck {} {ctx}", b.x - a.x + 2.0 * radius);
            // The period is positive and the deck starts at the near rim.
            assert!(period > 0.0);
            let (dx, dy, ang) = m.scheduled_transform(0.0).unwrap();
            assert_eq!((dx, dy, ang), (0.0, 0.0, 0.0));
        }
        (MoverShape::Capsule { a, b, radius }, Motion::Hinge { pivot, limits, density, damping }) => {
            // Near end resting on the ground, rising toward +x, pivot on the
            // bar past its middle, turning clockwise from rest until the far
            // end meets the ground.
            assert!(b.x > a.x && b.y > a.y, "{ctx}");
            let ga = ground_height(c, a.x).unwrap();
            assert!((a.y - radius - (ga + LIFT)).abs() <= tol(a.y), "seesaw not resting {ctx}");
            let (u, v) = (b - a, pivot - a);
            assert!((u.x * v.y - u.y * v.x).abs() <= 1e-3 * u.length() * u.length(), "pivot off the bar {ctx}");
            let f = v.dot(u) / u.dot(u);
            assert!(f > 0.5 && f < 0.7, "pivot at {f} {ctx}");
            let lim = limits.expect("seesaw limits");
            assert_eq!(lim.max, 0.0);
            assert!(lim.min < -0.01 && lim.min > -1.5, "{lim:?} {ctx}");
            assert!(density >= 1.0 && damping >= 0.0);
            // Turned to its lower limit, the far end rests on the ground.
            let (sn, cs) = (lim.min as f64).sin_cos();
            let bx = (b.x - pivot.x) as f64;
            let by = (b.y - pivot.y) as f64;
            let fy = pivot.y as f64 + bx * sn + by * cs;
            let fx = (pivot.x as f64 + bx * cs - by * sn) as f32;
            let gf = ground_height(c, fx).unwrap() as f64;
            assert!((fy - radius as f64 - (gf + LIFT as f64)).abs() <= 3e-3 + 1e-4 * s as f64, "far end {fy} vs ground {gf} {ctx}");
        }
        (shape, Motion::Loose { density }) => {
            // Resting on the ground.
            assert!(density >= 1.0);
            let x = shape.center().x;
            let g = ground_height(c, x).unwrap();
            assert!((bottom(&shape) - (g + LIFT)).abs() <= tol(g), "loose part not on the ground {ctx}");
            if let MoverShape::Capsule { a, b, .. } = shape {
                assert_eq!(a.y, b.y, "bar not lying flat {ctx}");
                assert_eq!(ground_height(c, a.x), Some(g));
                assert_eq!(ground_height(c, b.x), Some(g));
            }
        }
        other => panic!("unexpected moving part {other:?} {ctx}"),
    }
}

#[test]
fn moving_courses_are_valid() {
    let mut count = 0;
    let mut movers = 0;
    for seed in 0..30u32 {
        for di in 0..=8 {
            let d = di as f32 / 8.0;
            for &s in &SCALES {
                for features in feature_sets(seed * 9 + di) {
                    for len in [3.0, 12.0, 30.0, 120.0] {
                        let p = gp(seed, d, s, len, features.clone());
                        let l = layout(&p);
                        check(&p, &l);
                        assert_eq!(l.course, generate(&p));
                        movers += l.course.movers.len();
                        count += 1;
                    }
                }
            }
        }
    }
    println!("{count} courses, {movers} moving parts");
    assert!(movers > 10_000, "{movers}");
}

#[test]
fn moving_part_limit_holds_on_long_courses() {
    let mut full = 0;
    for seed in 0..20 {
        for &s in &SCALES {
            for features in [vec![F::Loose], F::MOVING.to_vec(), F::ALL.to_vec()] {
                let p = gp(seed, 1.0, s, 500.0, features.clone());
                let l = layout(&p);
                check(&p, &l);
                if l.course.movers.len() == MAX_MOVING_PARTS {
                    full += 1;
                }
            }
        }
    }
    // The limit is actually reached (and then respected).
    assert!(full >= 50, "the limit was reached only {full} times");
}

#[test]
fn deterministic_and_order_independent() {
    for seed in [0, 1, 99, 123_456, u32::MAX] {
        for d in [0.0, 0.3, 0.77, 1.0] {
            let p = gp(seed, d, 1.55, 40.0, F::ALL.to_vec());
            let a = generate(&p);
            assert_eq!(a, generate(&p));
            let mut rev = F::ALL.to_vec();
            rev.reverse();
            rev.extend(F::MOVING);
            assert_eq!(a, generate(&GenParams { features: rev, ..p.clone() }));
        }
    }
}

#[test]
fn every_moving_kind_appears_when_allowed() {
    for f in F::MOVING {
        let mut seen = 0;
        for seed in 0..20 {
            let l = layout(&gp(seed, 0.8, 1.0, 30.0, vec![f]));
            seen += l.obstacles.iter().filter(|o| o.feature == f).count();
            assert!(l.obstacles.iter().all(|o| o.feature == f));
        }
        assert!(seen >= 20, "{f:?} appeared only {seen} times");
    }
    // Mixed with every static kind, at the hardest setting, each still shows up.
    let mut kinds = HashSet::new();
    for seed in 0..40 {
        for o in layout(&gp(seed, 1.0, 1.0, 60.0, F::ALL.to_vec())).obstacles {
            kinds.insert(o.feature);
        }
    }
    assert_eq!(kinds.len(), 9, "{kinds:?}");
}

#[test]
fn no_moving_parts_at_the_bottom_of_the_dial() {
    for seed in 0..100 {
        for d in [0.0, 0.05, 0.1] {
            let l = layout(&gp(seed, d, 1.0, 30.0, F::MOVING.to_vec()));
            assert!(l.course.movers.is_empty() && l.obstacles.is_empty(), "d={d}");
            assert!(l.course.terrain[0].points.iter().all(|q| q.y == 0.0));
        }
    }
}

/// Moving parts follow the robot's size: positions are `scale ×` those of a
/// 1 m robot up to the fixed millimetres of terrain thickness and minimum
/// radius, slide periods grow with √scale (the robot's natural time), and
/// angles, densities and the terrain itself are unchanged or exactly scaled.
#[test]
fn moving_parts_scale_with_the_robot() {
    for seed in 0..30 {
        for d in [0.2, 0.5, 0.8, 1.0] {
            let features = F::ALL.to_vec();
            let base = layout(&gp(seed, d, 1.0, 40.0, features.clone()));
            for s in [0.1f32, 0.37, 0.5, 1.55, 3.3, 10.0] {
                let l = layout(&gp(seed, d, s, 40.0, features.clone()));
                let (a, b) = (&base.course.terrain[0].points, &l.course.terrain[0].points);
                assert_eq!(a.len(), b.len());
                for (p, q) in a.iter().zip(b) {
                    assert_eq!(*q, *p * s);
                }
                assert_eq!(base.course.movers.len(), l.course.movers.len());
                let near = |p: Vec2, q: Vec2| {
                    // The 0.02 m terrain half-thickness is in both, scaled in
                    // one; radii may be raised to the minimum (0.01 m).
                    let e = 0.02 * (s - 1.0).abs() + 0.012 + 1e-5 * (p.x.abs() + p.y.abs()) * s;
                    (q.x - p.x * s).abs() <= e && (q.y - p.y * s).abs() <= e
                };
                for (m0, m) in base.course.movers.iter().zip(&l.course.movers) {
                    let ctx = format!("seed {seed} d {d} s {s}: {m0:?} vs {m:?}");
                    assert_eq!(m0.id, m.id);
                    assert_eq!(m0.friction, m.friction);
                    match (m0.shape, m.shape) {
                        (MoverShape::Capsule { a: a0, b: b0, .. }, MoverShape::Capsule { a, b, .. }) => {
                            assert!(near(a0, a) && near(b0, b), "{ctx}");
                        }
                        (MoverShape::Circle { center: c0, .. }, MoverShape::Circle { center, .. }) => {
                            assert!(near(c0, center), "{ctx}");
                        }
                        _ => panic!("shape kind differs: {ctx}"),
                    }
                    let r_expected = (m0.shape.radius() * s).max(MIN_RADIUS);
                    assert!((m.shape.radius() - r_expected).abs() <= 1e-5 * s.max(1.0), "{ctx}");
                    match (m0.motion, m.motion) {
                        (Motion::Slide { travel: t0, period: p0 }, Motion::Slide { travel, period }) => {
                            assert!((travel.x - t0.x * s).abs() <= 0.05 + 1e-5 * s, "{ctx}");
                            assert!((travel.y - t0.y * s).abs() <= 1e-4 * s, "{ctx}");
                            let want = p0 * s.sqrt();
                            assert!((period - want).abs() <= 1e-4 * want, "period {period} vs {want}: {ctx}");
                        }
                        (Motion::Hinge { pivot: q0, limits: l0, density: d0, .. }, Motion::Hinge { pivot, limits, density, damping }) => {
                            assert!(near(q0, pivot), "{ctx}");
                            assert_eq!(l0, limits, "{ctx}");
                            assert_eq!(d0, density);
                            assert!(damping > 0.0);
                        }
                        (Motion::Loose { density: d0 }, Motion::Loose { density }) => assert_eq!(d0, density),
                        _ => panic!("motion kind differs: {ctx}"),
                    }
                }
                let fa: Vec<(F, Vec<u32>)> = base.obstacles.iter().map(|o| (o.feature, o.movers.clone())).collect();
                let fb: Vec<(F, Vec<u32>)> = l.obstacles.iter().map(|o| (o.feature, o.movers.clone())).collect();
                assert_eq!(fa, fb);
            }
        }
    }
}

/// Per-kind averages over many seeds, in robot scales and τ = √(scale/g).
#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    n: f64,
    size: f64,
    // Platform: travel, deck length, peak speed (scales per τ).
    travel: f64,
    deck: f64,
    speed: f64,
    // Seesaw: how far it turns between its limits; damping per unit moment
    // of inertia (per τ).
    swing: f64,
    damping_rate: f64,
    // Loose: parts per cluster, density.
    count: f64,
    density: f64,
}

fn stats(f: F, d: f32, s: f32) -> Stats {
    let mut st = Stats::default();
    let tau = (s / GRAVITY).sqrt() as f64;
    for seed in 0..150 {
        let l = layout(&gp(seed, d, s, 60.0, vec![f]));
        for o in &l.obstacles {
            st.n += 1.0;
            st.size += (o.size / s) as f64;
            let parts: Vec<&MovingPart> = o.movers.iter().map(|&id| &l.course.movers[id as usize - 1]).collect();
            st.count += parts.len() as f64;
            for m in parts {
                match (m.shape, m.motion) {
                    (MoverShape::Capsule { a, b, radius }, Motion::Slide { travel, period }) => {
                        st.travel += (travel.length() / s) as f64;
                        st.deck += ((b.x - a.x + 2.0 * radius) / s) as f64;
                        st.speed += std::f64::consts::PI * (travel.length() / s) as f64 / (period as f64 / tau);
                    }
                    (MoverShape::Capsule { a, b, radius }, Motion::Hinge { pivot, limits, damping, density }) => {
                        let lim = limits.unwrap();
                        st.swing += (lim.max - lim.min) as f64;
                        let l = a.distance(b) as f64;
                        let mass = density as f64 * (l * 2.0 * radius as f64);
                        let e = (pivot.distance((a + b) * 0.5)) as f64;
                        let inertia = mass * (l * l / 12.0 + e * e);
                        st.damping_rate += damping as f64 * tau / inertia;
                    }
                    (_, Motion::Loose { density }) => st.density += density as f64,
                    _ => {}
                }
            }
        }
    }
    let n = st.n.max(1.0);
    let parts = st.count.max(1.0);
    Stats {
        n: st.n,
        size: st.size / n,
        travel: st.travel / n,
        deck: st.deck / n,
        speed: st.speed / n,
        swing: st.swing / n,
        damping_rate: st.damping_rate / n,
        count: st.count / n,
        density: st.density / parts,
    }
}

#[test]
fn moving_kinds_get_harder_with_difficulty() {
    for f in F::MOVING {
        let mut prev: Option<Stats> = None;
        for d in [0.25f32, 0.4, 0.55, 0.7, 0.85, 1.0] {
            let st = stats(f, d, 1.0);
            println!("{f:?} d={d:.2} {st:.3?}");
            assert!(st.n > 50.0, "{f:?} d={d}: only {} obstacles", st.n);
            if let Some(pr) = prev {
                assert!(st.size > pr.size, "{f:?}: size not increasing at d={d}");
                match f {
                    F::Platform => {
                        assert!(st.travel > pr.travel, "travel at d={d}");
                        assert!(st.deck < pr.deck, "deck at d={d}");
                        assert!(st.speed > pr.speed, "speed at d={d}");
                    }
                    F::Seesaw => {
                        assert!(st.swing > pr.swing, "swing at d={d}");
                        assert!(st.damping_rate < pr.damping_rate, "damping at d={d}");
                    }
                    F::Loose => {
                        assert!(st.count > pr.count, "count at d={d}");
                        assert!(st.density > pr.density, "density at d={d}");
                    }
                    _ => unreachable!(),
                }
            }
            prev = Some(st);
        }
    }
}

#[test]
fn moving_kind_sizes_stay_in_their_ranges() {
    let t = Tuning::default();
    for f in F::MOVING {
        for &s in &SCALES {
            for d in [0.3f32, 0.6, 1.0] {
                for seed in 0..40 {
                    let l = layout(&gp(seed, d, s, 60.0, vec![f]));
                    for o in &l.obstacles {
                        let u = (o.size / s) as f64;
                        let (lo, hi) = match f {
                            // Pit width: deck + travel + two end gaps.
                            F::Platform => (
                                t.platform_deck_hard + 0.85 * t.platform_travel_min + 2.0 * t.platform_end_gap_easy,
                                t.platform_deck_easy + t.platform_travel_max + 2.0 * t.platform_end_gap,
                            ),
                            F::Seesaw => (0.0, t.seesaw_height_max),
                            F::Loose => (t.loose_height_min, t.loose_height_max),
                            _ => unreachable!(),
                        };
                        assert!(u >= lo * 0.9999 && u <= hi * 1.0001, "{o:?}: {u} not in {lo}..{hi}");
                        // Wider than any plain gap: the platform is needed.
                        if f == F::Platform {
                            assert!(u > t.gap_width_max, "{o:?}");
                        } else {
                            assert_eq!(o.rise, 0.0, "{o:?}");
                        }
                        assert!(o.intensity as f64 >= t.moving_min_intensity && o.intensity <= 1.0);
                    }
                }
            }
        }
    }
}

/// The easy end of a platform is a bridge: in the lower third of the dial
/// its deck moves less than a walker's foot is long, over a shallow pit, and
/// it never steps up or down. The hard end still asks for a ride: at
/// difficulty 1 the deck travels up to the tuned maximum over a full-depth
/// pit.
#[test]
fn platform_easy_end_is_a_bridge_and_hard_end_a_ride() {
    let t = Tuning::default();
    let (mut easy, mut hard) = (0, 0);
    let mut longest: f32 = 0.0;
    for seed in 0..200 {
        for &s in &SCALES {
            for d in [0.15f32, 0.25, 0.35] {
                let l = layout(&gp(seed, d, s, 30.0, vec![F::Platform]));
                for (o, m) in l.obstacles.iter().map(|o| (o, &l.course.movers[o.movers[0] as usize - 1])) {
                    let Motion::Slide { travel, .. } = m.motion else { panic!() };
                    assert!(travel.x <= 0.12 * s + 0.01, "d={d}: travel {} at scale {s}", travel.x);
                    assert!(travel.y.abs() <= 0.01 * s, "d={d}: rise {}", travel.y);
                    assert_eq!(o.rise, travel.y);
                    let floor = ground_height(&l.course, 0.5 * (o.x_start + o.x_end)).unwrap();
                    let rim = ground_height(&l.course, o.x_start).unwrap();
                    assert!(rim - floor <= 0.75 * s + 1e-3, "d={d}: pit {} deep", (rim - floor) / s);
                    easy += 1;
                }
            }
            let l = layout(&gp(seed, 1.0, s, 60.0, vec![F::Platform]));
            for (o, m) in l.obstacles.iter().map(|o| (o, &l.course.movers[o.movers[0] as usize - 1])) {
                let Motion::Slide { travel, .. } = m.motion else { panic!() };
                longest = longest.max(travel.length() / s);
                let floor = ground_height(&l.course, 0.5 * (o.x_start + o.x_end)).unwrap();
                let rim = ground_height(&l.course, o.x_start).unwrap().min(ground_height(&l.course, o.x_end).unwrap());
                assert!(((rim - floor) / s - t.pit_depth as f32).abs() < 1e-3, "d=1: pit {} deep", (rim - floor) / s);
                assert!(travel.x >= 1.0 * s, "d=1: travel {}", travel.x / s);
                hard += 1;
            }
        }
    }
    assert!(easy > 300 && hard > 300, "{easy} easy, {hard} hard");
    assert!(longest > 0.95 * t.platform_travel_max as f32, "longest travel at d=1: {longest}");
}

/// An easy seesaw is a thin bar (its near end is a step of twice its
/// radius); at difficulty 1 every bar is as thick as the tuned maximum. The
/// bar's mass per unit length does not depend on its thickness.
#[test]
fn seesaw_is_thin_at_the_easy_end_and_keeps_its_mass() {
    let t = Tuning::default();
    let mut seen = [0, 0];
    for seed in 0..200 {
        for (k, d) in [(0usize, 0.3f32), (0, 0.45), (1, 1.0)] {
            let s = 1.55f32;
            let l = layout(&gp(seed, d, s, 30.0, vec![F::Seesaw]));
            for m in &l.course.movers {
                let (MoverShape::Capsule { a, b, radius }, Motion::Hinge { density, .. }) = (m.shape, m.motion) else {
                    panic!()
                };
                let r = (radius / s) as f64;
                if k == 0 {
                    assert!(r <= 0.0175, "d={d}: radius {r}");
                } else {
                    assert!((r - t.seesaw_radius).abs() < 1e-5, "d=1: radius {r}");
                }
                // Mass per unit area of the robot's scale² against a bar of the
                // tuned radius and density.
                let len = (a.distance(b) / s) as f64;
                let area = |rr: f64| len * 2.0 * rr + std::f64::consts::PI * rr * rr;
                let want = t.seesaw_density as f64 * area(t.seesaw_radius);
                let got = density as f64 * area(r);
                assert!((got / want - 1.0).abs() < 1e-3, "d={d}: mass {got} vs {want}");
                seen[k] += 1;
            }
        }
    }
    assert!(seen[0] > 100 && seen[1] > 100, "{seen:?}");
}

#[test]
fn platform_timing_lets_a_robot_board() {
    // The deck lingers within the boarding gap of the near rim for at least
    // the tuned window each cycle, and returns there every period.
    let t = Tuning::default();
    for seed in 0..60 {
        for &s in &SCALES {
            for d in [0.3f32, 0.7, 1.0] {
                let l = layout(&gp(seed, d, s, 60.0, vec![F::Platform]));
                let tau = (s / GRAVITY).sqrt();
                for m in &l.course.movers {
                    let Motion::Slide { travel, period } = m.motion else { panic!() };
                    let gap = t.platform_board_gap as f32 * s;
                    // Sample one cycle.
                    let n = 4000;
                    let dt = period / n as f32;
                    let near = (0..n)
                        .filter(|&i| {
                            let (dx, dy, _) = m.scheduled_transform(i as f32 * dt).unwrap();
                            (dx * dx + dy * dy).sqrt() <= gap
                        })
                        .count() as f32
                        * dt;
                    let want = t.platform_window_hard as f32 * tau;
                    assert!(near >= want * 0.98, "window {near} s < {want} s (s={s}, d={d})");
                    let (dx, dy, _) = m.scheduled_transform(period).unwrap();
                    assert!((dx * dx + dy * dy).sqrt() <= 1e-3 * travel.length().max(1.0));
                    // Peak acceleration within the tuned hard limit (2π²·|travel|/P²).
                    let acc = 2.0 * std::f32::consts::PI.powi(2) * travel.length() / (period * period);
                    assert!(acc <= t.platform_accel_hard as f32 * GRAVITY * 1.001, "accel {acc} (s={s})");
                    // Waiting for the deck costs at most about 21 τ.
                    assert!(period <= 21.5 * tau, "period {period} s = {} τ", period / tau);
                }
            }
        }
    }
}

#[test]
fn crazy_tuning_with_moving_kinds_is_sanitized() {
    let t = Tuning {
        moving_min_intensity: f64::NAN,
        platform_deck_easy: -3.0,
        platform_travel_min: 0.0,
        platform_travel_max: f64::INFINITY,
        platform_end_gap: -1.0,
        platform_accel_hard: 0.0,
        platform_window_hard: 1e9,
        seesaw_len_min: 0.0,
        seesaw_slope_max: 1e9,
        seesaw_offset: 0.9,
        seesaw_density: 0.0,
        seesaw_damping_hard: f64::NAN,
        loose_count_max: 1000,
        loose_height_max: 1e9,
        loose_gap_min: 0.0,
        loose_density_hard: f32::INFINITY,
        ..Tuning::default()
    };
    for seed in 0..30 {
        for &s in &SCALES {
            for d in [0.0, 0.5, 1.0] {
                let c = generate_with(&gp(seed, d, s, 60.0, F::ALL.to_vec()), &t);
                let issues = validate_course(&c);
                assert!(!has_errors(&issues), "{issues:?}");
                assert!(c.movers.len() <= MAX_MOVING_PARTS);
            }
        }
    }
}
