//! Property-style tests over many seeds × difficulties × scales × feature
//! subsets.

use std::collections::HashSet;
use tobor_model::{
    CourseRole, CourseSpec, GenParams, Polyline, TerrainFeature as F, Vec2,
    has_errors, validate_course,
};
use tobor_model::limits::MAX_COURSE_POINTS;
use tobor_terrain::{Tuning, generate, generate_layout, generate_with, ground_height, normalize};

const OBSTACLES: [F; 6] = [F::Slope, F::Rough, F::Step, F::Stairs, F::Gap, F::Hurdle];
const SCALES: [f32; 5] = [0.1, 0.5, 1.0, 1.55, 10.0];

fn gp(seed: u32, difficulty: f32, scale: f32, length_scales: f32, features: Vec<F>) -> GenParams {
    GenParams { seed, difficulty, scale, length: length_scales * scale, features }
}

/// Feature subset from a 6-bit mask over `OBSTACLES`.
fn subset(mask: u32) -> Vec<F> {
    OBSTACLES.iter().enumerate().filter(|(i, _)| mask & (1 << i) != 0).map(|(_, f)| *f).collect()
}

fn pts(c: &CourseSpec) -> &[Vec2] {
    &c.terrain[0].points
}

/// Every structural property a generated course must have.
fn check_course(p: &GenParams, c: &CourseSpec) {
    let n = normalize(p);
    let s = n.scale;
    let ctx = format!("{p:?}");
    assert!(!has_errors(&validate_course(c)), "validation errors {:?} for {ctx}", validate_course(c));
    assert_eq!(c.terrain.len(), 1, "{ctx}");
    assert_eq!(c.role, CourseRole::Train);
    let ps = pts(c);
    assert!(ps.len() >= 2 && ps.len() < MAX_COURSE_POINTS / 4, "{} points {ctx}", ps.len());
    for w in ps.windows(2) {
        assert!(w[0].is_finite() && w[1].is_finite(), "{ctx}");
        assert!(w[1].x >= w[0].x, "x decreases at {:?} {ctx}", w);
        assert!(w[0].distance(w[1]) >= 0.999e-3 * s, "tiny segment {:?} {ctx}", w);
    }
    // Start and goal.
    assert_eq!(c.start.x, 0.0, "{ctx}");
    assert_eq!(c.start.y, 0.0, "{ctx}");
    let len_m = n.length_scales as f32 * s;
    assert!((c.goal.x - len_m).abs() <= 1e-4 * len_m.max(1.0), "goal.x {} vs {len_m} {ctx}", c.goal.x);
    if p.length.is_finite() && p.length > 0.0 {
        let asked = p.length.clamp(3.0 * s, f32::MAX);
        if asked <= 400.0 * s && asked >= 1.0 {
            assert!((c.goal.x - asked).abs() <= 0.01 * s, "goal.x {} vs asked {asked} {ctx}", c.goal.x);
        }
    }
    assert!((c.goal_radius - (0.6 * s).max(0.3)).abs() < 1e-6, "{ctx}");
    assert_eq!(ground_height(c, c.start.x), Some(c.start.y), "start off surface {ctx}");
    assert_eq!(ground_height(c, c.goal.x), Some(c.goal.y), "goal off surface {ctx}");
    // Flat margins and pads.
    assert!(ps[0].x <= -5.0 * s, "{ctx}");
    assert!(ps[ps.len() - 1].x >= c.goal.x + 5.0 * s, "{ctx}");
    for i in 0..=40 {
        let f = i as f32 / 40.0;
        let xs = -5.0 * s + f * 8.0 * s; // [-5, 3] scales around the start
        assert_eq!(ground_height(c, xs), Some(c.start.y), "start pad not flat at {xs} {ctx}");
        let xg = c.goal.x - 1.5 * s + f * 6.5 * s; // [-1.5, +5] around the goal
        assert_eq!(ground_height(c, xg), Some(c.goal.y), "goal pad not flat at {xg} {ctx}");
    }
}

#[test]
fn valid_over_many_params() {
    let mut count = 0;
    for seed in 0..40u32 {
        for di in 0..=8 {
            let d = di as f32 / 8.0;
            for &s in &SCALES {
                let mask = (seed * 7 + di) % 64;
                for features in [F::STATIC.to_vec(), subset(mask)] {
                    for len in [3.0, 12.0, 30.0, 120.0] {
                        let p = gp(seed, d, s, len, features.clone());
                        check_course(&p, &generate(&p));
                        count += 1;
                    }
                }
            }
        }
    }
    assert!(count > 10_000);
}

#[test]
fn long_courses_stay_in_limits() {
    for seed in 0..20 {
        for &s in &SCALES {
            let p = gp(seed, 1.0, s, 500.0, F::STATIC.to_vec());
            let c = generate(&p);
            check_course(&p, &c);
            assert!(c.point_count() < 8000, "{}", c.point_count());
        }
    }
}

#[test]
fn deterministic_and_order_independent() {
    for seed in [0, 1, 99, 123_456, u32::MAX] {
        for d in [0.0, 0.3, 0.77, 1.0] {
            let p = gp(seed, d, 1.55, 30.0, F::STATIC.to_vec());
            let a = generate(&p);
            assert_eq!(a, generate(&p));
            let mut rev = F::STATIC.to_vec();
            rev.reverse();
            rev.extend(F::STATIC);
            let q = GenParams { features: rev, ..p.clone() };
            assert_eq!(a, generate(&q));
        }
    }
}

fn fingerprint() -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for seed in 0..20 {
        let c = generate(&gp(seed, 0.8, 1.0, 30.0, F::STATIC.to_vec()));
        for p in pts(&c) {
            for v in [p.x.to_bits(), p.y.to_bits()] {
                h ^= v as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

/// Guards against accidental changes to the generator's output and against
/// platform differences. Update the constant deliberately when the generator
/// or the default tuning changes.
#[test]
fn golden_fingerprint_is_stable() {
    let h = fingerprint();
    println!("fingerprint {h:#018x}");
    assert_eq!(h, GOLDEN);
}

const GOLDEN: u64 = 0xbcd3_426a_b80f_7434;

#[test]
fn flat_only_is_perfectly_flat() {
    for seed in 0..50 {
        for d in [0.0, 0.5, 1.0] {
            for features in [vec![], vec![F::Flat], vec![F::Flat, F::Flat]] {
                let p = gp(seed, d, 1.0, 30.0, features);
                let l = generate_layout(&p, &Tuning::default());
                assert!(l.obstacles.is_empty());
                assert!(pts(&l.course).iter().all(|q| q.y == 0.0));
                assert_eq!(l.course.point_count(), 2);
            }
        }
    }
}

#[test]
fn difficulty_zero_is_flat() {
    for seed in 0..100 {
        let c = generate(&gp(seed, 0.0, 1.0, 30.0, F::STATIC.to_vec()));
        assert!(pts(&c).iter().all(|q| q.y == 0.0));
    }
}

#[test]
fn only_allowed_features_appear() {
    for mask in 0..64u32 {
        let allowed = subset(mask);
        let set: HashSet<F> = allowed.iter().copied().collect();
        let vertical_ok = [F::Step, F::Stairs, F::Gap, F::Hurdle].iter().any(|f| set.contains(f));
        let sloped_ok = [F::Slope, F::Rough, F::Hurdle].iter().any(|f| set.contains(f));
        for seed in 0..12 {
            for d in [0.3, 0.7, 1.0] {
                let s = 1.0;
                let p = gp(seed, d, s, 40.0, allowed.clone());
                let l = generate_layout(&p, &Tuning::default());
                for o in &l.obstacles {
                    assert!(set.contains(&o.feature), "{:?} not allowed (mask {mask})", o.feature);
                }
                for w in pts(&l.course).windows(2) {
                    let (dx, dy) = (w[1].x - w[0].x, w[1].y - w[0].y);
                    if dx == 0.0 {
                        assert!(vertical_ok, "vertical face without step/stairs/gap/hurdle");
                        // Deeper than any step, riser or hurdle: a pit wall.
                        let t = Tuning::default();
                        let tallest = t.step_up_max.max(t.step_down_max).max(t.hurdle_height_max).max(t.stairs_riser_max);
                        if dy.abs() as f64 > tallest * s as f64 * 1.0001 {
                            assert!(set.contains(&F::Gap), "deep drop without gaps");
                        }
                    } else if dy != 0.0 {
                        assert!(sloped_ok, "sloped segment without slope/rough/hurdle (mask {mask})");
                    }
                }
            }
        }
    }
}

#[test]
fn every_feature_appears_when_allowed() {
    for f in OBSTACLES {
        let mut seen = 0;
        for seed in 0..20 {
            let l = generate_layout(&gp(seed, 0.8, 1.0, 30.0, vec![f]), &Tuning::default());
            seen += l.obstacles.iter().filter(|o| o.feature == f).count();
        }
        assert!(seen >= 20, "{f:?} appeared only {seen} times");
    }
}

#[test]
fn ups_and_downs_both_occur() {
    let t = Tuning::default();
    for f in [F::Step, F::Stairs, F::Slope] {
        let (mut up, mut down) = (0, 0);
        for seed in 0..40 {
            let l = generate_layout(&gp(seed, 1.0, 1.0, 30.0, vec![f]), &t);
            for o in &l.obstacles {
                if o.rise > 0.0 {
                    up += 1;
                } else if o.rise < 0.0 {
                    down += 1;
                }
            }
        }
        assert!(up >= 20 && down >= 20, "{f:?}: {up} up, {down} down");
    }
}

#[test]
fn gaps_are_deep_pits() {
    let t = Tuning::default();
    for seed in 0..40 {
        for &s in &SCALES {
            let l = generate_layout(&gp(seed, 1.0, s, 30.0, vec![F::Gap]), &t);
            let ps = pts(&l.course);
            let mut pits = 0;
            for w in ps.windows(4) {
                // down, across, up
                if w[0].x == w[1].x && w[1].y < w[0].y - 1.4 * s {
                    pits += 1;
                    assert_eq!(w[1].y, w[2].y);
                    assert!(w[2].x > w[1].x);
                    assert_eq!(w[2].x, w[3].x);
                    let rim = w[0].y.min(w[3].y);
                    assert!(rim - w[1].y >= 1.5 * s * 0.9999, "pit too shallow");
                    let width = w[2].x - w[1].x;
                    assert!(width <= t.gap_width_max as f32 * s * 1.0001);
                    assert!(width >= t.gap_width_min as f32 * s * 0.9999);
                }
            }
            assert_eq!(pits, l.obstacles.len());
        }
    }
}

#[test]
fn magnitudes_respect_tuning_maxima() {
    let t = Tuning::default();
    for seed in 0..60 {
        let s = 1.55;
        let l = generate_layout(&gp(seed, 1.0, s, 60.0, F::STATIC.to_vec()), &t);
        for o in &l.obstacles {
            let max = match o.feature {
                F::Step => t.step_up_max.max(t.step_down_max),
                F::Stairs => t.stairs_riser_max,
                F::Hurdle => t.hurdle_height_max,
                F::Gap => t.gap_width_max,
                F::Rough => t.rough_amp_max,
                F::Slope => t.slope_grade_max * t.slope_len_max,
                F::Flat | F::Platform | F::Seesaw | F::Loose => 0.0,
            } as f32
                * s;
            assert!(o.size <= max * 1.0001, "{o:?} exceeds {max}");
            assert!(o.intensity > 0.0 && o.intensity <= 1.0);
            if o.feature == F::Step && o.rise > 0.0 {
                assert!(o.rise <= t.step_up_max as f32 * s * 1.0001);
            }
        }
        // No vertical face (other than a pit wall) taller than the biggest drop.
        for w in pts(&l.course).windows(2) {
            if w[0].x == w[1].x {
                let dy = (w[1].y - w[0].y).abs();
                assert!(dy <= t.step_down_max as f32 * s * 1.0001 || dy >= 1.5 * s * 0.999, "face {dy}");
            }
        }
    }
}

#[test]
fn magnitude_curve_shapes_the_dial() {
    // Obstacle intensity is (1 − c)·d + c·d² times a fraction in [floor, 1].
    for c in [0.0, 0.5, 1.0] {
        let t = Tuning { magnitude_curve: c, ..Tuning::default() };
        for d in [0.1f32, 0.3, 0.5, 0.8, 1.0] {
            let dd = d as f64;
            let m = (1.0 - c) * dd + c * dd * dd;
            let mut max_seen = 0.0f64;
            for seed in 0..40 {
                let l = generate_layout(&gp(seed, d, 1.0, 60.0, F::STATIC.to_vec()), &t);
                for o in &l.obstacles {
                    let i = o.intensity as f64;
                    assert!(i <= m * 1.0001 + 1e-6, "c={c} d={d}: intensity {i} above {m}");
                    assert!(i >= m * t.magnitude_floor * 0.9999 - 1e-6, "c={c} d={d}: intensity {i} below the floor");
                    max_seen = max_seen.max(i);
                }
            }
            assert!(max_seen > 0.9 * m, "c={c} d={d}: the top of the range never occurs ({max_seen} vs {m})");
        }
    }
    // The default curve keeps the low end gentle: at difficulty 0.3 no
    // obstacle exceeds 9 % of the maxima.
    let t = Tuning::default();
    for seed in 0..40 {
        for o in &generate_layout(&gp(seed, 0.3, 1.0, 60.0, F::STATIC.to_vec()), &t).obstacles {
            assert!(o.intensity <= 0.09 * 1.0001, "{o:?}");
        }
    }
}

#[test]
fn scale_invariance_is_exact() {
    for seed in 0..30 {
        for d in [0.0, 0.2, 0.5, 0.9, 1.0] {
            for features in [F::STATIC.to_vec(), subset(seed % 64)] {
                for len in [30.0f32, 47.3] {
                    let base = generate_layout(&gp(seed, d, 1.0, len, features.clone()), &Tuning::default());
                    for s in [0.1f32, 0.37, 0.5, 1.55, 3.3, 10.0] {
                        let l = generate_layout(&gp(seed, d, s, len, features.clone()), &Tuning::default());
                        let (a, b) = (pts(&base.course), pts(&l.course));
                        assert_eq!(a.len(), b.len(), "point count differs at scale {s}");
                        for (p, q) in a.iter().zip(b) {
                            assert_eq!(q.x, p.x * s);
                            assert_eq!(q.y, p.y * s);
                        }
                        assert_eq!(l.course.start, base.course.start * s);
                        assert_eq!(l.course.goal, base.course.goal * s);
                        let fa: Vec<F> = base.obstacles.iter().map(|o| o.feature).collect();
                        let fb: Vec<F> = l.obstacles.iter().map(|o| o.feature).collect();
                        assert_eq!(fa, fb);
                    }
                }
            }
        }
    }
}

/// Hardness measure: total vertical variation per unit length, in scales.
fn hardness(c: &CourseSpec, s: f32) -> f64 {
    let sum: f64 = pts(c).windows(2).map(|w| ((w[1].y - w[0].y).abs() / s) as f64).sum();
    sum / (c.goal.x / s) as f64
}

#[test]
fn difficulty_is_monotone_on_average() {
    let t = Tuning::default();
    let mut prev = (-1.0f64, -1.0f64, 0.0f64, 0.0f64);
    for di in 0..=10 {
        let d = di as f32 / 10.0;
        let (mut hard, mut count, mut kinds, mut inten) = (0.0, 0.0, 0.0, 0.0);
        let mut n_obs = 0.0;
        let seeds = 200;
        for seed in 0..seeds {
            let l = generate_layout(&gp(seed, d, 1.0, 40.0, F::STATIC.to_vec()), &t);
            hard += hardness(&l.course, 1.0);
            count += l.obstacles.len() as f64;
            let k: HashSet<F> = l.obstacles.iter().map(|o| o.feature).collect();
            kinds += k.len() as f64;
            for o in &l.obstacles {
                inten += o.intensity as f64;
                n_obs += 1.0;
            }
        }
        let n = seeds as f64;
        let cur = (hard / n, count / n, kinds / n, if n_obs > 0.0 { inten / n_obs } else { 0.0 });
        println!("d={d:.1} hardness={:.3} obstacles={:.2} kinds={:.2} intensity={:.3}", cur.0, cur.1, cur.2, cur.3);
        if di == 0 {
            assert_eq!(cur.0, 0.0);
        } else {
            assert!(cur.0 > prev.0, "hardness not increasing at d={d}");
            assert!(cur.1 >= prev.1 * 0.97, "obstacle count dropped at d={d}");
            assert!(cur.2 >= prev.2 * 0.97, "variety dropped at d={d}");
            assert!(cur.3 > prev.3, "intensity not increasing at d={d}");
        }
        prev = cur;
    }
    assert!(prev.2 >= 3.5, "too little variety at difficulty 1: {}", prev.2);
}

#[test]
fn seeds_give_varied_courses() {
    let t = Tuning::default();
    let mut seqs = HashSet::new();
    let mut counts = HashSet::new();
    let mut nets = Vec::new();
    let mut firsts = HashSet::new();
    let n = 100;
    for seed in 0..n {
        let l = generate_layout(&gp(seed, 0.7, 1.0, 40.0, F::STATIC.to_vec()), &t);
        let seq: Vec<F> = l.obstacles.iter().map(|o| o.feature).collect();
        if let Some(f) = seq.first() {
            firsts.insert(*f);
        }
        counts.insert(seq.len());
        seqs.insert(seq);
        nets.push((l.course.goal.y - l.course.start.y) as f64);
    }
    assert!(seqs.len() >= 95, "only {} distinct feature sequences", seqs.len());
    assert!(counts.len() >= 4, "obstacle counts barely vary: {counts:?}");
    assert!(firsts.len() == 6, "first obstacle kind barely varies: {firsts:?}");
    let mean = nets.iter().sum::<f64>() / n as f64;
    let sd = (nets.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    assert!(sd > 0.5, "net elevation barely varies: sd {sd}");
    // Rhythm: spread of obstacle spacing differs between courses.
    let mut cv = Vec::new();
    for seed in 0..n {
        let l = generate_layout(&gp(seed, 0.7, 1.0, 60.0, F::STATIC.to_vec()), &t);
        let gaps: Vec<f64> =
            l.obstacles.windows(2).map(|w| (w[1].x_start - w[0].x_end) as f64).collect();
        if gaps.len() >= 3 {
            let m = gaps.iter().sum::<f64>() / gaps.len() as f64;
            let sd = (gaps.iter().map(|g| (g - m).powi(2)).sum::<f64>() / gaps.len() as f64).sqrt();
            cv.push(sd / m);
        }
    }
    let lo = cv.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = cv.iter().cloned().fold(0.0, f64::max);
    assert!(hi - lo > 0.4, "rhythm too uniform: cv {lo}..{hi}");
}

#[test]
fn easier_obstacles_tend_to_come_first() {
    let t = Tuning::default();
    let (mut first, mut second) = (0.0, 0.0);
    for seed in 0..300 {
        let l = generate_layout(&gp(seed, 1.0, 1.0, 60.0, F::STATIC.to_vec()), &t);
        let mid = l.course.goal.x / 2.0;
        for o in &l.obstacles {
            if o.x_end < mid {
                first += o.intensity as f64;
            } else {
                second += o.intensity as f64;
            }
        }
    }
    // Per-obstacle averages would be cleaner, but sums are close enough as
    // obstacle density is roughly uniform; require a clear margin anyway.
    assert!(second > first * 1.05, "first half {first}, second half {second}");
}

#[test]
fn crazy_params_are_clamped() {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    for d in [nan, -1.0, -inf, 1e9, inf, 0.5] {
        for s in [nan, 0.0, -3.0, 1e-9, 1e6, inf, -inf, 1.0] {
            for len in [nan, -5.0, 0.0, 1e-3, 1e12, inf, -inf, 20.0] {
                for features in [vec![], F::STATIC.to_vec()] {
                    let p = GenParams { seed: 5, difficulty: d, scale: s, length: len, features };
                    let c = generate(&p);
                    check_course(&p, &c);
                }
            }
        }
    }
    let base = |d: f32, s: f32| generate(&GenParams { seed: 3, difficulty: d, scale: s, length: 30.0, features: F::STATIC.to_vec() });
    assert_eq!(base(5.0, 1.0).terrain, base(1.0, 1.0).terrain);
    assert_eq!(base(-5.0, 1.0).terrain, base(0.0, 1.0).terrain);
    assert_eq!(base(nan, 1.0).terrain, base(0.0, 1.0).terrain);
    assert_eq!(base(0.5, 1e6).terrain, base(0.5, 10.0).terrain);
    assert_eq!(base(0.5, 0.0).terrain, base(0.5, 0.1).terrain);
    let n = normalize(&GenParams { seed: 0, difficulty: 0.5, scale: 1.0, length: 1e12, features: vec![] });
    assert!(n.length_scales <= 500.0);
}

#[test]
fn crazy_tuning_is_sanitized() {
    let t = Tuning {
        back_margin: f64::NAN,
        run_up_min: -4.0,
        run_up_max: -10.0,
        spacing_easy: 0.0,
        spacing_hard: f64::INFINITY,
        min_flat: -1.0,
        step_up_max: 1e9,
        stairs_steps_max: 0,
        rough_spacing: 0.0,
        rough_len_min: 1e9,
        gap_width_min: 1e9,
        pit_depth: 0.0,
        slope_len_max: -1.0,
        hurdle_width_max: f64::NAN,
        min_feature: 0.0,
        ..Tuning::default()
    };
    for seed in 0..30 {
        for d in [0.0, 0.5, 1.0] {
            let c = generate_with(&gp(seed, d, 1.0, 30.0, F::STATIC.to_vec()), &t);
            assert!(!has_errors(&validate_course(&c)));
            assert!(pts(&c).windows(2).all(|w| w[1].x >= w[0].x && w[0].distance(w[1]) >= 0.999e-3));
        }
    }
}

#[test]
fn ground_height_on_handmade_course() {
    let course = CourseSpec {
        movers: Vec::new(),
        id: "t".into(),
        name: "t".into(),
        terrain: vec![
            Polyline {
                points: vec![
                    Vec2::new(-5.0, 0.0),
                    Vec2::new(0.0, 0.0),
                    Vec2::new(2.0, 1.0),
                    Vec2::new(2.0, -2.0), // vertical face down into a pit
                    Vec2::new(3.0, -2.0),
                    Vec2::new(3.0, 0.5),
                    Vec2::new(6.0, 0.5),
                ],
            },
            // A shelf above part of the first line, drawn right to left.
            Polyline { points: vec![Vec2::new(5.0, 2.0), Vec2::new(4.0, 2.0)] },
        ],
        start: Vec2::new(-1.0, 0.0),
        goal: Vec2::new(5.5, 0.5),
        goal_radius: 0.5,
        role: CourseRole::Test,
    };
    assert_eq!(ground_height(&course, -5.0), Some(0.0));
    assert_eq!(ground_height(&course, -6.0), None);
    assert_eq!(ground_height(&course, 6.01), None);
    assert_eq!(ground_height(&course, f32::NAN), None);
    assert_eq!(ground_height(&course, 1.0), Some(0.5));
    assert_eq!(ground_height(&course, 2.0), Some(1.0)); // top of the face
    assert_eq!(ground_height(&course, 2.5), Some(-2.0)); // pit floor
    assert_eq!(ground_height(&course, 3.0), Some(0.5));
    assert_eq!(ground_height(&course, 4.5), Some(2.0)); // topmost of two lines
    assert_eq!(ground_height(&course, 5.5), Some(0.5));
    let empty = CourseSpec { terrain: vec![], ..course };
    assert_eq!(ground_height(&empty, 0.0), None);
}

#[test]
fn ground_height_on_generated_courses() {
    for seed in 0..30 {
        let c = generate(&gp(seed, 1.0, 1.0, 30.0, F::STATIC.to_vec()));
        let ps = pts(&c);
        assert_eq!(ground_height(&c, ps[0].x - 0.01), None);
        assert_eq!(ground_height(&c, ps[ps.len() - 1].x + 0.01), None);
        // At every interior non-vertical point the height matches the vertex.
        for w in ps.windows(3) {
            if w[0].x < w[1].x && w[1].x < w[2].x {
                assert_eq!(ground_height(&c, w[1].x), Some(w[1].y));
            }
        }
        // Midpoints of segments interpolate.
        for w in ps.windows(2) {
            if w[1].x > w[0].x {
                let xm = 0.5 * (w[0].x + w[1].x);
                let y = ground_height(&c, xm).unwrap();
                assert!((y - 0.5 * (w[0].y + w[1].y)).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn generation_is_fast() {
    let all = F::STATIC.to_vec();
    let n = 2000;
    let t0 = std::time::Instant::now();
    let mut total = 0;
    for i in 0..n {
        total += generate(&gp(i, (i % 11) as f32 / 10.0, 1.0, 60.0, all.clone())).point_count();
    }
    let per = t0.elapsed().as_secs_f64() / n as f64;
    println!("{:.1} µs per 60-scale course ({} points avg)", per * 1e6, total / n as usize);
    assert!(per < 1e-3, "{per} s per course");
}
